"""Explicit, local target-tokenizer conversion of bounded content workloads."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from .corpus import file_hash
from .errors import AgentGenError
from .prefix import materialize_many, tokenize_sequence
from .schema import CorpusData, Provenance
from .validation import validate_data


class LocalTokenizer:
    """Pinned tokenizer.json plus its actual Jinja chat template; no model download."""

    def __init__(self, directory: str | Path, *, revision: str):
        self.directory = Path(directory)
        self.revision = revision
        tokenizer_path = self.directory / "tokenizer.json"
        if not tokenizer_path.is_file():
            raise AgentGenError(f"missing tokenizer file: {tokenizer_path}", status="unavailable")
        try:
            self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        except Exception as exc:
            # The native tokenizers binding raises a plain Exception on parse errors.
            raise AgentGenError(f"cannot load tokenizer file: {tokenizer_path}") from exc
        config_path = self.directory / "tokenizer_config.json"
        self.config = json.loads(config_path.read_text()) if config_path.exists() else {}
        if not isinstance(self.config, dict):
            raise AgentGenError(f"expected a JSON object in {config_path}")
        self.template = self.config.get("chat_template")
        if self.template is not None and not isinstance(self.template, str):
            raise AgentGenError("select one explicit string chat template before conversion")
        self.template_revision = (
            "sha256:" + hashlib.sha256(self.template.encode()).hexdigest()
            if self.template
            else None
        )
        self.manifest = {
            "revision": revision,
            "tokenizer_sha256": file_hash(self.directory / "tokenizer.json"),
            "template_revision": self.template_revision,
            "config_sha256": file_hash(config_path) if config_path.exists() else None,
        }

    def encode(self, text: str, *, add_special_tokens: bool = False):
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens)

    def require_unmodified_lengths(self) -> None:
        if not self.revision.strip() or self.tokenizer.truncation or self.tokenizer.padding:
            raise AgentGenError("pin a tokenizer without automatic truncation or padding")

    def get_vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size(with_added_tokens=True)

    def apply_chat_template(
        self, messages: list[dict], *, tokenize: bool = True, add_generation_prompt: bool = True
    ):
        if self.template is None:
            raise AgentGenError(
                "messages require an explicit local chat template", status="unavailable"
            )

        def reject(message):
            raise AgentGenError(f"chat template rejected input: {message}")

        environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        environment.globals["raise_exception"] = reject
        template = environment.from_string(self.template)
        values = {key: value for key, value in self.config.items() if key.endswith("_token")}
        rendered = template.render(
            messages=messages, tools=None, add_generation_prompt=add_generation_prompt, **values
        )
        return self.encode(rendered).ids if tokenize else rendered


def _record_request_source(request, operation: str) -> None:
    fields = (
        "tokenizer",
        "template",
        "input_length",
        "output_length",
        "planned_input_length",
        "actual_input_length",
        "planned_output_length",
        "actual_output_length",
    )
    source = {field: getattr(request, field) for field in fields}
    source["provenance"] = {key: value.model_dump() for key, value in request.provenance.items()}
    request.metadata.setdefault("content_conversion_history", []).append(
        {"operation": operation, "source": source}
    )


def _preserve_source_count(request, side: str) -> None:
    field, source_field = f"{side}_length", f"source_{side}_length"
    if getattr(request, source_field) is None:
        value = getattr(request, field)
        setattr(request, source_field, value)
        request.provenance[source_field] = (
            request.provenance[field].model_copy(deep=True)
            if value is not None and field in request.provenance
            else Provenance(
                state="derived" if value is not None else "unknown",
                method="copy_canonical_source_length",
                inputs=[request.id],
                parameters={"field": field},
            )
        )


def tokenize_data(data: CorpusData, tokenizer: LocalTokenizer) -> tuple[CorpusData, dict]:
    """Retain source counts, materialize actual target payload, and record both lengths."""
    if data.contexts or any(sequence.parts for sequence in data.sequences):
        raise AgentGenError(
            "retokenization of token-indexed inheritance requires an explicit span remapping",
            status="unavailable",
        )
    output = data.model_copy(deep=True)
    roles = {}
    for request in output.requests:
        for side in ("input", "output"):
            roles.setdefault(getattr(request, f"{side}_sequence_id"), set()).add(side)
    converted = {}
    for sequence in output.sequences:
        if sequence.messages is not None or sequence.text is not None:
            sequence_roles = roles.get(sequence.id, {"input"})
            if sequence.messages is not None and len(sequence_roles) > 1:
                raise AgentGenError(
                    "one messages sequence cannot use both input and completion serialization",
                    status="unavailable",
                    details={"sequence_id": sequence.id},
                )
            converted[sequence.id] = tokenize_sequence(
                sequence,
                tokenizer,
                tokenizer_revision=tokenizer.revision,
                template_revision=tokenizer.template_revision
                if sequence.messages is not None
                else None,
                add_generation_prompt="output" not in sequence_roles,
            )
    output.sequences = [converted.get(sequence.id, sequence) for sequence in output.sequences]
    measurements = []
    for request in output.requests:
        _record_request_source(request, "actual_target_tokenizer")
        for side in ("input", "output"):
            sequence_id = getattr(request, f"{side}_sequence_id")
            if sequence_id not in converted:
                raise AgentGenError(
                    f"missing {side} text/messages for tokenizer conversion", status="unavailable"
                )
            sequence = converted[sequence_id]
            source = getattr(request, f"{side}_length")
            _preserve_source_count(request, side)
            setattr(request, f"planned_{side}_length", sequence.length)
            setattr(request, f"actual_{side}_length", sequence.length)
            for field in (f"planned_{side}_length", f"actual_{side}_length"):
                request.provenance[field] = Provenance(
                    state="derived",
                    method="actual_target_tokenizer",
                    version=tokenizer.revision,
                    inputs=[sequence_id],
                    parameters=tokenizer.manifest,
                )
            measurements.append(
                {
                    "request_id": request.id,
                    "side": side,
                    "source_length": source,
                    "target_length": sequence.length,
                }
            )
        request.tokenizer = tokenizer.revision
        request.template = converted[request.input_sequence_id].template
        for field in ("tokenizer", "template"):
            request.provenance[field] = Provenance(
                state="derived",
                method="actual_target_tokenizer",
                version=tokenizer.revision,
                inputs=[request.input_sequence_id],
                parameters=tokenizer.manifest,
            )
    check = validate_data(output)
    if check.errors:
        raise AgentGenError(
            "target-tokenizer conversion violated data contract", details=check.model_dump()
        )
    return output, {
        "status": "satisfied",
        "tokenizer": tokenizer.manifest,
        "measurements": measurements,
        "source_histories": "fixed recorded content",
        "message_serialization": {
            "input": "chat_template_with_generation_prompt",
            "output": "chat_template_without_generation_prompt",
        },
        "output_semantics": "tokenized recorded completions; future generated length is not guaranteed",
    }


def materialize_inputs(
    data: CorpusData, *, vocab_size: int, tokenizer_revision: str, seed: int = 0
) -> tuple[CorpusData, dict]:
    """Resolve input IDs, preserving existing content and marking synthesis explicitly."""
    output = data.model_copy(deep=True)
    resolver = {sequence.id: sequence for sequence in output.sequences}
    needed = {request.input_sequence_id for request in output.requests}
    if None in needed or not needed <= resolver.keys():
        raise AgentGenError(
            "materialization needs input sequence representations", status="unavailable"
        )
    for request in output.requests:
        output_sequence = resolver.get(request.output_sequence_id)
        if output_sequence is not None:
            if output_sequence.id in needed and output_sequence.tokens is None:
                raise AgentGenError(
                    "input synthesis cannot also replace a recorded output sequence",
                    status="unavailable",
                )
            if output_sequence.tokenizer not in {None, tokenizer_revision}:
                raise AgentGenError(
                    "output content uses a different tokenizer; convert both sides explicitly",
                    status="unavailable",
                )
    dependencies = set(needed)
    pending = list(needed)
    while pending:
        current = pending.pop()
        for part in resolver[current].parts or []:
            if part.sequence_id not in resolver:
                raise AgentGenError(
                    "input materialization has a missing composite dependency", status="unavailable"
                )
            if part.sequence_id not in dependencies:
                dependencies.add(part.sequence_id)
                pending.append(part.sequence_id)
    sequences = [resolver[key] for key in sorted(needed)]
    tokens, report = materialize_many(
        [resolver[key] for key in sorted(dependencies)],
        vocab_size=vocab_size,
        seed=seed,
        target_tokenizer=tokenizer_revision,
    )
    synthetic = {}

    def is_synthetic(sequence_id):
        if sequence_id not in synthetic:
            sequence = resolver[sequence_id]
            if sequence.tokens is not None:
                provenance = sequence.provenance.get("tokens")
                synthetic[sequence_id] = provenance is not None and provenance.state == "synthetic"
            elif sequence.parts is not None:
                synthetic[sequence_id] = any(
                    is_synthetic(part.sequence_id) for part in sequence.parts
                )
            else:
                synthetic[sequence_id] = True
        return synthetic[sequence_id]

    for sequence in sequences:
        is_synthetic(sequence.id)
    for sequence in sequences:
        values = sequence.model_dump()
        source = {
            field: values[field]
            for field in (
                "length",
                "length_exact",
                "tokenizer",
                "template",
                "vocab_size",
                "representation",
            )
        }
        source["provenance"] = dict(values["provenance"])
        values["metadata"].setdefault("content_conversion_history", []).append(
            {
                "operation": "input_materialization",
                "source": source,
                "target_tokenizer": tokenizer_revision,
            }
        )
        values.update(
            tokens=tokens[sequence.id],
            tokenizer=tokenizer_revision,
            vocab_size=vocab_size,
            length=len(tokens[sequence.id]),
            length_exact=True,
            representation="tokens",
            parts=None,
            blocks=None,
            payload_ref=None,
            unknown_tail_length=0,
        )
        if sequence.tokens is None:
            values.update(text=None, messages=None, template=None)
            for field in ("text", "messages", "template"):
                values["provenance"][field] = Provenance(
                    state="not_applicable",
                    method="materialized_token_payload",
                    inputs=[sequence.id],
                ).model_dump()
            values["provenance"]["tokens"] = Provenance(
                state="synthetic" if synthetic[sequence.id] else "derived",
                method="known_prefix_materialization"
                if synthetic[sequence.id]
                else "composite_token_assembly",
                version=report.get("algorithm", "materialize-v1"),
                seed=seed if synthetic[sequence.id] else None,
                inputs=[sequence.id],
                parameters={"tokenizer": tokenizer_revision, "vocab_size": vocab_size},
            ).model_dump()
        values["metadata"].setdefault("source_representation", sequence.representation)
        for field in (
            "length",
            "length_exact",
            "tokenizer",
            "vocab_size",
            "representation",
            "unknown_tail_length",
        ):
            values["provenance"][field] = Provenance(
                state="derived",
                method="materialized_token_payload",
                version=tokenizer_revision,
                inputs=[sequence.id],
                parameters={"synthetic_tokens": synthetic[sequence.id]},
            ).model_dump()
        for field in ("parts", "blocks", "payload_ref"):
            values["provenance"][field] = Provenance(
                state="not_applicable", method="materialized_token_payload", inputs=[sequence.id]
            ).model_dump()
        resolver[sequence.id] = type(sequence).model_validate(values)
    output.sequences = [resolver[sequence.id] for sequence in output.sequences]
    for request in output.requests:
        _record_request_source(request, "input_materialization")
        _preserve_source_count(request, "input")
        request.planned_input_length = resolver[request.input_sequence_id].length
        request.actual_input_length = request.planned_input_length
        request.tokenizer = tokenizer_revision
        request.template = resolver[request.input_sequence_id].template
        for field in ("planned_input_length", "actual_input_length"):
            request.provenance[field] = Provenance(
                state="derived",
                method="materialized_token_count",
                version="1",
                inputs=[request.input_sequence_id],
                parameters={"synthetic_tokens": synthetic[request.input_sequence_id]},
            )
        for field in ("tokenizer", "template"):
            request.provenance[field] = Provenance(
                state="derived",
                method="materialized_token_payload",
                version=tokenizer_revision,
                inputs=[request.input_sequence_id],
            )
        # Output counts stay in their declared source semantics; no future model
        # output is inferred from synthetic input IDs.
    check = validate_data(output)
    if check.errors:
        raise AgentGenError(
            "input materialization violated data contract", details=check.model_dump()
        )
    report["input_payload_provenance"] = {
        sequence.id: (
            resolver[sequence.id].provenance["tokens"].state
            if "tokens" in resolver[sequence.id].provenance
            else "unknown"
        )
        for sequence in sequences
    }
    report["provenance"] = "synthetic" if any(synthetic.values()) else "derived"
    return output, report

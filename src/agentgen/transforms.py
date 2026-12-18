"""Immutable, explicit structural transformations with auditable preconditions."""

from __future__ import annotations

import math
from collections.abc import Iterable
from fractions import Fraction
from itertools import pairwise
from typing import Literal

from agentgen.graph import dependency_closure, validate_graph
from agentgen.prefix import materialize_sequence
from agentgen.schema import (
    Block,
    CorpusData,
    Provenance,
    Sequence,
    SequenceSpan,
    canonical_json,
    stable_id,
)


def _record(values: dict, method: str, parameters: dict, fields: Iterable[str]) -> None:
    for field in fields:
        values.setdefault("provenance", {})[field] = Provenance(
            state="synthetic",
            method=method,
            version="1",
            inputs=[values["id"]],
            parameters=parameters,
        ).model_dump()


def _preserve_source_length(request: dict, side: str) -> None:
    field, source = f"{side}_length", f"source_{side}_length"
    if request[source] is None and request[field] is not None:
        request[source] = request[field]
        provenance = request.get("provenance", {})
        request["provenance"][source] = provenance.get(
            field, provenance.get("*", provenance.get("default", {"state": "unknown"}))
        )


def clone(
    data: CorpusData,
    occurrence_id: str,
    *,
    private_policy: Literal["isolate", "preserve"] = "isolate",
    group_policy: Literal["isolate", "preserve"] = "preserve",
    unknown_policy: Literal["isolate", "preserve"] = "isolate",
) -> CorpusData:
    if not occurrence_id:
        raise ValueError("occurrence_id cannot be empty")
    policies = {
        "global": "preserve",
        "group": group_policy,
        "private": private_policy,
        "unknown": unknown_policy,
    }
    if any(value not in {"isolate", "preserve"} for value in policies.values()):
        raise ValueError("invalid clone prefix policy")
    value = data.model_dump()
    ids: dict[str, str] = {}
    for table in ("requests", "sessions", "turns", "events", "sequences"):
        for row in value[table]:
            ids[row["id"]] = stable_id("occurrence", occurrence_id, table, row["id"])
    scalar_refs = {
        "session_id",
        "turn_id",
        "event_id",
        "request_id",
        "input_sequence_id",
        "output_sequence_id",
        "completion_event_id",
    }
    list_refs = {"turn_ids", "event_ids", "root_ids", "sink_ids", "boundary_predecessors"}
    for table in ("requests", "sessions", "turns", "events", "sequences"):
        for row in value[table]:
            original = row["id"]
            row["source_id"] = row["source_id"] or original
            row["metadata"].update(
                canonical_id=original, occurrence_id=occurrence_id, clone_prefix_policy=policies
            )
            row["id"] = ids[original]
            for key in scalar_refs:
                if row.get(key) in ids:
                    row[key] = ids[row[key]]
            for key in list_refs:
                if key in row:
                    row[key] = [ids.get(item, item) for item in row[key]]
            for block in row.get("blocks") or ():
                if policies[block["scope"]] == "isolate":
                    block["namespace"] = stable_id(
                        "prefix-clone", occurrence_id, "namespace", block["namespace"]
                    )
            for part in row.get("parts") or ():
                part["sequence_id"] = ids[part["sequence_id"]]
            _record(
                row, "clone", {"occurrence_id": occurrence_id, "prefix_policies": policies}, ["id"]
            )
    for edge in value["edges"]:
        edge["src"] = ids.get(edge["src"], edge["src"])
        edge["dst"] = ids.get(edge["dst"], edge["dst"])
    for context in value["contexts"]:
        context["source_sequence_id"] = ids[context["source_sequence_id"]]
        context["target_sequence_id"] = ids[context["target_sequence_id"]]
    return CorpusData.model_validate(value)


def time_transform(
    data: CorpusData,
    *,
    factor: float = 1.0,
    shift_us: int = 0,
    targets: tuple[str, ...] = ("recorded_arrival",),
) -> CorpusData:
    """Scale only selected time domains; never scale observed GPU/service durations."""
    if not math.isfinite(factor) or factor < 0:
        raise ValueError("time scale must be finite and nonnegative")
    # Multiplying a large integer timestamp by even 1.0 can lose microseconds.
    scale = Fraction(str(factor))
    allowed = {"recorded_arrival", "tool_wait", "think_wait", "edge_wait"}
    if not set(targets) <= allowed:
        raise ValueError("unsupported time target; service times cannot be transformed")
    value = data.model_dump()
    fields_by_table = {
        "requests": ["observed_arrival_us"] if "recorded_arrival" in targets else [],
        "sessions": ["observed_start_us"] if "recorded_arrival" in targets else [],
        "turns": ["think_time_us"] if "think_wait" in targets else [],
        "events": ["external_duration_us"] if "tool_wait" in targets else [],
    }
    for table, fields in fields_by_table.items():
        for row in value[table]:
            changed = []
            for field in fields:
                if row[field] is not None:
                    row["metadata"].setdefault("original_time_values", {}).setdefault(
                        field, row[field]
                    )
                    row[field] = round(row[field] * scale) + (
                        shift_us if field in {"observed_arrival_us", "observed_start_us"} else 0
                    )
                    if row[field] < 0:
                        raise ValueError("time transformation creates negative time")
                    changed.append(field)
            if changed:
                _record(
                    row,
                    "time_transform",
                    {
                        "factor": factor,
                        "shift_us": shift_us,
                        "targets": list(targets),
                        "rounding": "ties-to-even",
                    },
                    changed,
                )
    if "edge_wait" in targets:
        for edge in value["edges"]:
            edge["delay_us"] = round(edge["delay_us"] * scale)
            edge["provenance"] = Provenance(
                state="synthetic", method="time_scale", version="1", parameters={"factor": factor}
            ).model_dump()
    return CorpusData.model_validate(value)


def shift_starts(starts: dict[str, int], offset_us: int = 0, factor: float = 1.0) -> dict[str, int]:
    if factor < 0 or not math.isfinite(factor):
        raise ValueError("invalid external start scale")
    scale = Fraction(str(factor))
    result = {key: round(value * scale) + offset_us for key, value in starts.items()}
    if any(value < 0 for value in result.values()):
        raise ValueError("negative shifted external start")
    return result


def slice_corpus(
    data: CorpusData,
    request_ids: Iterable[str],
    *,
    dependency_policy: Literal["closure", "reject", "boundary"] = "closure",
    satisfied_predecessors: set[str] | None = None,
    event_ids: Iterable[str] = (),
) -> CorpusData:
    """Select a request subgraph with explicit closure/boundary and retained context."""
    wanted = set(request_ids)
    requests = {r.id: r for r in data.requests}
    if not wanted <= set(requests):
        raise ValueError("unknown selected request")
    if dependency_policy not in {"closure", "reject", "boundary"}:
        raise ValueError("invalid dependency closure policy")
    selected_events = {requests[r].event_id for r in wanted if requests[r].event_id is not None}
    extra_events = set(event_ids)
    if not extra_events <= {event.id for event in data.events}:
        raise ValueError("unknown selected event")
    selected_events.update(extra_events)
    closure = dependency_closure(selected_events, data.edges)
    missing = closure - selected_events
    if dependency_policy == "closure":
        selected_events = closure
    elif missing:
        if dependency_policy == "reject":
            raise ValueError("selection drops execution ancestors")
        if not missing <= set(satisfied_predecessors or ()):
            raise ValueError("missing explicit boundary predecessor evidence")
    selected_events.discard(None)
    wanted.update(
        e.request_id for e in data.events if e.id in selected_events and e.request_id is not None
    )
    value = data.model_dump()
    value["requests"] = [r for r in value["requests"] if r["id"] in wanted]
    value["events"] = [e for e in value["events"] if e["id"] in selected_events]
    turn_ids = {e["turn_id"] for e in value["events"]} | {r["turn_id"] for r in value["requests"]}
    session_ids = {e["session_id"] for e in value["events"]} | {
        r["session_id"] for r in value["requests"]
    }
    value["turns"] = [t for t in value["turns"] if t["id"] in turn_ids]
    value["sessions"] = [s for s in value["sessions"] if s["id"] in session_ids]
    value["edges"] = [
        e
        for e in value["edges"]
        if e["dst"] in selected_events
        and (e["src"] in selected_events or dependency_policy == "boundary")
    ]
    for event in value["events"]:
        outside = [
            e["src"]
            for e in value["edges"]
            if e["dst"] == event["id"] and e["src"] not in selected_events
        ]
        event["boundary_predecessors"] = sorted(set(event["boundary_predecessors"]) | set(outside))
    for turn in value["turns"]:
        old_events = turn["event_ids"]
        turn["event_ids"] = [e for e in old_events if e in selected_events]
        nodes = set(turn["event_ids"])
        edges = [e for e in value["edges"] if e["type"] == "execution" and e["dst"] in nodes]
        turn["root_ids"] = sorted(nodes - {e["dst"] for e in edges if e["src"] in nodes})
        turn["sink_ids"] = sorted(nodes - {e["src"] for e in edges})
        if len(old_events) != len(nodes):
            turn["metadata"].update(
                truncated=True, original_event_ids=old_events, boundary_policy=dependency_policy
            )
            turn["completion_rule"] = "all_sinks"
            turn["completion_event_id"] = None
            _record(
                turn,
                "graph_slice",
                {"dependency_policy": dependency_policy},
                ["event_ids", "completion_rule"],
            )
    for session in value["sessions"]:
        old_turns = session["turn_ids"]
        session["turn_ids"] = [t for t in old_turns if t in turn_ids]
        session["truncated"] = (
            session["truncated"]
            or len(old_turns) != len(session["turn_ids"])
            or any(
                t["metadata"].get("truncated")
                for t in value["turns"]
                if t["session_id"] == session["id"]
            )
        )
        if session["truncated"]:
            session["metadata"]["slice_policy"] = dependency_policy
    needed = {
        r[k]
        for r in value["requests"]
        for k in ("input_sequence_id", "output_sequence_id")
        if r[k] is not None
    }
    sequence_map = {s.id: s for s in data.sequences}
    while True:
        old = len(needed)
        for sequence_id in list(needed):
            if sequence_id not in sequence_map:
                raise ValueError("dangling selected sequence")
            needed.update(p.sequence_id for p in sequence_map[sequence_id].parts or ())
        needed.update(c.source_sequence_id for c in data.contexts if c.target_sequence_id in needed)
        if len(needed) == old:
            break
    value["sequences"] = [s for s in value["sequences"] if s["id"] in needed]
    value["contexts"] = [
        c
        for c in value["contexts"]
        if c["target_sequence_id"] in needed and c["source_sequence_id"] in needed
    ]
    output = CorpusData.model_validate(value)
    validate_graph(output.events, output.edges, set(satisfied_predecessors or ()))
    return output


def clone_session(
    data: CorpusData, session_id: str, occurrence_id: str, **policies: str
) -> CorpusData:
    if session_id not in {s.id for s in data.sessions}:
        raise ValueError("unknown session")
    subset = slice_corpus(
        data,
        [r.id for r in data.requests if r.session_id == session_id],
        event_ids=[event.id for event in data.events if event.session_id == session_id],
    )
    return clone(subset, occurrence_id, **policies)


def _set_actual_length(request: dict, side: str, sequence_id: str, length: int | None) -> None:
    field = f"actual_{side}_length"
    request[field] = length
    request["provenance"][field] = Provenance(
        state="derived" if length is not None else "unknown",
        method="count_transformed_token_ids"
        if length is not None
        else "payload_measurement_invalidated",
        version="1",
        inputs=[sequence_id],
    ).model_dump()


def _update_lengths(value: dict, sequence_id: str, length: int, *, actual: bool) -> None:
    for request in value["requests"]:
        if request["input_sequence_id"] == sequence_id:
            _preserve_source_length(request, "input")
            request["input_length"] = request["planned_input_length"] = length
            _set_actual_length(request, "input", sequence_id, length if actual else None)
            _record(
                request,
                "sequence_transform",
                {"sequence_id": sequence_id},
                ["input_length", "planned_input_length"],
            )
        if request["output_sequence_id"] == sequence_id:
            _preserve_source_length(request, "output")
            request["output_length"] = request["planned_output_length"] = length
            _set_actual_length(request, "output", sequence_id, length if actual else None)
            _record(
                request,
                "sequence_transform",
                {"sequence_id": sequence_id},
                ["output_length", "planned_output_length"],
            )


def _token_replacement(sequence: dict, tokens: list[int], method: str) -> None:
    sequence.update(
        tokens=tokens,
        length=len(tokens),
        length_exact=True,
        blocks=None,
        parts=None,
        text=None,
        messages=None,
        unknown_tail_length=0,
        representation="tokens",
    )
    _record(sequence, method, {"new_length": len(tokens)}, ["tokens", "length"])


def output_resize(
    data: CorpusData,
    request_id: str,
    *,
    tokens: list[int] | None = None,
    length: int | None = None,
    policy: Literal["retain_all_output", "fixed_input_counterfactual"] = "retain_all_output",
    seed: int = 0,
    vocab_size: int = 32000,
) -> CorpusData:
    """Propagate an output replacement through explicit full-retention spans.

    Every affected successor is rebuilt and its prefix representation invalidated.
    Unknown or partial retention is rejected in the structure-preserving policy.
    """
    requests = {r.id: r for r in data.requests}
    if request_id not in requests:
        raise ValueError("unknown output request")
    request = requests[request_id]
    if request.output_sequence_id is None:
        raise ValueError("output resize requires an identified output sequence")
    if tokens is None and length is None:
        raise ValueError("provide output tokens or length")
    if length is not None and length < 0:
        raise ValueError("negative output length")
    if tokens is not None and length is not None and len(tokens) != length:
        raise ValueError("output token/length mismatch")
    if policy not in {"retain_all_output", "fixed_input_counterfactual"}:
        raise ValueError("unknown output resize policy")
    sequence_map = {s.id: s for s in data.sequences}
    old_sequence = sequence_map[request.output_sequence_id]
    if tokens is None:
        synthetic = Sequence(id=old_sequence.id + f":resized:{length}", length=length)
        tokens = materialize_sequence(
            synthetic, vocab_size=vocab_size, seed=seed, allow_length_synthesis=True
        )
    if any(t < 0 or t >= vocab_size for t in tokens):
        raise ValueError("output token outside vocabulary")
    outgoing = [c for c in data.contexts if c.source_sequence_id == old_sequence.id]
    later_events = (
        dependency_closure([request.event_id], data.edges, direction="descendants")
        if request.event_id
        else set()
    )
    turn_indices = {t.id: t.index for t in data.turns}
    current_index = turn_indices.get(request.turn_id)
    later_requests = [
        r
        for r in data.requests
        if r.id != request_id
        and (
            r.event_id in later_events
            or (
                request.session_id is not None
                and r.session_id == request.session_id
                and (
                    current_index is None
                    or turn_indices.get(r.turn_id) is None
                    or turn_indices[r.turn_id] > current_index
                )
            )
        )
    ]
    if policy == "retain_all_output" and later_requests and not outgoing:
        raise ValueError(
            "unknown output inheritance; choose explicit fixed-input counterfactual or reconstruct"
        )
    value = data.model_dump()
    rows = {s["id"]: s for s in value["sequences"]}
    if sum(r.input_sequence_id == request.output_sequence_id for r in data.requests):
        raise ValueError(
            "output sequence is also a direct request input; explicit context reconstruction required"
        )
    updates: list[tuple[str, list[int], list[int]]] = []
    old_tokens = materialize_sequence(
        old_sequence,
        sequence_map,
        vocab_size=vocab_size,
        seed=seed,
        allow_unknown_tail=False,
        target_tokenizer=old_sequence.tokenizer,
    )
    if policy == "fixed_input_counterfactual":
        dependents = [
            row
            for row in rows.values()
            if any(part["sequence_id"] == old_sequence.id for part in row["parts"] or ())
        ]
        if dependents:
            snapshot = old_sequence.model_dump()
            snapshot["id"] = stable_id(
                "fixed-input-counterfactual",
                old_sequence.id,
                "sequence",
                canonical_json(old_sequence),
            )
            if snapshot["id"] in rows:
                raise ValueError("counterfactual snapshot sequence ID collision")
            snapshot["metadata"]["frozen_source_sequence_id"] = old_sequence.id
            value["sequences"].append(snapshot)
            rows[snapshot["id"]] = snapshot
            for row in dependents:
                for part in row["parts"]:
                    if part["sequence_id"] == old_sequence.id:
                        part["sequence_id"] = snapshot["id"]
                _record(row, "fixed_input_counterfactual", {"snapshot": snapshot["id"]}, ["parts"])
    updates.append((old_sequence.id, old_tokens, tokens))
    changed: set[str] = set()
    while updates:
        sid, before, after = updates.pop(0)
        if sid in changed:
            raise ValueError(
                "multiple or cyclic inheritance updates require explicit reconstruction"
            )
        changed.add(sid)
        before_resolver = {key: Sequence.model_validate(row) for key, row in rows.items()}
        _token_replacement(rows[sid], after, "output_resize")
        _update_lengths(value, sid, len(after), actual=True)
        if policy == "fixed_input_counterfactual":
            continue
        relations = [c for c in value["contexts"] if c["source_sequence_id"] == sid]
        declared_targets = {c["target_sequence_id"] for c in relations}
        if any(
            row["id"] not in declared_targets
            and any(part["sequence_id"] == sid for part in row["parts"] or ())
            for row in rows.values()
        ):
            raise ValueError(
                "composite output inheritance requires explicit context reconstruction"
            )
        grouped: dict[str, list[dict]] = {}
        for relation in relations:
            if (
                relation["policy"] != "retain_all"
                or relation["source_start"] != 0
                or relation["source_stop"] not in {None, len(before)}
            ):
                raise ValueError(
                    "only explicit full-output retention can be resized without reconstruction"
                )
            grouped.setdefault(relation["target_sequence_id"], []).append(relation)
        for target_id, group in grouped.items():
            target = before_resolver[target_id]
            current = materialize_sequence(
                target,
                before_resolver,
                vocab_size=vocab_size,
                seed=seed,
                target_tokenizer=target.tokenizer,
            )
            replaced = list(current)
            intervals = []
            for relation in group:
                start = relation["target_start"]
                stop = (
                    relation["target_stop"]
                    if relation["target_stop"] is not None
                    else start + len(before)
                )
                if current[start:stop] != before:
                    raise ValueError("declared inheritance span differs from source output")
                intervals.append((start, stop, relation))
            intervals.sort(key=lambda item: item[0])
            if any(a[1] > b[0] for a, b in pairwise(intervals)):
                raise ValueError("overlapping inherited spans")
            for relation in value["contexts"]:
                if relation["target_sequence_id"] != target_id or any(
                    relation is item[2] for item in intervals
                ):
                    continue
                begin = relation["target_start"]
                end = (
                    relation["target_stop"] if relation["target_stop"] is not None else len(current)
                )
                if any(begin < stop and end > start for start, stop, _ in intervals):
                    raise ValueError(
                        "output replacement overlaps another inherited context relation"
                    )
            for start, stop, _ in reversed(intervals):
                replaced[start:stop] = after
            for relation in value["contexts"]:
                if relation["target_sequence_id"] != target_id:
                    continue
                start = relation["target_start"]
                shift = sum(len(after) - (b - a) for a, b, _ in intervals if b <= start)
                relation["target_start"] += shift
                if relation["target_stop"] is not None:
                    relation["target_stop"] += shift
            for _, _, relation in intervals:
                relation["source_stop"] = len(after)
                relation["target_stop"] = relation["target_start"] + len(after)
                relation["provenance"] = Provenance(
                    state="synthetic", method="output_resize_retention", version="1"
                ).model_dump()
            updates.append((target_id, current, replaced))
    if policy == "fixed_input_counterfactual":
        value["contexts"] = [
            c for c in value["contexts"] if c["source_sequence_id"] != old_sequence.id
        ]
        for row in value["requests"]:
            if row["id"] == request_id:
                row["metadata"]["context_policy"] = (
                    "fixed_input_counterfactual: output disconnected from historical successor inputs"
                )
    return CorpusData.model_validate(value)


def suffix_resize(
    data: CorpusData, request_id: str, new_length: int, *, seed: int = 0, vocab_size: int = 32000
) -> CorpusData:
    """Resize only the unshared suffix; inherited spans and known prefix blocks stay intact."""
    if new_length < 0:
        raise ValueError("negative suffix target")
    request = next((r for r in data.requests if r.id == request_id), None)
    if request is None or request.input_sequence_id is None:
        raise ValueError("suffix resize requires a known input sequence")
    source = next(s for s in data.sequences if s.id == request.input_sequence_id)
    if source.length is None:
        raise ValueError("suffix resize requires exact sequence length")
    if any(c.source_sequence_id == source.id for c in data.contexts):
        raise ValueError(
            "resizing an inherited source input requires an explicit context reconstruction"
        )
    protected = max(
        (
            c.target_stop or source.length
            for c in data.contexts
            if c.target_sequence_id == source.id
        ),
        default=0,
    )
    if source.blocks:
        protected = max(protected, sum(b.token_count for b in source.blocks))
    if new_length < protected:
        raise ValueError("suffix resize would truncate inherited context or known prefix")
    value = data.model_dump()
    row = next(s for s in value["sequences"] if s["id"] == source.id)
    if source.blocks is not None:
        row.update(
            length=new_length,
            unknown_tail_length=new_length - sum(b.token_count for b in source.blocks),
        )
    elif source.tokens is not None:
        tokens = source.tokens[:new_length]
        if new_length > len(tokens):
            filler = Sequence(
                id=source.id + f":suffix:{new_length}", length=new_length - len(tokens)
            )
            tokens += materialize_sequence(
                filler, vocab_size=vocab_size, seed=seed, allow_length_synthesis=True
            )
        _token_replacement(row, tokens, "suffix_resize")
    elif source.representation == "length_only":
        row["length"] = new_length
    else:
        raise ValueError(
            "suffix resize of text/composite requires tokenization or explicit reconstruction"
        )
    _record(row, "suffix_resize", {"new_length": new_length, "seed": seed}, ["length"])
    _update_lengths(value, source.id, new_length, actual=row["tokens"] is not None)
    return CorpusData.model_validate(value)


def inject_prefix(
    data: CorpusData,
    request_ids: Iterable[str],
    prefix: Sequence,
    *,
    preserve_length: bool = False,
    context_policy: Literal["reject", "fixed_input_counterfactual"] = "reject",
) -> CorpusData:
    """Prepend an explicit synthetic/shared prefix; optional tail replacement is audited."""
    wanted = set(request_ids)
    requests = {r.id: r for r in data.requests}
    if not wanted <= set(requests):
        raise ValueError("unknown prefix target request")
    if prefix.length is None or prefix.length <= 0:
        raise ValueError("injected prefix requires positive known length")
    if prefix.tokens is None and prefix.blocks is None:
        raise ValueError("injected prefix requires explicit token or block identity")
    if prefix.id in {s.id for s in data.sequences}:
        raise ValueError("new prefix sequence ID collides with corpus")
    value = data.model_dump()
    prefix_row = prefix.model_dump()
    _record(
        prefix_row, "shared_prefix_injection", {"request_ids": sorted(wanted)}, ["tokens", "blocks"]
    )
    value["sequences"].append(prefix_row)
    sequence_map = {s.id: s for s in data.sequences}
    affected = {requests[r].input_sequence_id for r in wanted}
    if None in affected:
        raise ValueError("prefix injection requires identified inputs")
    if (
        any(
            c.source_sequence_id in affected or c.target_sequence_id in affected
            for c in data.contexts
        )
        and context_policy != "fixed_input_counterfactual"
    ):
        raise ValueError(
            "prefix injection changes inherited context; explicit counterfactual required"
        )
    for request in value["requests"]:
        if request["id"] not in wanted:
            continue
        original = sequence_map[request["input_sequence_id"]]
        if original.length is None:
            raise ValueError("prefix injection requires known full input length")
        retained = original.length - prefix.length if preserve_length else original.length
        if retained < 0:
            raise ValueError("prefix longer than input under preserve_length policy")
        sid = stable_id("prefix-injection", prefix.id, "sequence", request["id"])
        composite = Sequence(
            id=sid,
            length=prefix.length + retained,
            representation="composite",
            parts=[
                SequenceSpan(sequence_id=prefix.id),
                SequenceSpan(sequence_id=original.id, stop=retained),
            ],
            tokenizer=original.tokenizer,
            template=original.template,
            provenance={
                "parts": Provenance(
                    state="synthetic",
                    method="shared_prefix_injection",
                    version="1",
                    inputs=[prefix.id, original.id],
                )
            },
        )
        value["sequences"].append(composite.model_dump())
        _preserve_source_length(request, "input")
        request["input_sequence_id"] = sid
        request["input_length"] = request["planned_input_length"] = composite.length
        _set_actual_length(request, "input", sid, None)
        request["metadata"].update(
            prefix_injection=prefix.id,
            context_policy=context_policy,
            preserve_length=preserve_length,
        )
        _record(
            request,
            "shared_prefix_injection",
            {"prefix": prefix.id, "preserve_length": preserve_length},
            ["input_sequence_id", "input_length", "planned_input_length"],
        )
    return CorpusData.model_validate(value)


def resize_prefix(
    data: CorpusData,
    request_ids: Iterable[str],
    prefix: Sequence,
    new_length: int,
    **options: object,
) -> CorpusData:
    """Construct a requested shared-prefix size, then inject under explicit context policy."""
    if new_length <= 0:
        raise ValueError("prefix resize requires positive new_length; zero means omit injection")
    if prefix.length is None or new_length > prefix.length:
        raise ValueError(
            "prefix resize cannot invent additional unknown context; provide a larger explicit prefix"
        )
    if prefix.tokens is not None:
        values = prefix.model_dump()
        values.update(length=new_length, tokens=prefix.tokens[:new_length])
        resized = Sequence.model_validate(values)
    elif prefix.blocks is not None:
        retained: list[Block] = []
        count = 0
        for block in prefix.blocks:
            if count + block.token_count > new_length:
                raise ValueError("cannot refine a symbolic block below observed granularity")
            retained.append(block)
            count += block.token_count
            if count == new_length:
                break
        if count != new_length:
            raise ValueError("requested prefix length not supported by known blocks")
        values = prefix.model_dump()
        values.update(
            length=new_length, blocks=[b.model_dump() for b in retained], unknown_tail_length=0
        )
        resized = Sequence.model_validate(values)
    else:
        raise ValueError("prefix resize requires tokens or blocks")
    return inject_prefix(data, request_ids, resized, **options)

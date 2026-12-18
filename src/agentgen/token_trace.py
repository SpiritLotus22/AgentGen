"""Checked input token sidecars for finite AgentGen artifacts."""

import json
from collections import defaultdict
from pathlib import Path

from ._bundle import _digest, _publish, _staging, _write_rows, read_manifest, verify_file
from .arrival import MAX_TIME_US
from .artifact import Artifact
from .content import LocalTokenizer
from .errors import AgentGenError
from .exporters import _prepare, _source_licenses
from .prefix import MATERIALIZER_VERSION, _synthetic_tokens, block_key, validate_block_relations
from .schema import request_features

FORMAT = "agentgen-token-trace-1"


def _ordinary_ids(tok):
    """Retain actual base vocabulary IDs, excluding added and configured controls."""
    vocab = tok.tokenizer.get_vocab(with_added_tokens=False)
    excluded = set(tok.tokenizer.get_added_tokens_decoder())
    for key, value in tok.config.items():
        if key.endswith("_token_id") and isinstance(value, int):
            excluded.add(value)
        if key.endswith(("_token", "_tokens")):
            for item in value if isinstance(value, list) else [value]:
                name = item.get("content") if isinstance(item, dict) else item
                if isinstance(name, str) and name in vocab:
                    excluded.add(vocab[name])
    ids = sorted(set(vocab.values()) - excluded)
    if not ids:
        raise AgentGenError("no ordinary token IDs", status="unavailable")
    return ids


def _synthetic(paths, ids, seed):
    """A block head must be free under every parent of that block."""
    parents = defaultdict(set)
    edges = {}
    for path in paths.values():
        node = 0
        for key in path:
            parents[key].add(node)
            node = edges.setdefault((node, key), len(edges) + 1)
    heads = defaultdict(set)
    blocks = {}
    contents = set()
    for key in sorted(parents):
        dense = _synthetic_tokens(key, key[-1], len(ids), seed)
        values = [ids[i] for i in dense]
        for offset in range(len(ids)):
            first = ids[(dense[0] + offset) % len(ids)]
            if any(first in heads[p] for p in parents[key]):
                continue
            values[0] = first
            content = tuple(values)
            if content in contents:
                continue
            contents.add(content)
            blocks[key] = values
            for p in parents[key]:
                heads[p].add(first)
            break
        else:
            raise AgentGenError(
                "cannot separate synthetic branches with this seed and vocabulary",
                status="search_exhausted",
            )
    return {rid: [x for k in path for x in blocks[k]] for rid, path in paths.items()}


def _real_ids(seq, tok, *, output=False):
    if seq is None or seq.tokens is None or seq.tokenizer != tok.revision:
        raise AgentGenError("real mode requires text already converted with the target tokenizer")
    field = "messages" if seq.messages is not None else "text"
    prov = seq.provenance.get(field)
    if prov is None or prov.state not in {"observed", "derived"}:
        raise AgentGenError("missing observed or derived text provenance")
    if seq.messages is not None:
        if seq.template != tok.template_revision:
            raise AgentGenError("chat template mismatch")
        ids = tok.apply_chat_template(seq.messages, add_generation_prompt=not output)
    elif seq.text is not None:
        ids = tok.encode(seq.text).ids
    else:
        raise AgentGenError("missing text or messages")
    if ids != seq.tokens:
        raise AgentGenError("target retokenization changed token content")
    return ids


def export_token_trace(
    artifact,
    destination,
    *,
    tokenizer: LocalTokenizer,
    mode: str,
    seed: int = 0,
    allow_unknown_tail: bool = False,
):
    """Project exact target input IDs. No inference, decoding or runtime hit claims."""
    if mode not in {"real", "symbolic", "length"} or (allow_unknown_tail and mode != "symbolic"):
        raise AgentGenError("choose real, symbolic (optional synthetic tail) or length")
    tokenizer.require_unmodified_lengths()
    value = artifact if isinstance(artifact, Artifact) else Artifact(artifact)
    data, starts, profile, driver, origin = _prepare(value, None, None)
    if value.validate_targets(data).get("status") != "satisfied":
        raise AgentGenError("token trace requires satisfied finite targets", status="unavailable")
    if (
        not data.requests
        or not data.datasets
        or any(not d.redistribution_allowed for d in data.datasets)
    ):
        raise AgentGenError(
            "empty or restricted source for portable token trace", status="unavailable"
        )
    if profile.initial_state is not None or profile.context_policy != "fixed_input":
        raise AgentGenError(
            "token trace requires default cold state and fixed inputs", status="unavailable"
        )
    if profile.tokenizer not in {None, tokenizer.revision}:
        raise AgentGenError("target tokenizer differs from execution profile")
    if mode == "real":
        for d in data.datasets:
            if d.metadata.get("target_tokenizer") != tokenizer.manifest:
                raise AgentGenError(
                    "source lacks matching tokenizer fingerprint", status="unavailable"
                )
    seqs = {s.id: s for s in data.sequences}
    rows, paths = [], {}
    tail_tokens = 0
    validate_block_relations(data.sequences, resolver=seqs)
    for r in data.requests:
        seq = seqs.get(r.input_sequence_id)
        features = request_features(r)
        n, m = features["input_length"], features["output_length"]
        if not n or m is None:
            raise AgentGenError("need positive full input length and a declared output budget")
        row = {
            "request_id": r.id,
            "dataset_id": r.dataset_id,
            "session_id": r.session_id,
            "turn_id": r.turn_id,
            "group_id": r.group_id,
            "start_us": starts[r.id] if driver == "request" else None,
            "input_length": n,
            "output_length": m,
            "output_length_semantics": r.output_length_semantics,
        }
        if mode == "real":
            row["input_ids"] = _real_ids(seq, tokenizer)
            if r.output_sequence_id is not None:
                ref = _real_ids(seqs[r.output_sequence_id], tokenizer, output=True)
                if len(ref) != m:
                    raise AgentGenError("reference tokens disagree with planned output length")
        elif mode == "length":
            if seq is not None and (
                seq.representation != "length_only"
                or any(
                    v is not None
                    for v in (seq.text, seq.tokens, seq.messages, seq.blocks, seq.parts)
                )
            ):
                raise AgentGenError("length synthesis cannot discard content or prefix information")
            paths[r.id] = [("length", r.id, n)]
        else:
            if (
                seq is None
                or not seq.blocks
                or any(x is not None for x in (seq.tokens, seq.parts, seq.text, seq.messages))
            ):
                raise AgentGenError("symbolic mode requires block-only inputs")
            path = [("block", block_key(b), b.token_count) for b in seq.blocks]
            if seq.unknown_tail_length:
                if not allow_unknown_tail:
                    raise AgentGenError("unknown tail requires --allow-unknown-tail")
                path.append(("tail", r.id, seq.unknown_tail_length))
                tail_tokens += seq.unknown_tail_length
            paths[r.id] = path
        rows.append(row)
    if paths:
        ids = _ordinary_ids(tokenizer)
        tokens = _synthetic(paths, ids, seed)
        for row in rows:
            row["input_ids"] = tokens[row["request_id"]]
    if any(len(r["input_ids"]) != r["input_length"] for r in rows):
        raise AgentGenError("materialized input length differs from finite workload")
    rows.sort(key=lambda r: (r["start_us"], r["request_id"]))
    independent = driver == "request" and not any(
        (data.sessions, data.turns, data.events, data.edges, data.contexts)
    )
    manifest = {
        "format": FORMAT,
        "mode": mode,
        "tokenizer": tokenizer.manifest,
        "artifact_manifest_hash": origin["artifact_manifest_hash"],
        "artifact_semantic_hash": origin["artifact_semantic_hash"],
        "sources": _source_licenses(data),
        "driver": driver,
        "independent_requests": independent,
        "requires_artifact_for_dependencies": not independent,
        "input_provenance": "retokenized_text" if not paths else "synthetic",
        "output_semantics": "budget only, no generated tokens",
        "runtime_cache_hit": None,
        "total_input_tokens": sum(r["input_length"] for r in rows),
    }
    if paths:
        manifest["synthesis"] = {
            "seed": seed,
            "algorithm": MATERIALIZER_VERSION + "+distinct-heads-v1",
            "ordinary_ids_sha256": _digest(ids),
            "ordinary_ids": len(ids),
            "unknown_tail_tokens": tail_tokens,
            "allow_unknown_tail": allow_unknown_tail,
            "fine_grained_ground_truth_recovered": False,
        }
    path, staging = _staging(destination)
    manifest["requests"] = _write_rows(staging, "requests", rows)
    return _publish(path, staging, manifest)


def read_token_trace(directory):
    folder = Path(directory)
    manifest = read_manifest(folder, FORMAT)
    driver = manifest.get("driver")
    if (
        driver not in ("request", "turn", "session")
        or manifest.get("mode") not in ("real", "length", "symbolic")
        or type(manifest.get("total_input_tokens")) is not int
        or type(manifest.get("independent_requests")) is not bool
        or type(manifest.get("requires_artifact_for_dependencies")) is not bool
        or manifest["independent_requests"] == manifest["requires_artifact_for_dependencies"]
        or (driver != "request" and manifest["independent_requests"])
    ):
        raise AgentGenError("invalid token trace driver, mode, or independent request metadata")
    spec = manifest.get("requests")
    file = verify_file(folder, spec, filename="requests.jsonl")
    with file.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    for r in rows:
        if (
            not isinstance(r, dict)
            or not isinstance(r.get("request_id"), str)
            or not r["request_id"]
            or not isinstance(r.get("input_ids"), list)
            or not r["input_ids"]
            or type(r.get("input_length")) is not int
            or len(r["input_ids"]) != r["input_length"]
            or any(type(t) is not int or t < 0 for t in r["input_ids"])
            or "start_us" not in r
            or (
                driver == "request"
                and (type(r["start_us"]) is not int or not 0 <= r["start_us"] <= MAX_TIME_US)
            )
            or (driver != "request" and r["start_us"] is not None)
        ):
            raise AgentGenError("invalid token trace row")
    if (
        not rows
        or len(rows) != spec["rows"]
        or len({r["request_id"] for r in rows}) != len(rows)
        or sum(r["input_length"] for r in rows) != manifest["total_input_tokens"]
    ):
        raise AgentGenError("invalid token trace counts or repeated request IDs")
    return manifest, rows


def _verified_real_trace(workload, trace):
    """Bind an independently scheduled real-token projection to its complete Artifact."""
    artifact = Artifact(workload.path if isinstance(workload, Artifact) else workload)
    data, starts, profile, driver, origin = _prepare(artifact, None, None)
    if (
        driver != "request"
        or profile.initial_state is not None
        or profile.context_policy != "fixed_input"
        or any((data.sessions, data.turns, data.events, data.edges, data.contexts))
        or artifact.validate_targets(data)["status"] != "satisfied"
    ):
        raise AgentGenError("require a validated cold-start Artifact with independent requests")
    binding, rows = read_token_trace(trace)
    tokenizer = binding.get("tokenizer")
    if (
        binding.get("artifact_manifest_hash") != origin["artifact_manifest_hash"]
        or binding.get("artifact_semantic_hash") != origin["artifact_semantic_hash"]
        or binding["mode"] != "real"
        or not binding["independent_requests"]
        or binding.get("input_provenance") != "retokenized_text"
        or not isinstance(tokenizer, dict)
        or not tokenizer.get("revision")
        or profile.tokenizer not in (None, tokenizer["revision"])
        or not data.datasets
        or any(
            not d.redistribution_allowed or d.metadata.get("target_tokenizer") != tokenizer
            for d in data.datasets
        )
        or binding.get("sources") != _source_licenses(data)
    ):
        raise AgentGenError("require the real token trace of this exact Artifact")
    requests = sorted(data.requests, key=lambda r: (starts[r.id], r.id))
    if len(rows) != len(requests):
        raise AgentGenError("token trace does not cover the declared requests")
    sequences = {s.id: s for s in data.sequences}
    for row, req in zip(rows, requests, strict=True):
        seq = sequences.get(req.input_sequence_id)
        features = request_features(req)
        if (
            row["request_id"] != req.id
            or row["start_us"] != starts[req.id]
            or any(
                row.get(k) != getattr(req, k)
                for k in ("dataset_id", "session_id", "turn_id", "group_id")
            )
            or req.session_id is not None
            or req.turn_id is not None
            or seq is None
            or seq.tokenizer != tokenizer["revision"]
            or row["input_ids"] != seq.tokens
            or row["input_length"] != features["input_length"]
            or type(row.get("output_length")) is not int
            or row["output_length"] != features["output_length"]
            or row.get("output_length_semantics") != req.output_length_semantics
        ):
            raise AgentGenError("token trace inputs, budget or timing differ from workload")
    return data, profile, binding, rows

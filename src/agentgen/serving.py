"""Offline HTTP projections of independent real-token requests. Never start a server."""

import hashlib
import tempfile
from pathlib import Path

from ._bundle import _digest, _publish, _write_rows, read_manifest, verify_file
from .arrival import MAX_TIME_US
from .errors import AgentGenError
from .results import _parse
from .schema import canonical_json
from .token_trace import FORMAT as TRACE_FORMAT
from .token_trace import _verified_real_trace

FORMAT = "agentgen-serving-1"
ENDPOINTS = {"sglang": "/generate", "vllm": "/v1/completions"}


def _options(backend, model, limit, stream):
    if type(stream) is not bool:
        raise AgentGenError("stream must be a boolean")
    if backend not in ("sglang", "vllm"):
        raise AgentGenError("choose sglang or vllm")
    if not isinstance(model, str) or not model.strip():
        raise AgentGenError("supply the served model name")
    if type(limit) is not int or limit < 1:
        raise AgentGenError("context_limit must be a positive integer")


def _body(row, backend, model, trace_hash, stream):
    transport = "wg-" + _digest([trace_hash, row["request_id"]])
    if backend == "sglang":
        return {
            "rid": transport,
            "input_ids": row["input_ids"],
            "sampling_params": {"temperature": 0.0, "max_new_tokens": row["output_length"]},
            "stream": stream,
        }
    body = {
        "request_id": transport,
        "model": model,
        "prompt": row["input_ids"],
        "add_special_tokens": False,
        "temperature": 0.0,
        "max_tokens": row["output_length"],
        "stream": stream,
    }
    if stream:
        body["stream_options"] = {"include_usage": True, "continuous_usage_stats": True}
    return body


def _check_rows(rows, trace, limit):
    """Recover the exact canonical Token Trace bytes, including all scheduled offsets."""
    digest = hashlib.sha256()
    size = total = peak = 0
    seen = set()
    previous = None
    for row in rows:
        rid, start = row.get("request_id"), row.get("start_us")
        ids, budget = row.get("input_ids"), row.get("output_length")
        if (
            not isinstance(rid, str)
            or not rid
            or rid in seen
            or type(start) is not int
            or not 0 <= start <= MAX_TIME_US
            or (previous is not None and (start, rid) < previous)
            or row.get("session_id") is not None
            or row.get("turn_id") is not None
            or not isinstance(ids, list)
            or not ids
            or any(type(t) is not int or t < 0 for t in ids)
            or type(row.get("input_length")) is not int
            or len(ids) != row["input_length"]
            or not isinstance(row.get("output_length_semantics"), str)
        ):
            raise AgentGenError("invalid independent serving request or schedule")
        if type(budget) is not int or budget < 1:
            raise AgentGenError("serving requires a positive output budget for every request")
        peak = max(peak, len(ids) + budget)
        total += len(ids)
        previous = start, rid
        seen.add(rid)
        line = (canonical_json(row) + "\n").encode()
        digest.update(line)
        size += len(line)
    if peak > limit:
        raise AgentGenError(
            "input plus output budget exceeds context_limit",
            status="unavailable",
            details={"required_context": peak, "context_limit": limit},
        )
    table = {
        "path": "requests.jsonl",
        "rows": len(rows),
        "bytes": size,
        "sha256": digest.hexdigest(),
    }
    if (
        not rows
        or _digest(table) != _digest(trace.get("requests"))
        or total != trace.get("total_input_tokens")
    ):
        raise AgentGenError(
            "serving inputs do not reconstruct the original Token Trace", status="violated"
        )
    return {"requests": len(rows), "input_tokens": total, "required_context": peak}


def export_serving(workload, trace, destination, *, backend, model, context_limit, stream=False):
    """Materialize transport-ready bodies. No re-tokenization, padding or truncation."""
    _options(backend, model, context_limit, stream)
    target = Path(destination).absolute()
    if target.exists() or target.is_symlink():
        raise AgentGenError("serving destination already exists")
    _, profile, binding, rows = _verified_real_trace(workload, trace)
    if profile.target_model not in (None, model):
        raise AgentGenError("model differs from the saved execution profile")
    limit = min(context_limit, profile.context_limit or context_limit)
    counts = _check_rows(rows, binding, limit)
    manifest = {
        "format": FORMAT,
        "backend": backend,
        "endpoint": ENDPOINTS[backend],
        "model": model,
        "context_limit": limit,
        "counts": counts,
        "trace": binding,
        "output_policy": "budget_only",
        "timing": "request offsets in microseconds",
    }

    if stream:
        manifest["stream"] = True

    def requests():
        for row in rows:
            projected = dict(row)
            del projected["input_ids"]
            projected["body"] = _body(row, backend, model, binding["manifest_hash"], stream)
            yield projected

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".serving-") as temp:
        folder = Path(temp) / "data"
        folder.mkdir()
        manifest["requests"] = _write_rows(folder, "requests", requests())
        return _publish(target, folder, manifest)


def read_serving(directory):
    """Verify endpoint, IDs, budgets, exact input tokens and timing before returning any body."""
    root = Path(directory)
    m = read_manifest(root, FORMAT)
    backend, model, limit = m.get("backend"), m.get("model"), m.get("context_limit")
    streaming = m.get("stream", False)
    _options(backend, model, limit, streaming)
    trace = m.get("trace")
    if (
        m.get("endpoint") != ENDPOINTS[backend]
        or m.get("output_policy") != "budget_only"
        or m.get("timing") != "request offsets in microseconds"
        or not isinstance(trace, dict)
        or trace.get("format") != TRACE_FORMAT
        or trace.get("manifest_hash")
        != _digest({k: v for k, v in trace.items() if k != "manifest_hash"})
        or trace.get("mode") != "real"
        or trace.get("driver") != "request"
        or trace.get("independent_requests") is not True
        or trace.get("requires_artifact_for_dependencies") is not False
        or trace.get("input_provenance") != "retokenized_text"
        or not isinstance(trace.get("tokenizer"), dict)
        or not trace["tokenizer"].get("revision")
        or not isinstance(trace.get("sources"), list)
        or not trace["sources"]
        or any(
            not isinstance(s, dict) or s.get("redistribution_allowed") is not True
            for s in trace["sources"]
        )
    ):
        raise AgentGenError("invalid serving endpoint, timing or Token Trace binding")
    path = verify_file(root, m.get("requests"), filename="requests.jsonl")
    field = "input_ids" if backend == "sglang" else "prompt"
    rows, originals = [], []
    with path.open("rb") as stream:
        for i, line in enumerate(stream, 1):
            row = _parse(line, i)
            body = row.get("body")
            if not isinstance(body, dict) or "input_ids" in row:
                raise AgentGenError("invalid serving body")
            original = dict(row)
            del original["body"]
            original["input_ids"] = body.get(field)
            originals.append(original)
            rows.append(row)
    counts = _check_rows(originals, trace, limit)
    if len(rows) != m["requests"]["rows"] or _digest(counts) != _digest(m.get("counts")):
        raise AgentGenError("invalid serving counts")
    for row, original in zip(rows, originals, strict=True):
        expected = _body(original, backend, model, trace["manifest_hash"], streaming)
        if _digest(row["body"]) != _digest(expected):
            raise AgentGenError(
                "serving body differs from the declared projection", status="violated"
            )
    return m, rows

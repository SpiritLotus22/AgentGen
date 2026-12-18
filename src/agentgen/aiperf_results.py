"""Import the pinned AIPerf profile_export.jsonl without a runtime AIPerf dependency."""

import hashlib
import math
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, StrictBool, StrictInt

from .errors import AgentGenError
from .exporters import AIPERF_COMMIT, AIPERF_VERSION, _aiperf_binding, _read_manifest
from .results import (
    AIPERF_RECORDS,
    Number,
    RequestResult,
    RunHeader,
    _parse,
    _Plan,
    _save,
    _validate,
)


class _Metadata(BaseModel):
    """Only the native fields needed for a single-turn, fixed-schedule run."""

    conversation_id: str
    turn_index: StrictInt = Field(ge=0, le=0)
    benchmark_phase: Literal["warmup", "profiling"]
    phase_kind: Literal["warmup", "profiling"] | None = None
    phase_index: Number | None = None
    profiling_index: Number | None = None
    phase_name: str | None = None
    request_start_ns: Number
    request_end_ns: Number
    was_cancelled: StrictBool = False
    cancellation_time_ns: Number | None = None
    context_overflow_skip: StrictBool = False


def _table(root, manifest, name):
    file = manifest["files"][name]
    if file["path"] != f"{name}.jsonl":
        raise AgentGenError("unexpected AIPerf export table path")
    with (root / file["path"]).open("rb") as stream:
        rows = [_parse(line, i) for i, line in enumerate(stream, 1)]
    if not rows or len(rows) != file["rows"]:
        raise AgentGenError(f"invalid {name} row count")
    return rows


def _projection(root):
    m = _read_manifest(root, "agentgen-aiperf-1")
    target = m.get("target")
    if not isinstance(target, dict) or (
        target.get("version"),
        target.get("commit"),
        target.get("dataset_type"),
    ) != (AIPERF_VERSION, AIPERF_COMMIT, "mooncake_trace"):
        raise AgentGenError("unsupported AIPerf version or dataset")
    if not m.get("results_binding"):
        raise AgentGenError("export again with --bind-results before running AIPerf")
    if (
        not isinstance(m.get("origin"), dict)
        or m.get("mode") not in ("length", "prefix")
        or m.get("output_policy") not in ("live_generation", "approximate")
        or "block_size" not in m
        or not isinstance(m.get("dropped"), list)
    ):
        raise AgentGenError("missing or invalid AIPerf projection metadata")
    rows, mapping = (_table(root, m, name) for name in ("requests", "mapping"))
    if len(rows) != len(mapping):
        raise AgentGenError("request and mapping counts disagree")
    binding = _aiperf_binding(
        m["origin"], m["mode"], m["block_size"], m["output_policy"], rows, mapping
    )
    if binding != m["results_binding"]:
        raise AgentGenError("AIPerf mapping or projection has changed", status="violated")
    ids, plans = {}, {}
    for i, (row, link) in enumerate(zip(rows, mapping, strict=True)):
        transport = f"wg-{binding}-{i}"
        rid = link.get("request_id")
        if (
            not isinstance(rid, str)
            or not rid
            or rid in plans
            or type(link.get("row")) is not int
            or link["row"] != i
            or row.get("session_id") != transport
            or link.get("transport_session_id") != transport
            or any(
                type(row.get(k)) is not int or row[k] < 1 for k in ("input_length", "output_length")
            )
        ):
            raise AgentGenError("invalid bound AIPerf request mapping")
        ids[transport] = rid
        plans[rid] = _Plan(
            input_tokens=row["input_length"],
            output_tokens=row["output_length"],
            output_semantics="max_tokens_budget",
            eligible=True,
            primer=False,
        )
    return m, ids, plans


def _metric(metrics, tag, unit, line):
    if tag not in metrics:
        return None
    item = metrics[tag]
    if not isinstance(item, dict) or item.get("unit") != unit or "value" not in item:
        raise AgentGenError(f"line {line}: expected {tag} in {unit}")
    value = item["value"]
    if value is None:
        return None
    if (
        type(value) not in (int, float)
        or value < 0
        or (type(value) is float and not math.isfinite(value))
    ):
        raise AgentGenError(f"line {line}: invalid {tag}")
    if unit == "tokens":
        if int(value) != value:
            raise AgentGenError(f"line {line}: fractional {tag}")
        return int(value)
    # Displayed ms come from integer ns. Recover ns before checking timestamp bounds.
    return round(Decimal(str(value)) * 1_000_000)


def _event(raw, meta, rid, line, token_source):
    error, metrics = raw.get("error"), raw.get("metrics")
    if not isinstance(metrics, dict) or (error is not None and not isinstance(error, dict)):
        raise AgentGenError(f"line {line}: invalid AIPerf metrics or error")
    if meta.cancellation_time_ns is not None and not meta.was_cancelled:
        raise AgentGenError(f"line {line}: conflicting cancellation metadata")
    status = "cancelled" if meta.was_cancelled else "failed" if error is not None else "completed"
    duration = meta.request_end_ns - meta.request_start_ns
    latency = _metric(metrics, "request_latency", "ms", line)
    first = _metric(metrics, "time_to_first_token", "ms", line)
    if (
        duration < 0
        or (latency is not None and latency > duration)
        or (first is not None and first > (latency if latency is not None else duration))
    ):
        raise AgentGenError(f"line {line}: inconsistent AIPerf timing")
    # request_end_ns can include trailing usage chunks. Only use it for failed/cancelled work.
    if status != "completed":
        latency = duration
    start = meta.request_start_ns // 1000
    if token_source == "usage":
        input_tag, output_tag = "usage_prompt_tokens", "usage_completion_tokens"
        cached = _metric(metrics, "usage_prompt_cache_read_tokens", "tokens", line)
    else:
        input_tag, output_tag = "input_sequence_length", "output_sequence_length"
        cached = None
    return _validate(
        RequestResult,
        {
            "request_id": rid,
            "status": status,
            "start_us": start,
            "finish_us": start + (latency + 500) // 1000 if latency is not None else None,
            "ttft_us": (first + 500) // 1000 if first is not None else None,
            "input_tokens": _metric(metrics, input_tag, "tokens", line),
            "output_tokens": _metric(metrics, output_tag, "tokens", line),
            "cached_input_tokens": cached,
        },
        line,
    )


def import_aiperf_results(
    export, log, destination, *, backend, run_id, kind, tokenizer=None, token_source="usage"
):
    """Join one native profiling phase to a bound export. Count warmup separately."""
    if kind not in ("measured", "synthetic") or token_source not in ("usage", "sequence"):
        raise AgentGenError("declare measured/synthetic and usage/sequence for AIPerf results")
    m, ids, plans = _projection(Path(export))
    header = RunHeader(
        workload_hash=m["manifest_hash"],
        kind=kind,
        backend=backend,
        run_id=run_id,
        tokenizer=tokenizer,
    )
    events = {}
    digest = hashlib.sha256()
    warmup = 0
    phase = None
    with Path(log).open("rb") as stream:
        for i, line in enumerate(stream, 1):
            digest.update(line)
            raw = _parse(line, i)
            meta = _validate(_Metadata, raw.get("metadata"), i)
            rid = ids.get(meta.conversation_id)
            if rid is None:
                raise AgentGenError(f"line {i}: conversation_id outside this AIPerf export")
            if meta.phase_kind not in (None, meta.benchmark_phase) or meta.context_overflow_skip:
                raise AgentGenError(f"line {i}: inconsistent or unsupported AIPerf phase")
            if meta.benchmark_phase == "warmup":
                warmup += 1
                continue
            current = (meta.phase_index, meta.profiling_index, meta.phase_name)
            if phase is not None and current != phase:
                raise AgentGenError(
                    f"line {i}: split distinct AIPerf profiling phases into separate runs"
                )
            phase = current
            if rid in events:
                raise AgentGenError(f"line {i}: repeated profiling request, use one pass per run")
            events[rid] = _event(raw, meta, rid, i, token_source)
    source = {
        "format": AIPERF_RECORDS,
        "version": AIPERF_VERSION,
        "commit": AIPERF_COMMIT,
        "sha256": digest.hexdigest(),
        "results_binding": m["results_binding"],
        "artifact_manifest_hash": m["origin"].get("artifact_manifest_hash"),
        "mode": m["mode"],
        "dropped": m["dropped"],
        "token_source": token_source,
        "warmup_records": warmup,
        "timing": "start floored to us; completed content latency and TTFT rounded half up to us",
    }
    return _save(destination, header, plans, events, source)

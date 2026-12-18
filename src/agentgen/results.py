"""Join downstream events to an immutable finite workload, without logging payloads."""

import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, StrictBool, StrictInt, ValidationError, model_validator

from ._bundle import _digest, _publish, _write_rows, read_manifest, verify_file
from .arrival import MAX_TIME_US
from .artifact import Artifact
from .errors import AgentGenError
from .exporters import AIPERF_COMMIT, AIPERF_VERSION, CANONICAL_FORMAT, open_canonical
from .initial_state import selected_measurement_requests
from .schema import ExecutionProfile, Model, request_features
from .statistics import describe

FORMAT = "agentgen-results-1"
AIPERF_RECORDS = "aiperf-profile-export-1"
STREAM_FORMAT = "agentgen-serving-stream-1"
STREAM_TIMING = "client POST to EOF, token arrivals from cumulative SSE counts"
Number = Annotated[StrictInt, Field(ge=0, le=MAX_TIME_US)]
Label = Annotated[str, Field(min_length=1, pattern=r"\S")]
METRICS = (
    "latency_us",
    "ttft_us",
    "tpot_us",
    "input_tokens",
    "output_tokens",
    "input_delta",
    "output_delta",
    "cached_input_tokens",
)


class RunHeader(Model):
    format: Literal["agentgen-run-1"] = "agentgen-run-1"
    workload_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    kind: Literal["measured", "synthetic", "cpu_replay", "offline_cache"]
    backend: Label
    run_id: Label
    tokenizer: Label | None = None
    measurement_start_us: Number | None = None
    measurement_end_us: Number | None = None

    @model_validator(mode="after")
    def ordered(self):
        if self.measurement_end_us is not None and self.measurement_end_us <= (
            self.measurement_start_us or 0
        ):
            raise ValueError("measurement window must have positive width")
        return self


class RequestResult(Model):
    """One attempt, on the run clock. All token counts are supplied by the consumer."""

    request_id: Label
    status: Literal["completed", "failed", "cancelled", "not_executed"]
    start_us: Number | None = None
    finish_us: Number | None = None
    latency_us: Number | None = None
    ttft_us: Number | None = None
    input_tokens: Number | None = None
    output_tokens: Number | None = None
    cached_input_tokens: Number | None = None

    @model_validator(mode="after")
    def consistent(self):
        if self.status == "not_executed" and any(
            v is not None for k, v in self.model_dump().items() if k not in ("request_id", "status")
        ):
            raise ValueError("not_executed cannot have runtime observations")
        if self.finish_us is not None:
            if self.start_us is None or self.finish_us < self.start_us:
                raise ValueError("finish_us requires a start_us at or before finish_us")
            if self.latency_us is not None and self.finish_us - self.start_us != self.latency_us:
                raise ValueError("latency_us disagrees with timestamps")
        if self.ttft_us is not None and (
            self.output_tokens == 0 or (self.elapsed is not None and self.ttft_us > self.elapsed)
        ):
            raise ValueError("first token conflicts with output_tokens or latency")
        if self.cached_input_tokens is not None and (
            self.input_tokens is None or self.cached_input_tokens > self.input_tokens
        ):
            raise ValueError("cache measurement requires sufficient actual input_tokens")
        return self

    @property
    def elapsed(self):
        return self.finish_us - self.start_us if self.finish_us is not None else self.latency_us


class _StreamResult(RequestResult):
    """Each pair marks the client arrival of a higher cumulative generated-token count."""

    start_us: Number
    finish_us: Number
    token_arrivals: list[tuple[Number, Number]]
    failure: (
        Literal[
            "http_status",
            "timeout",
            "transport",
            "invalid_response",
            "response_id",
            "invalid_usage",
            "input_length_mismatch",
            "budget_exceeded",
            "finish_reason",
            "server_error",
            "cancelled",
            "truncated",
            "missing_usage",
        ]
        | None
    )

    @model_validator(mode="after")
    def check_stream(self):
        elapsed = count = 0
        for time, total in self.token_arrivals:
            if not elapsed <= time <= self.elapsed or total <= count:
                raise ValueError("invalid stream arrival order or count")
            elapsed, count = time, total
        if self.ttft_us != (self.token_arrivals[0][0] if self.token_arrivals else None):
            raise ValueError("first arrival disagrees with TTFT")
        if self.failure is None:
            if (
                self.status != "completed"
                or self.input_tokens is None
                or self.output_tokens != count
            ):
                raise ValueError("incomplete stream measurements")
        elif (
            self.status != ("cancelled" if self.failure == "cancelled" else "failed")
            or self.output_tokens is not None
        ):
            raise ValueError("invalid interrupted stream")
        return self

    @property
    def last_token_us(self):
        return self.token_arrivals[-1][0] if self.token_arrivals else None


class _Plan(Model):
    input_tokens: Number | None
    output_tokens: Number | None
    output_semantics: str
    eligible: StrictBool
    primer: StrictBool
    scheduled_start_us: Number | None = None

    def stored(self):
        # Preserve hashes of existing plans without request-level schedules.
        return self.model_dump(
            exclude={"scheduled_start_us"} if self.scheduled_start_us is None else set()
        )


def _load(path):
    root = path.path if isinstance(path, Artifact) else Path(path)
    manifest = json.loads((root / "manifest.json").read_text())
    if not isinstance(manifest, dict):
        raise AgentGenError("invalid workload manifest")
    if manifest.get("format") == CANONICAL_FORMAT:
        bundle = open_canonical(root)
        if not bundle.validation["profile_checked"] or bundle.validation["status"] != "satisfied":
            raise AgentGenError("need a verified executable Canonical bundle", status="unavailable")
        return bundle.manifest["manifest_hash"], bundle.data, bundle.profile
    artifact = Artifact(root)
    data = artifact.load()
    if artifact.validate_targets(data)["status"] != "satisfied":
        raise AgentGenError("require a workload with satisfied targets", status="unavailable")
    return (
        artifact.manifest["manifest_hash"],
        data,
        ExecutionProfile.model_validate(artifact.manifest["profile"]),
    )


def _plans(data, profile):
    initial = profile.initial_state
    eligible = selected_measurement_requests(data, initial)
    primers = set(initial.primer_request_ids) if initial else set()
    plans = {}
    for r in data.requests:
        f = request_features(r)
        plans[r.id] = _Plan(
            input_tokens=f["input_length"],
            output_tokens=f["output_length"],
            output_semantics=r.output_length_semantics,
            eligible=eligible is None or r.id in eligible,
            primer=r.id in primers,
        )
    if not plans:
        raise AgentGenError("no requests in workload", status="unavailable")
    return plans


def _header(identity, profile, **kwargs):
    initial = profile.initial_state
    for key in ("measurement_start_us", "measurement_end_us"):
        frozen = getattr(initial, key, None)
        if frozen is not None:
            if kwargs.get(key) not in (None, frozen):
                raise AgentGenError("measurement window conflicts with saved initial state")
            kwargs[key] = frozen
    return RunHeader(workload_hash=identity, **kwargs)


def results_header(
    workload,
    *,
    backend,
    run_id,
    kind,
    tokenizer=None,
    measurement_start_us=None,
    measurement_end_us=None,
):
    """Create the first line of a normalized downstream JSONL log."""
    if kind not in ("measured", "synthetic"):
        raise AgentGenError("external logs require explicit measured or synthetic provenance")
    identity, _, profile = _load(workload)
    return _header(
        identity,
        profile,
        backend=backend,
        run_id=run_id,
        kind=kind,
        tokenizer=tokenizer,
        measurement_start_us=measurement_start_us,
        measurement_end_us=measurement_end_us,
    ).model_dump()


def _derive(plan, event, header):
    lo, hi = header.measurement_start_us, header.measurement_end_us
    if plan.primer and not (
        event
        and event.status == "completed"
        and lo is not None
        and event.start_us is not None
        and event.start_us < lo
        and event.finish_us is not None
        and event.finish_us <= lo
    ):
        raise AgentGenError(
            "primer completion before measurement not established", status="unavailable"
        )
    if event is None:
        return {"phase": "missing"}
    if not plan.eligible or plan.primer:
        phase = "warmup"
    elif event.status == "not_executed":
        phase = "not_executed"
    elif (lo is not None or hi is not None) and event.start_us is None:
        phase = "unknown"
    elif lo is not None and event.start_us < lo:
        phase = "warmup"
    elif hi is not None and event.start_us >= hi:
        phase = "after_window"
    else:
        phase = "measurement"
    tpot = None
    end = event.elapsed
    if isinstance(event, _StreamResult):
        # A single burst gives no interval. Exclude trailing usage, DONE and HTTP drain.
        end = event.last_token_us if len(event.token_arrivals) > 1 else None
    if end is not None and event.ttft_us is not None and (event.output_tokens or 0) > 1:
        tpot = (end - event.ttft_us) / (event.output_tokens - 1)

    def delta(value, expected):
        return value - expected if value is not None and expected is not None else None

    return {
        "phase": phase,
        "latency_us": event.elapsed,
        "tpot_us": tpot,
        "input_delta": delta(event.input_tokens, plan.input_tokens),
        "output_delta": delta(event.output_tokens, plan.output_tokens),
    }


def _throughput(header, cohort, complete):
    rates = {"span_us": None, "completed_requests_s": None, "output_tokens_s": None}
    if not complete or not cohort or any(e.start_us is None or e.finish_us is None for e in cohort):
        return rates
    start = header.measurement_start_us
    if start is None:
        start = min(e.start_us for e in cohort)
    end = max(header.measurement_end_us or 0, max(e.finish_us for e in cohort))
    span = rates["span_us"] = end - start
    done = [e for e in cohort if e.status == "completed"]
    if span > 0 and done:
        rates["completed_requests_s"] = len(done) * 1e6 / span
        if all(e.output_tokens is not None for e in done):
            rates["output_tokens_s"] = sum(e.output_tokens for e in done) * 1e6 / span
    return rates


def _measured(row):
    return row["derived"]["phase"] == "measurement" and row["result"]["status"] == "completed"


def _value(row, metric):
    return row["derived"].get(metric, row["result"].get(metric))


def _cache_summary(rows):
    cached = [r["result"] for r in rows if r["result"]["cached_input_tokens"] is not None]
    total = sum(e["input_tokens"] for e in cached)
    hits = sum(e["cached_input_tokens"] for e in cached)
    return {
        "known_requests": len(cached),
        "input_tokens": total if cached else None,
        "cached_tokens": hits if cached else None,
        "token_fraction": hits / total if total else None,
    }


def _stream_summary(cohort):
    """Pool intervals separately from per-request metrics. Never expand a batched count."""
    gaps, itl = [], []
    eligible = 0
    by_cache = {"unknown": [], "zero": [], "positive": []}
    for event in cohort:
        if event.status != "completed":
            continue
        cached = event.cached_input_tokens
        by_cache["unknown" if cached is None else "positive" if cached else "zero"].append(
            event.ttft_us
        )
        eligible += max(0, event.output_tokens - 1)
        last_time = last_count = last_size = 0
        for time, count in event.token_arrivals:
            size = count - last_count
            if last_count:
                gaps.append(time - last_time)
                if last_size == size == 1:
                    itl.append(time - last_time)
            last_time, last_count, last_size = time, count, size
    intervals = describe(itl)
    intervals.update(
        eligible_count=eligible,
        missing_count=eligible - len(itl),
        coverage=len(itl) / eligible if eligible else None,
    )
    return {
        "itl_us": intervals,
        "inter_chunk_us": describe(gaps),
        "ttft_by_cached_input": {name: describe(values) for name, values in by_cache.items()},
        "interrupted_after_tokens": sum(
            e.status != "completed" and bool(e.token_arrivals) for e in cohort
        ),
    }


def _join(header, plans, events):
    if events.keys() - plans.keys():
        raise AgentGenError(
            "request IDs outside this workload",
            details={"unknown_ids": len(events.keys() - plans.keys())},
        )
    counts = dict.fromkeys(["completed", "failed", "cancelled", "not_executed", "missing"], 0)
    rows = []
    cohort = []
    for rid, plan in sorted(plans.items()):
        event = events.get(rid)
        derived = _derive(plan, event, header)
        if isinstance(event, _StreamResult):
            if (
                plan.scheduled_start_us is None
                or not plan.eligible
                or plan.primer
                or plan.input_tokens is None
                or not plan.output_tokens
                or (event.input_tokens is not None and event.input_tokens != plan.input_tokens)
                or (event.token_arrivals and event.token_arrivals[-1][1] > plan.output_tokens)
            ):
                raise AgentGenError("stream measurements conflict with request plan")
            derived["last_token_us"] = event.last_token_us
        if plan.scheduled_start_us is not None:
            if not event or event.start_us is None or event.start_us < plan.scheduled_start_us:
                raise AgentGenError("missing or early dispatch for a scheduled request")
            derived["dispatch_lag_us"] = event.start_us - plan.scheduled_start_us
        counts[event.status if event else "missing"] += 1
        if derived["phase"] == "measurement":
            cohort.append(event)
        rows.append(
            {
                "request_id": rid,
                "plan": plan.stored(),
                "result": event.model_dump(mode="json", exclude={"request_id"}) if event else None,
                "derived": derived,
            }
        )
    phases = Counter(row["derived"]["phase"] for row in rows)
    successful = [row for row in rows if _measured(row)]
    end = header.measurement_end_us
    complete = not counts["missing"] and not phases["unknown"]
    summary = {
        "counts": counts,
        "requests": len(rows),
        "phases": dict(phases),
        "measured_completed": len(successful),
        "drained": sum(
            end is not None and e.finish_us is not None and e.finish_us > end for e in cohort
        ),
        "metrics": {key: describe([_value(r, key) for r in successful]) for key in METRICS},
        "cache": _cache_summary(successful),
        "throughput": _throughput(header, cohort, complete),
    }
    if any(p.scheduled_start_us is not None for p in plans.values()):
        summary["dispatch_lag_us"] = describe([r["derived"].get("dispatch_lag_us") for r in rows])
    if any(isinstance(e, _StreamResult) for e in events.values()):
        summary["stream"] = _stream_summary(cohort)
        span = summary["throughput"]["span_us"]
        total = sum(r["result"]["input_tokens"] for r in successful)
        summary["throughput"]["input_tokens_s"] = (
            total * 1e6 / span if span and successful else None
        )
    status = (
        "satisfied" if complete and successful and counts["completed"] == len(rows) else "partial"
    )
    return {
        "status": status,
        "format": FORMAT,
        "header": header.model_dump(),
        "summary": summary,
        "plan_hash": _digest({k: v.stored() for k, v in plans.items()}),
        "scope": "all IDs retained; metrics on completed starts in [start,end); throughput includes drain",
    }, rows


def _save(destination, header, plans, events, source):
    manifest, rows = _join(header, plans, events)
    target = Path(destination).absolute()
    if target.exists() or target.is_symlink():
        raise AgentGenError("results destination already exists; choose a new directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".results-") as tmp:
        folder = Path(tmp) / "data"
        folder.mkdir()
        manifest["source"] = source
        manifest["requests"] = _write_rows(folder, "requests", rows)
        return _publish(target, folder, manifest)


def _unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate key")
    return data


def _parse(line, number):
    try:
        value = json.loads(line, object_pairs_hook=_unique)
        if not isinstance(value, dict):
            raise TypeError
        return value
    except (ValueError, TypeError, RecursionError) as exc:
        raise AgentGenError(f"line {number}: expected a JSON object with unique keys") from exc


def _validate(model, record, number):
    try:
        return model.model_validate(record)
    except ValidationError as exc:
        # Never echo unexpected keys, contents or raw server responses.
        error = exc.errors(include_input=False, include_context=False)[0]
        field = error["loc"][0] if error["loc"] else ""
        label = field if field in model.model_fields else "record"
        raise AgentGenError(f"line {number}, {label}: {error['msg']}") from exc


def import_results(workload, log, destination):
    """Join a normalized JSONL log. Unknown or duplicated IDs cannot be disambiguated."""
    identity, data, profile = _load(workload)
    digest = hashlib.sha256()
    events = {}
    with Path(log).open("rb") as stream:
        line = stream.readline()
        digest.update(line)
        raw = _parse(line, 1)
        if raw.get("format") != "agentgen-run-1" or raw.get("kind") not in (
            "measured",
            "synthetic",
        ):
            raise AgentGenError("line 1: use results-header to bind the log to the workload")
        header = _validate(RunHeader, raw, 1)
        if header.workload_hash != identity:
            raise AgentGenError("run header belongs to another workload")
        header = _header(identity, profile, **header.model_dump(exclude={"workload_hash"}))
        for i, line in enumerate(stream, 2):
            digest.update(line)
            e = _validate(RequestResult, _parse(line, i), i)
            if e.request_id in events:
                raise AgentGenError(
                    f"line {i}: duplicate request ID; separate retries into different runs"
                )
            events[e.request_id] = e
    return _save(
        destination,
        header,
        _plans(data, profile),
        events,
        {"format": "agentgen-run-1", "sha256": digest.hexdigest()},
    )


def _check_source(header, source, events):
    expected = {"offline_cache": "agentgen-cache-study-1", "cpu_replay": "agentgen-replay"}
    if isinstance(source, dict) and source.get("format") in ("agentgen-serving-1", STREAM_FORMAT):
        failures = source.get("failures")
        if (
            header.kind not in ("measured", "synthetic")
            or header.backend not in ("sglang", "vllm")
            or not source.get("model")
            or not source.get("trace_hash")
            or not isinstance(failures, dict)
            or any(type(n) is not int or n < 1 for n in failures.values())
        ):
            raise AgentGenError("invalid serving source")
        if source["format"] == STREAM_FORMAT:
            if (
                source.get("timing") != STREAM_TIMING
                or header.measurement_start_us != 0
                or header.measurement_end_us is not None
                or not events
                or failures != dict(Counter(e.failure for e in events if e.failure))
            ):
                raise AgentGenError("invalid streaming serving results")
        elif sum(failures.values()) != sum(e.status == "failed" for e in events) or any(
            e.ttft_us is not None or e.start_us is None or e.finish_us is None for e in events
        ):
            raise AgentGenError("invalid non-streaming serving results")
        return
    if isinstance(source, dict) and source.get("format") == AIPERF_RECORDS:
        if (
            header.kind not in ("measured", "synthetic")
            or source.get("commit") != AIPERF_COMMIT
            or source.get("version") != AIPERF_VERSION
            or source.get("token_source") not in ("usage", "sequence")
            or (
                source["token_source"] == "sequence"
                and any(e.cached_input_tokens is not None for e in events)
            )
            or not source.get("results_binding")
            or type(source.get("warmup_records")) is not int
            or source["warmup_records"] < 0
        ):
            raise AgentGenError("invalid AIPerf results source")
        return
    if not isinstance(source, dict) or source.get("format") != expected.get(
        header.kind, header.format
    ):
        raise AgentGenError("run kind conflicts with results source")
    if header.kind == "offline_cache":
        if (
            source.get("mode") != "real"
            or not source.get("trace_hash")
            or any(
                e.status != "completed"
                or e.cached_input_tokens is None
                or any(v is not None for v in (e.start_us, e.elapsed, e.ttft_us, e.output_tokens))
                for e in events
            )
        ):
            raise AgentGenError("offline cache events require prompt matches only")
    elif header.kind == "cpu_replay" and (
        source.get("service_time") != "injected"
        or any(
            e.ttft_us is not None or e.output_tokens is not None or e.input_tokens is not None
            for e in events
        )
    ):
        raise AgentGenError("CPU replay cannot supply engine token observations")


def read_results(directory):
    """Recompute every per-request derived field, coverage statistic and aggregate."""
    root = Path(directory)
    m = read_manifest(root, FORMAT)
    header = _validate(RunHeader, m.get("header"), 1)
    source = m.get("source")
    streaming = isinstance(source, dict) and source.get("format") == STREAM_FORMAT
    path = verify_file(root, m.get("requests"), filename="requests.jsonl")
    plans, events, rows = {}, {}, []
    with path.open("rb") as stream:
        for i, line in enumerate(stream, 1):
            row = _parse(line, i)
            rid = row.get("request_id")
            if not isinstance(rid, str) or not rid or rid in plans:
                raise AgentGenError("invalid stored request ID")
            plans[rid] = _validate(_Plan, row.get("plan"), i)
            event = row.get("result")
            if event is not None or streaming:
                if not isinstance(event, dict) or "request_id" in event:
                    raise AgentGenError("invalid stored request result")
                cls = _StreamResult if streaming else RequestResult
                events[rid] = _validate(cls, dict(event, request_id=rid), i)
            rows.append(row)
    _check_source(header, m.get("source"), events.values())
    expected, joined = _join(header, plans, events)
    if (
        not rows
        or len(rows) != m["requests"]["rows"]
        or _digest(rows) != _digest(joined)
        or _digest(expected) != _digest({k: m.get(k) for k in expected})
    ):
        raise AgentGenError("stored results differ from recomputed measurements", status="violated")
    return m, joined


def _ttft_by_cache_change(pairs):
    """Keep unreported cache counts separate. Values are paired client TTFT differences."""
    groups = {"increased": [], "unchanged": [], "decreased": [], "unknown": []}
    for first, second in pairs:
        left, right = first["result"], second["result"]
        a, b = left["cached_input_tokens"], right["cached_input_tokens"]
        group = "unknown"
        if a is not None and b is not None:
            group = "increased" if b > a else "decreased" if b < a else "unchanged"
        x, y = left["ttft_us"], right["ttft_us"]
        groups[group].append(y - x if x is not None and y is not None else None)
    return {name: describe(values) for name, values in groups.items()}


def compare_results(left, right):
    """Per-pair right-minus-left deltas, never differences of marginal percentiles."""
    a, x = read_results(left)
    b, y = read_results(right)
    for key in ("workload_hash", "kind", "tokenizer", "measurement_start_us", "measurement_end_us"):
        if a["header"][key] != b["header"][key]:
            raise AgentGenError(f"cannot pair runs with different {key}")
    if a["plan_hash"] != b["plan_hash"]:
        raise AgentGenError("cannot pair runs with different plans")
    for key in ("format", "token_source", "results_binding", "model"):
        if a["source"].get(key) != b["source"].get(key):
            raise AgentGenError(f"cannot pair runs with different source {key}")
    if (
        a["source"]["format"] in ("agentgen-serving-1", STREAM_FORMAT, "agentgen-cache-study-1")
        and a["source"]["trace_hash"] != b["source"]["trace_hash"]
    ):
        raise AgentGenError("cannot pair runs with different token traces")
    pairs = [(i, j) for i, j in zip(x, y, strict=True) if _measured(i) and _measured(j)]
    delta = {}
    streaming = a["source"]["format"] == STREAM_FORMAT
    keys = METRICS + ("dispatch_lag_us",) if streaming else METRICS
    for key in keys:
        values = [(_value(i, key), _value(j, key)) for i, j in pairs]
        delta[key] = describe(
            [v - u if u is not None and v is not None else None for u, v in values]
        )
    cache_pairs = [
        (i, j)
        for i, j in pairs
        if i["result"]["cached_input_tokens"] is not None
        and j["result"]["cached_input_tokens"] is not None
    ]
    l_cache = _cache_summary(i for i, _ in cache_pairs)
    r_cache = _cache_summary(j for _, j in cache_pairs)
    lf, rf = l_cache["token_fraction"], r_cache["token_fraction"]
    paired_cache = {
        "left": l_cache,
        "right": r_cache,
        "delta_fraction": rf - lf if lf is not None and rf is not None else None,
    }
    if streaming:
        paired_cache["ttft_delta_us_by_cache_change"] = _ttft_by_cache_change(pairs)
    left_only = a["summary"]["measured_completed"] - len(pairs)
    right_only = b["summary"]["measured_completed"] - len(pairs)
    complete = pairs and not (left_only or right_only) and a["status"] == b["status"] == "satisfied"
    return {
        "status": "satisfied" if complete else "partial",
        "left": a["header"],
        "right": b["header"],
        "left_counts": a["summary"]["counts"],
        "right_counts": b["summary"]["counts"],
        "throughput": {"left": a["summary"]["throughput"], "right": b["summary"]["throughput"]},
        "paired_cache": paired_cache,
        "paired_completed": len(pairs),
        "left_only_completed": left_only,
        "right_only_completed": right_only,
        "requests": len(x),
        "direction": "right minus left on common completed measurements",
        "delta": delta,
    }


def save_replay_results(identity, data, profile, replay, destination):
    """Record injected CPU service as simulation, never as engine token telemetry."""
    header = _header(
        identity,
        profile,
        kind="cpu_replay",
        run_id=Path(destination).name,
        backend="agentgen.replay",
    )
    events = {}
    for e in replay.events:
        if e.request_id is None:
            continue
        if e.request_id in events:
            raise AgentGenError("repeated request in CPU replay")
        events[e.request_id] = RequestResult(
            request_id=e.request_id, status=e.status, start_us=e.start_us, finish_us=e.finish_us
        )
    return _save(
        destination,
        header,
        _plans(data, profile),
        events,
        {
            "format": "agentgen-replay",
            "policy": replay.metadata["policy"],
            "service_time": "injected",
            "events_hash": _digest([e.model_dump() for e in replay.events]),
        },
    )

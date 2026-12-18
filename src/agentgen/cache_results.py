"""Recheck an existing SGLang CPU receipt before attaching hits to request IDs."""

import json
from pathlib import Path

from ._bundle import _digest, read_manifest, verify_file
from ._sglang_cpu import SOURCES, VERSION
from .cache_study import CacheStudy, _point
from .errors import AgentGenError
from .radix import _page_paths
from .results import RequestResult, RunHeader, _plans, _save
from .token_trace import _verified_real_trace


def _select(study, binding, rows, case, page_size, capacity_tokens):
    root = Path(study)
    m = read_manifest(root, "agentgen-cache-study-1")
    spec = CacheStudy.model_validate(m["config"])
    selected = [c for c in spec.cases if c.name == case]
    if (
        not selected
        or type(page_size) is not int
        or page_size not in spec.page_sizes
        or (capacity_tokens is not None and type(capacity_tokens) is not int)
        or capacity_tokens not in spec.capacities_tokens
    ):
        raise AgentGenError(
            "case, page size or capacity not present in this study", status="unavailable"
        )
    if selected[0].order != "scheduled":
        raise AgentGenError(
            "cache-results requires the original scheduled order", status="unavailable"
        )
    backend = m["backend"]
    if (
        m["status"] != "satisfied"
        or backend["device"] != "cpu"
        or backend["version"] != VERSION
        or backend["source_sha256"] != SOURCES
        or backend["status"] != "ready"
    ):
        raise AgentGenError("need a verified pinned SGLang CPU study")
    # Never follow filesystem paths embedded in the study. The caller supplies a local trace.
    expected = {
        "name": case,
        "token_trace_hash": binding["manifest_hash"],
        "order_sha256": _digest([(r["request_id"], r["start_us"]) for r in rows]),
        "mode": binding["mode"],
        "requests": len(rows),
        "input_tokens": binding["total_input_tokens"],
    }
    if [item for item in m["cases"] if item["name"] == case] != [expected]:
        raise AgentGenError("cache study case differs from supplied trace or order")

    def matches(x):
        return (x["case"], x["page_size"], x["capacity_tokens"]) == (
            case,
            page_size,
            capacity_tokens,
        )

    count = len(spec.cases) * len(spec.page_sizes) * len(spec.capacities_tokens)
    path = verify_file(root, m["events"], filename="events.jsonl", rows=count)
    with path.open(encoding="utf-8") as stream:
        receipts = []
        lines = 0
        for lines, line in enumerate(stream, 1):
            obj = json.loads(line)
            if matches(obj):
                receipts.append(obj)
    points = [p for p in m["points"] if matches(p)]
    if lines != count or len(receipts) != 1 or len(points) != 1:
        raise AgentGenError("expected one matching cache point and event receipt")
    receipt = receipts[0]
    inputs = [r["input_ids"] for r in rows]
    paths, parents = _page_paths(inputs, page_size)
    computed = _point(expected, inputs, paths, parents, page_size, capacity_tokens, receipt)
    if _digest(computed) != _digest(points[0]):
        raise AgentGenError(
            "cache point disagrees with audited per-request events", status="violated"
        )
    return m, receipt


def import_cache_results(workload, trace, study, destination, *, case, page_size, capacity_tokens):
    """Offline prompt lookups only, with no generated-token or timing claims."""
    data, profile, binding, rows = _verified_real_trace(workload, trace)
    try:
        m, receipt = _select(study, binding, rows, case, page_size, capacity_tokens)
    except (KeyError, IndexError, AttributeError, TypeError) as exc:
        raise AgentGenError("invalid cache study metadata or receipt") from exc
    plans = _plans(data, profile)
    events = {}
    for row, measurement in zip(rows, receipt["events"], strict=True):
        rid = row["request_id"]
        events[rid] = RequestResult(
            request_id=rid,
            status="completed",
            input_tokens=row["input_length"],
            cached_input_tokens=measurement["matched"],
        )
    header = RunHeader(
        workload_hash=binding["artifact_manifest_hash"],
        kind="offline_cache",
        backend=f"SGLang {VERSION} CPU RadixCache",
        run_id=f"{case}/{page_size}/{capacity_tokens}",
        tokenizer=binding["tokenizer"]["revision"],
    )
    source = {
        "format": m["format"],
        "study_hash": m["manifest_hash"],
        "trace_hash": binding["manifest_hash"],
        "case": case,
        "page_size": page_size,
        "capacity_tokens": capacity_tokens,
        "mode": binding["mode"],
    }
    return _save(destination, header, plans, events, source)

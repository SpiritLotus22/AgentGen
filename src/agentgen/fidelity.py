"""Compare two finite workloads. Only explicit preservation limits are checks."""

from collections import Counter
from pathlib import Path
from typing import Annotated

from pydantic import Field, StrictInt, model_validator

from ._fidelity_input import load_population
from ._fidelity_profile import profile
from .arrival import RequestClock
from .schema import Model

FORMAT = "agentgen-fidelity-1"
DISTRIBUTIONS = {
    "input_length": "tokens",
    "output_length": "tokens",
    "interarrival_us": "us",
    "session_requests": "requests",
    "session_turns": "turns",
    "session_duration_us": "us",
    "lcp": "tokens",
    "reuse_distance": "distinct_prefixes",
    "fanout": "children",
}
SCALARS = {
    "joint.spearman": "correlation",
    "joint.pearson": "correlation",
    "source.duplicate_fraction": "fraction",
    "source.ess": "requests",
    "arrival.peak": "requests",
    "arrival.fano": "count",
    "arrival.acf1": "correlation",
    "prefix.reuse_ratio": "fraction",
    "prefix.branches": "nodes",
    "prefix.max_fanout": "children",
    "prefix.cold_fraction": "fraction",
    "prefix.peak_tokens": "tokens",
    "prefix.p95_tokens": "tokens",
    "dag.depth_nodes": "nodes",
    "dag.max_level_width": "nodes",
    "dag.branch_count": "nodes",
}
PAIRED = ("input_length", "output_length", "input_tokens", "start_us", "position")
TAILS = {"p95": "0.95", "p99": "0.99", "p999": "0.999"}
METRICS = (
    set(SCALARS)
    | {"joint.tv", "source.tv", "paired.request_ids", "arrival.slots"}
    | {"paired." + k for k in PAIRED}
    | {f"{k}.{s}" for k in DISTRIBUTIONS for s in ("ks", "w1", "mean", *TAILS)}
)


class FidelitySpec(Model):
    """All preservation tolerances are inclusive upper bounds on absolute differences."""

    intentional: list[str] = Field(default_factory=list)
    preserve: dict[str, Annotated[float, Field(strict=True, ge=0)]] = Field(default_factory=dict)
    window_us: StrictInt = Field(default=1_000_000, gt=0)
    prefix_tokens: StrictInt = Field(default=64, gt=0)
    page_size: StrictInt = Field(default=16, gt=0)

    @model_validator(mode="after")
    def validate_roles(self):
        names = set(self.intentional)
        if len(names) != len(self.intentional) or names.intersection(self.preserve):
            raise ValueError("each fidelity metric must have a single role")
        unknown = (names | self.preserve.keys()) - METRICS
        if unknown:
            raise ValueError(f"unknown fidelity metrics: {sorted(unknown)}")
        return self


def _tv(a, b):
    n, m = a.total(), b.total()
    if not n or not m:
        return None
    return sum(abs(a[k] * m - b[k] * n) for k in a.keys() | b.keys()) / (2 * n * m)


def _integer_distances(left, right):
    """Integer CDF numerators prevent false drift at exact inclusive limits."""
    if not left or not right or None in left or None in right:
        return None, None, None
    n, m = len(left), len(right)
    a, b = Counter(left), Counter(right)
    previous = cdf = peak = area = 0
    for value in sorted(a.keys() | b.keys()):
        area += abs(cdf) * (value - previous)
        cdf += a[value] * m - b[value] * n
        peak = max(peak, abs(cdf))
        previous = value
    return peak / (n * m), area / (n * m), (sum(right) * n - sum(left) * m) / (n * m)


def _incompatible(left, right, a, b):
    """Reasons to withhold a comparison even if both profiles have numeric values."""
    mismatch = {}
    tokenizer = a["tokenizers"]
    fingerprints = a["tokenizer_fingerprints"]
    if (
        tokenizer != b["tokenizers"]
        or len(tokenizer) != 1
        or fingerprints != b["tokenizer_fingerprints"]
        or len(fingerprints) > 1
        or (
            tokenizer == ["unknown"]
            and (
                {r.dataset_id for r in left.data.requests}
                != {r.dataset_id for r in right.data.requests}
                or any(r.dataset_id is None for r in left.data.requests)
            )
        )
    ):
        mismatch.update(input_length="tokenizer_or_source", output_length="tokenizer_or_source")
    for name in ("input_length", "output_length"):
        basis = a["length_semantics"][name]
        if basis != b["length_semantics"][name] or len(basis) != 1 or basis == ["unknown"]:
            mismatch[name] = "length_semantics"
    if mismatch:
        mismatch["joint"] = "length_basis"
    if any(p["valid_pairs"] != p["requests"] for p in (a, b)):
        mismatch["joint"] = "incomplete_pairs"
    if "input_length" in mismatch or any(p["tokenized_requests"] != p["requests"] for p in (a, b)):
        for k in ("prefix", "fanout", "lcp", "reuse_distance", "input_tokens"):
            mismatch[k] = "requires_comparable_full_tokens"
    if any(p["requests_with_session"] != p["requests"] for p in (a, b)):
        for k in ("session_requests", "session_turns", "session_duration_us"):
            mismatch[k] = "incomplete_session_membership"
    if a["clock"] != b["clock"] or (
        a["clock"] == "observed_arrival"
        and left.starts
        and right.starts
        and RequestClock.from_info(left.data.requests[0].time_info)
        != RequestClock.from_info(right.data.requests[0].time_info)
    ):
        mismatch["start_us"] = "different_clock_origins"
    return mismatch


def _paired(left, right, a, b, issues, add):
    ids = a.by_id.keys()
    other = b.by_id.keys()
    add("paired.request_ids", len(ids ^ other) / len(ids | other), "fraction")
    for key in PAIRED:
        reason = issues.get(key)
        if ids != other:
            reason = "different_request_sets"
        elif key in ("start_us", "position") and not (left.starts and right.starts):
            reason = "no_request_clock"
        delta = None
        if not reason:
            if key == "position":
                changed = sum(i != j for i, j in zip(a.by_id, b.by_id, strict=True))
            elif key in ("start_us", "input_tokens"):
                x, y = (
                    (left.starts, right.starts)
                    if key == "start_us"
                    else (left.tokens, right.tokens)
                )
                changed = sum(x[i] != y[i] for _, i in ids)
            else:
                if any(p.by_id[i][key] is None for p in (a, b) for i in ids):
                    reason = "incomplete_lengths"
                changed = sum(a.by_id[i][key] != b.by_id[i][key] for i in ids)
            if not reason:
                delta = changed / len(ids)
        add("paired." + key, delta, "fraction", reason)


def fidelity_report(
    reference: str | Path,
    candidate: str | Path,
    config: FidelitySpec | dict | None = None,
    *,
    left_order: str | Path | None = None,
    right_order: str | Path | None = None,
) -> dict:
    """Measure candidate drift relative to reference without sampling or inferring intent."""
    if isinstance(config, FidelitySpec):
        config = config.model_dump()
    spec = FidelitySpec.model_validate({} if config is None else config)
    left, right = load_population(reference, left_order), load_population(candidate, right_order)
    a, b = profile(left, spec), profile(right, spec)
    issues = _incompatible(left, right, a.report, b.report)
    metrics = {}

    def add(name, delta, unit, reason=None):
        limit = spec.preserve.get(name)
        if delta is None:
            reason = reason or "missing_or_undefined"
        role = "intentional" if name in spec.intentional else "observe"
        entry = {
            "role": "preserve" if limit is not None else role,
            "unit": unit,
            "delta": None if reason else delta,
            "status": "unavailable" if reason else "available",
        }
        if reason:
            entry["reason"] = reason
        if limit is not None:
            entry["limit"] = limit
            entry["check"] = (
                "unavailable" if reason else "passed" if abs(delta) <= limit else "violated"
            )
        metrics[name] = entry

    def change(name, x, y, unit, reason):
        add(name, y - x if x is not None and y is not None else None, unit, reason)
        metrics[name].update(reference=x, candidate=y)

    for key, unit in DISTRIBUTIONS.items():
        x, y = (p.report["distributions"].get(key, {}) for p in (a, b))
        reason = issues.get(key)
        if x.get("missing_count") or y.get("missing_count"):
            reason = "incomplete_coverage"
        ks, w1, mean = _integer_distances(a.samples.get(key, []), b.samples.get(key, []))
        add(key + ".ks", ks, "fraction", reason)
        add(key + ".w1", w1, unit, reason)
        add(key + ".mean", mean, unit, reason)
        metrics[key + ".mean"].update(reference=x.get("mean"), candidate=y.get("mean"))
        for label, q in TAILS.items():
            change(
                key + "." + label,
                x.get("quantiles", {}).get(q),
                y.get("quantiles", {}).get(q),
                unit,
                reason,
            )
    for key, unit in SCALARS.items():
        change(
            key,
            a.report["values"].get(key),
            b.report["values"].get(key),
            unit,
            issues.get(key.split(".")[0]),
        )
    add("joint.tv", _tv(a.pairs, b.pairs), "fraction", issues.get("joint"))
    missing = None in a.sources or None in b.sources
    add("source.tv", _tv(a.sources, b.sources), "fraction", "missing_dataset" if missing else None)
    slots = None
    if left.starts and len(left.starts) == len(right.starts):
        times = zip(sorted(left.starts.values()), sorted(right.starts.values()), strict=True)
        slots = sum(x != y for x, y in times) / len(left.starts)
    add("arrival.slots", slots, "fraction", issues.get("start_us"))
    _paired(left, right, a, b, issues, add)
    checks = {k: metrics[k]["check"] for k in spec.preserve}
    status = "descriptive"
    if checks:
        status = next(s for s in ("violated", "unavailable", "passed") if s in checks.values())
    return {
        "format": FORMAT,
        "status": status,
        "config": spec.model_dump(),
        "checks": checks,
        "reference": a.report,
        "candidate": b.report,
        "metrics": metrics,
        "estimators": {
            "length": "planned when present, otherwise canonical; output is not a runtime measurement",
            "delta": "candidate minus reference for scalars, unsigned distances otherwise",
            "joint.tv": "empirical total variation over exact (input_length, output_length) pairs",
            "source.ess": "inverse concentration of realized canonical request multiplicities",
            "arrival": "nonoverlapping bins from first arrival through last including empty bins",
            "prefix": "cold potential only, full Token IDs; reuse distance excludes first visits",
            "session_duration_us": "observed session end minus start",
        },
    }


def markdown_overview(report):
    """Show declared checks first, then measurable drift. JSON retains the full population."""

    def number(value):
        return "—" if value is None else f"{value:.8g}"

    lines = [
        f"## Fidelity · {report['status']}",
        "",
        f"参考 {report['reference']['requests']} 条请求，候选 {report['candidate']['requests']} 条。",
        "标量变化按候选减参考计算，距离和变化比例直接列在差异栏。只有 preserve 参与判定。",
        "",
        "| 指标 | 用途 | 参考 | 候选 | 差异 | 单位 | 绝对上限 | 结果 |",
        "|---|---|---:|---:|---:|---|---:|---|",
    ]
    hidden = 0
    for role in ("preserve", "intentional", "observe"):
        for key, item in report["metrics"].items():
            if item["role"] != role:
                continue
            if role == "observe" and item["delta"] is None:
                hidden += 1
                continue
            lines.append(
                f"| `{key}` | {role} | {number(item.get('reference'))} | {number(item.get('candidate'))} "
                f"| {number(item['delta'])} | {item['unit']} | {number(item.get('limit'))} "
                f"| {item.get('reason', item.get('check', '—'))} |"
            )
    lines.extend(["", f"另有 {hidden} 项观察指标不可用。原因、覆盖率和版本信息见下方 JSON。", ""])
    return "\n".join(lines) + "\n"

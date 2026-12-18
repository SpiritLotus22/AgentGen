"""Bounded whole-unit exchanges after a feasible finite selection."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import accumulate, pairwise

import numpy as np
from pydantic import Field, StrictInt, field_validator, model_serializer

from ._bundle import _digest
from .arrival import RequestClock
from .errors import AgentGenError
from .sampling import _count_weight, validate_selection
from .schema import Model, request_features
from .statistics import correlation

LENGTHS = ("input_length", "output_length")
TAILS = {"p95": 950, "p99": 990, "p999": 999}
MARGINALS = (*LENGTHS, "interarrival_us")
OBJECTIVES = {f"{key}.{stat}" for key in MARGINALS for stat in ("ks", "w1", "mean", *TAILS)} | {
    "joint.tv",
    "joint.pearson",
    "joint.spearman",
    "source.tv",
}


class Refine(Model):
    """Absolute Fidelity deltas to reduce, relative to the initial feasible sample."""

    metrics: list[str] = Field(min_length=1)
    budget: StrictInt = Field(default=512, ge=1, le=10000)

    @field_validator("metrics")
    @classmethod
    def known_once(cls, names):
        if len(names) != len(set(names)) or set(names) - OBJECTIVES:
            raise ValueError(f"expected distinct refinement metrics from {sorted(OBJECTIVES)}")
        return names


class Refinable(Model):
    refine: Refine | None = None

    @model_serializer(mode="wrap")
    def omit_absent_refinement(self, handler):
        values = handler(self)
        if self.refine is None:
            values.pop("refine", None)
        return values


def _population(units):
    # Overlapping closures/windows must not give their shared requests extra mass.
    return list({(r.get("dataset_id"), r["id"]): r for u in units for r in u.records}.values())


def prepare_reference(spec, units, scope, corpora):
    if (
        spec.sampling_method != "constrained"
        or spec.allow_approximate
        or spec.transforms
        or spec.prefix_design
    ):
        raise AgentGenError(
            "refine requires constrained sampling without transforms, prefix design or approximate export"
        )
    if not scope["complete_search_population"] or not units:
        raise AgentGenError(
            "refine requires a complete, nonempty eligible population", status="unavailable"
        )
    policy = Refine.model_validate(spec.refine.model_dump())
    rows = _population(units)
    if any(m.startswith("interarrival_us.") for m in policy.metrics):
        arrival = spec.arrival
        if arrival.process != "recorded" or arrival.driver != "request" or arrival.recorded_us:
            raise AgentGenError(
                "interarrival refinement requires recorded request times from the data"
            )
        clocks = {RequestClock.from_info(r.get("time_info")) for r in rows}
        if (
            len(rows) < 2
            or len(clocks) != 1
            or not next(iter(clocks)).known
            or any(r.get("observed_arrival_us") is None for r in rows)
        ):
            raise AgentGenError(
                "refine requires complete arrivals on a single clock", status="unavailable"
            )
    required = [
        k for k in LENGTHS if any(m.startswith((k + ".", "joint.")) for m in policy.metrics)
    ]
    for key in required:
        semantics = {r.get(key + "_semantics") for r in rows}
        if (
            len(semantics) != 1
            or semantics & {None, "unknown", ""}
            or any(type(r.get(key)) is not int for r in rows)
        ):
            raise AgentGenError(
                f"refine requires complete {key} with one known meaning", status="unavailable"
            )
    sources = {r.get("dataset_id") for r in rows}
    if "source.tv" in policy.metrics and None in sources:
        raise AgentGenError("source.tv requires dataset identities", status="unavailable")
    if required:
        tokenizers = {r.get("tokenizer") or "unknown" for r in rows}
        fingerprints = {
            _digest(d["metadata"]["target_tokenizer"])
            for c in corpora
            for d in c.rows("datasets", include_payload=False)
            if d["id"] in sources and d.get("metadata", {}).get("target_tokenizer")
        }
        if (
            len(tokenizers) != 1
            or len(fingerprints) > 1
            or ("unknown" in tokenizers and (len(sources) != 1 or None in sources))
        ):
            raise AgentGenError(
                "refine requires a common tokenizer or a single known source", status="unavailable"
            )
    if {"joint.spearman", "joint.pearson"}.intersection(policy.metrics) and any(
        len({r[k] for r in rows}) < 2 for k in LENGTHS
    ):
        raise AgentGenError("reference correlation is undefined", status="unavailable")
    return {
        "population": "unique requests in complete eligible units",
        "requests": len(rows),
        "metrics": policy.metrics,
        "budget": policy.budget,
        "membership_sha256": _digest(sorted((r.get("dataset_id") or "", r["id"]) for r in rows)),
    }


class _Marginal:
    """Cache reference ranks and quantile integrals across many small proposals."""

    def __init__(self, values):
        self.values = sorted(values)
        self.prefix = list(accumulate(self.values, initial=0))

    def distances(self, values, stats):
        a, b = self.values, sorted(values)
        n, m = len(a), len(b)
        result = {}
        if "mean" in stats:
            result["mean"] = abs(sum(b) * n - self.prefix[-1] * m) / (n * m)
        for label, q in TAILS.items():
            if label in stats:
                result[label] = abs(b[(m * q - 1) // 1000] - a[(n * q - 1) // 1000])
        if "ks" in stats:
            # Between two jumps of the candidate CDF the reference CDF is monotone.
            gap = 0
            for i, x in enumerate(b):
                if not i or b[i - 1] != x:
                    gap = max(gap, abs(bisect_left(a, x) * m - i * n))
                if i + 1 == m or b[i + 1] != x:
                    gap = max(gap, abs(bisect_right(a, x) * m - (i + 1) * n))
            result["ks"] = gap / (n * m)
        if "w1" in stats:
            # On the common n*m grid each b[i] occupies n slots. Split its
            # interval at the reference rank of b[i] to integrate |Q_a-Q_b|.
            def integral(slot):
                k, extra = divmod(slot, m)
                return self.prefix[k] * m + (extra * a[k] if extra else 0)

            total = 0
            for i, x in enumerate(b):
                lo, hi = i * n, (i + 1) * n
                mid = min(hi, max(lo, bisect_left(a, x) * m))
                total += integral(lo) + integral(hi) - 2 * integral(mid) + x * (2 * mid - lo - hi)
            result["w1"] = total / (n * m)
        return result


def _joint(rows, stats):
    pairs = sorted((r["input_length"], r["output_length"]) for r in rows)
    x, y = zip(*pairs, strict=True)
    return {key: Counter(pairs) if key == "tv" else correlation(x, y, method=key) for key in stats}


def _tv(a, b):
    n, m = a.total(), b.total()
    # Only common support contributes to overlap. Avoid a full reference scan.
    return (n * m - sum(min(a[k] * m, v * n) for k, v in b.items())) / (n * m)


def _values(rows, key, starts=None):
    if key == "interarrival_us":
        times = sorted(
            starts.values() if starts is not None else (r["observed_arrival_us"] for r in rows)
        )
        return [y - x for x, y in pairwise(times)]
    return [r[key] for r in rows]


class _Objectives:
    def __init__(self, rows, metrics):
        self.stats = defaultdict(list)
        for metric in metrics:
            field, stat = metric.split(".")
            self.stats[field].append(stat)
        self.marginals = {k: _Marginal(_values(rows, k)) for k in MARGINALS if k in self.stats}
        self.joint = _joint(rows, self.stats["joint"]) if "joint" in self.stats else {}
        self.sources = Counter(r["dataset_id"] for r in rows) if "source" in self.stats else None

    def measure(self, rows, starts=None):
        deltas = {}
        for key, ref in self.marginals.items():
            sample = _values(rows, key, starts)
            if not sample:
                return None
            values = ref.distances(sample, self.stats[key])
            deltas.update({key + "." + name: v for name, v in values.items()})
        if self.joint:
            for key, value in _joint(rows, self.joint).items():
                if value is None:
                    return None
                ref = self.joint[key]
                deltas["joint." + key] = _tv(ref, value) if key == "tv" else abs(value - ref)
        if self.sources:
            deltas["source.tv"] = _tv(self.sources, Counter(r["dataset_id"] for r in rows))
        return deltas


def _soft_worse(baseline, candidate):
    """Keep every measured soft constraint, including its individual bin limits."""
    for old, new in zip(baseline.constraint_results, candidate.constraint_results, strict=True):
        if old.hard or old.violation is None:
            continue
        if (
            new.violation is None
            or new.violation > old.violation
            or (old.status == "satisfied" and new.status != "satisfied")
            or any(
                after > before
                for before, after in zip(
                    old.details.get("component_violations", ()),
                    new.details.get("component_violations", ()),
                    strict=True,
                )
            )
        ):
            return True
    return False


def refine_selection(units, target, baseline, policy):
    """Replace one occurrence by a unit of equal count weight. Never split a unit."""
    objectives = _Objectives(_population(units), policy.metrics)
    lookup = {u.id: u for u in units}
    buckets = defaultdict(list)
    for u in units:
        buckets[_count_weight(u, target.count_unit)].append(u.id)
    active = [uid for uid, count in sorted(baseline.counts.items()) for _ in range(count)]

    def measure():
        return objectives.measure([r for uid in active for r in lookup[uid].records])

    initial = measure()
    if initial is None:
        raise AgentGenError(
            "baseline correlation or interarrival distribution is undefined",
            status="unavailable",
        )

    def score(values):
        return math.fsum(v / initial[k] for k, v in values.items() if initial[k])

    rng = np.random.Generator(np.random.PCG64(target.seed))
    chosen, best = baseline, initial
    counts = Counter()
    for _ in range(policy.budget):
        if not any(best.values()):
            break
        slot = int(rng.integers(len(active)))
        old = active[slot]
        pool = buckets[_count_weight(lookup[old], target.count_unit)]
        new = pool[int(rng.integers(len(pool)))]
        if old == new or (not target.with_replacement and new in chosen.counts):
            counts["unchanged_or_duplicate"] += 1
            continue
        active[slot] = new
        proposed = measure()
        if proposed is None:
            counts["undefined"] += 1
        elif any(v > initial[k] for k, v in proposed.items()) or score(proposed) >= score(best):
            counts["no_gain"] += 1
        else:
            candidate = validate_selection(units, Counter(active), target)
            if candidate.status != "satisfied":
                counts["constraints"] += 1
            elif _soft_worse(baseline, candidate):
                counts["soft_regression"] += 1
            else:
                chosen, best = candidate, proposed
                counts["accepted"] += 1
                continue
        active[slot] = old
    report = {
        "algorithm": "whole-unit-exchange-v1",
        "seed": target.seed,
        "rng": "numpy.PCG64",
        "numpy_version": np.__version__,
        "budget": policy.budget,
        "tried": counts.total(),
        "outcomes": dict(counts),
        "accepted": counts["accepted"],
        "status": "improved" if counts["accepted"] else "unchanged",
        "stop": "zero_drift" if not any(best.values()) else "budget",
        "baseline_requests": sum(len(lookup[k].records) * n for k, n in baseline.counts.items()),
        "selected_requests": sum(len(lookup[k].records) * n for k, n in chosen.counts.items()),
        "baseline_counts": baseline.counts,
        "before": initial,
        "after": best,
        "score": "sum of absolute deltas divided by positive baseline deltas",
        "initial_score": score(initial),
        "final_score": score(best),
    }
    if chosen is not baseline:
        chosen.diagnostics["initial_solver"] = baseline.diagnostics
        chosen.diagnostics["method"] = "whole-unit-exchange-v1"
    chosen.diagnostics["refinement"] = report
    return chosen, objectives


def verify_refinement(data, starts, objectives, report):
    measured = objectives.measure([request_features(r) for r in data.requests], starts)
    if measured != report["after"]:
        raise AgentGenError(
            "materialized workload differs from refinement scores", status="violated"
        )
    report["materialized_check"] = "passed"

"""Finite-sample constraints on materialized token prefixes and request order."""

from collections import Counter, defaultdict, deque
from itertools import islice, pairwise
from pathlib import Path
from random import Random

from pydantic import Field, StrictFloat, StrictInt, field_validator, model_validator

from ._bundle import _digest, _publish, _staging, _write_rows, read_manifest
from ._working_set import Bounds, WorkingSet, p95, working_set
from .errors import AgentGenError
from .prefix import reference_cache
from .radix import (
    _cold_lru,
    _independent_trace,
    _lcp,
    _page_paths,
    _placements,
    _read_schedule,
    _round_robin,
)
from .schema import Model

FORMAT = "agentgen-prefix-control-1"
ALGORITHM = "reference-orders-random-swap-v1"
WINDOW_ALGORITHM = "prefix-waves-random-swap-v2"
Interval = tuple[StrictFloat, StrictFloat]


class PrefixControl(Model):
    """Inclusive bounds. Structural goals apply to a fixed set of inputs."""

    anchor_tokens: StrictInt = Field(ge=0)
    prefix_tokens: StrictInt = Field(gt=0)
    within_us: StrictInt = Field(ge=0)
    branch_depth_tokens: tuple[StrictInt, StrictInt] | None = None
    fanout: StrictInt | None = Field(default=None, ge=2)
    hot_counts: list[StrictInt] | None = None
    shared_input_fraction: Interval | None = None
    mean_reuse_distance: Interval | None = None
    p95_reuse_distance: Bounds | None = None
    distance_counts: dict[str, StrictInt] | None = None
    working_set: WorkingSet | None = None
    within_window_fraction: Interval | None = None
    reverse_within_window_fraction: Interval | None = None
    page_size: StrictInt = Field(default=16, gt=0)
    capacity_pages: StrictInt = Field(default=512, ge=0)
    seed: StrictInt = Field(default=0, ge=0)
    candidate_budget: StrictInt = Field(default=256, gt=0)

    @property
    def algorithm(self):
        if self.working_set or self.p95_reuse_distance or self.distance_counts:
            return WINDOW_ALGORITHM
        return ALGORITHM

    @field_validator("distance_counts", mode="before")
    @classmethod
    def distances(cls, value):
        if value is None:
            return None
        if not isinstance(value, dict) or not value:
            raise ValueError("distance_counts requires a nonempty histogram")
        counts = {}
        for key, count in value.items():
            label = str(key)
            if (
                not label.isascii()
                or not label.isdigit()
                or str(int(label)) != label
                or label in counts
            ):
                raise ValueError("distance bins must be unique nonnegative integers")
            if type(count) is not int or count < 1:
                raise ValueError("use positive counts and omit empty distance bins")
            counts[label] = count
        return counts

    @model_validator(mode="after")
    def validate_controls(self):
        if self.anchor_tokens >= self.prefix_tokens:
            raise ValueError("anchor_tokens must be smaller than prefix_tokens")
        if self.hot_counts is not None and (
            not self.hot_counts
            or min(self.hot_counts) < 1
            or self.hot_counts != sorted(self.hot_counts, reverse=True)
        ):
            raise ValueError("hot_counts must be positive and sorted in descending order")
        for name in (
            "branch_depth_tokens",
            "shared_input_fraction",
            "mean_reuse_distance",
            "p95_reuse_distance",
            "within_window_fraction",
            "reverse_within_window_fraction",
        ):
            bounds = getattr(self, name)
            if bounds and (
                not 0 <= bounds[0] <= bounds[1] or (name.endswith("fraction") and bounds[1] > 1)
            ):
                raise ValueError(f"invalid bounds for {name}")
        return self


def _structure(rows, spec):
    inputs = [row["input_ids"] for row in rows]
    short = sum(len(ids) < spec.prefix_tokens for ids in inputs)
    if short:
        raise AgentGenError(
            "inputs shorter than prefix_tokens",
            status="unavailable",
            details={"short_requests": short, "requests": len(inputs)},
        )
    groups = defaultdict(list)
    keys, labels = {}, []
    for ids in inputs:
        groups[tuple(ids[: spec.anchor_tokens])].append(ids)
        key = tuple(ids[: spec.prefix_tokens])
        labels.append(keys.setdefault(key, len(keys)))
    forks = []
    for members in groups.values():
        first, last = min(members), max(members)
        depth = _lcp(first, last) if first != last else None
        # A proper prefix ends with a distinct terminal edge at the fork.
        degree = (
            len({x[depth] if len(x) > depth else None for x in members})
            if depth is not None
            else None
        )
        forks.append({"requests": len(members), "branch_depth_tokens": depth, "fanout": degree})
    counts = sorted(Counter(labels).values(), reverse=True)
    potential = sum(_lcp(x, y) for x, y in pairwise(sorted(inputs)))
    return labels, {
        "anchors": forks,
        "hot_counts": counts,
        "top1_request_fraction": counts[0] / len(rows),
        "reusable_tokens_unbounded": potential,
        "shared_input_fraction": potential / sum(map(len, inputs)),
    }


def _fixed_misses(structure, spec):
    misses = []
    counts = structure["hot_counts"]
    reuses = sum(counts) - len(counts)
    if spec.distance_counts and (
        sum(spec.distance_counts.values()) != reuses
        or max(map(int, spec.distance_counts)) >= len(counts)
    ):
        misses.append("distance_counts")
    if reuses and spec.p95_reuse_distance and spec.p95_reuse_distance[0] >= len(counts):
        misses.append("p95_reuse_distance")
    if spec.working_set:
        size = spec.page_size
        for key in ("peak_tokens", "p95_tokens"):
            bounds = getattr(spec.working_set, key)
            if bounds and (
                bounds[0] > structure["distinct_page_tokens"]
                or (bounds[0] + size - 1) // size > bounds[1] // size
                or (key == "peak_tokens" and bounds[1] < structure["largest_request_page_tokens"])
            ):
                misses.append("working_set." + key)
    if spec.hot_counts is not None and spec.hot_counts != structure["hot_counts"]:
        misses.append("hot_counts")
    if spec.shared_input_fraction:
        low, high = spec.shared_input_fraction
        if not low <= structure["shared_input_fraction"] <= high:
            misses.append("shared_input_fraction")
    for field in ("branch_depth_tokens", "fanout"):
        target = getattr(spec, field)
        if target is None:
            continue
        low, high = target if field == "branch_depth_tokens" else (target, target)
        if any(a[field] is None or not low <= a[field] <= high for a in structure["anchors"]):
            misses.append(field)
    return misses


def _locality(labels, starts, order, window, *, extended=False):
    sequence = [labels[i] for i in order]
    stack = reference_cache(sequence, capacities=())["reuse_distance"]
    distances = [d for d in stack if d is not None]
    ages, reverse_ages, previous = [], [], {}
    for slot, key in enumerate(sequence):
        if key in previous:
            old = previous[key]
            ages.append(starts[slot] - starts[old])
            # Reversal preserves the intervening identities of every repeat
            # pair, but maps it onto a different interval of the fixed slots.
            reverse_ages.append(starts[-1 - old] - starts[-1 - slot])
        previous[key] = slot
    n = len(ages)
    result = {
        "cold": len(previous),
        "reuses": n,
        "mean_reuse_distance": sum(distances) / n if n else None,
        "distance_counts": {str(k): v for k, v in sorted(Counter(distances).items())},
        "mean_age_us": sum(ages) / n if n else None,
        "within_window_fraction": sum(a <= window for a in ages) / n if n else None,
        "reverse_within_window_fraction": sum(a <= window for a in reverse_ages) / n if n else None,
    }
    if extended:
        result["p95_reuse_distance"] = p95(distances)
    return result


def _metrics(rows, spec):
    """Construct page identities once for all candidates, validation and reference replay."""
    labels, structure = _structure(rows, spec)
    starts = [row["start_us"] for row in rows]
    paths, parents = _page_paths([r["input_ids"] for r in rows], spec.page_size)
    if spec.working_set:
        structure["distinct_page_tokens"] = (len(parents) - 1) * spec.page_size
        structure["largest_request_page_tokens"] = max(map(len, paths)) * spec.page_size

    def measure(order):
        values = _locality(
            labels, starts, order, spec.within_us, extended=spec.algorithm != ALGORITHM
        )
        if spec.working_set:
            values["working_set"] = working_set(
                paths,
                starts,
                order,
                spec.working_set.window_us,
                spec.page_size,
                spec.capacity_pages,
            )
        return values

    def reference(order):
        matched, evicted = _cold_lru(paths, parents, order, spec.capacity_pages)
        return {
            "matched_tokens": matched * spec.page_size,
            "matched_input_fraction": matched
            * spec.page_size
            / sum(r["input_length"] for r in rows),
            "evicted_pages": evicted,
        }

    return labels, structure, measure, reference


def _gaps(actual, spec):
    gaps = {}
    for key in (
        "mean_reuse_distance",
        "p95_reuse_distance",
        "within_window_fraction",
        "reverse_within_window_fraction",
    ):
        bounds = getattr(spec, key)
        if bounds:
            x = actual[key]
            if x is None:
                raise AgentGenError(
                    "no repeated prefix, locality undefined",
                    status="unavailable",
                    details={"cold": actual["cold"], "metric": key},
                )
            if not bounds[0] <= x <= bounds[1]:
                gaps[key] = max(bounds[0] - x, x - bounds[1])
    if spec.distance_counts and spec.distance_counts != actual["distance_counts"]:
        counts = actual["distance_counts"]
        gaps["distance_counts"] = (
            sum(
                abs(counts.get(k, 0) - spec.distance_counts.get(k, 0))
                for k in counts.keys() | spec.distance_counts.keys()
            )
            // 2
        )
    if spec.working_set:
        for key in ("peak_tokens", "p95_tokens"):
            bounds = getattr(spec.working_set, key)
            x = actual["working_set"][key]
            if bounds and not bounds[0] <= x <= bounds[1]:
                gaps["working_set." + key] = max(bounds[0] - x, x - bounds[1])
    return gaps


def _waves(labels, width):
    """Round-robin over one subset of prefix identities at a time."""
    groups = defaultdict(list)
    for i, label in enumerate(labels):
        groups[label].append(i)
    visits = list(groups.values())
    order = []
    for start in range(0, len(visits), width):
        order.extend(_round_robin(visits[start : start + width]))
    return order


def _variants(rows, labels, order):
    """Change window pressure without changing the complete reuse-distance histogram."""
    yield order[::-1]
    for reverse in (False, True):
        groups = defaultdict(deque)
        for i in sorted(order, key=lambda i: rows[i]["input_length"], reverse=reverse):
            groups[labels[i]].append(i)
        yield [groups[labels[i]].popleft() for i in order]


def _candidates(templates, labels, count, spec):
    yield from templates.values()
    if spec.algorithm == ALGORITHM:
        return
    # Try the target widths first. Leave room for variants and local search on large traces.
    widths = []
    if spec.p95_reuse_distance:
        widths.append(spec.p95_reuse_distance[0] + 1)
    if spec.distance_counts:
        widths.append(int(max(spec.distance_counts, key=spec.distance_counts.get)) + 1)
    widths.extend(islice(range(2, count), spec.candidate_budget // 2))
    for width in dict.fromkeys(widths):
        if 1 < width < count:
            yield _waves(labels, width)


def _search(rows, labels, spec, measure, structure):
    """Try reference orders, then deterministic best-so-far swaps with restarts."""
    templates, count = _placements(rows, spec.prefix_tokens, spec.seed)
    candidates = _candidates(templates, labels, count, spec)
    variants = None
    scales = {
        "mean_reuse_distance": max(1, count - 1),
        "p95_reuse_distance": max(1, count - 1),
        "distance_counts": max(1, len(rows) - count),
        "working_set.peak_tokens": max(1, structure.get("distinct_page_tokens", 0)),
        "working_set.p95_tokens": max(1, structure.get("distinct_page_tokens", 0)),
    }
    rng = Random(spec.seed)
    best_score = float("inf")
    best = None
    baseline = None
    for step in range(spec.candidate_budget):
        order = next(candidates, None)
        if order is None and spec.working_set:
            if variants is None:
                variants = _variants(rows, labels, best["order"])
            order = next(variants, None)
        if order is None:
            order = best["order"].copy()
            if step % 32 == 0:
                rng.shuffle(order)
            else:
                a, b = rng.sample(range(len(order)), 2)
                order[a], order[b] = order[b], order[a]
        measured = measure(order)
        if baseline is None:
            baseline = measured
        gaps = _gaps(measured, spec)
        score = sum(gap / scales.get(key, 1) for key, gap in gaps.items())
        if not gaps or score < best_score:
            best_score = score
            best = {"order": order, "actual": measured, "gaps": gaps}
        if not gaps or len(order) == 1:
            break
    return baseline, best, step + 1


def _reverse_pair(order, spec, actual, measure, reference):
    if spec.reverse_within_window_fraction is None:
        return None
    reverse = order[::-1]
    paired = measure(reverse)
    if (
        paired["distance_counts"] != actual["distance_counts"]
        or paired["within_window_fraction"] != actual["reverse_within_window_fraction"]
    ):
        raise AgentGenError("reversed order violates pairing", status="violated")
    return {"actual": paired, "reference": reference(reverse)}


def control_prefix(trace, config, destination):
    """Publish only a hard-feasible permutation of independent requests."""
    spec = PrefixControl.model_validate(config)
    source, rows = _independent_trace(trace)
    labels, structure, measure, reference = _metrics(rows, spec)
    unused = {
        key
        for key in ("working_set", "p95_reuse_distance", "distance_counts")
        if getattr(spec, key) is None
    }
    report = {
        "format": FORMAT,
        "token_trace_hash": source["manifest_hash"],
        "mode": source["mode"],
        "requests": len(rows),
        "config": spec.model_dump(mode="json", exclude=unused),
        "structure": structure,
        "algorithm": spec.algorithm,
        "schedule_policy": "preserve sorted microsecond slots, file order breaks ties",
        "reference_policy": "cold serial input-only leaf LRU, full pages, leading pages pinned",
        "runtime_cache_hit": None,
    }
    misses = _fixed_misses(structure, spec)
    if misses:
        return {
            **report,
            "status": "proven_infeasible",
            "scope": "permutations of this trace",
            "fixed_misses": misses,
            "evaluated": 0,
        }
    baseline, best, evaluated = _search(rows, labels, spec, measure, structure)
    order = best["order"]
    report.update(baseline=baseline, actual=best["actual"], gaps=best["gaps"], evaluated=evaluated)
    if best["gaps"]:
        return {**report, "status": "search_exhausted"}
    report.update(status="satisfied", reference=reference(order))
    report["reverse"] = _reverse_pair(order, spec, best["actual"], measure, reference)
    path, staging = _staging(destination)
    report["schedule"] = _write_rows(
        staging,
        "schedule",
        (
            {"request_id": rows[i]["request_id"], "start_us": rows[slot]["start_us"]}
            for slot, i in enumerate(order)
        ),
    )
    return _publish(path, staging, report)


def read_prefix_order(trace, directory, *, reverse=False):
    """Verify the exported permutation and its realized controls before joining IDs."""
    source, rows = _independent_trace(trace)
    folder = Path(directory)
    report = read_manifest(folder, FORMAT)
    spec = PrefixControl.model_validate(report.get("config"))
    if (
        report.get("algorithm") != spec.algorithm
        or report.get("runtime_cache_hit", False) is not None
        or report.get("status") != "satisfied"
        or report.get("token_trace_hash") != source["manifest_hash"]
        or report.get("requests") != len(rows)
        or report.get("mode") != source["mode"]
    ):
        raise AgentGenError("invalid prefix control manifest or mismatched trace")
    if (
        type(report.get("evaluated")) is not int
        or not 1 <= report["evaluated"] <= spec.candidate_budget
    ):
        raise AgentGenError("invalid prefix search budget")
    order = _read_schedule(folder, "schedule", report["schedule"], rows)
    _, structure, measure, reference = _metrics(rows, spec)
    starts = [row["start_us"] for row in rows]
    actual = measure(order)
    if (
        _digest(structure) != _digest(report.get("structure"))
        or _fixed_misses(structure, spec)
        or _digest(actual) != _digest(report.get("actual"))
        or report.get("gaps") != {}
        or _gaps(actual, spec)
        or _digest(report.get("baseline")) != _digest(measure(range(len(rows))))
        or _digest(report.get("reference")) != _digest(reference(order))
        or "reverse" not in report
        or _digest(report["reverse"])
        != _digest(_reverse_pair(order, spec, actual, measure, reference))
    ):
        raise AgentGenError("prefix control verification failed", status="violated")
    if reverse:
        if report["reverse"] is None:
            raise AgentGenError("reverse pair not requested")
        order = order[::-1]
    return [dict(rows[i], start_us=starts[slot]) for slot, i in enumerate(order)]

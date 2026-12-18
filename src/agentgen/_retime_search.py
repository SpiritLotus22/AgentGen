"""Exact-span schedules on ordered groups of simultaneous external arrivals."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import accumulate, pairwise
from typing import Literal

import numpy as np
from pydantic import Field, StrictFloat, StrictInt, model_validator

from ._bundle import _digest
from ._fidelity_input import complete_inputs
from ._fidelity_profile import _bursts
from ._working_set import working_set
from .arrival import MAX_TIME_US
from .errors import AgentGenError
from .radix import _page_paths
from .refinement import _Marginal
from .schema import Model

ALGORITHM = "ordered-gap-blocks-v1"
Metric = Literal[
    "rate",
    "gap_ks",
    "gap_w1_us",
    "p99_us",
    "peak",
    "fano",
    "acf1",
    "within_window_fraction",
    "peak_tokens",
    "p95_tokens",
]
PREFIX_METRICS = {"within_window_fraction", "peak_tokens", "p95_tokens"}
Number = StrictInt | StrictFloat


class PrefixWindow(Model):
    prefix_tokens: StrictInt = Field(gt=0)
    window_us: StrictInt = Field(gt=0)
    page_size: StrictInt = Field(default=16, gt=0)


class Retime(Model):
    """Keep the count, order and ties of the parent. Rates count driver intervals per second."""

    method: Literal["scale", "bootstrap"]
    rate: Literal["reference"] | Number = "reference"
    seed: StrictInt = Field(default=0, ge=0)
    budget: StrictInt = Field(default=128, gt=0, le=4096)
    block_gaps: StrictInt = Field(default=1, gt=0)
    bin_us: StrictInt = Field(default=1_000_000, gt=0)
    prefix: PrefixWindow | None = None
    bounds: dict[Metric, tuple[Number, Number]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_controls(self):
        if self.rate != "reference" and self.rate <= 0:
            raise ValueError("rate must be positive")
        if self.method == "scale" and self.block_gaps != 1:
            raise ValueError("block_gaps applies only to bootstrap")
        if PREFIX_METRICS.intersection(self.bounds) and not self.prefix:
            raise ValueError("prefix metrics require a prefix window")
        for key, (lo, hi) in self.bounds.items():
            if lo > hi or lo < (-1 if key == "acf1" else 0):
                raise ValueError(f"invalid bounds for {key}")
            if key in {"acf1", "gap_ks", "within_window_fraction"} and hi > 1:
                raise ValueError(f"invalid upper bound for {key}")
        return self


def gaps(times):
    return [b - a for a, b in pairwise(times)]


def _apply_span(first, weights, multiplicities, span):
    """Round cumulative offsets once, without floating point or moving tie members."""
    total = sum(weights)
    times = []
    previous = None
    for offset, count in zip(accumulate(weights, initial=0), multiplicities, strict=True):
        now = first + round(Fraction(offset * span, total))
        if previous is not None and now <= previous:
            return None
        times.extend([now] * count)
        previous = now
    return times


class _Prefix:
    def __init__(self, data, order, config):
        self.config = config
        tokens = complete_inputs(data)
        inputs = []
        previous = {}
        self.repeats = []
        fingerprints = {
            _digest(d.metadata["target_tokenizer"])
            for d in data.datasets
            if d.metadata.get("target_tokenizer")
        }
        if len({r.tokenizer for r in data.requests}) != 1 or len(fingerprints) > 1:
            raise AgentGenError(
                "prefix comparison requires a common tokenizer", status="unavailable"
            )
        for i, identity in enumerate(order):
            ids = tokens.get(identity)
            if not ids or len(ids) < config.prefix_tokens:
                raise AgentGenError(
                    "prefix window requires complete, compatible input IDs on every request",
                    status="unavailable",
                )
            inputs.append(ids)
            label = tuple(ids[: config.prefix_tokens])
            if label in previous:
                self.repeats.append((previous[label], i))
            previous[label] = i
        self.paths, _ = _page_paths(inputs, config.page_size)

    def measure(self, times):
        window = self.config.window_us
        n = len(self.repeats)
        recent = sum(times[j] - times[i] <= window for i, j in self.repeats)
        pages = working_set(self.paths, times, range(len(times)), window, self.config.page_size, 0)
        return {
            "reuses": n,
            "within_window_fraction": recent / n if n else None,
            "peak_tokens": pages["peak_tokens"],
            "p95_tokens": pages["p95_tokens"],
        }


class Schedules:
    def __init__(self, spec, parent_times, reference_gaps, data, order):
        self.spec = spec
        self.parent_times = parent_times
        self.multiplicities = list(Counter(parent_times).values())
        self.original = [d for d in gaps(parent_times) if d]
        self.pool = [d for d in reference_gaps if d]
        if not self.original or not self.pool:
            raise AgentGenError(
                "need at least two distinct times in both schedules", status="unavailable"
            )
        if spec.method == "bootstrap" and spec.block_gaps > len(self.pool):
            raise AgentGenError("block_gaps exceeds the number of positive reference gaps")
        self.reference = _Marginal(reference_gaps)
        n = len(parent_times) - 1
        span = (
            Fraction(n * sum(reference_gaps), len(reference_gaps))
            if spec.rate == "reference"
            else Fraction(n * 1_000_000) / Fraction(str(spec.rate))
        )
        self.span = round(span)
        if self.span < len(self.original):
            raise AgentGenError(
                "target span cannot preserve all distinct microsecond slots",
                status="proven_infeasible",
                details={"minimum_span_us": len(self.original), "target_span_us": self.span},
            )
        if self.span + parent_times[0] > MAX_TIME_US:
            raise AgentGenError("retimed plan exceeds signed 64-bit microseconds")
        self.prefix = _Prefix(data, order, spec.prefix) if spec.prefix else None
        if self.prefix and not self.prefix.repeats and "within_window_fraction" in spec.bounds:
            raise AgentGenError("no non-cold prefix visits to measure", status="unavailable")

    def realize(self, blocks):
        if self.spec.method == "scale":
            if blocks:
                raise AgentGenError("scale cannot use sampled blocks")
            weights = self.original
        else:
            width = self.spec.block_gaps
            if len(blocks) != (len(self.original) + width - 1) // width:
                raise AgentGenError("wrong number of sampled blocks")
            weights = []
            for i in blocks:
                if type(i) is not int or not 0 <= i <= len(self.pool) - width:
                    raise AgentGenError("invalid sampled block offset")
                weights.extend(self.pool[i : i + min(width, len(self.original) - len(weights))])
        return _apply_span(self.parent_times[0], weights, self.multiplicities, self.span)

    def measure(self, times, *, reference=False):
        intervals = gaps(times)
        dist = (
            {"ks": 0.0, "w1": 0.0}
            if reference
            else self.reference.distances(intervals, ("ks", "w1"))
        )
        bursts = _bursts(times, self.spec.bin_us)
        span = times[-1] - times[0]
        result = {
            "events": len(times),
            "distinct_times": len(set(times)),
            "span_us": span,
            "rate": len(intervals) * 1_000_000 / span,
            "p99_us": sorted(intervals)[(len(intervals) * 99 - 1) // 100],
            "gap_ks": dist["ks"],
            "gap_w1_us": dist["w1"],
            **{k.removeprefix("arrival."): v for k, v in bursts.items()},
        }
        if self.prefix and not reference:
            result.update(self.prefix.measure(times))
        return result

    def misses(self, actual):
        return {
            key: {"bounds": [lo, hi], "actual": actual[key]}
            for key, (lo, hi) in self.spec.bounds.items()
            if actual[key] is None or not lo <= actual[key] <= hi
        }

    def search(self):
        rng = np.random.Generator(np.random.PCG64(self.spec.seed))
        budget = 1 if self.spec.method == "scale" else self.spec.budget
        best = None
        closest = None
        failures = Counter()
        width = self.spec.block_gaps
        size = (len(self.original) + width - 1) // width
        for trial in range(budget):
            blocks = (
                []
                if self.spec.method == "scale"
                else rng.integers(0, len(self.pool) - width + 1, size=size).tolist()
            )
            times = self.realize(blocks)
            if times is None:
                failures["collapsed_slots"] += 1
                continue
            actual = self.measure(times)
            misses = self.misses(actual)
            key = (len(misses), actual["gap_ks"], actual["gap_w1_us"], trial)
            if misses:
                failures.update(misses.keys())
                if closest is None or key < closest[0]:
                    closest = (key, misses, actual)
            elif best is None or key < best[0]:
                best = (key, times, blocks, actual)
        summary = {
            "evaluated": budget,
            "miss_counts": dict(failures),
            "rng": "numpy.PCG64" if self.spec.method == "bootstrap" else None,
            "numpy_version": np.__version__ if self.spec.method == "bootstrap" else None,
        }
        if best is None:
            status = "violated" if self.spec.method == "scale" else "search_exhausted"
            if closest:
                summary.update(misses=closest[1], closest=closest[2])
                if self.spec.method == "scale" and all(
                    v["actual"] is None for v in closest[1].values()
                ):
                    status = "unavailable"
            raise AgentGenError("no retiming met all bounds", status=status, details=summary)
        key, times, blocks, actual = best
        return times, blocks, actual, {**summary, "selected_trial": key[-1]}

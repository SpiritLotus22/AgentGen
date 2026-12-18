"""Exogenous arrival processes. Integer microseconds, explicit PCG64 seeds."""

from __future__ import annotations

from collections.abc import Iterable
from itertools import pairwise
from typing import Literal, NamedTuple

import numpy as np
from pydantic import Field, model_validator

from agentgen.errors import AgentGenError
from agentgen.schema import CorpusData, Model, Request, TimeInfo

MAX_TIME_US = 2**63 - 1


class RequestClock(NamedTuple):
    """Fields that must agree before subtracting normalized request timestamps."""

    domain: str
    base: str | None
    relative: bool | None
    event: str

    @classmethod
    def from_info(cls, info: TimeInfo | dict | None) -> RequestClock:
        if not isinstance(info, TimeInfo):
            info = TimeInfo.model_validate(info or {})
        return cls(info.clock_domain, info.base, info.relative, info.event_semantics)

    @property
    def known(self) -> bool:
        return self.domain.strip().lower() not in ("", "unknown")


def check_recorded_requests(requests: Iterable[Request | dict]) -> None:
    """Zero alignment shifts a single clock. It cannot synchronize unrelated clocks."""
    first = None
    for r in requests:
        info = r.time_info if isinstance(r, Request) else r.get("time_info")
        source = r.dataset_id if isinstance(r, Request) else r.get("dataset_id")
        clock = RequestClock.from_info(info)
        # Legacy single-source data can have no TimeInfo. Never pool that
        # implicit local origin across different sources.
        key = (clock, None if clock.known else source)
        if first is None:
            first = key
        elif key != first:
            raise AgentGenError(
                "incompatible request clocks; select requests on a common clock",
                status="unavailable",
            )


def driver_entities(data: CorpusData, driver: str):
    """Return the population to schedule, checking coverage of the finite workload."""
    if driver == "request":
        return data.requests
    if driver not in ("session", "turn"):
        raise AgentGenError("unknown arrival driver")
    entities = data.sessions if driver == "session" else data.turns
    identities = {entity.id for entity in entities}
    field = f"{driver}_id"
    missing = sum(getattr(r, field) not in identities for r in data.requests)
    if missing:
        raise AgentGenError(
            f"{driver} arrival requires a valid {field} on every request",
            status="unavailable",
            details={"driver": driver, "unassigned_requests": missing},
        )
    return entities


def _quantize_times(raw: np.ndarray, start_us: int) -> np.ndarray:
    rounded = np.rint(raw)
    if (
        not np.all(np.isfinite(rounded))
        or np.any(rounded < 0)
        or (len(rounded) and int(np.max(rounded)) > MAX_TIME_US - start_us)
    ):
        raise ValueError("arrival exceeds signed 64-bit integer microsecond range")
    return rounded.astype(np.int64)


class RateSegment(Model):
    start_us: int = Field(ge=0)
    end_us: int = Field(gt=0)
    rate: float = Field(ge=0)
    mixture: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def boundaries(self) -> RateSegment:
        if self.end_us <= self.start_us:
            raise ValueError("segment end must exceed start")
        if self.mixture and (
            any(v < 0 for v in self.mixture.values()) or abs(sum(self.mixture.values()) - 1) > 1e-12
        ):
            raise ValueError("mixture probabilities must be nonnegative and sum to one")
        return self


class ArrivalSpec(Model):
    process: Literal[
        "recorded", "poisson", "gamma", "piecewise", "window_bootstrap", "repeat_jitter"
    ]
    driver: Literal["request", "session", "turn"] = "request"
    seed: int = Field(default=0, ge=0)
    rate: float = Field(default=1.0, ge=0)
    cv: float = Field(default=1.0, ge=0)
    count: int | None = Field(default=None, ge=0)
    horizon_us: int | None = Field(default=None, ge=0)
    start_us: int = Field(default=0, ge=0)
    first_at_zero: bool = False
    max_events: int = Field(default=1_000_000, gt=0)
    recorded_us: list[int] = Field(default_factory=list)
    time_info: TimeInfo | None = None
    alignment: Literal["preserve", "zero"] = "preserve"
    segments: list[RateSegment] = Field(default_factory=list)
    windows: list[list[int]] = Field(default_factory=list)
    window_width_us: int | None = Field(default=None, gt=0)
    window_count: int | None = Field(default=None, ge=0)
    jitter_us: int = Field(default=0, ge=0)


class ArrivalPlan(Model):
    times_us: list[int]
    labels: list[str | None] = Field(default_factory=list)
    source_indices: list[int] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)


def generate_arrivals(spec: ArrivalSpec | dict) -> ArrivalPlan:
    if isinstance(spec, dict):
        spec = ArrivalSpec.model_validate(spec)
    if spec.start_us > MAX_TIME_US or any(
        t is not None and t > MAX_TIME_US
        for t in [spec.horizon_us, *(s.end_us for s in spec.segments)]
    ):
        raise ValueError("arrival exceeds signed 64-bit integer microsecond range")
    rng = np.random.Generator(np.random.PCG64(spec.seed))
    metadata = {
        "process": spec.process,
        "driver": spec.driver,
        "rate_unit": f"{spec.driver}s/s",
        "seed": spec.seed,
        "rng": "PCG64",
        "numpy_version": np.__version__,
        "time_unit": "us",
        "rounding": "nearest integer, ties to even",
        "provenance": "synthetic",
    }
    labels: list[str | None] = []
    indices: list[int] = []
    if spec.process == "recorded":
        values = list(spec.recorded_us)
        order = sorted(range(len(values)), key=lambda i: (values[i], i))
        base = min(values, default=0) if spec.alignment == "zero" else 0
        times = [values[i] - base + spec.start_us for i in order]
        if any(t < 0 for t in times):
            raise ValueError(
                "negative recorded timestamp; use explicit zero alignment or valid origin"
            )
        if spec.count is not None and len(times) != spec.count:
            raise ValueError(
                "recorded count differs from requested count; explicit slicing required"
            )
        indices = order
        metadata.update(
            provenance="derived",
            alignment=spec.alignment,
            base_us=base,
            tie_policy="stable source order; not evidence of sub-resolution ordering",
            time_info=spec.time_info.model_dump() if spec.time_info else None,
        )
    elif spec.process in {"poisson", "gamma"}:
        if spec.count is None and spec.horizon_us is None:
            raise ValueError("renewal process requires count or finite horizon")
        if spec.count is not None and spec.count > spec.max_events:
            raise ValueError("count exceeds max_events resource bound")
        if spec.rate == 0 or spec.count == 0 or spec.horizon_us == 0:
            times = []
        else:
            count = spec.count
            horizon = spec.horizon_us
            cv = 1.0 if spec.process == "poisson" else spec.cv

            def intervals(n: int) -> np.ndarray:
                if cv == 0:
                    return np.full(n, 1_000_000.0 / spec.rate)
                return rng.gamma(1.0 / (cv * cv), cv * cv * 1_000_000.0 / spec.rate, n)

            if count is not None:
                gaps = intervals(count)
                if spec.first_at_zero and count:
                    gaps[0] = 0
                raw = np.cumsum(gaps)
                if horizon is not None:
                    raw = raw[raw < horizon]
            else:
                chunks: list[np.ndarray] = []
                elapsed = 0.0
                total = 0
                if spec.first_at_zero:
                    chunks.append(np.array([0.0]))
                    total = 1
                while elapsed < horizon:
                    raw_chunk = elapsed + np.cumsum(intervals(4096))
                    valid = raw_chunk[raw_chunk < horizon]
                    total += len(valid)
                    if total > spec.max_events:
                        raise ValueError("arrival horizon exceeds max_events resource bound")
                    chunks.append(valid)
                    elapsed = float(raw_chunk[-1])
                raw = np.concatenate(chunks) if chunks else np.empty(0)
            rounded = _quantize_times(raw, spec.start_us)
            # The declared finite interval is half-open even after quantization.
            if horizon is not None:
                rounded = rounded[rounded < horizon]
            times = (rounded + spec.start_us).tolist()
        metadata.update(
            rate=spec.rate,
            cv=1.0 if spec.process == "poisson" else spec.cv,
            first_at_zero=spec.first_at_zero,
            horizon_us=spec.horizon_us,
            interval_semantics="ordinary renewal started with a fresh gap; not equilibrium renewal",
        )
    elif spec.process == "piecewise":
        segments = sorted(spec.segments, key=lambda s: s.start_us)
        if any(a.end_us > b.start_us for a, b in pairwise(segments)):
            raise ValueError("overlapping piecewise intensity segments")
        times = []
        segment_counts = []
        for segment in segments:
            end = (
                min(segment.end_us, spec.horizon_us)
                if spec.horizon_us is not None
                else segment.end_us
            )
            if end <= segment.start_us:
                segment_counts.append(0)
                continue
            n = int(rng.poisson(segment.rate * (end - segment.start_us) / 1_000_000))
            if len(times) + n > spec.max_events:
                raise ValueError("piecewise count exceeds max_events resource bound")
            # Conditional uniform order statistics are exactly a constant-rate Poisson segment.
            offsets = np.sort(rng.uniform(segment.start_us, end, n))
            quantized = np.minimum(_quantize_times(offsets, spec.start_us), end - 1)
            times.extend((quantized + spec.start_us).tolist())
            if segment.mixture:
                categories = list(segment.mixture)
                labels.extend(
                    rng.choice(categories, size=n, p=list(segment.mixture.values())).tolist()
                )
            else:
                labels.extend([None] * n)
            segment_counts.append(n)
        metadata.update(
            method="independent Poisson counts and uniform order statistics per disjoint segment",
            segments=[s.model_dump() for s in segments],
            segment_counts=segment_counts,
            gaps="zero intensity",
            horizon_us=spec.horizon_us,
        )
        if spec.count is not None:
            raise ValueError("piecewise NHPP uses a finite segment horizon, not an exact count")
    else:
        if not spec.windows or spec.window_width_us is None or spec.window_count is None:
            raise ValueError("window process requires windows, width, and number of whole windows")
        width = spec.window_width_us
        if any(any(t < 0 or t >= width for t in window) for window in spec.windows):
            raise ValueError("window offsets must lie in [0, window_width_us)")
        if any(window != sorted(window) for window in spec.windows):
            raise ValueError("window input must be ordered; no implicit internal rearrangement")
        choices = (
            rng.integers(0, len(spec.windows), spec.window_count).tolist()
            if spec.process == "window_bootstrap"
            else [i % len(spec.windows) for i in range(spec.window_count)]
        )
        times = []
        source_occurrences = []
        for occurrence, choice in enumerate(choices):
            # Whole-window nonnegative shift preserves every internal interval and tie.
            jitter = int(rng.integers(0, spec.jitter_us + 1)) if spec.jitter_us else 0
            anchor = spec.start_us + occurrence * (width + spec.jitter_us) + jitter
            for row, offset in enumerate(spec.windows[choice]):
                times.append(anchor + offset)
                source_occurrences.append([choice, row, occurrence])
        if spec.count is not None and len(times) != spec.count:
            raise ValueError(
                "whole-window selection cannot silently truncate to requested event count"
            )
        metadata.update(
            selected_windows=choices,
            source_occurrences=source_occurrences,
            window_width_us=width,
            jitter_us=spec.jitter_us,
            jitter_policy="whole-window uniform integer shift; disjoint slots; internal intervals preserved",
            dependency_policy="caller must supply complete groups or explicit boundary inputs",
        )
    if len(times) > spec.max_events:
        raise ValueError("result exceeds max_events resource bound")
    if any(t < 0 or t > MAX_TIME_US for t in times):
        raise ValueError("arrival exceeds signed 64-bit integer microsecond range")
    if not labels:
        labels = [None] * len(times)
    metadata["actual_count"] = len(times)
    return ArrivalPlan(times_us=times, labels=labels, source_indices=indices, metadata=metadata)


def time_features(
    timestamps_us: list[int],
    *,
    bin_width_us: int = 1_000_000,
    start_us: int | None = None,
    end_us: int | None = None,
    lags: tuple[int, ...] = (1, 2, 5),
    burst_threshold: int = 2,
    resolution_us: int | None = None,
) -> dict:
    """Descriptive statistics on a stated reference order/grid; include empty bins."""
    if bin_width_us <= 0 or burst_threshold < 0 or any(lag < 1 for lag in lags):
        raise ValueError("invalid time feature grid/lag/threshold")
    values = np.asarray(sorted(timestamps_us), dtype=np.int64)
    if not len(values):
        return {
            "n": 0,
            "interarrival_mean_us": None,
            "interarrival_cv": None,
            "fano_factor": None,
            "acf": {},
            "burst_duration_us": [],
        }
    gaps = np.diff(values)
    mean = float(gaps.mean()) if len(gaps) else None
    cv = float(gaps.std() / mean) if mean is not None and mean > 0 else None
    left = int(values[0]) if start_us is None else start_us
    right = int(values[-1]) + 1 if end_us is None else end_us
    if right <= left or values[0] < left or values[-1] >= right:
        raise ValueError("timestamps outside declared half-open measurement interval")
    size = (right - left + bin_width_us - 1) // bin_width_us
    counts = np.bincount((values - left) // bin_width_us, minlength=size)
    centered = counts.astype(float) - counts.mean()
    denominator = float(centered @ centered)
    acf = {
        str(lag): float(centered[:-lag] @ centered[lag:] / denominator)
        if denominator > 0 and lag < len(counts)
        else None
        for lag in lags
    }
    bursts: list[int] = []
    run = 0
    for count in counts:
        if count >= burst_threshold:
            run += 1
        elif run:
            bursts.append(run * bin_width_us)
            run = 0
    if run:
        bursts.append(run * bin_width_us)
    return {
        "n": len(values),
        "unique_timestamps": len(np.unique(values)),
        "tie_fraction_beyond_first": 1 - len(np.unique(values)) / len(values),
        "interarrival_us": gaps.tolist(),
        "interarrival_mean_us": mean,
        "interarrival_cv": cv,
        "resolution_us": resolution_us,
        "fine_grained_arrival_known": resolution_us == 1,
        "bin_width_us": bin_width_us,
        "start_us": left,
        "end_us": right,
        "include_empty_bins": True,
        "last_bin": "may be partial; counts retained without rate normalization",
        "counts": counts.tolist(),
        "fano_factor": float(counts.var() / counts.mean()) if counts.mean() else None,
        "acf": acf,
        "acf_definition": "demeaned lag products divided by full sum of squared deviations",
        "burst_threshold_count": burst_threshold,
        "burst_duration_us": bursts,
    }

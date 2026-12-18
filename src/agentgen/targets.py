"""Versioned, storage-independent target and selection contracts."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import pairwise
from numbers import Real
from typing import Any


@dataclass(slots=True)
class SamplingUnit:
    """An indivisible candidate; records remain paired throughout selection."""

    id: str
    records: list[dict[str, Any]]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> SamplingUnit:
        return cls(**dict(value))


@dataclass(slots=True)
class Constraint:
    """A statistic on an explicitly declared finite population."""

    feature: str
    estimator: str
    target: Any
    unit: str = "request"
    condition: dict[str, Any] = field(default_factory=dict)
    hard: bool = True
    absolute_tolerance: float = 0.0
    relative_tolerance: float | None = None
    p: float | None = None
    min_coverage: float = 1.0
    min_count: int = 1
    options: dict[str, Any] = field(default_factory=dict)
    weight: float = 1.0
    name: str | None = None
    allowed_provenance: list[str] | None = None

    def __post_init__(self) -> None:
        self._validate_structure()

    def _validate_structure(self) -> None:
        """Validate current fields, including mutable vectors and option shapes."""
        if not isinstance(self.hard, bool):
            raise ValueError("hard must be a boolean")  # noqa: TRY004 - preserve the serialized input validation contract
        if isinstance(self.min_count, bool) or not isinstance(self.min_count, int):
            raise ValueError("min_count must be a positive integer")  # noqa: TRY004 - preserve the serialized input validation contract
        estimators = {
            "mean",
            "variance",
            "second_moment",
            "quantile",
            "cdf",
            "ecdf",
            "histogram",
            "joint_histogram",
            "proportion",
            "tail",
            "sum",
            "count",
            "ks",
            "wasserstein",
            "pearson",
        }
        if self.estimator not in estimators:
            raise ValueError(f"Unsupported estimator: {self.estimator}")
        if self.unit not in {
            "request",
            "session",
            "turn",
            "session_group",
            "trace_window",
            "sampling_unit",
            "input_token",
            "output_token",
        }:
            raise ValueError(f"Unsupported statistic unit: {self.unit}")
        if not math.isfinite(self.absolute_tolerance) or self.absolute_tolerance < 0:
            raise ValueError("absolute_tolerance must be finite and nonnegative")
        if self.relative_tolerance is not None and (
            not math.isfinite(self.relative_tolerance) or self.relative_tolerance < 0
        ):
            raise ValueError("relative_tolerance must be finite and nonnegative")
        if not 0 <= self.min_coverage <= 1 or self.min_count < 1:
            raise ValueError("Invalid coverage or minimum population")
        if not math.isfinite(self.weight) or self.weight <= 0:
            raise ValueError("Constraint weight must be positive and finite")
        if self.estimator == "quantile" and (self.p is None or not 0 <= self.p <= 1):
            raise ValueError("Quantile p must lie in [0, 1]")
        if self.estimator in {"cdf", "tail"} and "threshold" not in self.options:
            raise ValueError("cdf/tail requires options.threshold")
        if self.estimator == "proportion" and "value" not in self.options:
            raise ValueError("proportion requires options.value")
        if self.estimator == "ecdf":
            knots = self.options.get("knots", [])
            if (
                not knots
                or len(knots) != len(self.target)
                or any(a >= b for a, b in pairwise(knots))
            ):
                raise ValueError("ECDF requires increasing knots and one probability per knot")
            if any(not 0 <= x <= 1 for x in self.target) or any(
                a > b for a, b in pairwise(self.target)
            ):
                raise ValueError("ECDF probabilities must be monotone in [0, 1]")
        if self.estimator in {"histogram", "joint_histogram"}:
            axes = (
                [self.options.get("edges", [])]
                if self.estimator == "histogram"
                else self.options.get("edges", [])
            )
            if not axes or any(
                len(axis) < 2 or any(a >= b for a, b in pairwise(axis)) for axis in axes
            ):
                raise ValueError("Histogram edges must be strictly increasing")
            if self.estimator == "joint_histogram" and len(self.options.get("features", [])) != len(
                axes
            ):
                raise ValueError("joint_histogram requires one feature per edge axis")
            count = math.prod(len(axis) - 1 for axis in axes)
            if (
                len(self.target) != count
                or any(not 0 <= x <= 1 for x in self.target)
                or not math.isclose(sum(self.target), 1.0, abs_tol=1e-12)
            ):
                raise ValueError("Histogram target must cover all bins and sum to one")

    @property
    def label(self) -> str:
        return self.name or f"{self.unit}:{self.feature}:{self.estimator}"

    def validate_numeric_options(self) -> None:
        """Recheck the current target and reject undefined probability locations.

        Validation at the solve boundary preserves its structured invalid_spec
        result for programmatically assembled targets. Histogram outer edges may
        be infinite to express underflow and overflow bins; CDF locations may not.
        """
        self._validate_structure()
        if self.estimator in {"cdf", "tail", "ecdf"}:
            positions = (
                self.options["knots"] if self.estimator == "ecdf" else [self.options["threshold"]]
            )
            if any(
                isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
                for value in positions
            ):
                raise ValueError("CDF/ECDF/tail positions must be finite real numbers")
        if self.estimator in {"histogram", "joint_histogram"}:
            axes = (
                [self.options["edges"]] if self.estimator == "histogram" else self.options["edges"]
            )
            if any(
                isinstance(value, bool) or not isinstance(value, Real) or math.isnan(value)
                for axis in axes
                for value in axis
            ):
                raise ValueError("Histogram edges must be real numbers, not NaN")

    def bounds(
        self, target: float | list[float] | tuple[float, float] | None = None
    ) -> tuple[float, float]:
        value = self.target if target is None else target
        if isinstance(value, (list, tuple)):
            if len(value) != 2 or value[0] > value[1]:
                raise ValueError("Scalar target interval must contain ordered [lower, upper]")
            lower, upper = map(float, value)
        else:
            lower = upper = float(value)
        if not math.isfinite(lower) or not math.isfinite(upper):
            raise ValueError("Target must be finite")
        if self.relative_tolerance is not None and (lower == 0 or upper == 0):
            raise ValueError("Relative tolerance at zero is undefined; use absolute_tolerance")
        relative = self.relative_tolerance or 0
        return lower - self.absolute_tolerance - abs(
            lower
        ) * relative, upper + self.absolute_tolerance + abs(upper) * relative

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Constraint:
        try:
            constraint = cls(**dict(value))
            constraint.validate_numeric_options()
        except TypeError as exc:
            raise ValueError(f"invalid constraint: {exc}") from exc
        return constraint


@dataclass(slots=True)
class TargetSpec:
    """Finite selection policy; count_unit defaults to candidate occurrences."""

    count: int
    sampling_unit: str = "request"
    count_unit: str = "sampling_unit"
    constraints: list[Constraint] = field(default_factory=list)
    with_replacement: bool = False
    max_copies: int | None = None
    min_unique: int | None = None
    max_duplicate_fraction: float | None = None
    max_weight: float | None = None
    ess_floor: float | None = None
    seed: int = 0
    time_limit_s: float = 30.0
    candidate_budget: int = 10000
    allow_overlap: bool = False

    def __post_init__(self) -> None:
        self.constraints = [
            Constraint.from_dict(c) if isinstance(c, Mapping) else c for c in self.constraints
        ]
        self.validate_policy()

    def validate_policy(self) -> None:
        """Recheck mutable selection settings before using counts, RNG or copy limits."""
        if not all(isinstance(c, Constraint) for c in self.constraints):
            raise ValueError("constraints must contain constraint specifications")
        if not all(
            isinstance(value, bool) for value in (self.with_replacement, self.allow_overlap)
        ):
            raise ValueError("with_replacement and allow_overlap must be booleans")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if isinstance(self.count, bool) or not isinstance(self.count, int) or self.count < 1:
            raise ValueError("count must be a positive integer")
        if self.max_copies is not None and (
            isinstance(self.max_copies, bool)
            or not isinstance(self.max_copies, int)
            or self.max_copies < 1
        ):
            raise ValueError("max_copies must be a positive integer")
        if self.min_unique is not None and (
            isinstance(self.min_unique, bool)
            or not isinstance(self.min_unique, int)
            or self.min_unique < 1
        ):
            raise ValueError("min_unique must be a positive integer")
        if isinstance(self.candidate_budget, bool) or not isinstance(self.candidate_budget, int):
            raise ValueError("candidate_budget must be a positive integer")  # noqa: TRY004 - preserve the serialized input validation contract
        if self.ess_floor is not None and (
            not math.isfinite(self.ess_floor) or self.ess_floor <= 0
        ):
            raise ValueError("ess_floor must be positive and finite")
        if self.max_duplicate_fraction is not None and not 0 <= self.max_duplicate_fraction <= 1:
            raise ValueError("max_duplicate_fraction must be in [0, 1]")
        if self.max_weight is not None and not 0 < self.max_weight <= 1:
            raise ValueError("max_weight must be in (0, 1]")
        if (
            not math.isfinite(self.time_limit_s)
            or self.time_limit_s < 0
            or self.candidate_budget < 1
        ):
            raise ValueError("Invalid search budget")
        if self.count_unit not in {
            "sampling_unit",
            "request",
            "session",
            "turn",
            "input_token",
            "output_token",
        }:
            raise ValueError("Unsupported count_unit")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> TargetSpec:
        try:
            return cls(**dict(value))
        except TypeError as exc:
            raise ValueError(f"invalid target: {exc}") from exc


@dataclass(slots=True)
class ConstraintResult:
    name: str
    status: str
    target: Any
    observed: Any
    hard: bool
    violation: float | None
    signed_error: Any
    eligible_count: int
    valid_count: int
    coverage: float | None
    unit: str
    estimator: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(slots=True)
class SelectionResult:
    status: str
    counts: dict[str, int] = field(default_factory=dict)
    constraint_results: list[ConstraintResult] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

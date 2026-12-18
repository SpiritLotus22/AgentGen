"""Constraint compilation and finite, structure-atomic integer selection."""

from __future__ import annotations

import itertools
import math
import time
import warnings
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any

import numpy as np

from .statistics import get_value, is_number, matches, provenance_state, weighted_quantile
from .targets import Constraint, ConstraintResult, SamplingUnit, SelectionResult, TargetSpec


def unit_rows(unit: SamplingUnit, measure: str) -> list[dict[str, Any]]:
    """Build statistical objects without changing request pairings or source records."""
    records = [{**unit.metadata, **row} for row in unit.records]
    if measure in {"request", "input_token", "output_token"}:
        return records
    if measure in {"sampling_unit", "trace_window"}:
        return [{**unit.metadata, "id": unit.id, "request_count": len(records)}]
    key = {"session": "session_id", "turn": "turn_id", "session_group": "group_id"}[measure]
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        identity = row.get(key, unit.metadata.get(key))
        if identity is not None:
            groups[str(identity)].append(row)
    if not groups and unit.metadata.get("grain") == measure:
        groups[unit.id] = records
    output = []
    for identity, group in groups.items():
        common = dict(unit.metadata)
        for field in (
            "source",
            "dataset_id",
            "task",
            "model",
            "domain",
            "workflow",
            "harness",
            "thinking_mode",
            "session_id",
            "group_id",
        ):
            values = {get_value(row, field) for row in group if get_value(row, field) is not None}
            common[field] = (
                next(iter(values))
                if len(values) == 1 and all(get_value(row, field) is not None for row in group)
                else None
            )
        common.update(
            {
                "id": identity,
                key: identity,
                "request_count": len(group),
                "turn_count": len({r["turn_id"] for r in group if r.get("turn_id") is not None})
                or None,
            }
        )
        for field in ("input_length", "output_length"):
            known = [get_value(row, field) for row in group]
            common[f"{field}_total"] = (
                math.fsum(known) if all(is_number(v) for v in known) else None
            )
            common[f"{field}_max"] = max(known) if all(is_number(v) for v in known) else None
        agents = {r.get("agent_id") for r in group}
        common["agent_count"] = len(agents) if None not in agents else None
        output.append(common)
    return output


def _features(constraint: Constraint) -> list[str]:
    if constraint.estimator in {"joint_histogram", "pearson"}:
        return list(constraint.options.get("features", []))
    return [constraint.feature]


def _population(
    units: Sequence[SamplingUnit], counts: Mapping[str, int], constraint: Constraint
) -> dict[str, Any]:
    values, weights = [], []
    eligible = valid = unknown_condition = population_count = 0
    states: Counter[str] = Counter()
    per_feature_states: dict[str, Counter[str]] = defaultdict(Counter)
    features = _features(constraint)
    weight_feature = {"input_token": "input_length", "output_token": "output_length"}.get(
        constraint.unit
    )
    required_features = list(dict.fromkeys(features + ([weight_feature] if weight_feature else [])))
    for unit in units:
        copies = counts.get(unit.id, 0)
        if not copies:
            continue
        for row in unit_rows(unit, constraint.unit):
            population_count += copies
            condition = matches(row, constraint.condition)
            if condition is None:
                unknown_condition += copies
            if condition is not True:
                continue
            eligible += copies
            field_values = tuple(get_value(row, feature) for feature in features)
            # Token-weighted statistics consume the length as well as the value.
            # Its origin therefore participates in the same eligibility policy.
            field_states = [provenance_state(row, feature) for feature in required_features]
            states.update({field_states[0] if len(set(field_states)) == 1 else "mixed": copies})
            for feature, state in zip(required_features, field_states, strict=True):
                per_feature_states[feature][state] += copies
            if constraint.allowed_provenance is not None and any(
                state not in constraint.allowed_provenance for state in field_states
            ):
                continue
            categorical = constraint.estimator == "proportion"
            known = (
                all(value is not None for value in field_values)
                if categorical
                else all(is_number(value) for value in field_values)
            )
            if constraint.estimator == "count":
                known = True
            weight = 1
            if weight_feature is not None:
                weight = get_value(row, weight_feature)
                known = known and is_number(weight) and weight >= 0
            if not known:
                continue
            valid += copies
            values.append(field_values[0] if len(field_values) == 1 else field_values)
            weights.append(float(weight) * copies)
    return {
        "values": values,
        "weights": np.asarray(weights),
        "eligible": eligible,
        "valid": valid,
        "condition_unknown": unknown_condition,
        "population_count": population_count,
        "provenance": dict(states),
        "provenance_by_feature": {key: dict(value) for key, value in per_feature_states.items()},
    }


def _bin(value: float, edges: Sequence[float]) -> int | None:
    if value < edges[0] or value > edges[-1]:
        return None
    return min(int(np.searchsorted(edges, value, side="right")) - 1, len(edges) - 2)


def _observed(population: Mapping[str, Any], constraint: Constraint) -> Any:
    values, weights = population["values"], population["weights"]
    total = float(weights.sum())
    if not values or total <= 0:
        return None
    estimator = constraint.estimator
    if estimator == "count":
        return total
    if estimator == "proportion":
        return (
            math.fsum(
                w for x, w in zip(values, weights, strict=True) if x == constraint.options["value"]
            )
            / total
        )
    if estimator in {"mean", "sum", "second_moment", "variance"}:
        mean = math.fsum(float(x) * w for x, w in zip(values, weights, strict=True)) / total
        if estimator == "mean":
            return mean
        if estimator == "sum":
            return math.fsum(float(x) * w for x, w in zip(values, weights, strict=True))
        if estimator == "second_moment":
            return (
                math.fsum(float(x) ** 2 * w for x, w in zip(values, weights, strict=True)) / total
            )
        return (
            math.fsum((float(x) - mean) ** 2 * w for x, w in zip(values, weights, strict=True))
            / total
        )
    if estimator == "quantile":
        return weighted_quantile(values, weights, constraint.p or 0)
    if estimator in {"cdf", "tail", "ecdf"}:
        knots = (
            constraint.options["knots"]
            if estimator == "ecdf"
            else [constraint.options["threshold"]]
        )
        probabilities = [
            math.fsum(w for x, w in zip(values, weights, strict=True) if x <= knot) / total
            for knot in knots
        ]
        if estimator == "tail":
            threshold = knots[0]
            return (
                math.fsum(
                    w
                    for x, w in zip(values, weights, strict=True)
                    if (
                        x >= threshold
                        if constraint.options.get("inclusive", False)
                        else x > threshold
                    )
                )
                / total
            )
        return probabilities if estimator == "ecdf" else probabilities[0]
    if estimator in {"histogram", "joint_histogram"}:
        axes = (
            [constraint.options["edges"]]
            if estimator == "histogram"
            else constraint.options["edges"]
        )
        shape = tuple(len(edge) - 1 for edge in axes)
        mass = np.zeros(shape)
        for value, weight in zip(values, weights, strict=True):
            point = (value,) if len(axes) == 1 else value
            indices = tuple(_bin(x, edges) for x, edges in zip(point, axes, strict=True))
            if all(index is not None for index in indices):
                mass[indices] += weight
        return (mass.ravel() / total).tolist()
    if estimator in {"ks", "wasserstein"}:
        reference = constraint.options.get("reference", [])
        if not reference:
            return None
        support = sorted(set(values) | set(reference))
        right = np.sort(reference)
        delta = [
            abs(
                math.fsum(w for x, w in zip(values, weights, strict=True) if x <= knot) / total
                - float(np.searchsorted(right, knot, side="right")) / len(right)
            )
            for knot in support
        ]
        return (
            max(delta)
            if estimator == "ks"
            else math.fsum(
                delta[i] * (b - a) for i, (a, b) in enumerate(itertools.pairwise(support))
            )
        )
    if estimator == "pearson":
        x, y = np.asarray(values, dtype=float).T
        x, y = x - np.average(x, weights=weights), y - np.average(y, weights=weights)
        denominator = math.sqrt(float(np.dot(weights, x * x)) * float(np.dot(weights, y * y)))
        return float(np.dot(weights, x * y)) / denominator if denominator else None
    raise ValueError(f"Unsupported estimator: {estimator}")


def evaluate_constraint(
    units: Sequence[SamplingUnit], counts: Mapping[str, int], constraint: Constraint
) -> ConstraintResult:
    constraint.validate_numeric_options()
    population = _population(units, counts, constraint)
    observed = _observed(population, constraint)
    eligible, valid = population["eligible"], population["valid"]
    coverage = valid / eligible if eligible else None
    vector = constraint.estimator in {"ecdf", "histogram", "joint_histogram"}
    details = {
        "condition": constraint.condition,
        "condition_unknown_count": population["condition_unknown"],
        "population_count": population["population_count"],
        "denominator_weight": float(population["weights"].sum()),
        "provenance_counts": population["provenance"],
        "provenance_by_feature": population["provenance_by_feature"],
        "absolute_tolerance": constraint.absolute_tolerance,
        "relative_tolerance": constraint.relative_tolerance,
        "min_count": constraint.min_count,
        "min_coverage": constraint.min_coverage,
        "weight": constraint.weight,
    }
    if constraint.estimator == "quantile":
        probability = Fraction(str(constraint.p))
        rank = max(1, math.ceil(probability * valid)) if valid else None
        details.update(
            {
                "p": constraint.p,
                "tail_count": valid - rank + 1 if rank else 0,
                "quantile_resolution": 1 / valid if valid else None,
                "definition": "inverse_right_continuous_ECDF",
            }
        )
    if (
        observed is None
        or valid < constraint.min_count
        or coverage is None
        or coverage < constraint.min_coverage
    ):
        return ConstraintResult(
            constraint.label,
            "unavailable",
            constraint.target,
            observed,
            constraint.hard,
            None,
            None,
            eligible,
            valid,
            coverage,
            constraint.unit,
            constraint.estimator,
            details,
        )
    observed_values = observed if vector else [observed]
    targets = constraint.target if vector else [constraint.target]
    bounds = [constraint.bounds(t) for t in targets]
    violations = [
        max(lower - value, value - upper, 0.0)
        for value, (lower, upper) in zip(observed_values, bounds, strict=True)
    ]
    signed = [
        value
        - (float(target) if not isinstance(target, (list, tuple)) else (target[0] + target[1]) / 2)
        for value, target in zip(observed_values, targets, strict=True)
    ]
    numeric_slack = [
        0
        if constraint.estimator in {"quantile", "count"}
        else 8 * max(math.ulp(value), math.ulp(lower), math.ulp(upper))
        for value, (lower, upper) in zip(observed_values, bounds, strict=True)
    ]
    satisfied = all(v <= slack for v, slack in zip(violations, numeric_slack, strict=True))
    if constraint.estimator == "quantile" and details["tail_count"] < constraint.options.get(
        "min_tail_count", 0
    ):
        satisfied = False
        details["tail_coverage_failure"] = True
    details["numerical_comparison_tolerance"] = (
        "zero for quantile/count; eight binary64 ULP for arithmetic statistics"
    )
    if vector:
        details["component_violations"] = violations
    return ConstraintResult(
        constraint.label,
        "satisfied" if satisfied else "violated",
        constraint.target,
        observed,
        constraint.hard,
        max(violations, default=0),
        signed if vector else signed[0],
        eligible,
        valid,
        coverage,
        constraint.unit,
        constraint.estimator,
        details,
    )


def _count_weight(unit: SamplingUnit, measure: str) -> int:
    if measure == "sampling_unit":
        return 1
    if measure in {"input_token", "output_token"}:
        feature = "input_length" if measure == "input_token" else "output_length"
        values = [get_value(row, feature) for row in unit.records]
        if any(not is_number(v) or v < 0 or int(v) != v for v in values):
            raise ValueError(f"Unknown or noninteger {measure} count")
        return sum(int(v) for v in values)
    return len(unit_rows(unit, measure))


def _invalid_policy(spec: TargetSpec) -> SelectionResult | None:
    try:
        spec.validate_policy()
    except (ValueError, TypeError) as exc:
        return SelectionResult("invalid_spec", diagnostics={"reason": str(exc)})
    return None


def validate_selection(
    units: Sequence[SamplingUnit], counts: Mapping[str, int], spec: TargetSpec
) -> SelectionResult:
    """Recompute all statistics from the selected records, independent of solver flags."""
    if error := _invalid_policy(spec):
        return error
    lookup = {u.id: u for u in units}
    errors = []
    if len(lookup) != len(units):
        errors.append("duplicate_candidate_id")
    for unit in units:
        identities = [str(row["id"]) for row in unit.records if row.get("id") is not None]
        if len(identities) != len(set(identities)):
            return SelectionResult(
                "invalid_spec",
                diagnostics={"errors": ["duplicate_request_in_candidate"], "unit": unit.id},
            )
    for identity, count in counts.items():
        if (
            identity not in lookup
            or isinstance(count, bool)
            or not isinstance(count, (int, np.integer))
            or count < 0
        ):
            return SelectionResult(
                "invalid_spec", diagnostics={"errors": ["Unknown unit or invalid integer count"]}
            )
        limit = spec.max_copies if spec.with_replacement else 1
        if limit is not None and count > limit:
            errors.append("copy_limit")
    actual = sum(
        _count_weight(lookup[identity], spec.count_unit) * count
        for identity, count in counts.items()
    )
    if actual != spec.count:
        errors.append("finite_count")
    occurrence_count = sum(counts.values())
    active = [int(v) for v in counts.values() if v > 0]
    unique = len(active)
    duplicate = 1 - unique / occurrence_count if occurrence_count else None
    ess = occurrence_count**2 / sum(v * v for v in active) if active else None
    max_weight = max(active) / occurrence_count if active else None
    if spec.min_unique is not None and unique < spec.min_unique:
        errors.append("min_unique")
    if spec.max_duplicate_fraction is not None and (
        duplicate is None or duplicate > spec.max_duplicate_fraction + 1e-12
    ):
        errors.append("max_duplicate_fraction")
    if spec.ess_floor is not None and (ess is None or ess < spec.ess_floor - 1e-12):
        errors.append("ess_floor")
    if spec.max_weight is not None and (max_weight is None or max_weight > spec.max_weight + 1e-12):
        errors.append("max_weight")
    if not spec.allow_overlap:
        owners: dict[str, str] = {}
        for unit in units:
            if not counts.get(unit.id):
                continue
            for row in unit.records:
                identity = row.get("id")
                if identity is not None:
                    identity = str(identity)
                    if identity in owners and owners[identity] != unit.id:
                        errors.append("overlapping_units")
                    owners[identity] = unit.id
    results = [evaluate_constraint(units, counts, c) for c in spec.constraints]
    hard = [result for result in results if result.hard]
    status = (
        "satisfied" if not errors and all(r.status == "satisfied" for r in hard) else "violated"
    )
    return SelectionResult(
        status,
        {k: int(v) for k, v in counts.items() if v},
        results,
        {
            "errors": sorted(set(errors)),
            "actual_count": actual,
            "count_unit": spec.count_unit,
            "occurrences": occurrence_count,
            "unique_source_units": unique,
            "eligible_units": len(units),
            "duplicate_fraction_occurrences_beyond_first": duplicate,
            "weight_ess": ess,
            "max_weight": max_weight,
            "weight_definition": "realized candidate occurrence frequencies",
            "seed": spec.seed,
            "algorithm_version": "finite-milp-2",
            "rng": "numpy.PCG64",
            "numpy_version": np.__version__,
        },
    )


@dataclass
class _Rows:
    coefficients: list[dict[int, float]]
    lower: list[float]
    upper: list[float]
    costs: list[float]
    bounds: list[float]
    integrality: list[int]

    def add(
        self, coefficients: Mapping[int, float], lower: float = -math.inf, upper: float = math.inf
    ) -> None:
        self.coefficients.append({i: float(v) for i, v in coefficients.items() if v != 0})
        self.lower.append(lower)
        self.upper.append(upper)

    def variable(self, upper: float, *, integral: bool = False, cost: float = 0) -> int:
        index = len(self.costs)
        self.costs.append(cost)
        self.bounds.append(upper)
        self.integrality.append(int(integral))
        return index


def _atom_stats(
    unit: SamplingUnit, constraint: Constraint, numerator: Any
) -> tuple[float, float, int, int]:
    pop = _population([unit], {unit.id: 1}, constraint)
    return (
        math.fsum(numerator(v) * w for v, w in zip(pop["values"], pop["weights"], strict=True)),
        float(pop["weights"].sum()),
        pop["eligible"],
        pop["valid"],
    )


def _ratio_rows(
    rows: _Rows,
    stats: Sequence[tuple[float, float, int, int]],
    lower: float,
    upper: float,
    constraint: Constraint,
) -> None:
    a = {
        i: numerator - lower * denominator for i, (numerator, denominator, _, _) in enumerate(stats)
    }
    b = {
        i: numerator - upper * denominator for i, (numerator, denominator, _, _) in enumerate(stats)
    }
    if constraint.hard:
        rows.add(a, lower=0)
        rows.add(b, upper=0)
    else:
        normalizer = max(1, abs(lower), abs(upper))
        lo_slack = rows.variable(math.inf, cost=constraint.weight / normalizer)
        hi_slack = rows.variable(math.inf, cost=constraint.weight / normalizer)
        rows.add({**a, lo_slack: 1}, lower=0)
        rows.add({**b, hi_slack: -1}, upper=0)


def _compile(
    units: Sequence[SamplingUnit], spec: TargetSpec, rng: np.random.Generator
) -> tuple[_Rows, list[str]]:
    count_weights = [_count_weight(unit, spec.count_unit) for unit in units]
    caps = [
        min(spec.count // w if w > 0 else spec.count, spec.max_copies or spec.count)
        if spec.with_replacement
        else 1
        for w in count_weights
    ]
    # A hard-only target is a feasibility problem. An arbitrary random objective
    # forces branch-and-bound to prove an irrelevant optimum at potentially
    # unbounded memory cost. Seeded candidate order supplies repeatable variety.
    rows = _Rows([], [], [], [0.0] * len(units), list(caps), [1] * len(units))
    rows.add(dict(enumerate(count_weights)), spec.count, spec.count)
    nonlinear = []
    for constraint in spec.constraints:
        baseline = [_atom_stats(unit, constraint, lambda x: 0) for unit in units]
        if constraint.hard:
            rows.add({i: s[3] for i, s in enumerate(baseline)}, lower=constraint.min_count)
            rows.add(
                {i: s[3] - constraint.min_coverage * s[2] for i, s in enumerate(baseline)}, lower=0
            )
            rows.add({i: s[1] for i, s in enumerate(baseline)}, lower=1)
        estimator = constraint.estimator
        atoms: list[tuple[Any, Any]] = []
        if estimator in {"mean", "sum", "second_moment"}:
            atoms = [
                (
                    lambda x, estimator=estimator: x**2 if estimator == "second_moment" else x,
                    constraint.target,
                )
            ]
        elif estimator == "count":
            atoms = [(lambda x: 1, constraint.target)]
        elif estimator == "proportion":
            atoms = [
                (lambda x, value=constraint.options["value"]: int(x == value), constraint.target)
            ]
        elif estimator == "cdf":
            atoms = [
                (
                    lambda x, threshold=constraint.options["threshold"]: int(x <= threshold),
                    constraint.target,
                )
            ]
        elif estimator == "tail":
            inclusive = constraint.options.get("inclusive", False)
            atoms = [
                (
                    lambda x, threshold=constraint.options["threshold"], inclusive=inclusive: int(
                        x >= threshold if inclusive else x > threshold
                    ),
                    constraint.target,
                )
            ]
        elif estimator == "ecdf":
            atoms = [
                (lambda x, knot=knot: int(x <= knot), target)
                for knot, target in zip(constraint.options["knots"], constraint.target, strict=True)
            ]
        elif estimator in {"histogram", "joint_histogram"}:
            axes = (
                [constraint.options["edges"]]
                if estimator == "histogram"
                else constraint.options["edges"]
            )
            for indices, target in zip(
                itertools.product(*(range(len(axis) - 1) for axis in axes)),
                constraint.target,
                strict=True,
            ):

                def numerator(
                    x: Any,
                    indices: tuple[int, ...] = indices,
                    estimator: str = estimator,
                    axes: list = axes,
                ) -> int:
                    point = (x,) if len(axes) == 1 else x
                    return int(
                        tuple(_bin(v, e) for v, e in zip(point, axes, strict=True)) == indices
                    )

                atoms.append((numerator, target))
        elif estimator == "quantile" and constraint.hard:
            lower, upper = constraint.bounds()
            below = [
                _atom_stats(unit, constraint, lambda x, lower=lower: int(x < lower))
                for unit in units
            ]
            at_upper = [
                _atom_stats(unit, constraint, lambda x, upper=upper: int(x <= upper))
                for unit in units
            ]
            p = Fraction(str(constraint.p))
            if p == 0:
                rows.add({i: s[0] for i, s in enumerate(below)}, upper=0)
                rows.add({i: s[0] for i, s in enumerate(at_upper)}, lower=1)
            else:
                rows.add(
                    {i: p.denominator * s[0] - p.numerator * s[1] for i, s in enumerate(below)},
                    upper=-1,
                )
                rows.add(
                    {i: p.denominator * s[0] - p.numerator * s[1] for i, s in enumerate(at_upper)},
                    lower=0,
                )
            continue
        elif estimator == "variance":
            exact_means = [
                other
                for other in spec.constraints
                if other.hard
                and other.estimator == "mean"
                and other.feature == constraint.feature
                and other.unit == constraint.unit
                and other.condition == constraint.condition
                and other.allowed_provenance == constraint.allowed_provenance
                and other.bounds()[0] == other.bounds()[1]
            ]
            if exact_means:
                mean = exact_means[0].bounds()[0]
                lo, hi = constraint.bounds()
                stats = [
                    _atom_stats(unit, constraint, lambda x, mean=mean: (x - mean) ** 2)
                    for unit in units
                ]
                _ratio_rows(rows, stats, lo, hi, constraint)
                continue
            nonlinear.append(constraint.label)
            continue
        else:
            nonlinear.append(constraint.label)
            continue
        for numerator, target in atoms:
            stats = [_atom_stats(unit, constraint, numerator) for unit in units]
            lower, upper = constraint.bounds(target)
            if estimator in {"sum", "count"}:
                coefficients = {i: stat[0] for i, stat in enumerate(stats)}
                if constraint.hard:
                    rows.add(coefficients, lower, upper)
                else:
                    lo_slack = rows.variable(math.inf, cost=constraint.weight)
                    hi_slack = rows.variable(math.inf, cost=constraint.weight)
                    rows.add({**coefficients, lo_slack: 1}, lower=lower)
                    rows.add({**coefficients, hi_slack: -1}, upper=upper)
            else:
                _ratio_rows(rows, stats, lower, upper, constraint)
    need_unique = spec.min_unique is not None or spec.max_duplicate_fraction is not None
    indicators = []
    if need_unique:
        for i, cap in enumerate(caps):
            indicator = rows.variable(1, integral=True)
            indicators.append(indicator)
            rows.add({i: 1, indicator: -1}, lower=0)
            rows.add({i: 1, indicator: -cap}, upper=0)
        if spec.min_unique is not None:
            rows.add(dict.fromkeys(indicators, 1), lower=spec.min_unique)
        if spec.max_duplicate_fraction is not None:
            rows.add(
                {
                    **dict.fromkeys(range(len(units)), -(1 - spec.max_duplicate_fraction)),
                    **dict.fromkeys(indicators, 1),
                },
                lower=0,
            )
    if spec.max_weight is not None:
        total_variable = rows.variable(sum(caps), integral=True)
        rows.add({**dict.fromkeys(range(len(units)), -1), total_variable: 1}, 0, 0)
        for i in range(len(units)):
            rows.add({i: 1, total_variable: -spec.max_weight}, upper=0)
    if not spec.allow_overlap:
        owners: dict[str, list[int]] = defaultdict(list)
        for i, unit in enumerate(units):
            for identity in {str(r["id"]) for r in unit.records if r.get("id") is not None}:
                owners[identity].append(i)
        for indices in owners.values():
            if len(indices) > 1:
                active = []
                for i in indices:
                    z = rows.variable(1, integral=True)
                    rows.add({i: 1, z: -caps[i]}, upper=0)
                    active.append(z)
                rows.add(dict.fromkeys(active, 1), upper=1)
    if spec.ess_floor is not None:
        nonlinear.append("ess_floor")
    return rows, nonlinear


def _score(result: SelectionResult) -> tuple[int, float]:
    hard = sum(r.hard and r.status != "satisfied" for r in result.constraint_results) + len(
        result.diagnostics.get("errors", [])
    )
    error = math.fsum(
        r.details.get("weight", 1)
        * (r.violation or 0)
        / max(1, abs(r.target) if isinstance(r.target, (int, float)) else 1)
        if r.observed is not None
        else 1e6
        for r in result.constraint_results
    )
    return hard, error


def _exhaustive(
    units: Sequence[SamplingUnit], spec: TargetSpec, *, deadline: float
) -> SelectionResult | None:
    if spec.count_unit != "sampling_unit":
        return None
    n, count = len(units), spec.count
    limit = min(spec.candidate_budget, 100000)
    top = n + count - 1 if spec.with_replacement else n
    if count > top:
        possibilities = 0
    else:
        possibilities = 1
        k = min(count, top - count)
        for j in range(1, k + 1):
            possibilities = possibilities * (top - k + j) // j
            if possibilities > limit:
                break
    if possibilities > limit:
        return None
    order = np.random.default_rng(spec.seed).permutation(n).tolist()
    iterator = (
        itertools.combinations_with_replacement(order, count)
        if spec.with_replacement
        else itertools.combinations(order, count)
    )
    best = None
    searched = 0
    for indices in iterator:
        if time.monotonic() >= deadline:
            if best is None:
                return SelectionResult(
                    "search_exhausted", diagnostics={"reason": "time_limit", "searched": searched}
                )
            best.status = "search_exhausted"
            best.diagnostics.update({"reason": "time_limit", "searched": searched})
            return best
        counts = dict(Counter(units[i].id for i in indices))
        result = validate_selection(units, counts, spec)
        searched += 1
        if best is None or _score(result) < _score(best):
            best = result
        if result.status == "satisfied" and not any(not c.hard for c in spec.constraints):
            result.diagnostics.update(
                {
                    "method": "finite_enumeration",
                    "searched": searched,
                    "candidate_space": possibilities,
                }
            )
            return result
    if best is None:
        return SelectionResult(
            "proven_infeasible",
            diagnostics={"proof": "empty finite selection space", "candidate_space": possibilities},
        )
    best.diagnostics.update(
        {"method": "finite_enumeration", "searched": searched, "candidate_space": possibilities}
    )
    if best.status != "satisfied":
        best.status = "proven_infeasible"
        best.diagnostics["proof"] = (
            "all permitted finite count vectors evaluated against the target"
        )
    return best


def _histogram_shortage(units, spec, constraint, population):
    """Upper-bound each bin independently. Only use a fixed, known denominator."""
    if (
        constraint.estimator not in {"histogram", "joint_histogram"}
        or constraint.unit != "request"
        or constraint.condition
        or constraint.min_coverage != 1
        or spec.count > 2**53
        or not (
            spec.count_unit == "request"
            or (spec.count_unit == "sampling_unit" and all(len(u.records) == 1 for u in units))
        )
    ):
        return None
    single = constraint.estimator == "histogram"
    edges = constraint.options["edges"]
    axes = [edges] if single else edges
    available = Counter()
    for value in population["values"]:
        point = (value,) if single or len(axes) == 1 else value
        available[tuple(_bin(x, axis) for x, axis in zip(point, axes, strict=True))] += 1
    copies = (spec.max_copies or spec.count) if spec.with_replacement else 1
    bins = itertools.product(*(range(len(axis) - 1) for axis in axes))
    for index, target in zip(bins, constraint.target, strict=True):
        lower, upper = constraint.bounds(target)
        slack = 8 * max(math.ulp(1.0), math.ulp(lower), math.ulp(upper))
        if lower <= slack:
            continue
        required = math.ceil((Fraction(lower) - Fraction(slack)) * spec.count)
        capacity = available[index] * copies
        if capacity < required:
            return {
                "proof": "histogram bin capacity below required finite count",
                "constraint": constraint.label,
                "bin": list(index),
                "denominator": spec.count,
                "required_at_least": required,
                "capacity_at_most": capacity,
                "source_rows": available[index],
                "copy_cap": copies,
            }
    return None


def _pearson_guidance(units, spec, counts, width):
    """Heuristic MILP bands in standardized moment space. Never a certificate."""
    bands = []
    for c in spec.constraints:
        if not c.hard or c.estimator != "pearson" or len(_features(c)) != 2:
            continue
        pop = _population(units, counts, c)
        weights = pop["weights"]
        if not weights.sum():
            continue
        xy = np.asarray(pop["values"], dtype=float)
        center = np.average(xy, axis=0, weights=weights)
        scale = np.sqrt(np.average((xy - center) ** 2, axis=0, weights=weights))
        if not np.all(scale > 0):
            continue
        # At self-consistent centers/scales the ratio below is Pearson r.
        # Recenter on each proposal and always check the original constraints.
        lo, hi = c.bounds()
        goal = (lo + hi) / 2
        margin = max(1e-5, (hi - lo) * width)
        moments = np.zeros((2, len(units)))
        for i, unit in enumerate(units):
            atom = _population([unit], {unit.id: 1}, c)
            for pair, weight in zip(atom["values"], atom["weights"], strict=True):
                x, y = (pair - center) / scale
                moments[0, i] += x * y * weight
                moments[1, i] += (x * x + y * y) * weight / 2
        bands.append(moments[0] - (goal - margin) * moments[1])
        bands.append((goal + margin) * moments[1] - moments[0])
    return bands


def _constraint_obstacle(units, spec, constraint, population) -> SelectionResult | None:
    """Necessary conditions shared by solve and the read-only planner."""
    if population["valid"] == 0 or float(population["weights"].sum()) == 0:
        return SelectionResult(
            "unavailable",
            diagnostics={
                "reason": "no known eligible values",
                "constraint": constraint.label,
                "condition_unknown": population["condition_unknown"],
            },
        )
    shortage = _histogram_shortage(units, spec, constraint, population)
    if shortage:
        return SelectionResult("proven_infeasible", diagnostics=shortage)
    if constraint.estimator in {"mean", "quantile"}:
        lower, upper = constraint.bounds()
        support_min, support_max = min(population["values"]), max(population["values"])
        slack = (
            8 * max(math.ulp(float(v)) for v in (lower, upper, support_min, support_max))
            if constraint.estimator == "mean"
            else 0
        )
        if upper < support_min - slack or lower > support_max + slack:
            return SelectionResult(
                "proven_infeasible",
                diagnostics={
                    "proof": "target interval disjoint from candidate support",
                    "constraint": constraint.label,
                    "support": [support_min, support_max],
                    "target_bounds": [lower, upper],
                },
            )
        if constraint.estimator == "quantile":
            # The inverse empirical CDF always returns a supported
            # value, including for repeated or token-weighted units.
            points = [float(x) for x in population["values"]]
            if not any(lower <= x <= upper for x in points):
                return SelectionResult(
                    "proven_infeasible",
                    diagnostics={
                        "proof": "nearest-rank interval contains no candidate value",
                        "constraint": constraint.label,
                        "target_bounds": [lower, upper],
                        "nearest_below": max((x for x in points if x < lower), default=None),
                        "nearest_above": min((x for x in points if x > upper), default=None),
                    },
                )
    return None


def solve(units: Sequence[SamplingUnit], spec: TargetSpec | Mapping[str, Any]) -> SelectionResult:
    """Solve finite counts. Every candidate is revalidated from records before success."""
    try:
        spec = TargetSpec.from_dict(spec) if isinstance(spec, Mapping) else spec
        spec.validate_policy()
        for constraint in spec.constraints:
            constraint.validate_numeric_options()
        if len({u.id for u in units}) != len(units):
            return SelectionResult(
                "invalid_spec", diagnostics={"reason": "duplicate candidate IDs"}
            )
        if not units:
            return SelectionResult(
                "unavailable", diagnostics={"reason": "empty candidate population"}
            )
        for unit in units:
            identities = [str(row["id"]) for row in unit.records if row.get("id") is not None]
            if len(identities) != len(set(identities)):
                return SelectionResult(
                    "invalid_spec",
                    diagnostics={"reason": "duplicate request within candidate", "unit": unit.id},
                )
        if spec.min_unique is not None and spec.min_unique > len(units):
            return SelectionResult(
                "proven_infeasible",
                diagnostics={
                    "proof": "required unique source units exceed complete candidate support",
                    "required_unique": spec.min_unique,
                    "available_source_units": len(units),
                },
            )
        deadline = time.monotonic() + spec.time_limit_s
        if spec.time_limit_s == 0:
            return SelectionResult(
                "search_exhausted", diagnostics={"reason": "time_limit", "searched": 0}
            )
        for constraint in spec.constraints:
            if constraint.hard:
                population = _population(units, {u.id: 1 for u in units}, constraint)
                obstacle = _constraint_obstacle(units, spec, constraint, population)
                if obstacle is not None:
                    return obstacle
        weights = [_count_weight(unit, spec.count_unit) for unit in units]
        divisor = math.gcd(*weights)
        if divisor and spec.count % divisor:
            return SelectionResult(
                "proven_infeasible",
                diagnostics={
                    "proof": "requested count is not divisible by candidate count gcd",
                    "gcd": divisor,
                    "count": spec.count,
                },
            )
        exhaustive = _exhaustive(units, spec, deadline=deadline)
        if exhaustive is not None:
            return exhaustive
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import csc_matrix

        rng = np.random.default_rng(spec.seed)
        units = [units[index] for index in rng.permutation(len(units))]
        rows, nonlinear = _compile(units, spec, rng)
        row_indices, column_indices, values = [], [], []
        for row_index, coefficients in enumerate(rows.coefficients):
            for column_index, value in coefficients.items():
                row_indices.append(row_index)
                column_indices.append(column_index)
                values.append(value)
        matrix = csc_matrix(
            (values, (row_indices, column_indices)), shape=(len(rows.lower), len(rows.costs))
        )
        best = None
        trials = 0
        guided_trials = 0
        anchor = {unit.id: 1 for unit in units}
        while trials < (min(spec.candidate_budget, 64) if nonlinear else 1):
            bands = _pearson_guidance(units, spec, anchor, 0.15) if trials % 4 != 3 else []
            constraints = [LinearConstraint(matrix, rows.lower, rows.upper)]
            if bands:
                guided_trials += 1
                padded = np.pad(bands, ((0, 0), (0, len(rows.costs) - len(units))))
                constraints.append(LinearConstraint(csc_matrix(padded), 0, np.inf))
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            objective = np.asarray(rows.costs)
            if trials and not bands:
                objective[: len(units)] = rng.random(len(units))
            # SciPy forwards this supported HiGHS option verbatim. Its public
            # options list is narrower, hence suppress only the forwarding notice.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="Unrecognized options detected:.*threads.*",
                    category=RuntimeWarning,
                )
                solved = milp(
                    objective,
                    integrality=np.asarray(rows.integrality),
                    bounds=Bounds(np.zeros(len(rows.costs)), rows.bounds),
                    constraints=constraints,
                    options={
                        "time_limit": min(remaining, max(0.1, spec.time_limit_s / 4))
                        if bands
                        else remaining,
                        "mip_rel_gap": 0.0,
                        "threads": 4,
                    },
                )
            trials += 1
            if solved.x is None:
                if bands:
                    # A failed auxiliary band says nothing about the hard problem.
                    anchor = {unit.id: int(rng.integers(1, 5)) for unit in units}
                    continue
                if solved.status == 2:
                    return SelectionResult(
                        "search_exhausted",
                        diagnostics={
                            "reason": "HiGHS reports infeasible; independent exact certificate unavailable",
                            "solver_status": 2,
                            "solver_message": solved.message,
                            "linear_rows": matrix.shape[0],
                            "nonlinear_postchecks": nonlinear,
                        },
                    )
                if best is None:
                    return SelectionResult(
                        "not_converged" if solved.status == 4 else "search_exhausted",
                        diagnostics={
                            "solver_status": solved.status,
                            "solver_message": solved.message,
                            "trials": trials,
                        },
                    )
                break
            counts = {
                unit.id: round(solved.x[i]) for i, unit in enumerate(units) if solved.x[i] >= 0.5
            }
            candidate = validate_selection(units, counts, spec)
            anchor = counts
            candidate.diagnostics.update(
                {
                    "method": "scipy.optimize.milp/HiGHS",
                    "solver_status": int(solved.status),
                    "solver_message": solved.message,
                    "linear_rows": matrix.shape[0],
                    "sparse_nonzeros": matrix.nnz,
                    "nonlinear_postchecks": nonlinear,
                    "pearson_moment_trials": guided_trials,
                    "trials": trials,
                    "objective": "soft-constraint deviation; zero for hard-only feasibility",
                    "candidate_order": "seeded PCG64 permutation",
                    "solver_threads": 4,
                    "scipy_version": __import__("scipy").__version__,
                }
            )
            if best is None or _score(candidate) < _score(best):
                best = candidate
            if candidate.status == "satisfied":
                return candidate
        if best is None:
            return SelectionResult(
                "search_exhausted",
                diagnostics={
                    "reason": "time_limit" if time.monotonic() >= deadline else "candidate_budget",
                    "trials": trials,
                    "pearson_moment_trials": guided_trials,
                },
            )
        best.status = "search_exhausted"
        best.diagnostics.update(trials=trials, pearson_moment_trials=guided_trials)
        best.diagnostics["reason"] = (
            "bounded nonlinear candidate search or exact postvalidation did not satisfy hard constraints"
        )
        return best
    except (ValueError, TypeError, KeyError, OverflowError) as error:
        return SelectionResult("invalid_spec", diagnostics={"reason": str(error)})


def random_sample(units: Sequence[SamplingUnit], spec: TargetSpec) -> SelectionResult:
    """Uniform candidate baseline, with the same final constraints and count report."""
    if error := _invalid_policy(spec):
        return error
    weights = {_count_weight(unit, spec.count_unit) for unit in units}
    if len(weights) > 1:
        return SelectionResult(
            "invalid_spec",
            diagnostics={
                "reason": "uniform candidate sampling needs equal count weights; use constrained selection for variable-sized units"
            },
        )
    weight = next(iter(weights), 1)
    if not weight or spec.count % weight:
        return SelectionResult(
            "proven_infeasible",
            diagnostics={
                "proof": "count not divisible by uniform candidate weight",
                "weight": weight,
            },
        )
    occurrences = spec.count // weight
    if not units or (not spec.with_replacement and occurrences > len(units)):
        return SelectionResult(
            "proven_infeasible", diagnostics={"proof": "insufficient uniform candidate population"}
        )
    rng = np.random.default_rng(spec.seed)
    limit = spec.max_copies if spec.with_replacement else 1
    if limit is not None and occurrences > limit * len(units):
        return SelectionResult(
            "proven_infeasible", diagnostics={"proof": "copy cap smaller than requested count"}
        )
    counts: Counter[str] = Counter()
    available = list(range(len(units)))
    for _ in range(occurrences):
        # Draw a position without converting the whole list to an array on each draw.
        position = int(rng.integers(len(available)))
        index = available[position]
        counts[units[index].id] += 1
        if limit is not None and counts[units[index].id] == limit:
            del available[position]
    result = validate_selection(units, counts, spec)
    result.diagnostics["method"] = "uniform_candidate_baseline"
    result.diagnostics["uniform_count_weight"] = weight
    return result


def stratified_sample(
    units: Sequence[SamplingUnit], spec: TargetSpec, *, field: str, quotas: Mapping[str, int]
) -> SelectionResult:
    if error := _invalid_policy(spec):
        return error
    if (
        not isinstance(field, str)
        or not field
        or not isinstance(quotas, Mapping)
        or any(not isinstance(k, str) or type(v) is not int or v < 0 for k, v in quotas.items())
    ):
        return SelectionResult(
            "invalid_spec", diagnostics={"reason": "invalid stratum field or quotas"}
        )
    if sum(quotas.values()) != spec.count or any(
        _count_weight(unit, spec.count_unit) != 1 for unit in units
    ):
        return SelectionResult(
            "invalid_spec", diagnostics={"reason": "stratum quotas must sum to candidate count"}
        )
    selected: Counter[str] = Counter()
    labels = {}
    for unit in units:
        label = get_value(unit.metadata, field)
        if label is None:
            values = {get_value(row, field) for row in unit.records}
            label = next(iter(values)) if len(values) == 1 else None
        labels[unit.id] = label
    for offset, (label, count) in enumerate(sorted(quotas.items())):
        if count == 0:
            continue
        members = [u for u in units if labels[u.id] == label]
        sub = random_sample(
            members,
            replace(
                spec,
                count=count,
                constraints=[],
                seed=spec.seed + offset,
                min_unique=None,
                max_duplicate_fraction=None,
                max_weight=None,
                ess_floor=None,
            ),
        )
        if sub.status != "satisfied":
            return SelectionResult(sub.status, diagnostics={"stratum": label, **sub.diagnostics})
        selected.update(sub.counts)
    result = validate_selection(units, selected, spec)
    result.diagnostics.update(
        {
            "method": "stratified_quota_baseline",
            "field": field,
            "quotas": dict(quotas),
            "unknown_or_mixed_stratum_units": sum(value is None for value in labels.values()),
        }
    )
    return result


def solve_streaming(
    units: Iterable[SamplingUnit], spec: TargetSpec, *, reservoir_size: int = 10000
) -> SelectionResult:
    """Bounded-memory uniform candidate reservoir followed by exact finite selection.

    The result records the reduced search population. Infeasibility of a reservoir
    never proves infeasibility of the full stream.
    """
    if error := _invalid_policy(spec):
        return error
    if reservoir_size < 1:
        raise ValueError("reservoir_size must be positive")
    rng = np.random.default_rng(spec.seed)
    reservoir: list[SamplingUnit] = []
    population_size = 0
    for population_size, unit in enumerate(units, 1):
        if len(reservoir) < reservoir_size:
            reservoir.append(unit)
        else:
            index = int(rng.integers(population_size))
            if index < reservoir_size:
                reservoir[index] = unit
    result = solve(reservoir, spec)
    result.diagnostics.update(
        {
            "candidate_population": population_size,
            "reservoir_size": len(reservoir),
            "candidate_policy": "uniform_algorithm_R; bounded memory",
            "search_scope": "reservoir" if population_size > reservoir_size else "full_population",
        }
    )
    if population_size > reservoir_size and result.status in {"proven_infeasible", "unavailable"}:
        result.status = "search_exhausted"
        result.diagnostics["reason"] = (
            "No feasible selection in sampled candidate pool; full-population feasibility unknown"
        )
    return result

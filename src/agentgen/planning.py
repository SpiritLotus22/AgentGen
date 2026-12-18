"""Read-only necessary conditions for a finite selection, and a unified entry point."""

from __future__ import annotations

import math
from itertools import combinations
from pathlib import Path

from .calibration import Design, calibrate, compile_design, support
from .construction import WorkloadSpec, _prepare_candidates, construct
from .errors import AgentGenError
from .sampling import _constraint_obstacle, _count_weight, _population

Intent = Design | WorkloadSpec | dict


def _intent(config: Intent, seed: int | None) -> Design | WorkloadSpec:
    if isinstance(config, dict):
        config = (WorkloadSpec if "target" in config else Design).model_validate(config)
    if seed is None:
        return config
    if type(seed) is not int or seed < 0:
        raise AgentGenError("seed must be a nonnegative integer")
    if isinstance(config, Design):
        arrival = compile_design(config).arrival.model_dump(mode="json")
        return config.model_copy(
            update={
                "selection": {**config.selection, "seed": seed},
                "arrival": {**arrival, "seed": seed},
            }
        )
    return config.model_copy(
        update={
            "target": {**config.target, "seed": seed},
            "arrival": config.arrival.model_copy(update={"seed": seed}),
        }
    )


def generate(
    config: Intent, output: str | Path, *, seed: int | None = None, dry_run: bool = False
) -> dict:
    """Accept either supported configuration, preserving the native result contract."""
    intent = _intent(config, seed)
    if isinstance(intent, Design):
        return calibrate(intent, output, dry_run=dry_run)
    return construct(intent, output, dry_run=dry_run)


def _count_obstacles(units, target):
    if not units:
        yield {"status": "unavailable", "reason": "empty candidate population"}
        return
    if target.min_unique is not None and target.min_unique > len(units):
        yield {
            "status": "proven_infeasible",
            "proof": "required distinct units exceed candidates",
            "required": target.min_unique,
            "available": len(units),
        }
    weights = [_count_weight(u, target.count_unit) for u in units]
    copies = target.max_copies if target.with_replacement else 1
    capacity = None if copies is None else sum(weights) * copies
    if capacity is not None and capacity < target.count:
        yield {
            "status": "proven_infeasible",
            "proof": "insufficient finite count capacity",
            "capacity_at_most": capacity,
            "required": target.count,
            "copy_cap": copies,
        }
    divisor = math.gcd(*weights)
    if divisor and target.count % divisor:
        yield {
            "status": "proven_infeasible",
            "proof": "count not divisible by candidate weights",
            "gcd": divisor,
            "required": target.count,
        }


def _finite_mean_bounds(units, target, constraint, pop):
    """Sharp marginal bounds for unweighted, complete one-row requests without copies."""
    if (
        constraint.estimator != "mean"
        or constraint.condition
        or constraint.unit != "request"
        or target.count_unit not in {"request", "sampling_unit"}
        or target.with_replacement
        or target.count > len(units)
        or pop["valid"] != len(units)
        or not all(len(u.records) == 1 for u in units)
    ):
        return None
    values = sorted(pop["values"])
    n = target.count
    return [math.fsum(values[:n]) / n, math.fsum(values[-n:]) / n]


def _conflicts(constraints):
    """Compare only identical statistical populations and estimators."""
    hard = [c for c in constraints if c.hard and c.estimator in {"mean", "quantile"}]
    for left, right in combinations(hard, 2):
        if any(
            getattr(left, k) != getattr(right, k)
            for k in (
                "unit",
                "feature",
                "estimator",
                "condition",
                "allowed_provenance",
                "p",
                "options",
            )
        ):
            continue
        a, b = left.bounds(), right.bounds()
        # Leave close arithmetic boundaries to the final evaluator.
        margin = 32 * max(math.ulp(x) for x in (*a, *b)) if left.estimator == "mean" else 0
        if max(a[0], b[0]) > min(a[1], b[1]) + margin:
            yield {
                "status": "proven_infeasible",
                "proof": "disjoint hard intervals on the same statistic",
                "constraints": [left.label, right.label],
                "intervals": [a, b],
            }


def _inspect_recipe(spec: WorkloadSpec) -> dict:
    _, units, _, scope, target, _ = _prepare_candidates(spec)
    complete = scope["complete_search_population"]
    source_only = bool(spec.transforms and spec.selection_space == "source")
    issues = list(_count_obstacles(units, target))
    issues.extend(_conflicts(target.constraints))
    constraints = []
    counts = {u.id: 1 for u in units}
    for c in target.constraints:
        pop = _population(units, counts, c)
        row = {
            "name": c.label,
            "feature": c.feature,
            "p": c.p,
            "unit": c.unit,
            "estimator": c.estimator,
            "hard": c.hard,
            "eligible": pop["eligible"],
            "valid": pop["valid"],
            "unknown_condition": pop["condition_unknown"],
            "provenance": pop["provenance_by_feature"],
        }
        constraints.append(row)
        if c.estimator in {"mean", "quantile"}:
            row["target_bounds"] = c.bounds()
            if pop["valid"]:
                row["support"] = [min(pop["values"]), max(pop["values"])]
        if not c.hard:
            continue
        obstacle = _constraint_obstacle(units, target, c, pop)
        if obstacle is not None:
            issues.append({"status": obstacle.status, **obstacle.diagnostics})
            continue
        bounds = _finite_mean_bounds(units, target, c, pop)
        if bounds is not None:
            row["finite_mean_bounds"] = bounds
            low, high = c.bounds()
            slack = 8 * max(math.ulp(v) for v in (low, high, *bounds))
            if low > bounds[1] + slack or high < bounds[0] - slack:
                issues.append(
                    {
                        "status": "proven_infeasible",
                        "constraint": c.label,
                        "proof": "target excludes every finite mean without replacement",
                        "finite_mean_bounds": bounds,
                        "target_bounds": [low, high],
                    }
                )
    suggestions = []
    status = "planned"
    if issues:
        if not complete:
            suggestions.append("Increase candidate_limit or inspect a complete bounded partition.")
        if source_only:
            suggestions.append("Check transformed lengths with planned selection where supported.")
        if not complete or source_only:
            # No search was attempted. A pool-only proof cannot certify the final target.
            status = "unavailable"
        elif any(i["status"] == "proven_infeasible" for i in issues):
            status = "proven_infeasible"
        else:
            status = "unavailable"
        if any(i["status"] == "unavailable" for i in issues):
            suggestions.append("Check filters, required fields and their allowed provenance.")
        if any("proof" in i for i in issues):
            suggestions.append(
                "Review count, copy limits and target intervals, or choose a different source."
            )
    return {
        "status": status,
        "units": len(units),
        "sampling_unit": target.sampling_unit,
        "count": target.count,
        "count_unit": target.count_unit,
        "selection_space": spec.selection_space,
        "candidate_scope": scope,
        "support": scope.get("planned_support") or support(units),
        "constraints": constraints,
        "candidate_obstacles": issues,
        "suggestions": suggestions,
    }


def explain(config: Intent, *, seed: int | None = None) -> dict:
    """Inspect each explicitly requested recipe without optimizing or publishing a workload."""
    intent = _intent(config, seed)
    plans = []
    for i in range(len(intent.recipes) if isinstance(intent, Design) else 1):
        spec = compile_design(intent, recipe=i) if isinstance(intent, Design) else intent
        try:
            result = _inspect_recipe(spec)
        except AgentGenError as exc:
            result = exc.as_dict()
        plans.append({"recipe": i, **result})
    statuses = {p["status"] for p in plans}
    status = (
        "planned"
        if "planned" in statuses
        else (plans[0]["status"] if len(statuses) == 1 else "partial")
    )
    return {
        "status": status,
        "format": "agentgen-plan-1",
        "input": "design" if isinstance(intent, Design) else "workload",
        "scope": "candidate memberships only; planned does not establish joint feasibility, replay eligibility or final target satisfaction",
        "selection_performed": False,
        "attempts": plans,
    }

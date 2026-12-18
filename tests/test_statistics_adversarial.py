"""Independent review tests authored outside the statistical implementation stream."""

import itertools
import math
import random
import statistics

import pytest

from agentgen.sampling import evaluate_constraint, solve, solve_streaming, validate_selection
from agentgen.statistics import weighted_quantile
from agentgen.targets import Constraint, SamplingUnit, TargetSpec


def request_units(values):
    return [
        SamplingUnit(f"u{i}", [{"id": f"r{i}", "input_length": x}]) for i, x in enumerate(values)
    ]


def test_review_wildcard_provenance_respects_canonical_default():
    units = [
        SamplingUnit(
            "u", [{"id": "r", "input_length": 2, "provenance": {"*": {"state": "observed"}}}]
        )
    ]
    constraint = Constraint("input_length", "mean", 2, allowed_provenance=["observed"])
    result = evaluate_constraint(units, {"u": 1}, constraint)
    assert result.status == "satisfied"
    assert result.details["provenance_counts"] == {"observed": 1}


def test_review_duplicate_request_inside_candidate_cannot_pass():
    units = [SamplingUnit("u", [{"id": "r", "input_length": 2}, {"id": "r", "input_length": 2}])]
    result = validate_selection(units, {"u": 1}, TargetSpec(count=1))
    assert result.status != "satisfied"


def test_review_mixed_session_and_token_denominators_are_distinct():
    units = [
        SamplingUnit(
            "A",
            [
                {"id": "a1", "session_id": "A", "input_length": 100, "task": "chat"},
                {"id": "a2", "session_id": "A", "input_length": 300, "task": "chat"},
            ],
        ),
        SamplingUnit("B", [{"id": "b", "session_id": "B", "input_length": 700, "task": "agent"}]),
    ]
    for unit, expected in [("request", 1 / 3), ("session", 1 / 2), ("input_token", 7 / 11)]:
        result = evaluate_constraint(
            units,
            {"A": 1, "B": 1},
            Constraint("task", "proportion", expected, unit=unit, options={"value": "agent"}),
        )
        assert result.status == "satisfied"
        assert result.observed == expected


def test_review_quantile_probability_ties_and_integer_weighted_rank():
    assert weighted_quantile([0, 1], [93, 7], 0.93) == 0
    assert weighted_quantile([0, 1], [93, 7], 0.93000001) == 1
    values = [0, 5, 5, 5, 10, 100]
    units = request_units(values)
    counts = {u.id: 1 for u in units}
    q = evaluate_constraint(units, counts, Constraint("input_length", "quantile", 5, p=0.5))
    assert q.status == "satisfied"
    assert sum(x <= 5 for x in values) / len(values) != 0.5
    assert (
        evaluate_constraint(
            units, counts, Constraint("input_length", "quantile", 5.000000000000001, p=0.5)
        ).status
        == "violated"
    )


def test_review_finite_milp_against_unpublished_enumerated_profiles():
    rng = random.Random(44901)
    for case in range(15):
        values = [rng.choice([0, 2, 4, 6, 8, 10]) for _ in range(8)]
        holdout = rng.sample(range(8), 4)
        selected = sorted(values[i] for i in holdout)
        mean = sum(selected) / 4
        median = selected[1]
        feasible = {
            tuple(combo)
            for combo in itertools.combinations(range(8), 4)
            if sum(values[i] for i in combo) / 4 == mean
            and sorted(values[i] for i in combo)[1] == median
        }
        assert feasible
        units = request_units(values)
        spec = TargetSpec(
            count=4,
            candidate_budget=1,
            seed=case,
            constraints=[
                Constraint("input_length", "mean", mean),
                Constraint("input_length", "quantile", median, p=0.5),
            ],
        )
        result = solve(units, spec)
        assert result.status == "satisfied", result.to_dict()
        actual = tuple(
            sorted(int(key[1:]) for key, count in result.counts.items() for _ in range(count))
        )
        assert actual in feasible
        assert result.diagnostics["method"] == "scipy.optimize.milp/HiGHS"


def test_review_variance_has_actual_mean_not_assumed_fixed_mean():
    units = request_units([1, 2, 3, 4, 5])
    target = TargetSpec(
        count=3,
        constraints=[Constraint("input_length", "variance", 8 / 3, absolute_tolerance=1e-12)],
    )
    result = solve(units, target)
    assert result.status == "satisfied"
    actual = [
        units[int(key[1:])].records[0]["input_length"]
        for key, count in result.counts.items()
        for _ in range(count)
    ]
    assert statistics.pvariance(actual) == pytest.approx(8 / 3)


def test_review_conditional_coverage_unknown_and_zero_denominator():
    units = [
        SamplingUnit(
            "u",
            [
                {"id": "a", "task": "chat", "output_length": 0},
                {"id": "b", "task": "chat", "output_length": None},
                {"id": "c", "task": None, "output_length": 999},
            ],
        )
    ]
    result = evaluate_constraint(
        units,
        {"u": 1},
        Constraint("output_length", "mean", 0, condition={"task": "chat"}, min_coverage=0.5),
    )
    assert result.status == "satisfied"
    assert result.eligible_count == 2
    assert result.valid_count == 1
    assert result.details["condition_unknown_count"] == 1
    assert (
        evaluate_constraint(
            units, {"u": 1}, Constraint("output_length", "mean", 0, condition={"task": "agent"})
        ).status
        == "unavailable"
    )
    token_zero = [SamplingUnit("z", [{"id": "z", "input_length": 0, "task": "chat"}])]
    assert (
        evaluate_constraint(
            token_zero,
            {"z": 1},
            Constraint("task", "proportion", 1, unit="input_token", options={"value": "chat"}),
        ).status
        == "unavailable"
    )


def test_review_hard_soft_and_overlap_cannot_silently_relax():
    units = request_units([0, 10])
    target = TargetSpec(
        count=1,
        constraints=[
            Constraint("input_length", "mean", 0),
            Constraint("input_length", "mean", 10, hard=False, weight=1000),
        ],
    )
    result = solve(units, target)
    assert result.status == "satisfied"
    assert result.counts == {"u0": 1}
    assert result.constraint_results[1].observed == 0
    assert result.constraint_results[1].status == "violated"
    overlapping = [
        SamplingUnit("a", [{"id": "r", "input_length": 1}]),
        SamplingUnit("b", [{"id": "r", "input_length": 1}]),
    ]
    assert solve(overlapping, TargetSpec(count=2)).status == "proven_infeasible"
    assert solve(overlapping, TargetSpec(count=2, allow_overlap=True)).status == "satisfied"


def test_review_uncertain_search_is_not_global_infeasibility():
    units = request_units(list(range(20)))
    target = TargetSpec(count=1, constraints=[Constraint("input_length", "mean", 19)])
    restricted = solve_streaming(iter(units), target, reservoir_size=1)
    assert restricted.status in {"satisfied", "search_exhausted"}
    if restricted.status != "satisfied":
        assert restricted.diagnostics["search_scope"] == "reservoir"
    exhausted = solve(units, TargetSpec(count=2, time_limit_s=0))
    assert exhausted.status == "search_exhausted"


def test_review_joint_constraint_preserves_pairs_and_histogram_mass():
    units = [
        SamplingUnit(str(i), [{"id": str(i), "x": x, "y": y}])
        for i, (x, y) in enumerate([(1, 1), (1, 9), (9, 1), (9, 9)])
    ]
    joint = Constraint(
        "xy",
        "joint_histogram",
        [0.5, 0, 0, 0.5],
        options={"features": ["x", "y"], "edges": [[0, 5, 10], [0, 5, 10]]},
    )
    result = solve(units, TargetSpec(count=2, constraints=[joint]))
    assert result.status == "satisfied"
    assert result.counts == {"0": 1, "3": 1}
    outside = [SamplingUnit("outside", [{"id": "r", "x": 100}])]
    constraint = Constraint("x", "histogram", [1], options={"edges": [0, 10]})
    assert evaluate_constraint(outside, {"outside": 1}, constraint).status == "violated"


def test_review_nonfinite_and_invalid_probability_rejected():
    for p in [-1, float("nan"), 2]:
        with pytest.raises(ValueError):
            weighted_quantile([1], [1], p)
    with pytest.raises(ValueError):
        Constraint("x", "ecdf", [0.9, 0.1], options={"knots": [1, 2]})
    assert (
        solve(
            request_units([1, 2]),
            TargetSpec(count=1, constraints=[Constraint("input_length", "mean", math.inf)]),
        ).status
        == "invalid_spec"
    )

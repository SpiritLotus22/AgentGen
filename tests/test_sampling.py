import itertools
import json
import statistics
from pathlib import Path

import pytest

from agentgen.sampling import (
    evaluate_constraint,
    random_sample,
    solve,
    solve_streaming,
    stratified_sample,
    validate_selection,
)
from agentgen.targets import Constraint, SamplingUnit, TargetSpec

CASES = {
    c["id"]: c
    for c in json.loads(
        (Path(__file__).parents[1] / "tests/fixtures/reference_cases.json").read_text()
    )["cases"]
}


def requests(values, *, sources=None):
    return [
        SamplingUnit(
            str(i),
            [
                {
                    "id": str(i),
                    "input_length": x,
                    "output_length": x // 10,
                    "dataset_id": sources[i] if sources else "test",
                }
            ],
        )
        for i, x in enumerate(values)
    ]


def finite_fixture_units():
    case = CASES["finite_selection"]
    return [
        SamplingUnit(
            s["id"],
            [
                {
                    "id": f"{s['id']}:{i}",
                    "input_length": x,
                    "output_length": y,
                    "dataset_id": s["source"],
                    "session_id": s["id"],
                }
                for i, (x, y) in enumerate(zip(s["isl"], s["osl"]))
            ],
            {"grain": "session", "source": s["source"]},
        )
        for s in case["sessions"]
    ]


def test_finite_selection_independent_fixture():
    spec = TargetSpec(
        2,
        sampling_unit="session",
        constraints=[
            Constraint("input_length", "mean", 35),
            Constraint("input_length", "quantile", 30, p=0.5),
            Constraint("source", "proportion", 0.5, options={"value": "Y"}),
        ],
    )
    result = solve(finite_fixture_units(), spec)
    assert result.status == "satisfied", result.to_dict()
    assert result.counts == {"A": 1, "B": 1}
    assert [r.observed for r in result.constraint_results] == [35, 30, 0.5]


def test_mixed_units_and_conditional_denominator():
    case = CASES["mixed_units"]
    units = [
        SamplingUnit(
            s["id"],
            [
                {
                    "input_length": r["isl"],
                    "output_length": r["osl"],
                    "session_id": s["id"],
                    "task": s["category"],
                }
                for r in s["requests"]
            ],
            {"grain": "session"},
        )
        for s in case["sessions"]
    ]
    for unit, expected in [
        ("session", 0.5),
        ("request", 1 / 3),
        ("input_token", 700 / 1100),
        ("output_token", 70 / 110),
    ]:
        c = Constraint("task", "proportion", expected, unit=unit, options={"value": "agent"})
        result = evaluate_constraint(units, {"A": 1, "B": 1}, c)
        assert result.status == "satisfied"
        assert result.observed == pytest.approx(expected)
    result = evaluate_constraint(
        units, {"A": 1, "B": 1}, Constraint("input_length", "mean", 200, condition={"task": "chat"})
    )
    assert result.observed == 200
    assert result.eligible_count == 2


def test_quantile_ties_not_cdf_equality():
    values = CASES["quantile_ties"]["values"]
    spec = TargetSpec(6, constraints=[Constraint("input_length", "quantile", 5, p=0.5)])
    result = solve(requests(values), spec)
    assert result.status == "satisfied"
    assert result.constraint_results[0].observed == 5
    assert result.constraint_results[0].details["tail_count"] == 4


def test_feasible_ecdf_joint_positive():
    pairs = [(1, 1), (1, 1), (9, 9), (9, 9), (1, 9), (9, 1)]
    units = [
        SamplingUnit(str(i), [{"id": str(i), "input_length": a, "output_length": b}])
        for i, (a, b) in enumerate(pairs)
    ]
    spec = TargetSpec(
        4,
        constraints=[
            Constraint("input_length", "ecdf", [0.5, 1], options={"knots": [5, 9]}),
            Constraint(
                "pair",
                "joint_histogram",
                [0.5, 0, 0, 0.5],
                options={
                    "features": ["input_length", "output_length"],
                    "edges": [[0, 5, 10], [0, 5, 10]],
                },
            ),
        ],
    )
    result = solve(units, spec)
    assert result.status == "satisfied", result.to_dict()
    chosen = [pairs[int(i)] for i in result.counts]
    assert all(a == b for a, b in chosen)
    assert sum(a == 1 for a, b in chosen) == 2


def test_conditional_mixture_positive():
    units = requests([10, 20, 30, 40, 50, 60], sources=["A", "A", "A", "B", "B", "B"])
    spec = TargetSpec(
        4,
        constraints=[
            Constraint("source", "proportion", 0.5, options={"value": "A"}),
            Constraint("input_length", "mean", 15, condition={"source": "A"}),
            Constraint("input_length", "quantile", 60, p=0.95),
        ],
    )
    result = solve(units, spec)
    assert result.status == "satisfied", result.to_dict()
    assert result.counts["0"] == result.counts["1"] == result.counts["5"] == 1


def test_infeasible_support_certificate():
    case = CASES["infeasible_support"]
    result = solve(
        requests(case["candidate_isl"]),
        TargetSpec(
            10, with_replacement=True, constraints=[Constraint("input_length", "mean", 100)]
        ),
    )
    assert result.status == "proven_infeasible"
    assert result.diagnostics["support"][1] == 40


def test_indivisible_request_count_certificate():
    units = [
        SamplingUnit("A", [{"input_length": 1}] * 2),
        SamplingUnit("B", [{"input_length": 1}] * 4),
    ]
    result = solve(
        units, TargetSpec(3, sampling_unit="session", count_unit="request", with_replacement=True)
    )
    assert result.status == "proven_infeasible"
    assert result.diagnostics["gcd"] == 2


def test_empty_condition_and_missing_zero():
    units = [
        SamplingUnit(
            str(row["id"]),
            [
                {
                    "output_length": row["osl"],
                    "task": row["task"],
                    "provenance": {"output_length": {"state": row["provenance"]}},
                }
            ],
        )
        for row in CASES["missing_vs_zero"]["rows"]
    ]
    assert (
        solve(
            units,
            TargetSpec(
                1, constraints=[Constraint("output_length", "mean", 3, condition={"task": "agent"})]
            ),
        ).status
        == "unavailable"
    )
    c = Constraint("output_length", "mean", 0, allowed_provenance=["observed"], min_coverage=1 / 3)
    result = evaluate_constraint(units, {"1": 1, "2": 1, "3": 1}, c)
    assert result.observed == 0
    assert result.valid_count == 1


def test_coverage_failure_is_not_success():
    units = requests([0, 10]) + [SamplingUnit("missing", [{"input_length": None}])]
    result = solve(units, TargetSpec(3, constraints=[Constraint("input_length", "mean", 5)]))
    assert result.status == "proven_infeasible"
    assert result.constraint_results[0].coverage == 2 / 3


def test_soft_constraint_violation_reported():
    result = solve(
        requests([10, 20]),
        TargetSpec(2, constraints=[Constraint("input_length", "mean", 100, hard=False)]),
    )
    assert result.status == "satisfied"
    assert result.constraint_results[0].status == "violated"
    assert result.constraint_results[0].violation == 85


def test_variance_without_fixed_mean_is_finite_not_linearized():
    result = solve(
        requests([0, 2, 4, 10]),
        TargetSpec(2, constraints=[Constraint("input_length", "variance", 1)]),
    )
    assert result.status == "satisfied"
    selected = [int(i) for i in result.counts]
    chosen = [[0, 2, 4, 10][i] for i in selected]
    assert statistics.pvariance(chosen) == 1


def test_variance_and_fixed_mean_sparse_milp():
    units = requests(list(range(20)))
    spec = TargetSpec(
        4,
        constraints=[
            Constraint("input_length", "mean", 5),
            Constraint("input_length", "variance", 5),
        ],
        candidate_budget=1,
    )
    result = solve(units, spec)
    assert result.status == "satisfied", result.to_dict()
    values = [int(i) for i in result.counts]
    assert statistics.mean(values) == 5
    assert statistics.pvariance(values) == 5
    assert result.diagnostics["method"] == "scipy.optimize.milp/HiGHS"


def test_sparse_milp_discrete_quantile_with_variable_denominator():
    units = finite_fixture_units()
    spec = TargetSpec(
        2,
        sampling_unit="session",
        constraints=[
            Constraint("input_length", "mean", 35),
            Constraint("input_length", "quantile", 30, p=0.5),
        ],
        candidate_budget=1,
    )
    result = solve(units, spec)
    assert result.status == "satisfied", result.to_dict()
    assert result.counts == {"A": 1, "B": 1}


def test_sparse_milp_population_and_histogram():
    units = requests(list(range(100)))
    spec = TargetSpec(
        10,
        constraints=[
            Constraint("input_length", "mean", 49.5),
            Constraint("input_length", "histogram", [0.5, 0.5], options={"edges": [0, 50, 100]}),
        ],
        candidate_budget=1,
    )
    result = solve(units, spec)
    assert result.status == "satisfied", result.to_dict()
    selected = [int(i) for i in result.counts]
    assert sum(selected) == 495
    assert sum(x < 50 for x in selected) == 5


def test_timeout_is_search_exhausted():
    assert solve(requests([1, 2]), TargetSpec(1, time_limit_s=0)).status == "search_exhausted"


def test_copy_diversity_and_overlap():
    units = requests([0, 10, 20])
    spec = TargetSpec(
        4,
        with_replacement=True,
        max_copies=2,
        min_unique=3,
        max_duplicate_fraction=0.25,
        ess_floor=8 / 3,
    )
    result = solve(units, spec)
    assert result.status == "satisfied", result.to_dict()
    assert sorted(result.counts.values()) == [1, 1, 2]
    assert result.diagnostics["weight_ess"] == pytest.approx(8 / 3)
    overlapping = [
        SamplingUnit("A", [{"id": "same", "input_length": 1}]),
        SamplingUnit("B", [{"id": "same", "input_length": 1}]),
    ]
    assert solve(overlapping, TargetSpec(2)).status == "proven_infeasible"


def test_random_baseline_and_stratified_quotas():
    units = [
        SamplingUnit(str(i), [{"id": str(i), "input_length": i}], {"source": "A" if i < 3 else "B"})
        for i in range(6)
    ]
    spec = TargetSpec(4, seed=42)
    assert random_sample(units, spec).to_dict() == random_sample(units, spec).to_dict()
    result = stratified_sample(units, spec, field="source", quotas={"A": 1, "B": 3})
    assert result.status == "satisfied"
    assert sum(int(identity) < 3 for identity in result.counts) == 1


def test_streaming_candidate_infeasibility_does_not_claim_global_proof():
    result = solve_streaming(
        iter(requests(range(100))),
        TargetSpec(2, constraints=[Constraint("input_length", "mean", 1000)]),
        reservoir_size=10,
    )
    assert result.status == "search_exhausted"
    assert result.diagnostics["candidate_population"] == 100


def test_seed_changes_valid_realizations():
    units = requests([1] * 12)
    results = [
        solve(units, TargetSpec(3, seed=seed, constraints=[Constraint("input_length", "mean", 1)]))
        for seed in (101, 102, 103)
    ]
    assert all(result.status == "satisfied" for result in results)
    assert len({tuple(sorted(result.counts)) for result in results}) == 3


def test_quantile_large_integer_no_relative_acceptance_slack():
    units = requests([10**12 + 1])
    result = evaluate_constraint(
        units, {"0": 1}, Constraint("input_length", "quantile", 10**12, p=0.5)
    )
    assert result.status == "violated"


@pytest.mark.parametrize("target", range(11))
def test_small_solver_matches_independent_bruteforce(target):
    values = [0, 2, 3, 7, 10]
    feasible = [
        indices
        for indices in itertools.combinations(range(5), 3)
        if sum(values[i] for i in indices) == 3 * target
    ]
    result = solve(
        requests(values), TargetSpec(3, constraints=[Constraint("input_length", "mean", target)])
    )
    assert (result.status == "satisfied") == bool(feasible)
    if not feasible:
        assert result.status == "proven_infeasible"


def test_target_roundtrip_and_invalid_tolerance():
    spec = TargetSpec(
        5, constraints=[Constraint("input_length", "mean", 10, relative_tolerance=0.1)]
    )
    assert TargetSpec.from_dict(spec.to_dict()).to_dict() == spec.to_dict()
    invalid = solve(
        requests([0]),
        {
            "count": 1,
            "constraints": [
                {
                    "feature": "input_length",
                    "estimator": "mean",
                    "target": 0,
                    "relative_tolerance": 0.1,
                }
            ],
        },
    )
    assert invalid.status == "invalid_spec"


def test_validation_rejects_unknown_source_id():
    assert validate_selection(requests([1]), {"wrong": 1}, TargetSpec(1)).status == "invalid_spec"

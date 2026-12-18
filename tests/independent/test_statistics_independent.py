"""Independent statistical oracles based on standard-library arithmetic."""

import itertools
import json
import math
import random
import statistics as std
from collections import Counter
from fractions import Fraction
from pathlib import Path

import pytest

from agentgen import statistics as tested
from agentgen.sampling import (
    evaluate_constraint,
    random_sample,
    solve,
    solve_streaming,
    stratified_sample,
    validate_selection,
)
from agentgen.targets import Constraint, SamplingUnit, TargetSpec

ROOT = Path(__file__).resolve().parents[2]
CASES = {
    x["id"]: x
    for x in json.loads((ROOT / "tests/fixtures/reference_cases.json").read_text())["cases"]
}


def q(values, p):
    if not values:
        return None
    return sorted(values)[max(1, math.ceil(Fraction(str(p)) * len(values))) - 1]


def units(values):
    return [
        SamplingUnit(str(i), [{"id": str(i), "input_length": value}])
        for i, value in enumerate(values)
    ]


def expanded(population, counts):
    return [
        row for unit in population for _ in range(counts.get(unit.id, 0)) for row in unit.records
    ]


def test_reference_quantile_vector_independent_arithmetic():
    values = CASES["quantile_ties"]["values"]
    expected = CASES["quantile_ties"]["expected"]
    assert std.mean(values) == pytest.approx(expected["mean"])
    assert std.pvariance(values) == pytest.approx(expected["population_variance"])
    actual = tested.describe(values)
    assert actual["variance"] == pytest.approx(
        float(
            sum((Fraction(x) - Fraction(sum(values), len(values))) ** 2 for x in values)
            / len(values)
        )
    )
    for p in [0, 0.5, 0.9, 0.95, 0.99, 1]:
        assert tested.nearest_rank(values, p) == q(values, p)
    assert tested.ecdf(values, [0, 5]) == [
        sum(x <= t for x in values) / len(values) for t in [0, 5]
    ]
    assert tested.ecdf(values, [5], strict=True) == [sum(x < 5 for x in values) / len(values)]


@pytest.mark.parametrize("seed", range(5))
def test_random_descriptive_oracles(seed):
    rng = random.Random(91817 + seed)
    for _ in range(40):
        values = [rng.choice([None, 0, 0, 1, 7, 1000, 10**9]) for _ in range(rng.randrange(0, 30))]
        valid = [x for x in values if x is not None]
        actual = tested.describe(values)
        assert actual["valid_count"] == len(valid)
        assert actual["missing_count"] == len(values) - len(valid)
        assert actual["mean"] == pytest.approx(std.mean(valid)) if valid else actual["mean"] is None
        if valid:
            assert actual["variance"] == pytest.approx(std.pvariance(valid), rel=1e-12, abs=1e-12)
        for p in [0.5, 0.9, 0.95, 0.99]:
            assert actual["quantiles"][str(p)] == q(valid, p)


def test_weighted_inverse_cdf_and_weight_scaling():
    values = [0, 7, 9, 100]
    weights = [0, 3, 5, 2]
    exploded = [v for v, w in zip(values, weights) for _ in range(w)]
    for p in [0, 0.1, 0.3, 0.30001, 0.8, 0.99, 1]:
        assert tested.weighted_quantile(values, weights, p) == q(exploded, p)
        assert tested.weighted_quantile(values, [w * 19 for w in weights], p) == q(exploded, p)


def test_histogram_mass_and_joint_dependence():
    values = [-5, 0, 2, 5, 10, 11, None]
    report = tested.histogram(values, [0, 5, 10])
    assert report["counts"] == [2, 2]
    assert report["underflow"] == report["overflow"] == 1
    assert sum(report["counts"]) + report["underflow"] + report["overflow"] == 6
    case = CASES["joint_dependence"]
    left, right = case["left"], case["right"]
    assert tested.distribution_distance([x for x, y in left], [x for x, y in right])["ks"] == 0
    for points, expected in [(left, 1), (right, -1)]:
        assert tested.correlation([x for x, y in points], [y for x, y in points]) == expected
        joint = tested.joint_histogram(
            [{"x": x, "y": y} for x, y in points], ["x", "y"], [[0, 5, 10], [0, 5, 10]]
        )
        assert joint["counts"] == ([[2, 0], [0, 2]] if expected == 1 else [[0, 2], [2, 0]])
    assert tested.correlation([1, 1], [2, 3]) is None


def test_exact_ks_wasserstein_on_union_support():
    rng = random.Random(99201)
    for _ in range(50):
        a = [rng.randrange(-5, 20) for _ in range(rng.randrange(1, 15))]
        b = [rng.randrange(-5, 20) for _ in range(rng.randrange(1, 15))]
        support = sorted(set(a + b))
        delta = [
            abs(Fraction(sum(x <= t for x in a), len(a)) - Fraction(sum(x <= t for x in b), len(b)))
            for t in support
        ]
        actual = tested.distribution_distance(a, b)
        assert actual["ks"] == pytest.approx(float(max(delta)))
        assert actual["w1"] == pytest.approx(
            float(sum(d * (right - left) for d, left, right in zip(delta, support, support[1:])))
        )


def test_mixed_units_missing_and_conditional_oracle():
    population = [
        SamplingUnit(
            "A",
            [
                {
                    "id": "a1",
                    "session_id": "A",
                    "turn_id": "t1",
                    "input_length": 100,
                    "output_length": 10,
                    "task": "chat",
                },
                {
                    "id": "a2",
                    "session_id": "A",
                    "turn_id": "t2",
                    "input_length": 300,
                    "output_length": 30,
                    "task": "chat",
                },
            ],
        ),
        SamplingUnit(
            "B",
            [
                {
                    "id": "b1",
                    "session_id": "B",
                    "turn_id": "t3",
                    "input_length": 700,
                    "output_length": 70,
                    "task": "agent",
                }
            ],
        ),
    ]
    for unit, expected in [
        ("request", 1 / 3),
        ("turn", 1 / 3),
        ("session", 1 / 2),
        ("input_token", 7 / 11),
        ("output_token", 7 / 11),
    ]:
        result = evaluate_constraint(
            population,
            {"A": 1, "B": 1},
            Constraint("task", "proportion", expected, unit=unit, options={"value": "agent"}),
        )
        assert result.status == "satisfied"
        assert result.observed == expected
    missing = [
        SamplingUnit(
            "M",
            [
                {"id": "1", "output_length": 0, "task": "chat", "provenance": "observed"},
                {"id": "2", "output_length": None, "task": None, "provenance": "unknown"},
                {"id": "3", "output_length": 6, "task": "chat", "provenance": "sampled"},
            ],
        )
    ]
    check = evaluate_constraint(
        missing, {"M": 1}, Constraint("output_length", "mean", 3, min_coverage=2 / 3)
    )
    assert check.observed == 3 and check.coverage == 2 / 3
    assert check.details["provenance_counts"] == {"observed": 1, "unknown": 1, "sampled": 1}
    absent = evaluate_constraint(
        missing, {"M": 1}, Constraint("output_length", "mean", 0, condition={"task": "agent"})
    )
    assert absent.status == "unavailable" and absent.observed is None
    assert absent.details["condition_unknown_count"] == 1


def test_reference_finite_selection_by_exhaustive_oracle():
    source = CASES["finite_selection"]["sessions"]
    pop = [
        SamplingUnit(
            s["id"],
            [
                {
                    "id": f"{s['id']}:{i}",
                    "session_id": s["id"],
                    "input_length": x,
                    "output_length": y,
                    "source": s["source"],
                }
                for i, (x, y) in enumerate(zip(s["isl"], s["osl"]))
            ],
        )
        for s in source
    ]
    feasible = []
    for subset in itertools.combinations(pop, 2):
        rows = [row for u in subset for row in u.records]
        xs = [r["input_length"] for r in rows]
        if (
            sum(xs) == 35 * len(xs)
            and q(xs, 0.5) == 30
            and sum(r["source"] == "Y" for r in rows) * 2 == len(rows)
        ):
            feasible.append({u.id: 1 for u in subset})
    assert feasible == [{"A": 1, "B": 1}]
    spec = TargetSpec(
        2,
        sampling_unit="session",
        constraints=[
            Constraint("input_length", "mean", 35),
            Constraint("input_length", "quantile", 30, p=0.5),
            Constraint("source", "proportion", 0.5, options={"value": "Y"}),
        ],
    )
    assert solve(pop, spec).counts == feasible[0]


@pytest.mark.parametrize("case", range(30))
def test_unpublished_joint_conditional_variable_size_milp_profiles(case):
    rng = random.Random(662109 + case)
    pop = []
    for i in range(8):
        source = "A" if i < 4 else "B"
        rows = [
            {
                "id": f"{i}:{j}",
                "session_id": str(i),
                "input_length": rng.choice([0, 2, 4, 6, 8, 10]),
                "output_length": rng.choice([0, 1, 2, 3]),
                "source": source,
            }
            for j in range(rng.randrange(1, 5))
        ]
        pop.append(SamplingUnit(str(i), rows))
    selected = [pop[0], pop[5], pop[rng.choice([1, 2, 3, 6, 7])]]
    holdout = [r for u in selected for r in u.records]
    x = [r["input_length"] for r in holdout]
    conditional = [r["output_length"] for r in holdout if r["source"] == "A"]
    n = len(x)
    mean = sum(x) / n
    quantile = q(x, 0.95)
    cdf = sum(v <= 4 for v in x) / n
    mix = sum(r["source"] == "A" for r in holdout) / n
    cs = [
        Constraint("input_length", "mean", mean, absolute_tolerance=1e-12),
        Constraint("input_length", "quantile", quantile, p=0.95),
        Constraint("input_length", "cdf", cdf, options={"threshold": 4}, absolute_tolerance=1e-12),
        Constraint("source", "proportion", mix, options={"value": "A"}, absolute_tolerance=1e-12),
        Constraint(
            "output_length",
            "mean",
            sum(conditional) / len(conditional),
            condition={"source": "A"},
            absolute_tolerance=1e-12,
        ),
    ]
    spec = TargetSpec(
        3, sampling_unit="session", constraints=cs, candidate_budget=1, seed=case, time_limit_s=5
    )
    result = solve(pop, spec)
    assert result.status == "satisfied", result.to_dict()
    assert result.diagnostics["method"] == "scipy.optimize.milp/HiGHS"
    actual = expanded(pop, result.counts)
    values = [r["input_length"] for r in actual]
    cond = [r["output_length"] for r in actual if r["source"] == "A"]
    assert sum(result.counts.values()) == 3
    assert std.mean(values) == pytest.approx(mean, abs=1e-9)
    assert q(values, 0.95) == quantile
    assert sum(v <= 4 for v in values) / len(values) == pytest.approx(cdf, abs=1e-9)
    assert sum(r["source"] == "A" for r in actual) / len(actual) == pytest.approx(mix, abs=1e-9)
    assert std.mean(cond) == pytest.approx(std.mean(conditional), abs=1e-9)
    assert all(actual.count(row) == 1 for row in actual)


def test_hard_soft_diversity_and_failure_classes():
    pop = units([0, 10, 20, 40])
    hardsoft = solve(
        pop,
        TargetSpec(
            2,
            constraints=[
                Constraint("input_length", "mean", 5),
                Constraint("input_length", "mean", 40, hard=False, weight=1000),
            ],
        ),
    )
    assert hardsoft.status == "satisfied"
    assert hardsoft.constraint_results[1].signed_error == -35
    assert hardsoft.constraint_results[1].violation == 35
    assert (
        solve(pop, TargetSpec(2, constraints=[Constraint("input_length", "mean", 100)])).status
        == "proven_infeasible"
    )
    assert solve(pop, TargetSpec(2, time_limit_s=0)).status == "search_exhausted"
    assert solve([], TargetSpec(1)).status == "unavailable"
    ess = validate_selection(pop, {"0": 2, "1": 1, "2": 1}, TargetSpec(4, with_replacement=True))
    assert ess.diagnostics["weight_ess"] == pytest.approx(16 / 6)
    assert ess.diagnostics["duplicate_fraction_occurrences_beyond_first"] == 0.25
    assert ess.diagnostics["max_weight"] == 0.5
    assert (
        validate_selection(
            pop, {"0": 2, "1": 1, "2": 1}, TargetSpec(4, with_replacement=True, ess_floor=3)
        ).status
        == "violated"
    )
    sample = solve_streaming(
        iter(pop),
        TargetSpec(1, constraints=[Constraint("input_length", "mean", 40)]),
        reservoir_size=1,
    )
    assert sample.status in {"satisfied", "search_exhausted"}


def test_reference_count_gcd_and_duplicate_policies():
    pop = [
        SamplingUnit("A", [{"id": "a1"}, {"id": "a2"}]),
        SamplingUnit("B", [{"id": f"b{i}"} for i in range(4)]),
    ]
    outcome = solve(
        pop, TargetSpec(3, sampling_unit="session", count_unit="request", with_replacement=True)
    )
    assert outcome.status == "proven_infeasible" and outcome.diagnostics["gcd"] == 2
    overlap = [
        SamplingUnit("A", [{"id": "same", "input_length": 1}]),
        SamplingUnit("B", [{"id": "same", "input_length": 1}]),
    ]
    assert solve(overlap, TargetSpec(2)).status == "proven_infeasible"
    assert solve(overlap, TargetSpec(2, allow_overlap=True)).status == "satisfied"


def test_random_and_stratified_samples_determinism():
    pop = [
        SamplingUnit(str(i), [{"id": str(i), "input_length": i, "source": "A" if i < 5 else "B"}])
        for i in range(10)
    ]
    spec = TargetSpec(4, seed=808)
    a = random_sample(pop, spec)
    b = random_sample(pop, spec)
    assert a.status == b.status == "satisfied" and a.counts == b.counts
    s = stratified_sample(pop, spec, field="source", quotas={"A": 1, "B": 3})
    assert s.status == "satisfied"
    assert Counter(r["source"] for r in expanded(pop, s.counts)) == {"A": 1, "B": 3}


def test_nan_threshold_is_rejected_not_a_satisfied_probability_constraint():
    result = solve(
        units([1, 2]),
        TargetSpec(
            2,
            constraints=[Constraint("input_length", "cdf", 0, options={"threshold": float("nan")})],
        ),
    )
    assert result.status == "invalid_spec", result.to_dict()


def test_malformed_pearson_dimensions_return_invalid_spec():
    result = solve(
        units([1, 2]),
        TargetSpec(
            2,
            constraints=[Constraint("pair", "pearson", 1, options={"features": ["input_length"]})],
        ),
    )
    assert result.status == "invalid_spec", result.to_dict()


@pytest.mark.parametrize(
    "weight_unit,length_field", [("input_token", "input_length"), ("output_token", "output_length")]
)
def test_observed_only_token_weight_constraint_rejects_synthetic_denominator(
    weight_unit, length_field
):
    pop = [
        SamplingUnit(
            "a",
            [
                {
                    "id": "a",
                    length_field: 10,
                    "task": "chat",
                    "provenance": {"task": "observed", length_field: "observed"},
                }
            ],
        ),
        SamplingUnit(
            "b",
            [
                {
                    "id": "b",
                    length_field: 90,
                    "task": "agent",
                    "provenance": {"task": "observed", length_field: "synthetic"},
                }
            ],
        ),
    ]
    c = Constraint(
        "task",
        "proportion",
        0.9,
        unit=weight_unit,
        allowed_provenance=["observed"],
        options={"value": "agent"},
    )
    result = evaluate_constraint(pop, {"a": 1, "b": 1}, c)
    # The statistic consumes both the category and the token-count weight.
    # Complete observed-only coverage is unavailable when a weight is synthetic.
    assert result.status == "unavailable", result.to_dict()
    assert result.valid_count == 1 and result.coverage == 0.5


def test_nan_ecdf_knot_is_invalid_not_a_satisfied_real_probability():
    result = solve(
        units([1, 2]),
        TargetSpec(
            2,
            constraints=[
                Constraint("input_length", "ecdf", [0], options={"knots": [float("nan")]})
            ],
        ),
    )
    assert result.status == "invalid_spec", result.to_dict()


@pytest.mark.parametrize("case", range(10))
def test_variance_without_fixed_mean_exhaustive(case):
    rng = random.Random(52114 + case)
    values = [rng.randrange(10) for _ in range(7)]
    holdout = rng.sample(values, 3)
    variance = std.pvariance(holdout)
    feasible = {
        tuple(sorted(combo))
        for combo in itertools.combinations(range(7), 3)
        if abs(std.pvariance(values[i] for i in combo) - variance) < 1e-10
    }
    result = solve(
        units(values),
        TargetSpec(
            3,
            constraints=[
                Constraint("input_length", "variance", variance, absolute_tolerance=1e-10)
            ],
        ),
    )
    assert result.status == "satisfied"
    assert tuple(sorted(int(k) for k in result.counts)) in feasible


def test_ecdf_joint_positive_preserves_pairs():
    pairs = [(1, 1), (1, 1), (9, 9), (9, 9), (1, 9), (9, 1)]
    pop = [SamplingUnit(str(i), [{"id": str(i), "x": x, "y": y}]) for i, (x, y) in enumerate(pairs)]
    spec = TargetSpec(
        4,
        constraints=[
            Constraint("x", "ecdf", [0.5, 1], options={"knots": [5, 9]}),
            Constraint(
                "xy",
                "joint_histogram",
                [0.5, 0, 0, 0.5],
                options={"features": ["x", "y"], "edges": [[0, 5, 10], [0, 5, 10]]},
            ),
        ],
    )
    result = solve(pop, spec)
    assert result.status == "satisfied"
    assert Counter(pairs[int(k)] for k, v in result.counts.items() for _ in range(v)) == {
        (1, 1): 2,
        (9, 9): 2,
    }


@pytest.mark.parametrize(
    "grain,expected",
    [
        ("request", {"r0": {"r0"}, "r1": {"r1"}, "r2": {"r2"}, "r3": {"r3"}}),
        ("turn", {"t0": {"r0", "r1"}, "t1": {"r2", "r3"}}),
        ("session", {"s0": {"r0", "r1"}, "s1": {"r2", "r3"}}),
        ("group", {"g": {"r0", "r1", "r2", "r3"}}),
        ("window", {"window:0:5": {"r0", "r1"}, "window:10:15": {"r2", "r3"}}),
    ],
)
def test_all_five_grains_match_independent_membership(grain, expected):
    from agentgen.schema import CorpusData, Event, Request, Session, Turn
    from agentgen.selection import units_from_data

    requests = [
        Request(
            id=f"r{i}",
            session_id=f"s{i // 2}",
            turn_id=f"t{i // 2}",
            event_id=f"e{i}",
            group_id="g",
            input_length=i + 1,
            output_length=1,
            observed_arrival_us=[0, 1, 10, 11][i],
        )
        for i in range(4)
    ]
    data = CorpusData(
        requests=requests,
        sessions=[Session(id=f"s{i}", turn_ids=[f"t{i}"], group_id="g") for i in range(2)],
        turns=[
            Turn(
                id=f"t{i}",
                session_id=f"s{i}",
                event_ids=[f"e{2 * i}", f"e{2 * i + 1}"],
                root_ids=[f"e{2 * i}", f"e{2 * i + 1}"],
                sink_ids=[f"e{2 * i}", f"e{2 * i + 1}"],
            )
            for i in range(2)
        ],
        events=[
            Event(
                id=f"e{i}",
                type="llm_request",
                session_id=f"s{i // 2}",
                turn_id=f"t{i // 2}",
                request_id=f"r{i}",
            )
            for i in range(4)
        ],
    )
    candidates = units_from_data(data, grain, **({"window_us": 5} if grain == "window" else {}))
    assert {u.id: {r["id"] for r in u.records} for u in candidates} == expected
    sample = solve(candidates, TargetSpec(1, sampling_unit=grain, seed=31))
    assert sample.status == "satisfied"
    assert len(sample.counts) == 1 and next(iter(sample.counts)) in expected


def test_closure_and_reject_are_explicit():
    from agentgen.errors import AgentGenError
    from agentgen.schema import CorpusData, Edge, Event, Request
    from agentgen.selection import units_from_data

    data = CorpusData(
        requests=[Request(id="a", event_id="ea"), Request(id="b", event_id="eb")],
        events=[
            Event(id="ea", type="llm_request", request_id="a"),
            Event(id="eb", type="llm_request", request_id="b"),
        ],
        edges=[Edge(src="ea", dst="eb")],
    )
    closed = units_from_data(data, "request")
    assert {x.id: {r["id"] for r in x.records} for x in closed} == {"a": {"a"}, "b": {"a", "b"}}
    assert closed[1].metadata["closure_added_request_ids"] == ["a"]
    with pytest.raises(AgentGenError):
        units_from_data(data, "request", dependency_policy="reject")

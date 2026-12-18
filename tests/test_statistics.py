import json
import math
from pathlib import Path

import numpy as np
import pytest

from agentgen.statistics import (
    correlation,
    describe,
    distribution_distance,
    diversity,
    ecdf,
    energy_distance,
    histogram,
    joint_histogram,
    matches,
    nearest_rank,
    summarize_records,
    weighted_quantile,
)

CASES = {
    c["id"]: c
    for c in json.loads(
        (Path(__file__).parents[1] / "tests/fixtures/reference_cases.json").read_text()
    )["cases"]
}


def test_quantile_ties_oracle():
    case = CASES["quantile_ties"]
    actual = describe(case["values"])
    assert actual["mean"] == pytest.approx(case["expected"]["mean"], rel=1e-12)
    assert actual["variance"] == pytest.approx(case["expected"]["population_variance"], rel=1e-12)
    for p in (0.5, 0.9, 0.95, 0.99):
        assert nearest_rank(case["values"], p) == case["expected"][f"p{round(p * 100)}"]
    assert ecdf(case["values"], [0, 5]) == pytest.approx([1 / 6, 4 / 6])
    assert ecdf(case["values"], [5], strict=True) == pytest.approx([1 / 6])


def test_missing_vs_zero_oracle():
    case = CASES["missing_vs_zero"]
    report = summarize_records(case["rows"], ["osl"])
    assert report["features"]["osl"]["mean"] == 3
    assert report["features"]["osl"]["valid_count"] == 2
    assert report["features"]["osl"]["provenance_counts"] == {
        "observed": 1,
        "unknown": 1,
        "sampled": 1,
    }
    empty = summarize_records(case["rows"], ["osl"], condition={"task": "agent"})
    assert empty["features"]["osl"]["mean"] is None
    assert empty["condition_unknown_count"] == 1


def test_joint_dependence_oracle():
    case = CASES["joint_dependence"]
    left, right = np.array(case["left"]), np.array(case["right"])
    for axis in (0, 1):
        assert distribution_distance(left[:, axis], right[:, axis])["ks"] == 0
        assert distribution_distance(left[:, axis], right[:, axis])["w1"] == 0
    assert correlation(left[:, 0], left[:, 1]) == 1
    assert correlation(right[:, 0], right[:, 1]) == -1
    records = [{"isl": a, "osl": b} for a, b in case["left"]]
    hist = joint_histogram(records, ["isl", "osl"], [[0, 5, 10], [0, 5, 10]])
    assert hist["counts"] == [[2, 0], [0, 2]]


def test_distribution_distance_oracle():
    case = CASES["distribution_distance"]
    assert distribution_distance(case["a"], case["b"])["ks"] == case["expected"]["ks"]
    assert distribution_distance(case["a"], case["b"])["w1"] == case["expected"]["w1"]


def test_diversity_oracle():
    case = CASES["weight_concentration"]
    actual = diversity(case["normalized_weights"], case["occurrence_source_ids"])
    for name, value in case["expected"].items():
        assert actual[name] == pytest.approx(value)


def test_large_offset_variance_is_stable():
    assert describe([10**12 - 1, 10**12, 10**12 + 1])["variance"] == pytest.approx(2 / 3)


def test_histogram_reports_all_mass_and_boundary():
    result = histogram([-2, 0, 1, 2, 3, None], [0, 1, 2])
    assert result["counts"] == [1, 2]
    assert result["underflow"] == 1
    assert result["overflow"] == 1
    assert sum(result["counts"]) + result["underflow"] + result["overflow"] == 5
    assert result["coverage"] == 5 / 6


def test_empty_and_zero_variance_are_not_fabricated():
    assert describe([])["mean"] is None
    assert describe([0, 0])["cv"] is None
    assert correlation([1, 1], [1, 2]) is None
    assert distribution_distance([], [1])["ks"] is None


def test_weighted_quantile_inverse_ecdf():
    assert weighted_quantile([1, 3, 9], [1, 2, 1], 0.5) == 3
    assert weighted_quantile([1, 3, 9], [1, 2, 1], 0.75) == 3
    assert weighted_quantile([1, 3, 9], [0, 0, 0], 0.5) is None
    assert nearest_rank(list(range(1, 101)), 0.07) == 7


def test_condition_missing_and_explicit_exists():
    assert matches({"task": None}, {"task": {"ne": "agent"}}) is None
    assert matches({"task": None}, {"task": {"exists": False}}) is True
    assert matches({"x": 5}, {"x": {"ge": 3, "lt": 10}}) is True


def test_energy_distance_multivariate_and_sampling():
    left = [[0, 0], [1, 1]]
    assert energy_distance(left, left)["distance"] == pytest.approx(0, abs=1e-12)
    actual = energy_distance([[0]], [[2]])
    assert actual["distance"] == 2
    report = energy_distance(
        [[i, i] for i in range(20)], [[i, -i] for i in range(20)], max_points=10, seed=42
    )
    assert report["approximate"] is True
    assert report == energy_distance(
        [[i, i] for i in range(20)], [[i, -i] for i in range(20)], max_points=10, seed=42
    )


@pytest.mark.parametrize("p", [-0.1, 1.1, math.nan])
def test_invalid_quantile_probability(p):
    with pytest.raises(ValueError):
        nearest_rank([1], p)

"""Independent finite-population oracles for statistical constraints."""

import math
import random
from fractions import Fraction

import pytest

from agentgen.artifact import Artifact
from agentgen.construction import construct
from agentgen.corpus import Corpus
from agentgen.sampling import evaluate_constraint, solve
from agentgen.schema import CorpusData, DatasetRevision, Provenance, Request
from agentgen.targets import Constraint, SamplingUnit, TargetSpec


@pytest.mark.parametrize("side", ["input", "output"])
@pytest.mark.parametrize("seed", range(12))
def test_conditional_weighted_population_against_fraction_oracle(side, seed):
    rng = random.Random(934100 + seed)
    length = side + "_length"
    rows = []
    units = []
    copies = {}
    states = ["observed", "derived", "inferred", "sampled", "synthetic", "unknown"]
    for i in range(20):
        row = {
            "id": str(i),
            "task": rng.choice(["agent", "chat", None]),
            length: rng.choice([None, 0, 1, 7, 20, -1]),
            "domain": rng.choice(["included", "excluded", None]),
            "provenance": {"task": rng.choice(states), length: rng.choice(states)},
        }
        rows.append(row)
        units.append(SamplingUnit(str(i), [row]))
        copies[str(i)] = rng.randrange(4)
    # An observed, positive-weight conditional row makes the oracle evaluable.
    rows[0].update(task="agent", domain="included", **{length: 5})
    rows[0]["provenance"] = {"task": "observed", length: "observed"}
    copies["0"] = 2
    eligible = valid = unknown = numerator = denominator = population = 0
    per_field = {"task": {}, length: {}}
    for row in rows:
        n = copies[row["id"]]
        population += n
        if row["domain"] is None:
            unknown += n
        if row["domain"] != "included":
            continue
        eligible += n
        for field, counts in per_field.items():
            state = row["provenance"][field]
            if n:
                counts[state] = counts.get(state, 0) + n
        qualified = all(row["provenance"][field] in {"observed", "derived"} for field in per_field)
        if not qualified or row["task"] is None or row[length] is None or row[length] < 0:
            continue
        valid += n
        denominator += row[length] * n
        numerator += row[length] * n * (row["task"] == "agent")
    expected = Fraction(numerator, denominator)
    c = Constraint(
        "task",
        "proportion",
        float(expected),
        unit=side + "_token",
        options={"value": "agent"},
        condition={"domain": "included"},
        allowed_provenance=["observed", "derived"],
        min_coverage=0,
    )
    result = evaluate_constraint(units, copies, c)
    assert result.status == "satisfied"
    assert result.observed == float(expected)
    assert (result.eligible_count, result.valid_count) == (eligible, valid)
    assert result.coverage == float(Fraction(valid, eligible))
    assert result.details["denominator_weight"] == denominator
    assert result.details["condition_unknown_count"] == unknown
    assert result.details["population_count"] == population
    assert result.details["provenance_by_feature"] == per_field
    c.min_coverage = 1
    assert evaluate_constraint(units, copies, c).status == (
        "satisfied" if eligible == valid else "unavailable"
    )


@pytest.mark.parametrize("side", ["input", "output"])
def test_same_value_and_weight_feature_for_proportion(side):
    length = side + "_length"
    units = [
        SamplingUnit("a", [{"id": "a", length: 10, "provenance": {"default": "observed"}}]),
        SamplingUnit("b", [{"id": "b", length: 30, "provenance": {"*": "observed"}}]),
        SamplingUnit(
            "c", [{"id": "c", length: 50, "provenance": {"*": "observed", length: "inferred"}}]
        ),
    ]
    c = Constraint(
        length,
        "proportion",
        float(Fraction(90, 110)),
        unit=side + "_token",
        options={"value": 30},
        allowed_provenance=["observed"],
        min_coverage=5 / 6,
    )
    result = evaluate_constraint(units, {"a": 2, "b": 3, "c": 1}, c)
    assert result.status == "satisfied"
    assert result.observed == float(Fraction(90, 110))
    assert result.valid_count == 5 and result.eligible_count == 6
    assert result.details["denominator_weight"] == 110
    assert result.details["provenance_by_feature"] == {length: {"observed": 5, "inferred": 1}}


@pytest.mark.parametrize("side", ["input", "output"])
def test_planned_weight_source_is_rechecked_in_final_portable_artifact(tmp_path, side):
    dataset = DatasetRevision(
        id="d",
        revision="review-1",
        adapter="review-fixture",
        adapter_version="1",
        source_url="local-controlled-fixture",
        license="CC0",
        redistribution_allowed=True,
    )
    rows = []
    for ident, task, planned, state in [
        ("a", "chat", 10, "observed"),
        ("b", "agent", 90, "synthetic"),
    ]:
        rows.append(
            Request(
                id=ident,
                dataset_id="d",
                input_length=10,
                output_length=10,
                task=task,
                **{f"planned_{side}_length": planned},
                provenance={
                    "*": Provenance(state="observed"),
                    f"planned_{side}_length": Provenance(state=state),
                },
            )
        )
    corpus = Corpus.write(tmp_path / "corpus", CorpusData(datasets=[dataset], requests=rows))
    c = Constraint(
        "task",
        "proportion",
        0,
        unit=side + "_token",
        options={"value": "agent"},
        allowed_provenance=["observed"],
        min_coverage=0.5,
    )
    spec = {
        "sources": [str(corpus.path)],
        "kind": "portable",
        "target": TargetSpec(2, constraints=[c], seed=934150).to_dict(),
    }
    result = construct(spec, tmp_path / "portable")
    assert result["status"] == "satisfied"
    artifact = Artifact(tmp_path / "portable")
    check = artifact.validate_targets()["constraints"][0]
    assert check["observed"] == 0
    assert check["valid_count"] == 1 and check["eligible_count"] == 2 and check["coverage"] == 0.5
    assert check["details"]["denominator_weight"] == 10
    assert check["details"]["provenance_by_feature"][side + "_length"] == {
        "observed": 1,
        "synthetic": 1,
    }
    c.min_coverage = 1
    spec["target"] = TargetSpec(2, constraints=[c]).to_dict()
    rejected = construct(spec, tmp_path / "rejected")
    assert rejected["status"] == "proven_infeasible"
    assert not (tmp_path / "rejected").exists()


@pytest.mark.parametrize("position", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("estimator", ["cdf", "tail", "ecdf"])
def test_invalid_probability_location_rejected_even_without_population_or_search(
    position, estimator
):
    c = Constraint(
        "input_length",
        estimator,
        [0] if estimator == "ecdf" else 0,
        options={"knots": [position]} if estimator == "ecdf" else {"threshold": position},
        hard=False,
    )
    spec = TargetSpec(1, constraints=[c], time_limit_s=0)
    assert solve([], spec).status == "invalid_spec"
    assert (
        solve([SamplingUnit("a", [{"id": "a", "input_length": 1}])], spec).status == "invalid_spec"
    )
    with pytest.raises(ValueError):
        Constraint.from_dict(c.to_dict())


def test_histogram_infinite_ends_cover_all_finite_data():
    units = [
        SamplingUnit(str(i), [{"id": str(i), "value": v}]) for i, v in enumerate([-1000, 0, 1000])
    ]
    c = Constraint(
        "value", "histogram", [1 / 3, 2 / 3], options={"edges": [-math.inf, 0, math.inf]}
    )
    result = solve(units, TargetSpec(3, constraints=[c], candidate_budget=1))
    assert result.status == "satisfied"
    assert result.constraint_results[0].observed == [1 / 3, 2 / 3]


@pytest.mark.parametrize(
    "edges", [[-math.inf, math.inf, 1], [-math.inf, -math.inf, math.inf], [0, 0, 1]]
)
def test_malformed_histogram_edge_order_is_rejected_at_construction(edges):
    with pytest.raises(ValueError):
        Constraint("value", "histogram", [0.5, 0.5], options={"edges": edges})

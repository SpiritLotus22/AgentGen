"""Independent regressions for token-weight provenance and probability locations."""

import json
import math
import subprocess
import sys
from fractions import Fraction

import pytest
import yaml

from agentgen.artifact import Artifact
from agentgen.construction import construct
from agentgen.corpus import Corpus
from agentgen.sampling import evaluate_constraint, solve
from agentgen.schema import CorpusData, DatasetRevision, Provenance, Request
from agentgen.targets import Constraint, SamplingUnit, TargetSpec


def unit(ident, task, length, length_field, state="observed", **fields):
    row = {
        "id": ident,
        "task": task,
        length_field: length,
        "provenance": {"task": "observed", length_field: state},
        **fields,
    }
    return SamplingUnit(ident, [row])


@pytest.mark.parametrize(
    "measure,field", [("input_token", "input_length"), ("output_token", "output_length")]
)
@pytest.mark.parametrize("state", ["unknown", "inferred", "sampled", "synthetic", "not_applicable"])
def test_weight_origin_controls_conditional_coverage_and_denominator(measure, field, state):
    units = [
        unit("observed", "chat", 10, field, domain="selected"),
        unit("foreign", "agent", 90, field, state, domain="selected"),
        unit("excluded", "agent", 1000, field, domain="excluded"),
        unit("unknown-condition", "agent", 1000, field),
    ]
    counts = {"observed": 2, "foreign": 1, "excluded": 1, "unknown-condition": 1}
    constraint = Constraint(
        "task",
        "proportion",
        0,
        unit=measure,
        options={"value": "agent"},
        condition={"domain": "selected"},
        allowed_provenance=["observed"],
    )
    result = evaluate_constraint(units, counts, constraint)
    assert result.status == "unavailable"
    assert (result.eligible_count, result.valid_count) == (3, 2)
    assert result.coverage == float(Fraction(2, 3))
    assert result.observed == 0
    assert result.details["denominator_weight"] == 20
    assert result.details["population_count"] == 5
    assert result.details["condition_unknown_count"] == 1
    assert result.details["provenance_by_feature"] == {
        "task": {"observed": 3},
        field: {"observed": 2, state: 1},
    }
    assert result.details["provenance_counts"] == {"observed": 2, "mixed": 1}
    constraint.min_coverage = 2 / 3
    assert evaluate_constraint(units, counts, constraint).status == "satisfied"


@pytest.mark.parametrize("weight", [None, -1, math.nan, math.inf, True])
def test_missing_or_invalid_weight_never_counts_as_covered(weight):
    units = [unit("a", "chat", 10, "input_length"), unit("b", "agent", weight, "input_length")]
    result = evaluate_constraint(
        units,
        {"a": 1, "b": 1},
        Constraint(
            "task",
            "proportion",
            0,
            unit="input_token",
            options={"value": "agent"},
            allowed_provenance=["observed"],
        ),
    )
    assert result.status == "unavailable"
    assert result.valid_count == 1 and result.coverage == 0.5
    assert result.observed == 0 and result.details["denominator_weight"] == 10


def test_missing_weight_origin_is_unknown_and_explicit_wildcard_is_respected():
    a = unit("a", "chat", 10, "input_length")
    b = unit("b", "agent", 90, "input_length")
    del b.records[0]["provenance"]["input_length"]
    constraint = Constraint(
        "task",
        "proportion",
        0.9,
        unit="input_token",
        options={"value": "agent"},
        allowed_provenance=["observed"],
    )
    result = evaluate_constraint([a, b], {"a": 1, "b": 1}, constraint)
    assert result.status == "unavailable" and result.valid_count == 1
    assert result.details["provenance_by_feature"]["input_length"] == {"observed": 1, "unknown": 1}
    b.records[0]["provenance"]["*"] = "observed"
    assert evaluate_constraint([a, b], {"a": 1, "b": 1}, constraint).status == "satisfied"


def test_unrestricted_and_request_weight_statistics_keep_their_declared_populations():
    units = [
        unit("a", "chat", 10, "input_length"),
        unit("b", "agent", 90, "input_length", "synthetic"),
    ]
    tokens = evaluate_constraint(
        units,
        {"a": 1, "b": 1},
        Constraint("task", "proportion", 0.9, unit="input_token", options={"value": "agent"}),
    )
    assert tokens.status == "satisfied" and tokens.coverage == 1
    assert tokens.details["denominator_weight"] == 100
    requests = evaluate_constraint(
        units,
        {"a": 1, "b": 1},
        Constraint(
            "task", "proportion", 0.5, options={"value": "agent"}, allowed_provenance=["observed"]
        ),
    )
    assert requests.status == "satisfied" and requests.coverage == 1
    assert requests.details["provenance_by_feature"] == {"task": {"observed": 2}}


def test_weight_feature_also_used_as_value_has_one_provenance_count_per_request():
    units = [unit("a", "chat", 10, "input_length"), unit("b", "chat", 30, "input_length")]
    result = evaluate_constraint(
        units,
        {"a": 1, "b": 1},
        Constraint("input_length", "mean", 25, unit="input_token", allowed_provenance=["observed"]),
    )
    assert result.status == "satisfied"
    assert result.details["provenance_by_feature"] == {"input_length": {"observed": 2}}


def test_milp_uses_the_same_weight_eligibility_as_final_validation():
    units = [
        unit(
            str(i),
            "agent" if i % 2 else "chat",
            10,
            "input_length",
            "observed" if i < 20 else "synthetic",
        )
        for i in range(30)
    ]
    target = TargetSpec(
        10,
        min_unique=10,
        seed=2026121114,
        candidate_budget=1,
        constraints=[
            Constraint(
                "task",
                "proportion",
                0.5,
                unit="input_token",
                options={"value": "agent"},
                allowed_provenance=["observed"],
            )
        ],
    )
    result = solve(units, target)
    assert result.status == "satisfied", result.to_dict()
    selected = [
        units[int(ident)].records[0]
        for ident, copies in result.counts.items()
        for _ in range(copies)
    ]
    assert len(selected) == 10
    assert all(row["provenance"]["input_length"] == "observed" for row in selected)
    numerator = sum(row["input_length"] for row in selected if row["task"] == "agent")
    denominator = sum(row["input_length"] for row in selected)
    assert Fraction(numerator, denominator) == Fraction(1, 2)


def test_portable_construction_rejects_synthetic_denominator_and_can_declare_subset(tmp_path):
    dataset = DatasetRevision(
        id="d",
        revision="1",
        adapter="controlled-fixture",
        adapter_version="1",
        source_url="controlled-fixture",
        license="CC0",
        redistribution_allowed=True,
    )
    rows = [
        Request(
            id=ident,
            dataset_id="d",
            task=task,
            input_length=length,
            output_length=1,
            provenance={
                "task": Provenance(state="observed"),
                "input_length": Provenance(state=state),
            },
        )
        for ident, task, length, state in [
            ("a", "chat", 10, "observed"),
            ("b", "agent", 90, "synthetic"),
        ]
    ]
    corpus = Corpus.write(tmp_path / "corpus", CorpusData(datasets=[dataset], requests=rows))
    constraint = Constraint(
        "task",
        "proportion",
        0.9,
        unit="input_token",
        options={"value": "agent"},
        allowed_provenance=["observed"],
    )
    spec = {
        "sources": [str(corpus.path)],
        "kind": "portable",
        "target": TargetSpec(2, constraints=[constraint]).to_dict(),
    }
    rejected = construct(spec, tmp_path / "rejected")
    assert rejected["status"] == "proven_infeasible"
    assert not (tmp_path / "rejected").exists()
    constraint.target = 0
    constraint.min_coverage = 0.5
    spec["target"] = TargetSpec(2, constraints=[constraint]).to_dict()
    result = construct(spec, tmp_path / "subset")
    assert result["status"] == "satisfied"
    artifact = Artifact(tmp_path / "subset")
    assert len(artifact.load().requests) == 2
    validation = artifact.validate_targets()
    assert validation["status"] == "satisfied"
    checked = validation["constraints"][0]
    assert checked["valid_count"] == 1 and checked["coverage"] == 0.5
    assert checked["observed"] == 0 and checked["details"]["denominator_weight"] == 10


@pytest.mark.parametrize("estimator", ["cdf", "tail"])
@pytest.mark.parametrize("position", [math.nan, math.inf, -math.inf, True, "0"])
def test_invalid_probability_position_returns_invalid_spec_before_search(estimator, position):
    constraint = Constraint("input_length", estimator, 0, options={"threshold": position})
    units = [unit("a", "chat", 1, "input_length")]
    assert solve(units, TargetSpec(1, constraints=[constraint])).status == "invalid_spec"
    with pytest.raises(ValueError, match="finite real"):
        evaluate_constraint(units, {"a": 1}, constraint)


@pytest.mark.parametrize("knots", [[math.nan], [0, math.nan, 2], [math.inf], [-math.inf]])
def test_nonfinite_ecdf_knots_are_invalid_for_hard_and_soft_constraints(knots):
    for hard in (False, True):
        constraint = Constraint(
            "input_length", "ecdf", [0.5] * len(knots), options={"knots": knots}, hard=hard
        )
        result = solve(
            [unit("a", "chat", 1, "input_length")], TargetSpec(1, constraints=[constraint])
        )
        assert result.status == "invalid_spec"


@pytest.mark.parametrize("joint", [False, True])
def test_histogram_infinite_outer_edges_remain_valid_but_nan_does_not(joint):
    units = [unit(str(i), "chat", i, "input_length", output_length=i) for i in range(1, 5)]
    if joint:
        constraint = Constraint(
            "pair",
            "joint_histogram",
            [0.5, 0, 0, 0.5],
            options={
                "features": ["input_length", "output_length"],
                "edges": [[-math.inf, 2.5, math.inf]] * 2,
            },
        )
    else:
        constraint = Constraint(
            "input_length", "histogram", [0.5, 0.5], options={"edges": [-math.inf, 2.5, math.inf]}
        )
    assert solve(units, TargetSpec(4, constraints=[constraint])).status == "satisfied"
    constraint.options["edges"] = [[0, math.nan, 5]] * 2 if joint else [0, math.nan, 5]
    assert solve(units, TargetSpec(4, constraints=[constraint])).status == "invalid_spec"


@pytest.mark.parametrize("position", [math.nan, math.inf, -math.inf])
def test_cli_generate_and_dry_run_reject_nonfinite_positions(tmp_path, position):
    config = {
        "sources": [],
        "target": {
            "count": 1,
            "constraints": [
                {
                    "feature": "input_length",
                    "estimator": "cdf",
                    "target": 0,
                    "options": {"threshold": position},
                }
            ],
        },
    }
    path = tmp_path / "target.yaml"
    path.write_text(yaml.safe_dump(config))
    for extra in ([], ["--dry-run"]):
        process = subprocess.run(
            [
                sys.executable,
                "-m",
                "agentgen",
                "generate",
                str(path),
                str(tmp_path / "output"),
                *extra,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert process.returncode == 2, process.stderr
        assert json.loads(process.stdout)["status"] == "invalid_spec"
        assert "finite real" in json.loads(process.stdout)["message"]
    assert not (tmp_path / "output").exists()

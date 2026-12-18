"""A mutable Python target must satisfy the same contract as a parsed target."""

import pytest

from agentgen.sampling import evaluate_constraint, solve
from agentgen.targets import Constraint, SamplingUnit, TargetSpec


@pytest.mark.parametrize("mutation", ["reverse", "duplicate", "empty"])
@pytest.mark.parametrize("entry", ["solve", "evaluate"])
def test_mutated_ecdf_keeps_required_shape_and_order(mutation, entry):
    constraint = Constraint("input_length", "ecdf", [1, 1], options={"knots": [1, 2]})
    if mutation == "reverse":
        constraint.options["knots"] = [2, 1]
    elif mutation == "duplicate":
        constraint.options["knots"] = [1, 1]
    else:
        constraint.options["knots"] = []
        constraint.target = []
    # The JSON/mapping entry already rejects precisely this specification.
    with pytest.raises(ValueError):
        Constraint.from_dict(constraint.to_dict())
    units = [SamplingUnit("u", [{"id": "r", "input_length": 1}])]
    if entry == "solve":
        assert solve(units, TargetSpec(1, constraints=[constraint])).status == "invalid_spec"
    else:
        with pytest.raises(ValueError):
            evaluate_constraint(units, {"u": 1}, constraint)


@pytest.mark.parametrize("estimator", ["ecdf", "histogram", "joint_histogram"])
@pytest.mark.parametrize(
    "mutation", ["target_shape", "empty_positions", "position_order", "invalid_probability"]
)
@pytest.mark.parametrize("entry", ["solve", "evaluate"])
def test_mutable_distribution_vectors_revalidate_shape_order_and_mass(estimator, mutation, entry):
    if estimator == "ecdf":
        options = {"knots": [1, 2]}
        target = [0.5, 1]
    elif estimator == "histogram":
        options = {"edges": [0, 1.5, 3]}
        target = [0.5, 0.5]
    else:
        options = {"features": ["input_length", "output_length"], "edges": [[0, 1.5, 3], [0, 3]]}
        target = [0.5, 0.5]
    constraint = Constraint("input_length", estimator, target, options=options)
    if mutation == "target_shape":
        constraint.target.pop()
    elif mutation == "invalid_probability":
        constraint.target[0] = -0.1
    elif estimator == "ecdf":
        constraint.options["knots"] = [] if mutation == "empty_positions" else [2, 1]
    elif estimator == "histogram":
        constraint.options["edges"] = [] if mutation == "empty_positions" else [3, 1.5, 0]
    else:
        constraint.options["edges"][0] = [] if mutation == "empty_positions" else [3, 1.5, 0]
    with pytest.raises(ValueError):
        Constraint.from_dict(constraint.to_dict())
    units = [
        SamplingUnit(
            "u",
            [
                {"id": "r0", "input_length": 1, "output_length": 1},
                {"id": "r1", "input_length": 2, "output_length": 2},
            ],
        )
    ]
    if entry == "solve":
        assert solve(units, TargetSpec(1, constraints=[constraint])).status == "invalid_spec"
    else:
        with pytest.raises(ValueError):
            evaluate_constraint(units, {"u": 1}, constraint)


@pytest.mark.parametrize("joint", [False, True])
def test_mutable_valid_histogram_infinite_boundaries_remain_supported(joint):
    if joint:
        constraint = Constraint(
            "input_length",
            "joint_histogram",
            [0.5, 0.5],
            options={"features": ["input_length", "output_length"], "edges": [[0, 1.5, 3], [0, 3]]},
        )
        constraint.options["edges"] = [
            [float("-inf"), 1.5, float("inf")],
            [float("-inf"), float("inf")],
        ]
    else:
        constraint = Constraint(
            "input_length", "histogram", [0.5, 0.5], options={"edges": [0, 1.5, 3]}
        )
        constraint.options["edges"] = [float("-inf"), 1.5, float("inf")]
    units = [
        SamplingUnit(
            "u",
            [
                {"id": "r0", "input_length": 1, "output_length": 1},
                {"id": "r1", "input_length": 2, "output_length": 2},
            ],
        )
    ]
    result = solve(units, TargetSpec(1, constraints=[constraint]))
    assert result.status == "satisfied"
    assert result.constraint_results[0].observed == [0.5, 0.5]

import pytest

from agentgen.reconstruction import (
    derive_lengths,
    derive_think_times,
    empirical_impute,
    reconstruct_agent_structure,
)
from agentgen.schema import Block, CorpusData, Provenance, Request, Sequence, Session, Turn


def test_masked_length_recovered_without_confusing_zero_and_unknown():
    data = CorpusData(
        requests=[Request(id="r", input_sequence_id="i", output_sequence_id="o")],
        sequences=[
            Sequence(id="i", tokens=[1, 2, 3], representation="tokens"),
            Sequence(id="o", tokens=[], representation="tokens"),
        ],
    )
    result, report = derive_lengths(data)
    assert result.requests[0].input_length == 3
    assert result.requests[0].output_length == 0
    assert result.requests[0].provenance["output_length"].state == "derived"
    assert data.requests[0].output_length is None
    assert len(report["derived_sequences"]) == 2


def test_conditional_imputation_stays_in_group_and_marks_unknown():
    data = CorpusData(
        requests=[
            Request(
                id="d1",
                task="chat",
                output_length=0,
                provenance={"output_length": Provenance(state="observed")},
            ),
            Request(
                id="d2",
                task="agent",
                output_length=100,
                provenance={"output_length": Provenance(state="observed")},
            ),
            Request(id="t", task="chat"),
            Request(id="u"),
        ]
    )
    result, report = empirical_impute(
        data, table="requests", field="output_length", condition_fields=("task",), seed=91
    )
    assert result.requests[2].output_length == 0
    assert result.requests[2].provenance["output_length"].state == "sampled"
    assert result.requests[3].output_length is None
    assert report["status"] == "partial"
    assert report["unavailable"][0]["id"] == "u"


def test_explicit_metadata_reconstruction_and_no_timestamp_guessing():
    data = CorpusData(
        requests=[
            Request(
                id="a", metadata={"session_id": "s", "turn_id": "t", "dependency_request_ids": []}
            ),
            Request(
                id="b",
                metadata={"session_id": "s", "turn_id": "t", "dependency_request_ids": ["a"]},
            ),
        ]
    )
    result, report = reconstruct_agent_structure(data)
    assert len(result.sessions) == 1
    assert len(result.turns) == 1
    assert len(result.edges) == 1
    assert result.edges[0].provenance.state == "inferred"
    assert report["reconstructed_requests"] == 2
    data.requests[1].metadata.pop("dependency_request_ids")
    with pytest.raises(ValueError, match="unknown dependencies"):
        reconstruct_agent_structure(data)


def test_think_time_uses_completion_and_preserves_negative_anomaly():
    data = CorpusData(
        sessions=[Session(id="s", turn_ids=["a", "b", "c"])],
        turns=[
            Turn(id="a", session_id="s", observed_start_us=0, observed_end_us=10),
            Turn(id="b", session_id="s", observed_start_us=16, observed_end_us=20),
            Turn(id="c", session_id="s", observed_start_us=19, observed_end_us=30),
        ],
    )
    result, report = derive_think_times(data)
    assert result.turns[0].think_time_us == 6
    assert result.turns[1].think_time_us is None
    assert report["invalid_negative"] == [{"turn_id": "b", "raw_difference_us": -1}]


def test_lower_bound_block_coverage_does_not_become_exact_full_input():
    data = CorpusData(
        requests=[Request(id="r", input_sequence_id="s")],
        sequences=[
            Sequence(
                id="s",
                length=96,
                length_exact=False,
                representation="symbolic",
                blocks=[Block(identity=str(i), namespace="n", token_count=16) for i in range(6)],
            )
        ],
    )
    result, report = derive_lengths(data)
    assert not result.sequences[0].length_exact
    assert result.requests[0].input_length is None
    assert report["unresolved_sequences"] == ["s"]


@pytest.mark.parametrize("default_key", ["*", "default"])
def test_empirical_output_cannot_enter_observed_only_target(default_key):
    from agentgen.sampling import evaluate_constraint
    from agentgen.schema import request_features
    from agentgen.targets import Constraint, SamplingUnit

    data = CorpusData(
        requests=[
            Request(
                id="donor",
                task="chat",
                output_length=7,
                provenance={default_key: Provenance(state="observed")},
            ),
            Request(
                id="missing", task="chat", provenance={default_key: Provenance(state="observed")}
            ),
        ]
    )
    result, _ = empirical_impute(
        data, table="requests", field="output_length", condition_fields=("task",), seed=91
    )
    row = request_features(result.requests[1])
    assert row["output_length"] == 7
    assert row["provenance"]["output_length"]["state"] == "sampled"
    units = [SamplingUnit("u", [row])]
    observed = evaluate_constraint(
        units, {"u": 1}, Constraint("output_length", "mean", 7, allowed_provenance=["observed"])
    )
    sampled = evaluate_constraint(
        units, {"u": 1}, Constraint("output_length", "mean", 7, allowed_provenance=["sampled"])
    )
    assert observed.status == "unavailable" and observed.valid_count == 0
    assert sampled.status == "satisfied" and sampled.valid_count == 1

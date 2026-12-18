"""Independent checks for actual payload measurements and transformed lineage."""

import pytest

from agentgen.artifact import Artifact
from agentgen.reconstruction import derive_lengths, reconstruct_agent_structure
from agentgen.sampling import evaluate_constraint
from agentgen.schema import (
    Block,
    ContextRelation,
    CorpusData,
    Provenance,
    Request,
    Sequence,
    SequenceSpan,
    request_features,
)
from agentgen.targets import Constraint, SamplingUnit
from agentgen.transforms import inject_prefix, output_resize, suffix_resize


def observed():
    return Provenance(state="observed", source="original-row")


@pytest.mark.parametrize("side", ["input", "output"])
@pytest.mark.parametrize(
    "representation", ["symbolic", "length_only", "composite", "text", "messages"]
)
def test_exact_count_without_token_payload_does_not_create_actual_measurement(side, representation):
    parent = Sequence(id="parent", length=3, tokens=[11, 12, 13], tokenizer="T")
    options = {
        "symbolic": {
            "blocks": [Block(identity="b", namespace="n", token_count=2)],
            "unknown_tail_length": 1,
        },
        "length_only": {},
        "composite": {"parts": [SequenceSpan(sequence_id="parent", start=0, stop=3)]},
        "text": {"text": "abc"},
        "messages": {"messages": [{"role": "user", "content": "abc"}]},
    }[representation]
    sequence = Sequence(id="s", length=3, representation=representation, **options)
    request = Request(id="r", **{f"{side}_sequence_id": "s"}, provenance={"*": observed()})
    data = CorpusData(requests=[request], sequences=[sequence, parent])
    before = data.model_dump()
    result, _ = derive_lengths(data)
    row = result.requests[0]
    assert getattr(row, f"{side}_length") == 3
    assert getattr(row, f"actual_{side}_length") is None
    assert row.provenance[f"actual_{side}_length"].state == "unknown"
    assert row.provenance[f"{side}_length"].state == "derived"
    assert data.model_dump() == before


@pytest.mark.parametrize("side", ["input", "output"])
@pytest.mark.parametrize("tokens,expected", [([], 0), ([11, 12, 13], 3)])
@pytest.mark.parametrize("canonical_known", [False, True])
def test_actual_measurements_count_present_tokens_and_override_observed_default(
    side, tokens, expected, canonical_known
):
    request = Request(
        id="r",
        **{f"{side}_sequence_id": "s", f"{side}_length": expected if canonical_known else None},
        provenance={"default": observed(), f"actual_{side}_length": observed()},
    )
    data = CorpusData(
        requests=[request], sequences=[Sequence(id="s", tokens=tokens, tokenizer="T")]
    )
    result, _ = derive_lengths(data)
    row = result.requests[0]
    assert getattr(row, f"{side}_length") == expected
    assert getattr(row, f"actual_{side}_length") == expected
    assert row.provenance[f"actual_{side}_length"].state == "derived"
    assert row.provenance[f"actual_{side}_length"].inputs == ["s"]


def test_nested_composite_counts_do_not_materialize_payload():
    data = CorpusData(
        requests=[Request(id="r", input_sequence_id="outer")],
        sequences=[
            Sequence(
                id="outer", representation="composite", parts=[SequenceSpan(sequence_id="inner")]
            ),
            Sequence(
                id="inner",
                representation="composite",
                parts=[SequenceSpan(sequence_id="base", start=1, stop=3)],
            ),
            Sequence(id="base", tokens=[11, 12, 13], tokenizer="T"),
        ],
    )
    result, _ = derive_lengths(data)
    assert result.requests[0].input_length == 2
    assert result.requests[0].actual_input_length is None
    assert result.sequences[0].tokens is None


def test_existing_actual_measurement_is_preserved_when_only_missing_lengths_are_derived():
    data = CorpusData(
        requests=[
            Request(
                id="r",
                input_sequence_id="s",
                actual_input_length=3,
                provenance={"actual_input_length": observed()},
            )
        ],
        sequences=[Sequence(id="s", length=3)],
    )
    result, _ = derive_lengths(data)
    assert result.requests[0].input_length == 3
    assert result.requests[0].actual_input_length == 3
    assert result.requests[0].provenance["actual_input_length"] == observed()


@pytest.mark.parametrize("default_key", ["*", "default"])
@pytest.mark.parametrize("new_length", [0, 1, 3])
def test_resized_payload_measurement_is_derived_and_excluded_from_observed_only(
    default_key, new_length
):
    data = CorpusData(
        requests=[
            Request(
                id="r",
                input_sequence_id="s",
                input_length=2,
                actual_input_length=2,
                output_length=1,
                provenance={default_key: observed(), "actual_input_length": observed()},
            )
        ],
        sequences=[Sequence(id="s", tokens=[11, 12], length=2, tokenizer="T")],
    )
    result = suffix_resize(data, "r", new_length, vocab_size=100)
    row = result.requests[0]
    assert row.actual_input_length == new_length
    assert row.provenance["actual_input_length"].state == "derived"
    assert row.source_input_length == 2
    assert row.provenance["source_input_length"].state == "observed"
    assert data.requests[0].actual_input_length == 2
    units = [SamplingUnit("u", [request_features(row)])]
    check = evaluate_constraint(
        units,
        {"u": 1},
        Constraint("actual_input_length", "mean", new_length, allowed_provenance=["observed"]),
    )
    assert check.valid_count == 0 and check.status == "unavailable"


@pytest.mark.parametrize("representation", ["symbolic", "length_only"])
def test_symbolic_resize_invalidates_previous_actual_measurement(representation):
    blocks = (
        [Block(identity="b", namespace="n", token_count=2)]
        if representation == "symbolic"
        else None
    )
    data = CorpusData(
        requests=[
            Request(
                id="r",
                input_sequence_id="s",
                input_length=2,
                actual_input_length=2,
                output_length=1,
                provenance={"*": observed(), "actual_input_length": observed()},
            )
        ],
        sequences=[Sequence(id="s", length=2, blocks=blocks, representation=representation)],
    )
    result = suffix_resize(data, "r", 3)
    row = result.requests[0]
    assert row.input_length == 3 and row.actual_input_length is None
    assert row.provenance["actual_input_length"].state == "unknown"


def test_prefix_injection_invalidates_actual_measurement_until_materialized():
    data = CorpusData(
        requests=[
            Request(
                id="r",
                input_sequence_id="s",
                input_length=2,
                actual_input_length=2,
                output_length=1,
                provenance={"default": observed()},
            )
        ],
        sequences=[Sequence(id="s", length=2, tokens=[11, 12], tokenizer="T")],
    )
    result = inject_prefix(data, ["r"], Sequence(id="p", tokens=[21], length=1, tokenizer="T"))
    row = result.requests[0]
    assert row.input_length == 3 and row.actual_input_length is None
    assert row.provenance["actual_input_length"].state == "unknown"
    derived, _ = derive_lengths(result)
    assert derived.requests[0].actual_input_length is None


def test_output_resize_updates_output_and_inherited_input_measurements_through_artifact(tmp_path):
    data = CorpusData(
        requests=[
            Request(
                id="r0",
                input_sequence_id="i0",
                output_sequence_id="o0",
                input_length=2,
                output_length=2,
                actual_input_length=2,
                actual_output_length=2,
                provenance={"*": observed()},
            ),
            Request(
                id="r1",
                input_sequence_id="i1",
                input_length=5,
                output_length=1,
                actual_input_length=5,
                provenance={"default": observed()},
            ),
        ],
        sequences=[
            Sequence(id="i0", tokens=[1, 2], length=2, tokenizer="T"),
            Sequence(id="o0", tokens=[3, 4], length=2, tokenizer="T"),
            Sequence(id="i1", tokens=[1, 2, 3, 4, 5], length=5, tokenizer="T"),
        ],
        contexts=[
            ContextRelation(
                source_sequence_id="o0",
                target_sequence_id="i1",
                source_stop=2,
                target_start=2,
                target_stop=4,
                policy="retain_all",
            )
        ],
    )
    result = output_resize(data, "r0", tokens=[3, 4, 6])
    artifact = Artifact.write(
        tmp_path / "resized", result, kind="portable", starts={"r0": 0, "r1": 1}
    )
    rows = {r.id: r for r in artifact.load().requests}
    assert rows["r0"].actual_output_length == 3
    assert rows["r1"].actual_input_length == 6
    assert rows["r0"].provenance["actual_output_length"].state == "derived"
    assert rows["r1"].provenance["actual_input_length"].state == "derived"
    assert rows["r0"].actual_input_length == 2
    assert rows["r0"].provenance["*"].state == "observed"
    assert rows["r1"].source_input_length == 5
    assert rows["r1"].provenance["source_input_length"].state == "observed"


@pytest.mark.parametrize("default_key", ["*", "default"])
def test_all_reconstructed_memberships_override_observed_defaults(default_key):
    data = CorpusData(
        requests=[
            Request(
                id="r",
                input_length=2,
                output_length=1,
                provenance={default_key: observed(), "turn_id": observed()},
                metadata={"session_id": "s", "turn_id": "t", "dependency_request_ids": []},
            )
        ]
    )
    result, _ = reconstruct_agent_structure(data)
    row = result.requests[0]
    for field in ("session_id", "turn_id", "event_id"):
        assert getattr(row, field) is not None
        assert row.provenance[field].state == "inferred"
        assert row.provenance[field].inputs == ["r"]
    assert row.provenance[default_key].state == "observed"
    assert data.requests[0].turn_id is None

"""Small independent cases for the separately tracked not_applicable clause."""

from agentgen.artifact import Artifact
from agentgen.content import materialize_inputs
from agentgen.schema import Block, CorpusData, ExecutionProfile, Request, Sequence
from agentgen.statistics import summarize_records


def test_not_applicable_is_counted_separately_from_unknown_and_zero():
    records = [
        {
            "output_length": None,
            "provenance": {"output_length": {"state": "not_applicable", "method": "non_llm_event"}},
        },
        {"output_length": None, "provenance": {"output_length": {"state": "unknown"}}},
        {"output_length": 0, "provenance": {"output_length": {"state": "observed"}}},
    ]
    report = summarize_records(records, features=["output_length"])["features"]["output_length"]
    assert report["provenance_counts"] == {"not_applicable": 1, "unknown": 1, "observed": 1}
    assert report["valid_count"] == 1 and report["mean"] == 0


def test_materialized_representation_preserves_explained_not_applicable(tmp_path):
    d = CorpusData(
        sequences=[
            Sequence(
                id="s",
                length=4,
                representation="symbolic",
                blocks=[Block(identity="B", namespace="audit", token_count=4)],
            )
        ],
        requests=[Request(id="r", input_sequence_id="s", input_length=4, output_length=0)],
    )
    made, _ = materialize_inputs(d, vocab_size=32, tokenizer_revision="audit-vocab-1", seed=121111)
    a = Artifact.write(
        tmp_path / "portable",
        made,
        kind="portable",
        starts={"r": 0},
        profile=ExecutionProfile(
            profiles=["content_replay"], tokenizer="audit-vocab-1", output_policy="live_generation"
        ),
    )
    reread = a.load().sequences[0]
    for field in ["blocks", "parts", "payload_ref", "text", "messages", "template"]:
        assert getattr(reread, field) is None
        p = reread.provenance[field]
        assert (
            p.state == "not_applicable"
            and p.method == "materialized_token_payload"
            and p.inputs == ["s"]
        )
    assert reread.provenance["tokens"].state == "synthetic"

"""Independent counterexamples at in-memory, stored and consumer boundaries."""

import hashlib
import json
import subprocess
import sys

import pytest

from agentgen.artifact import Artifact
from agentgen.corpus import CorpusWriter
from agentgen.errors import AgentGenError
from agentgen.exporters import export_canonical, load_canonical, read_canonical_table
from agentgen.prefix import materialize_many, prefix_metrics, validate_block_relations
from agentgen.replay import replay
from agentgen.schema import (
    Block,
    ContextRelation,
    CorpusData,
    Edge,
    Event,
    ExecutionProfile,
    Request,
    Sequence,
    Session,
    Turn,
    canonical_json,
)
from agentgen.storage_validation import validate_large_metadata
from agentgen.validation import ValidationReport, validate_data


def block_sequence(name, identities, *, tokens=None, namespace="source", cumulative=False):
    return Sequence(
        id=name,
        length=2 * len(identities),
        tokens=tokens,
        tokenizer="T" if tokens is not None else None,
        representation="symbolic",
        blocks=[
            Block(
                identity=x,
                namespace=namespace,
                token_count=2,
                hash_kind="cumulative_prefix" if cumulative else "content",
            )
            for x in identities
        ],
    )


def invalid_case(case):
    if case == "cumulative":
        seqs = [
            block_sequence("a", ["A", "shared"], cumulative=True),
            block_sequence("b", ["B", "shared"], cumulative=True),
        ]
    elif case == "content":
        seqs = [
            block_sequence("a", ["shared"], tokens=[1, 2]),
            block_sequence("b", ["shared"], tokens=[3, 4]),
        ]
    elif case == "context":
        return CorpusData(
            sequences=[
                Sequence(id="a", tokens=[1, 2], length=2, tokenizer="A"),
                Sequence(id="b", tokens=[1, 2], length=2, tokenizer="B"),
            ],
            contexts=[
                ContextRelation(source_sequence_id="a", target_sequence_id="b", policy="retain_all")
            ],
        )
    else:
        return CorpusData(
            sessions=[Session(id="s", turn_ids=["t"])],
            turns=[
                Turn(
                    id="t",
                    session_id="s",
                    event_ids=["a", "b", "join"],
                    completion_rule="explicit",
                    completion_event_id="a",
                )
            ],
            events=[
                Event(id=x, type="barrier", session_id="s", turn_id="t") for x in ["a", "b", "join"]
            ],
            edges=[Edge(src="a", dst="join"), Edge(src="b", dst="join")],
        )
    return CorpusData(
        sequences=seqs,
        requests=[
            Request(id="r" + s.id, input_sequence_id=s.id, input_length=s.length, output_length=0)
            for s in seqs
        ],
    )


@pytest.mark.parametrize("case", ["cumulative", "content", "context", "completion"])
def test_legacy_invalid_artifact_rejected_by_load_export_and_cli(tmp_path, monkeypatch, case):
    data = invalid_case(case)
    profile = ExecutionProfile(
        profiles=["session_dag" if case == "completion" else "prefix_open_loop"]
    )
    starts = {"s": 0} if case == "completion" else {r.id: 0 for r in data.requests}
    plan = {"arrival": {"driver": "session" if case == "completion" else "request"}}
    # Reproduce a formerly accepted, checksum-consistent artifact without changing
    # its data or hashes after publication. Restore the real validator immediately.
    with monkeypatch.context() as patch:
        patch.setattr(
            "agentgen.artifact.validate_data", lambda *_: ValidationReport(status="satisfied")
        )
        artifact = Artifact.write(
            tmp_path / "legacy", data, kind="portable", profile=profile, starts=starts, plan=plan
        )
    with pytest.raises(AgentGenError):
        artifact.load()
    with pytest.raises(AgentGenError):
        export_canonical(artifact, tmp_path / "export")
    process = subprocess.run(
        [sys.executable, "-m", "agentgen", "validate", str(artifact.path)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert process.returncode != 0


@pytest.mark.parametrize("case", ["cumulative", "content", "context", "completion"])
def test_streamed_corpus_rejects_stored_conflicts(tmp_path, monkeypatch, case):
    data = invalid_case(case)
    writer = CorpusWriter(tmp_path / "stored", batch_size=1)
    for table in ("requests", "sequences", "contexts", "sessions", "turns", "events", "edges"):
        writer.write(table, getattr(data, table))
    with monkeypatch.context() as patch:
        patch.setattr(
            "agentgen.corpus.Corpus.validate_structure", lambda *_: {"status": "satisfied"}
        )
        corpus = writer.finish()
    with pytest.raises(AgentGenError):
        corpus.validate_structure()
    if case == "completion":
        with pytest.raises(AgentGenError, match="turn_completion_branches"):
            validate_large_metadata(corpus)


def test_valid_completion_and_prefix_repetition_pass_both_storage_paths(tmp_path):
    data = invalid_case("completion")
    data.turns[0].completion_event_id = "join"
    a = block_sequence("a", ["shared"], tokens=[1, 2])
    b = block_sequence("b", ["shared"], tokens=[1, 2])
    data.sequences = [a, b]
    assert validate_data(data).status == "satisfied"
    writer = CorpusWriter(tmp_path / "valid", batch_size=1)
    for table in ("sequences", "sessions", "turns", "events", "edges"):
        writer.write(table, getattr(data, table))
    corpus = writer.finish()
    assert validate_large_metadata(corpus)["status"] == "satisfied"
    assert materialize_many([a, b], target_tokenizer="T")[0] == {"a": [1, 2], "b": [1, 2]}


def test_prefix_statistics_reject_conflicting_raw_content():
    with pytest.raises(ValueError, match="same block identity"):
        prefix_metrics(invalid_case("content").sequences)


def test_cumulative_conflicts_are_checked_across_streamed_records():
    def rows():
        yield block_sequence("a", ["A", "shared"], cumulative=True)
        yield block_sequence("b", ["B", "shared"], cumulative=True)

    with pytest.raises(ValueError, match="inconsistent cumulative"):
        validate_block_relations(rows())


@pytest.mark.parametrize("source_template,target_template", [("A", "B"), (None, "B")])
def test_context_template_compatibility_required_for_execution(source_template, target_template):
    data = invalid_case("context")
    for seq in data.sequences:
        seq.tokenizer = "T"
    data.sequences[0].template = source_template
    data.sequences[1].template = target_template
    assert validate_data(data, ExecutionProfile()).status == "violated"


def test_unknown_encoding_remains_unverified_until_execution():
    data = invalid_case("context")
    for seq in data.sequences:
        seq.tokenizer = None
    normalized = validate_data(data)
    assert normalized.status == "satisfied"
    assert any(w["code"] == "context_identity_unverified" for w in normalized.warnings)
    assert validate_data(data, ExecutionProfile()).status == "violated"


def test_empty_composite_and_token_representations_agree():
    from agentgen.schema import SequenceSpan

    empty = Sequence(id="empty", tokens=[], length=0, tokenizer="T")
    copied = Sequence(
        id="copied", tokens=[], length=0, tokenizer="T", parts=[SequenceSpan(sequence_id="empty")]
    )
    data = CorpusData(sequences=[empty, copied])
    assert validate_data(data).status == "satisfied"
    assert materialize_many([empty, copied], target_tokenizer="T")[0] == {"empty": [], "copied": []}


def queue_data():
    return CorpusData(
        sessions=[Session(id=s, turn_ids=[s + "t"]) for s in ["z", "a"]],
        turns=[Turn(id=s + "t", session_id=s, event_ids=[s + "e"]) for s in ["z", "a"]],
        events=[
            Event(id=s + "e", type="llm_request", session_id=s, turn_id=s + "t", request_id=s + "r")
            for s in ["z", "a"]
        ],
        requests=[
            Request(
                id=s + "r",
                session_id=s,
                turn_id=s + "t",
                event_id=s + "e",
                input_length=2,
                output_length=1,
            )
            for s in ["z", "a"]
        ],
    )


@pytest.mark.parametrize("population,expected", [(1, {"z": 3, "a": 12}), (2, {"z": 3, "a": 7})])
def test_canonical_preserves_session_queue_separately_from_sorted_tables(
    tmp_path, population, expected
):
    data = queue_data()
    profile = ExecutionProfile(profiles=["session_dag"])
    export_canonical(
        data,
        tmp_path / "bundle",
        starts={"z": 0, "a": 0},
        profile=profile,
        arrival_driver="session",
    )
    restored, starts, _ = load_canonical(tmp_path / "bundle")
    assert [r["id"] for r in read_canonical_table(tmp_path / "bundle", "sessions")] == ["a", "z"]
    assert [s.id for s in restored.sessions] == ["z", "a"]
    for value in [data, restored]:
        result = replay(
            value,
            starts,
            {"zr": 3, "ar": 7},
            policy="fixed_active",
            population=population,
            reentry_delay_us=2,
        )
        assert result.session_finishes_us == expected


@pytest.mark.parametrize("order", [None, [], ["z", "z"], ["a", "missing"], ["a", 1], "az"])
def test_canonical_rejects_invalid_explicit_session_order(tmp_path, order):
    export_canonical(
        queue_data(), tmp_path / "bundle", starts={"z": 0, "a": 0}, arrival_driver="session"
    )
    path = tmp_path / "bundle" / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["timing"]["session_order"] = order
    manifest.pop("manifest_hash")
    manifest["manifest_hash"] = hashlib.sha256(canonical_json(manifest).encode()).hexdigest()
    path.write_text(canonical_json(manifest))
    with pytest.raises(AgentGenError, match="session_order"):
        load_canonical(path.parent)

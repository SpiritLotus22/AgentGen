"""Behavioral oracles for dependencies, replay and shared prefixes."""

import itertools
import json

import pytest

from agentgen.artifact import Artifact
from agentgen.corpus import Corpus, CorpusWriter
from agentgen.errors import AgentGenError
from agentgen.exporters import export_canonical, load_canonical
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
    SequenceSpan,
    Session,
    Turn,
)
from agentgen.storage_validation import validate_large_metadata
from agentgen.validation import validate_data


def sequence(name, names, tokens=None, namespace="n", cumulative=False):
    return Sequence(
        id=name,
        length=2 * len(names),
        tokenizer="T" if tokens is not None else None,
        tokens=tokens,
        blocks=[
            Block(
                identity=x,
                namespace=namespace,
                token_count=2,
                hash_kind="cumulative_prefix" if cumulative else "content",
            )
            for x in names
        ],
    )


def with_requests(sequences, ids):
    return CorpusData(
        sequences=sequences,
        requests=[
            Request(id="r" + name, input_sequence_id=name, input_length=2, output_length=0)
            for name in ids
        ],
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_mixed_real_symbolic_block_reuses_known_payload_in_either_order(reverse):
    real = sequence("real", ["common"], [1, 2])
    symbolic = sequence("symbolic", ["common"])
    values = [real, symbolic]
    if reverse:
        values.reverse()
    tokens, report = materialize_many(values, vocab_size=10, target_tokenizer="T", seed=897)
    assert tokens == {"real": [1, 2], "symbolic": [1, 2]}
    assert report["block_collision_count"] == 0


def test_equal_local_content_after_different_histories_is_valid():
    a = sequence("a", ["A", "C"], [1, 2, 3, 4], cumulative=True)
    b = sequence("b", ["B", "D"], [5, 6, 3, 4], cumulative=True)
    assert validate_data(CorpusData(sequences=[a, b])).status == "satisfied"
    result, _ = materialize_many([a, b], vocab_size=10, target_tokenizer="T")
    assert result == {"a": [1, 2, 3, 4], "b": [5, 6, 3, 4]}
    metrics = prefix_metrics([a, b])
    assert metrics["best_previous_lcp_tokens"] == [0, 0]


def test_nonadjacent_real_prefix_and_equal_suffix_have_distinct_roles():
    values = [
        sequence("a", ["A", "C"], [1, 2, 3, 4], cumulative=True),
        sequence("c", ["B", "E"], [7, 8, 3, 4], cumulative=True),
        sequence("b", ["A", "D"], [1, 2, 5, 6], cumulative=True),
    ]
    tokens, _ = materialize_many(values, vocab_size=10, target_tokenizer="T")
    observed = []
    previous = []
    for item in values:
        lengths = []
        for old in previous:
            count = 0
            for left, right in zip(tokens[item.id], old):
                if left != right:
                    break
                count += 1
            lengths.append(count)
        observed.append(max(lengths, default=0))
        previous.append(tokens[item.id])
    assert observed == [0, 0, 2]
    assert prefix_metrics(values)["best_previous_lcp_tokens"] == observed


def contradictory_composite():
    real = sequence("real", ["common"], [1, 2])
    parent = Sequence(id="parent", length=2, tokenizer="T", tokens=[3, 4])
    composite = sequence("composite", ["common"])
    composite.parts = [SequenceSpan(sequence_id="parent")]
    composite.tokenizer = "T"
    return with_requests([real, parent, composite], ["real", "composite"])


def test_composite_actual_content_cannot_contradict_declared_shared_block(tmp_path):
    data = contradictory_composite()
    assert validate_data(data, ExecutionProfile(profiles=["prefix_open_loop"])).status == "violated"
    with pytest.raises((ValueError, AgentGenError)):
        Artifact.write(
            tmp_path / "invalid",
            data,
            kind="portable",
            starts={"rreal": 0, "rcomposite": 1},
            profile=ExecutionProfile(profiles=["prefix_open_loop"]),
        )
    with pytest.raises((ValueError, AgentGenError)):
        export_canonical(data, tmp_path / "invalid-export", starts={"rreal": 0, "rcomposite": 1})


def test_composite_conflict_is_rejected_by_statistics_using_resolver():
    data = contradictory_composite()
    with pytest.raises(ValueError):
        prefix_metrics(
            [data.sequences[0], data.sequences[2]],
            resolver={item.id: item for item in data.sequences},
        )


def test_tokens_and_composite_cannot_disagree_without_any_block_ids():
    parent = Sequence(id="parent", length=2, tokenizer="T", tokens=[3, 4])
    composite = Sequence(
        id="composite",
        length=2,
        tokenizer="T",
        tokens=[1, 2],
        parts=[SequenceSpan(sequence_id="parent")],
    )
    data = with_requests([parent, composite], ["composite"])
    assert validate_data(data, ExecutionProfile(profiles=["prefix_open_loop"])).status == "violated"


@pytest.mark.parametrize("parent_tokens,start,stop", [([], 0, 0), ([3, 4], 1, 1)])
def test_empty_composite_and_token_views_remain_valid(parent_tokens, start, stop):
    parent = Sequence(id="parent", length=len(parent_tokens), tokenizer="T", tokens=parent_tokens)
    child = Sequence(
        id="child",
        length=0,
        tokenizer="T",
        tokens=[],
        parts=[SequenceSpan(sequence_id="parent", start=start, stop=stop)],
    )
    assert validate_data(CorpusData(sequences=[parent, child])).status == "satisfied"
    tokens, _ = materialize_many([parent, child], target_tokenizer="T")
    assert tokens == {"parent": parent_tokens, "child": []}


@pytest.mark.parametrize("kind", ["content", "cumulative_prefix"])
@pytest.mark.parametrize("mutation", ["tokens", "tokenizer", "template"])
def test_same_block_key_cannot_change_its_encoded_content(kind, mutation):
    a = sequence("a", ["common"], [1, 2], cumulative=kind == "cumulative_prefix")
    b = a.model_copy(deep=True, update={"id": "b"})
    if mutation == "tokens":
        b.tokens = [1, 3]
    elif mutation == "tokenizer":
        b.tokenizer = "another-tokenizer"
    else:
        a.template, b.template = "template-a", "template-b"
    with pytest.raises(ValueError):
        validate_block_relations(iter([a, b]))
    assert validate_data(CorpusData(sequences=[a, b])).status == "violated"


def test_cumulative_identity_cannot_reappear_at_another_position():
    a = sequence("a", ["shared"], cumulative=True)
    b = sequence("b", ["root", "shared"], cumulative=True)
    with pytest.raises(ValueError):
        validate_block_relations([a, b])


def test_namespace_separation_does_not_assert_cross_source_conflict():
    a = sequence("a", ["root", "shared"], namespace="one", cumulative=True)
    b = sequence("b", ["other", "shared"], namespace="two", cumulative=True)
    validate_block_relations([a, b])
    assert prefix_metrics([a, b])["best_previous_lcp_tokens"] == [0, 0]


@pytest.mark.parametrize(
    "left_tokenizer,right_tokenizer,left_template,right_template,normalized",
    [
        ("T", "T", None, None, "satisfied"),
        ("T", "Other", None, None, "violated"),
        ("T", "T", "A", "B", "violated"),
        (None, None, None, None, "warning"),
        (None, "T", None, None, "warning"),
        ("T", "T", None, "B", "warning"),
    ],
)
def test_unknown_encoding_and_conflicting_encoding_have_distinct_statuses(
    tmp_path,
    left_tokenizer,
    right_tokenizer,
    left_template,
    right_template,
    normalized,
):
    a = Sequence(id="a", length=2, tokens=[1, 2], tokenizer=left_tokenizer, template=left_template)
    b = Sequence(
        id="b", length=2, tokens=[1, 2], tokenizer=right_tokenizer, template=right_template
    )
    data = CorpusData(
        sequences=[a, b],
        contexts=[
            ContextRelation(source_sequence_id="a", target_sequence_id="b", policy="retain_all")
        ],
    )
    result = validate_data(data)
    assert result.status == ("satisfied" if normalized == "warning" else normalized)
    if normalized == "warning":
        assert any(x["code"] == "context_identity_unverified" for x in result.warnings)
    assert validate_data(data, ExecutionProfile()).status == (
        "satisfied" if normalized == "satisfied" else "violated"
    )
    if normalized == "violated":
        with pytest.raises(AgentGenError):
            Corpus.write(tmp_path / "corpus", data)
    else:
        corpus = Corpus.write(tmp_path / "corpus", data)
        stored = corpus.validate_structure()
        if normalized == "warning":
            assert any(x["code"] == "context_identity_unverified" for x in stored["warnings"])


def unknown_context():
    a = Sequence(id="a", length=2, tokens=[1, 2])
    b = Sequence(id="b", length=2, tokens=[1, 2])
    return CorpusData(
        sequences=[a, b],
        contexts=[
            ContextRelation(source_sequence_id="a", target_sequence_id="b", policy="retain_all")
        ],
    )


def test_canonical_normalized_unknown_context_round_trip_reports_no_profile_validation(tmp_path):
    destination = tmp_path / "normalized"
    export_canonical(unknown_context(), destination, starts={})
    data, starts, _ = load_canonical(destination)
    assert starts == {}
    assert len(data.contexts) == 1
    manifest = json.loads((destination / "manifest.json").read_text())
    assert manifest["validation"]["profile_checked"] is False


def test_canonical_declared_execution_profile_rejects_unknown_context_encoding(tmp_path):
    with pytest.raises(AgentGenError):
        export_canonical(
            unknown_context(),
            tmp_path / "executable",
            starts={},
            profile=ExecutionProfile(profiles=["prefix_open_loop"]),
        )


def dag(edges, completion, duplicates=False):
    ids = ["a", "b", "c", "d"]
    return CorpusData(
        sessions=[Session(id="s", turn_ids=["t"])],
        turns=[
            Turn(
                id="t",
                session_id="s",
                event_ids=ids + (["d"] if duplicates else []),
                completion_rule="explicit",
                completion_event_id=completion,
            )
        ],
        events=[Event(id=x, type="barrier", session_id="s", turn_id="t") for x in ids],
        edges=[Edge(src=a, dst=b) for a, b in edges],
    )


def test_explicit_completion_matches_independent_sink_oracle_for_all_four_node_dags():
    possible = list(itertools.combinations(["a", "b", "c", "d"], 2))
    for bitmask in range(1 << len(possible)):
        edges = [edge for i, edge in enumerate(possible) if bitmask & (1 << i)]
        sinks = {"a", "b", "c", "d"} - {a for a, _ in edges}
        for completion in ["a", "b", "c", "d"]:
            data = dag(edges, completion)
            expected = sinks == {completion}
            assert (validate_data(data).status == "satisfied") == expected
            if expected:
                assert replay(data, {"s": 0}, {}).session_finishes_us == {"s": 0}


def test_duplicate_turn_event_membership_is_rejected_before_execution(tmp_path):
    data = dag([("a", "d"), ("b", "d"), ("c", "d")], "d", duplicates=True)
    assert validate_data(data, ExecutionProfile(profiles=["session_dag"])).status == "violated"
    with pytest.raises(AgentGenError):
        Artifact.write(
            tmp_path / "bad",
            data,
            starts={"s": 0},
            plan={"arrival": {"driver": "session"}},
            profile=ExecutionProfile(profiles=["session_dag"]),
        )


@pytest.mark.parametrize("completion,valid", [("a", False), ("d", True)])
def test_large_metadata_completion_matches_memory_validation(
    tmp_path, monkeypatch, completion, valid
):
    data = dag([("a", "d"), ("b", "d"), ("c", "d")], completion)
    writer = CorpusWriter(tmp_path / "corpus")
    for table in ["sessions", "turns", "events", "edges"]:
        writer.write(table, getattr(data, table))
    with monkeypatch.context() as patched:
        patched.setattr(Corpus, "validate_structure", lambda self: {"status": "satisfied"})
        corpus = writer.finish()
    if valid:
        assert validate_large_metadata(corpus)["status"] == "satisfied"
    else:
        with pytest.raises(AgentGenError):
            validate_large_metadata(corpus)

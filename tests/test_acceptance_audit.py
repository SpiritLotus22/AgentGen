"""Independent A01-A13 acceptance counterexamples (not implementation-derived)."""

import pyarrow as pa
import pytest

from agentgen.corpus import CorpusWriter
from agentgen.errors import AgentGenError
from agentgen.schema import CorpusData, Edge, Event, Sequence, Session, Turn
from agentgen.validation import validate_data


@pytest.mark.parametrize(
    "edges",
    [
        [Edge(src="a", dst="b"), Edge(src="b", dst="a")],
        [Edge(src="missing", dst="a")],
    ],
    ids=["two_node_cycle", "dangling_edge"],
)
def test_large_corpus_must_not_skip_graph_invariants(tmp_path, edges):
    writer = CorpusWriter(tmp_path / "large")
    writer.write_requests_batch(
        pa.table(
            {
                "id": [f"r{i}" for i in range(100001)],
                "input_length": [1] * 100001,
                "output_length": [1] * 100001,
            }
        )
    )
    writer.write("events", [Event(id="a", type="barrier"), Event(id="b", type="barrier")])
    writer.write("edges", edges)
    # A directed a->b->a cycle and an absent endpoint are invalid at every size.
    with pytest.raises(AgentGenError):
        writer.finish()


@pytest.mark.parametrize(
    "data",
    [
        CorpusData(sessions=[Session(id="s", dataset_id="missing")]),
        CorpusData(sequences=[Sequence(id="q", dataset_id="missing", length=1)]),
        CorpusData(events=[Event(id="e", dataset_id="missing", type="barrier")]),
        CorpusData(
            sessions=[Session(id="s", turn_ids=["t"])],
            turns=[Turn(id="t", session_id="s", dataset_id="missing")],
        ),
    ],
    ids=["session_dataset", "sequence_dataset", "event_dataset", "turn_dataset"],
)
def test_every_nonnull_dataset_reference_must_resolve(data):
    report = validate_data(data)
    assert report.status == "violated", report.model_dump()


def staged_metadata(
    tmp_path,
    *,
    events=(),
    edges=(),
    sequences=(),
    contexts=(),
    sessions=(),
    turns=(),
    memory_limit="256MB",
):
    """Actual staged Parquet tables; no publisher validation is used as oracle."""
    import pyarrow.dataset as ds

    from agentgen.corpus import SCHEMAS

    writer = CorpusWriter(tmp_path / "staged")
    writer.write_requests_batch(
        pa.table(
            {
                "id": [f"r{i}" for i in range(100001)],
                "input_length": [1] * 100001,
                "output_length": [1] * 100001,
            }
        )
    )
    for name, values in [
        ("events", events),
        ("edges", edges),
        ("sequences", sequences),
        ("contexts", contexts),
        ("sessions", sessions),
        ("turns", turns),
    ]:
        writer.write(name, values)

    class Staged:
        path = writer.staging
        threads = 2

        def dataset(self, table):
            assert table != "payloads", "global metadata validator must not read payload"
            paths = [str(writer.staging / item["path"]) for item in writer.shards.get(table, [])]
            schema = SCHEMAS[table][0]
            return (
                ds.dataset(paths, schema=schema, format="parquet")
                if paths
                else ds.dataset(pa.Table.from_pylist([], schema=schema))
            )

    result = Staged()
    result.memory_limit = memory_limit
    return result


def test_large_metadata_direct_rejects_composite_cycle(tmp_path):
    from agentgen.schema import SequenceSpan
    from agentgen.storage_validation import validate_large_metadata

    sequences = [
        Sequence(id="a", length=2, parts=[SequenceSpan(sequence_id="b")]),
        Sequence(id="b", length=2, parts=[SequenceSpan(sequence_id="a")]),
    ]
    with pytest.raises(AgentGenError, match="composite_cycle"):
        validate_large_metadata(staged_metadata(tmp_path, sequences=sequences))


@pytest.mark.parametrize("kind", ["missing_parent", "wrong_total", "past_parent_end"])
def test_large_metadata_direct_rejects_invalid_composite_spans(tmp_path, kind):
    from agentgen.schema import SequenceSpan
    from agentgen.storage_validation import validate_large_metadata

    parent = Sequence(id="parent", length=7)
    if kind == "missing_parent":
        child = Sequence(id="child", length=7, parts=[SequenceSpan(sequence_id="absent")])
    elif kind == "wrong_total":
        # Two copies of [1:4] contain 6 tokens, not the declared 7.
        child = Sequence(
            id="child", length=7, parts=[SequenceSpan(sequence_id="parent", start=1, stop=4)] * 2
        )
    else:
        child = Sequence(id="child", length=0, parts=[SequenceSpan(sequence_id="parent", start=8)])
    with pytest.raises(AgentGenError):
        validate_large_metadata(staged_metadata(tmp_path, sequences=[parent, child]))


def test_large_metadata_accepts_repeated_parent_and_explicit_boundary(tmp_path):
    from agentgen.schema import SequenceSpan
    from agentgen.storage_validation import validate_large_metadata

    parent = Sequence(id="parent", length=7)
    child = Sequence(
        id="child", length=6, parts=[SequenceSpan(sequence_id="parent", start=1, stop=4)] * 2
    )
    events = [
        Event(id="a", type="barrier", boundary_predecessors=["outside"]),
        Event(id="b", type="barrier"),
    ]
    result = validate_large_metadata(
        staged_metadata(
            tmp_path,
            sequences=[parent, child],
            events=events,
            edges=[Edge(src="outside", dst="a"), Edge(src="a", dst="b")],
        )
    )
    assert result["status"] == "satisfied"
    assert result["request_objects_loaded"] is False
    assert result["graphs"][1]["edges"] == 1


def test_large_metadata_direct_rejects_invalid_unbounded_span(tmp_path):
    from agentgen.schema import ContextRelation
    from agentgen.storage_validation import validate_large_metadata

    sequences = [Sequence(id="a", length=2), Sequence(id="b", length=2)]
    context = ContextRelation(
        source_sequence_id="a", target_sequence_id="b", source_start=3, policy="retain_span"
    )
    with pytest.raises(AgentGenError, match="context_source_span"):
        validate_large_metadata(staged_metadata(tmp_path, sequences=sequences, contexts=[context]))


def test_large_metadata_direct_rejects_unequal_retained_spans(tmp_path):
    from agentgen.schema import ContextRelation
    from agentgen.storage_validation import validate_large_metadata

    sequences = [Sequence(id="a", length=8), Sequence(id="b", length=8)]
    # Source keeps [2:5] (3 tokens), target claims [2:6] (4 tokens).
    context = ContextRelation(
        source_sequence_id="a",
        target_sequence_id="b",
        source_start=2,
        source_stop=5,
        target_start=2,
        target_stop=6,
        policy="retain_span",
    )
    with pytest.raises(AgentGenError, match="retained_context_span_length"):
        validate_large_metadata(staged_metadata(tmp_path, sequences=sequences, contexts=[context]))


def test_large_metadata_direct_rejects_reciprocal_membership(tmp_path):
    from agentgen.storage_validation import validate_large_metadata

    sessions = [Session(id="s", turn_ids=["t"])]
    turns = [Turn(id="t", session_id="s", event_ids=[])]
    events = [Event(id="e", type="barrier", session_id="s", turn_id="t")]
    with pytest.raises(AgentGenError, match="event_turn_membership"):
        validate_large_metadata(
            staged_metadata(tmp_path, sessions=sessions, turns=turns, events=events)
        )


def test_large_metadata_direct_rejects_declared_roots(tmp_path):
    from agentgen.storage_validation import validate_large_metadata

    sessions = [Session(id="s", turn_ids=["t"])]
    turns = [Turn(id="t", session_id="s", event_ids=["a", "b"], root_ids=["b"], sink_ids=["b"])]
    events = [Event(id=k, type="barrier", session_id="s", turn_id="t") for k in ("a", "b")]
    with pytest.raises(AgentGenError, match="root_ids"):
        validate_large_metadata(
            staged_metadata(
                tmp_path,
                sessions=sessions,
                turns=turns,
                events=events,
                edges=[Edge(src="a", dst="b")],
            )
        )


def test_large_metadata_external_frontier_accepts_dag_and_rejects_cycle(tmp_path, monkeypatch):
    import agentgen.storage_validation as module

    # Force bounded-workspace fallback on a hand-verifiable graph.
    monkeypatch.setattr(module, "_bytes", lambda _: 1024)
    events = [Event(id=k, type="barrier") for k in ("a", "b", "c", "d")]
    graph = [
        Edge(src="a", dst="b"),
        Edge(src="a", dst="c"),
        Edge(src="b", dst="d"),
        Edge(src="c", dst="d"),
    ]
    result = module.validate_large_metadata(
        staged_metadata(tmp_path / "ok", events=events, edges=graph)
    )
    assert result["status"] == "satisfied" and result["payload_loaded"] is False
    assert result["graphs"][0]["strategy"] == "external_Kahn"
    graph.append(Edge(src="d", dst="a"))
    with pytest.raises(AgentGenError, match="execution_cycle"):
        module.validate_large_metadata(
            staged_metadata(tmp_path / "bad", events=events, edges=graph)
        )


def test_load_selected_keeps_independent_request_event(tmp_path):
    from agentgen.corpus import Corpus
    from agentgen.schema import Request
    from agentgen.selection import load_selected

    data = CorpusData(
        requests=[Request(id="r", event_id="e", input_length=1, output_length=1)],
        events=[Event(id="e", type="llm_request", request_id="r")],
    )
    corpus = Corpus.write(tmp_path / "independent_event", data)
    selected = load_selected(corpus, ["r"])
    assert [event.id for event in selected.events] == ["e"]
    assert validate_data(selected).status == "satisfied"


def test_session_unknown_turn_membership_is_not_zero():
    from agentgen.analysis import analyze
    from agentgen.schema import Request

    data = CorpusData(
        sessions=[Session(id="s")], requests=[Request(id="r", session_id="s", input_length=1)]
    )
    count = analyze(data)["sessions"]["turn_count"]
    assert count["valid_count"] == 0 and count["mean"] is None


def test_analysis_records_session_duration_and_ordered_context_growth():
    from agentgen.analysis import analyze
    from agentgen.schema import Request

    data = CorpusData(
        sessions=[Session(id="s", observed_start_us=10, observed_end_us=30)],
        requests=[
            Request(
                id=f"r{i}",
                session_id="s",
                input_length=n,
                observed_start_us=i,
                model="fixed-model",
                tokenizer="fixed-tokenizer",
            )
            for i, n in enumerate((10, 13, 9))
        ],
    )
    report = analyze(data)
    assert report["sessions"]["observed_duration_us"]["mean"] == 20
    # The two ordered differences are +3 and -4; mean = -0.5.
    growth = report["context_growth"]["statistics"]
    assert growth["valid_count"] == 2 and growth["mean"] == -0.5

import json
from pathlib import Path

import pytest

from agentgen.prefix import lcp_sequences, materialize_sequence
from agentgen.schema import (
    Block,
    ContextRelation,
    CorpusData,
    Edge,
    Event,
    Request,
    Sequence,
    Session,
    Turn,
)
from agentgen.transforms import (
    clone,
    clone_session,
    inject_prefix,
    output_resize,
    resize_prefix,
    shift_starts,
    slice_corpus,
    suffix_resize,
    time_transform,
)
from agentgen.validation import validate_data

CASES = {
    c["id"]: c for c in json.loads(Path("tests/fixtures/reference_cases.json").read_text())["cases"]
}


def test_clone_public_group_private_prefix_and_source_immutability():
    case = CASES["clone_policy"]
    seqs = []
    for request in case["source_session"]["requests"]:
        seqs.append(
            Sequence(
                id=request["id"],
                length=4 * len(request["blocks"]),
                representation="symbolic",
                blocks=[
                    Block(identity=b, namespace="n", scope=b.split(":")[0], token_count=4)
                    for b in request["blocks"]
                ],
            )
        )
    original = CorpusData(sequences=seqs, sessions=[Session(id="s")])
    before = original.model_dump()
    first, second = clone(original, "copy1"), clone(original, "copy2")
    assert lcp_sequences(first.sequences[0], first.sequences[1])["matching_blocks"] == 3
    assert lcp_sequences(first.sequences[0], second.sequences[0])["matching_blocks"] == 2
    assert {s.id for s in first.sequences}.isdisjoint(s.id for s in second.sequences)
    assert original.model_dump() == before


def context_corpus():
    case = CASES["context_resize"]["source"]
    return CorpusData(
        requests=[
            Request(
                id="r1",
                input_sequence_id="i1",
                output_sequence_id="o1",
                input_length=2,
                output_length=2,
            ),
            Request(id="r2", input_sequence_id="i2", input_length=5, output_length=1),
        ],
        sequences=[
            Sequence(
                id="i1",
                length=2,
                tokens=case["r1_input"],
                tokenizer="fixture",
                representation="tokens",
            ),
            Sequence(
                id="o1",
                length=2,
                tokens=case["r1_output"],
                tokenizer="fixture",
                representation="tokens",
            ),
            Sequence(
                id="i2",
                length=5,
                tokens=case["r2_input"],
                tokenizer="fixture",
                representation="tokens",
            ),
        ],
        contexts=[
            ContextRelation(
                source_sequence_id="o1",
                target_sequence_id="i2",
                source_start=0,
                source_stop=2,
                target_start=2,
                target_stop=4,
                policy="retain_all",
            )
        ],
    )


def test_output_resize_independent_context_vector_and_validator():
    original = context_corpus()
    before = original.model_dump()
    result = output_resize(original, "r1", tokens=[3, 4, 6])
    expected = CASES["context_resize"]["expected"]
    assert next(s for s in result.sequences if s.id == "i2").tokens == expected["r2_input"]
    assert result.requests[0].output_length == expected["r1_osl"]
    assert result.requests[1].input_length == expected["r2_isl"]
    assert validate_data(result).status == "satisfied"
    assert original.model_dump() == before
    assert result.contexts[0].target_stop == 5


def test_output_resize_unknown_inheritance_rejected_and_counterfactual_explicit():
    original = context_corpus()
    original.contexts = []
    for request in original.requests:
        request.session_id = "s"
    with pytest.raises(ValueError, match="unknown output inheritance"):
        output_resize(original, "r1", tokens=[3, 4, 6])
    result = output_resize(original, "r1", tokens=[3, 4, 6], policy="fixed_input_counterfactual")
    assert result.requests[1].input_length == 5
    assert "fixed_input_counterfactual" in result.requests[0].metadata["context_policy"]


@pytest.mark.parametrize(
    ("factor", "delta", "expected"),
    [(1.0, 1, 2**55 + 1), (0.5, 3, 2**54 + 2), (0.5, 1, 2**54)],
)
def test_time_scaling_rounds_integer_microseconds_only_once(factor, delta, expected):
    t = 2**55 + delta
    data = CorpusData(requests=[Request(id="r", observed_arrival_us=t)])
    changed = time_transform(data, factor=factor, shift_us=7)
    assert changed.requests[0].observed_arrival_us == expected + 7
    assert shift_starts({"r": t}, 7, factor) == {"r": expected + 7}
    assert data.requests[0].observed_arrival_us == t


def test_time_domains_and_suffix_preconditions():
    data = CorpusData(
        requests=[
            Request(
                id="r",
                input_sequence_id="i",
                input_length=3,
                output_length=1,
                observed_arrival_us=10,
                observed_duration_us=99,
            )
        ],
        sequences=[
            Sequence(
                id="i", length=3, tokens=[1, 2, 3], representation="tokens", tokenizer="fixture"
            )
        ],
    )
    transformed = time_transform(data, factor=2, shift_us=5)
    assert transformed.requests[0].observed_arrival_us == 25
    assert transformed.requests[0].observed_duration_us == 99
    assert shift_starts({"s": 10}, 5, 2) == {"s": 25}
    resized = suffix_resize(data, "r", 5)
    assert resized.sequences[0].tokens[:3] == [1, 2, 3]
    assert resized.requests[0].input_length == 5
    with pytest.raises(ValueError, match="negative"):
        suffix_resize(data, "r", -1)


def test_prefix_injection_materializes_and_rejects_illegal_shrink():
    data = CorpusData(
        requests=[Request(id="r", input_sequence_id="i", input_length=3, output_length=1)],
        sequences=[
            Sequence(
                id="i", length=3, tokens=[1, 2, 3], representation="tokens", tokenizer="fixture"
            )
        ],
    )
    prefix = Sequence(id="p", length=2, tokens=[9, 8], representation="tokens", tokenizer="fixture")
    result = inject_prefix(data, ["r"], prefix)
    resolver = {s.id: s for s in result.sequences}
    sequence = resolver[result.requests[0].input_sequence_id]
    assert materialize_sequence(sequence, resolver) == [9, 8, 1, 2, 3]
    assert result.requests[0].input_length == 5
    fixed = resize_prefix(data, ["r"], prefix, 1, preserve_length=True)
    assert fixed.requests[0].input_length == 3
    with pytest.raises(ValueError, match="invent"):
        resize_prefix(data, ["r"], prefix, 3)


def test_graph_slice_closure_or_explicit_boundary():
    data = CorpusData(
        sessions=[Session(id="s", turn_ids=["t"])],
        turns=[Turn(id="t", session_id="s", event_ids=["a", "b"], root_ids=["a"], sink_ids=["b"])],
        events=[
            Event(id="a", type="llm_request", request_id="ra", session_id="s", turn_id="t"),
            Event(id="b", type="llm_request", request_id="rb", session_id="s", turn_id="t"),
        ],
        requests=[
            Request(id="ra", session_id="s", turn_id="t", event_id="a"),
            Request(id="rb", session_id="s", turn_id="t", event_id="b"),
        ],
        edges=[Edge(src="a", dst="b")],
    )
    assert len(slice_corpus(data, ["rb"]).requests) == 2
    with pytest.raises(ValueError, match="ancestors"):
        slice_corpus(data, ["rb"], dependency_policy="reject")
    bounded = slice_corpus(data, ["rb"], dependency_policy="boundary", satisfied_predecessors={"a"})
    assert len(bounded.requests) == 1
    assert bounded.events[0].boundary_predecessors == ["a"]
    assert validate_data(bounded).status == "satisfied"


def test_clone_session_preserves_terminal_tool_and_explicit_completion():
    data = CorpusData(
        sessions=[Session(id="s", turn_ids=["t"])],
        turns=[
            Turn(
                id="t",
                session_id="s",
                event_ids=["llm", "tool", "done"],
                root_ids=["llm"],
                sink_ids=["done"],
                completion_rule="explicit",
                completion_event_id="done",
            )
        ],
        events=[
            Event(id="llm", type="llm_request", request_id="r", session_id="s", turn_id="t"),
            Event(
                id="tool", type="external_tool", external_duration_us=7, session_id="s", turn_id="t"
            ),
            Event(id="done", type="response_complete", session_id="s", turn_id="t"),
        ],
        requests=[Request(id="r", session_id="s", turn_id="t", event_id="llm")],
        edges=[Edge(src="llm", dst="tool"), Edge(src="tool", dst="done")],
    )
    result = clone_session(data, "s", "copy")
    assert len(result.events) == 3
    assert len(result.edges) == 2
    assert result.turns[0].completion_rule == "explicit"
    assert not result.sessions[0].truncated
    from agentgen.replay import replay

    runtime = replay(result, {result.sessions[0].id: 0}, {result.requests[0].id: 3})
    assert runtime.session_finishes_us[result.sessions[0].id] == 10


def test_repeated_time_transform_keeps_initial_observed_value():
    source = CorpusData(requests=[Request(id="r", observed_arrival_us=10)])
    result = time_transform(time_transform(source, factor=2), factor=3)
    assert result.requests[0].observed_arrival_us == 60
    assert result.requests[0].metadata["original_time_values"] == {"observed_arrival_us": 10}


def test_counterfactual_output_resize_cannot_silently_mutate_composite_successor():
    data = context_corpus()
    from agentgen.schema import SequenceSpan

    data.sequences[2] = Sequence(
        id="i2",
        length=4,
        representation="composite",
        parts=[SequenceSpan(sequence_id="i1"), SequenceSpan(sequence_id="o1")],
    )
    data.requests[1].input_length = 4
    before = materialize_sequence(data.sequences[2], {s.id: s for s in data.sequences})
    result = output_resize(data, "r1", tokens=[8, 9, 10], policy="fixed_input_counterfactual")
    after = materialize_sequence(
        next(s for s in result.sequences if s.id == "i2"), {s.id: s for s in result.sequences}
    )
    assert after == before
    assert result.requests[1].input_length == 4
    assert validate_data(result).status == "satisfied"

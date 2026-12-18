import json
import random
from pathlib import Path

import pytest

from agentgen.replay import replay
from agentgen.schema import CorpusData, Edge, Event, Request, Session, Turn
from agentgen.transforms import clone

CASES = {
    c["id"]: c for c in json.loads(Path("tests/fixtures/reference_cases.json").read_text())["cases"]
}


def parallel_corpus():
    case = CASES["parallel_dag"]
    data = CorpusData(sessions=[Session(id="s", turn_ids=["t1", "t2"])])
    durations = {}
    for number in (1, 2):
        source = case[f"turn{number}"]
        tid = f"t{number}"
        turn = Turn(
            id=tid,
            session_id="s",
            index=number - 1,
            event_ids=[n["id"] for n in source["nodes"]],
            think_time_us=case["think_time"] * 1000 if number == 1 else None,
        )
        for node in source["nodes"]:
            llm = node["type"] == "llm"
            event = Event(
                id=node["id"],
                type="llm_request" if llm else node["type"],
                session_id="s",
                turn_id=tid,
                request_id=node["id"] if llm else None,
                external_duration_us=None if llm else node["duration"] * 1000,
                observed_duration_us=999999999,
            )
            data.events.append(event)
            if llm:
                data.requests.append(
                    Request(
                        id=node["id"],
                        event_id=node["id"],
                        session_id="s",
                        turn_id=tid,
                        input_length=1,
                        output_length=1,
                    )
                )
                durations[node["id"]] = node["duration"] * 1000
        data.turns.append(turn)
        data.edges.extend(Edge(src=a, dst=b) for a, b in source["edges"])
    return data, durations


def test_parallel_fixture_and_counterfactual_service_time():
    data, durations = parallel_corpus()
    case = CASES["parallel_dag"]
    for changed, expected in [
        (durations, case["expected"]),
        ({**durations, "r1": 20000}, case["counterfactual"]["expected"]),
    ]:
        result = replay(data, {"s": 0}, changed)
        assert {e.id: e.start_us for e in result.events} == {
            k: v * 1000 for k, v in expected["starts"].items()
        }
        assert {e.id: e.finish_us for e in result.events} == {
            k: v * 1000 for k, v in expected["finishes"].items()
        }
    assert data.events[0].observed_duration_us == 999999999


def test_recorded_vs_causal_never_adds_wait_twice():
    data = CorpusData(
        requests=[
            Request(id="r1", input_length=1, output_length=1),
            Request(id="r2", input_length=1, output_length=1),
        ]
    )
    result = replay(data, {"r1": 0, "r2": 16000}, {"r1": 20000, "r2": 1000}, policy="request")
    assert result.events[1].start_us == 16000
    assert result.events[0].finish_us == 20000


def test_failed_branch_aborts_descendants_but_not_parallel_branch():
    data, durations = parallel_corpus()
    result = replay(data, {"s": 0}, durations, failures={"tool": "failed"})
    events = {e.id: e for e in result.events}
    assert events["sub"].status == "completed"
    assert events["join"].status == "not_executed"
    assert events["r2"].status == "not_executed"
    assert events["r3"].status == "not_executed"
    assert result.session_finishes_us["s"] is None


def test_missing_durations_and_think_times_are_not_zero():
    data, durations = parallel_corpus()
    with pytest.raises(ValueError, match="injected service duration"):
        replay(data, {"s": 0}, {})
    data.turns[0].think_time_us = None
    with pytest.raises(ValueError, match="unknown think"):
        replay(data, {"s": 0}, durations)
    result = replay(data, {"s": 0}, durations, missing_think_policy="zero_synthetic")
    assert next(e for e in result.events if e.id == "r3").start_us == 21000


def test_fixed_active_rate_depends_on_service_time():
    original, _ = parallel_corpus()
    combined = CorpusData()
    for copy in range(4):
        item = clone(original, str(copy))
        for table in ("requests", "sessions", "turns", "events", "edges"):
            getattr(combined, table).extend(getattr(item, table))
    fast = replay(combined, {}, lambda event: 1000, policy="fixed_active", population=2)
    slow = replay(combined, {}, lambda event: 10000, policy="fixed_active", population=2)
    assert max(fast.session_finishes_us.values()) < max(slow.session_finishes_us.values())
    starts = sorted(e.start_us for e in fast.events if e.request_id is not None)
    assert starts[:2] == [0, 0]


def test_turn_driver_rejects_or_queues_context_conflict():
    data, durations = parallel_corpus()
    with pytest.raises(ValueError, match="before prior turn"):
        replay(data, {"t1": 0, "t2": 1}, durations, policy="turn", turn_conflict="reject")
    result = replay(data, {"t1": 0, "t2": 1}, durations, policy="turn", turn_conflict="queue")
    assert next(e for e in result.events if e.id == "r3").start_us == 28000


def test_random_parallel_graph_against_independent_recursive_oracle():
    rng = random.Random(199)
    for trial in range(20):
        ids = [f"e{i}" for i in range(30)]
        durations = {eid: rng.randrange(20) for eid in ids}
        edges = [
            Edge(src=ids[i], dst=ids[j], delay_us=rng.randrange(5))
            for i in range(30)
            for j in range(i + 1, 30)
            if rng.random() < 0.08
        ]
        data = CorpusData(
            sessions=[Session(id="s", turn_ids=["t"])],
            turns=[Turn(id="t", session_id="s", event_ids=ids)],
            events=[
                Event(id=eid, type="llm_request", request_id=eid, session_id="s", turn_id="t")
                for eid in ids
            ],
            requests=[
                Request(
                    id=eid,
                    event_id=eid,
                    session_id="s",
                    turn_id="t",
                    input_length=1,
                    output_length=1,
                )
                for eid in ids
            ],
            edges=edges,
        )
        expected_finish = {}
        expected_start = {}
        for eid in ids:
            begin = max([7, *(expected_finish[e.src] + e.delay_us for e in edges if e.dst == eid)])
            expected_start[eid] = begin
            expected_finish[eid] = begin + durations[eid]
        result = replay(data, {"s": 7}, durations)
        assert {e.id: e.start_us for e in result.events} == expected_start
        assert {e.id: e.finish_us for e in result.events} == expected_finish


def test_replay_rejects_cross_session_execution_dependency():
    data = CorpusData(
        requests=[
            Request(id=f"r{i}", session_id=f"s{i}", turn_id=f"t{i}", event_id=f"e{i}")
            for i in range(2)
        ],
        sessions=[Session(id=f"s{i}", turn_ids=[f"t{i}"]) for i in range(2)],
        turns=[Turn(id=f"t{i}", session_id=f"s{i}", event_ids=[f"e{i}"]) for i in range(2)],
        events=[
            Event(
                id=f"e{i}",
                type="llm_request",
                request_id=f"r{i}",
                session_id=f"s{i}",
                turn_id=f"t{i}",
            )
            for i in range(2)
        ],
        edges=[Edge(src="e0", dst="e1")],
    )
    with pytest.raises(ValueError, match="cross-session"):
        replay(data, {"s0": 0, "s1": 0}, {"r0": 5, "r1": 3})


def test_replay_measurement_completion_at_end_is_finished():
    data = CorpusData(requests=[Request(id="r")])
    result = replay(data, {"r": 0}, {"r": 10}, policy="request", measurement_end_us=10)
    assert result.metadata["measurement_requests"] == 1
    assert result.metadata["unfinished_at_measurement_end"] == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"starts": {"r": True}},
        {"starts": {"r": 0}, "measurement_end_us": 1.5},
        {"starts": {"r": 0}, "reentry_delay_us": True},
    ],
)
def test_replay_requires_integer_time_values(kwargs):
    with pytest.raises(ValueError, match="integer"):
        replay(
            CorpusData(requests=[Request(id="r")]),
            service_durations={"r": 1},
            policy="request",
            **kwargs,
        )


def test_causal_replay_cannot_drop_requests_outside_the_graph():
    data, durations = parallel_corpus()
    data.requests.append(Request(id="stray", session_id="s", turn_id="t1"))
    calls = []
    with pytest.raises(ValueError, match="request"):
        replay(data, {"s": 0}, lambda event: calls.append(event.id) or durations[event.id])
    assert calls == []

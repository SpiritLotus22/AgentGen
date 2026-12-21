"""Hand-solvable release oracles for paired session plans."""

from __future__ import annotations

from heapq import heappop, heappush

import pytest

from agentgen.api import (
    Behavior,
    CorpusData,
    CorpusWriter,
    SessionDriver,
    compile_sessions,
    replay,
)
from agentgen.prefix_runs import pack
from agentgen.schema import Edge, Event, Request, Sequence, Session, Turn


def small():
    data = CorpusData(sessions=[Session(id="s", turn_ids=["x", "y"])])
    for i, (tid, keys, roots, sinks) in enumerate(
        [
            ("x", ["a", "b", "c", "d", "join"], ["a"], ["join", "d"]),
            ("y", ["e"], ["e"], ["e"]),
        ]
    ):
        data.turns.append(
            Turn(
                id=tid,
                index=i,
                session_id="s",
                event_ids=keys,
                root_ids=roots,
                sink_ids=sinks,
                think_time_us=7 if i == 0 else None,
            )
        )
        for key in keys:
            link = {"session_id": "s", "turn_id": tid}
            kind = {
                "b": "external_tool",
                "c": "external_tool",
                "d": "delay",
                "join": "barrier",
            }.get(key, "llm_request")
            data.events.append(
                Event(
                    id=key,
                    type=kind,
                    **link,
                    observed_duration_us=9999,
                    external_duration_us={"b": 5, "c": 9, "d": 2}.get(key),
                    request_id=key if kind == "llm_request" else None,
                )
            )
            if kind == "llm_request":
                data.requests.append(
                    Request(
                        id=key,
                        **link,
                        event_id=key,
                        input_length=65,
                        output_length=0 if key == "a" else 8,
                    )
                )
    for a, b, d in [
        ("a", "b", 0),
        ("a", "c", 0),
        ("a", "d", 3),
        ("b", "join", 0),
        ("c", "join", 0),
    ]:
        data.edges.append(Edge(src=a, dst=b, delay_us=d))
    return data


def execute(plan, duration=10):
    driver = SessionDriver(plan, [100])
    queue, times = [], {}

    def enqueue(items):
        for i, t in items:
            e = driver.events[i]
            end = t + (duration if e.kind == "llm_request" else e.wait_us)
            heappush(queue, (end, i))
            times[e.id] = (t, end)

    enqueue(driver.initial)
    while queue:
        end, i = heappop(queue)
        enqueue(driver.complete(i, end))
    assert driver.remaining == 0
    return times


def test_fixed_population_and_releases():
    data = small()
    source = data.model_dump()
    base = compile_sessions(data)
    assert base.vary(Behavior()) is base
    assert base.summary()["zero_output"] == 1
    assert base.summary()["known_pages"] is None
    assert base.summary()["tool_us"] == {"count": 2, "p50": 5, "p90": 9, "p99": 9}
    assert execute(base) == {
        "a": (100, 110),
        "b": (110, 115),
        "c": (110, 119),
        "d": (113, 115),
        "join": (119, 119),
        "e": (126, 136),
    }
    # The legacy reference evaluates an entire timeline, including both Turn sinks.
    for duration in (0, 17, 1_000_000):
        ref = replay(data, {"s": 100}, {"a": duration, "e": duration})
        assert execute(base, duration) == {e.id: (e.start_us, e.finish_us) for e in ref.events}
    serial = base.vary(Behavior(tool_lanes=1))
    assert serial.summary()["max_sibling_tools"] == 1
    assert execute(serial)["e"] == (131, 141)
    assert execute(base.vary(Behavior(tool_lanes=2))) == execute(base)
    fast = base.vary(Behavior(tool_us=0, think_us=0))
    assert fast.sessions[0].events[-1].think_source == "synthetic"
    assert base.sessions[0].events[-1].think_source == "unknown"
    assert execute(fast)["e"] == (115, 125)  # delay branch still costs 3+2
    assert fast.summary()["tool_sources"] == {"synthetic": 2}
    assert execute(base.vary(Behavior(tool_us=3, tool_lanes=1, think_us=1)))["e"] == (117, 127)
    assert data.model_dump() == source
    assert execute(base)["e"] == (126, 136)
    with pytest.raises(ValueError, match="unmodified"):
        fast.vary(Behavior(think_us=0))


def test_inexact_requires_explicit_plan():
    data = small()
    data.requests[0].input_length_exact = False
    with pytest.raises(ValueError, match="planned"):
        compile_sessions(data)
    data.requests[0].planned_input_length = 12
    assert compile_sessions(data).sessions[0].events[0].input_length == 12


def test_rejections_and_failure():
    base = compile_sessions(small())
    for starts in ([], [False], [-1], [1.5], [0, 1]):
        with pytest.raises(ValueError):
            SessionDriver(base, starts)
    driver = SessionDriver(base, [0])
    with pytest.raises(ValueError):
        driver.complete(1, 5)
    assert driver.complete(0, 10) == [(1, 10), (2, 10), (3, 13)]
    with pytest.raises(ValueError):
        driver.complete(0, 10)
    with pytest.raises(ValueError):
        driver.complete(1, 14)
    with pytest.raises(ValueError):
        driver.complete(1, 9, "cancelled")
    assert driver.complete(1, 12, "failed") == []
    assert driver.complete(3, 15) == []
    assert driver.complete(2, 19) == []
    assert driver.remaining == 0
    assert driver.status == [
        "completed",
        "failed",
        "completed",
        "completed",
        "not_executed",
        "not_executed",
    ]
    for config in (
        {"tool_us": False},
        {"think_us": -1},
        {"tool_lanes": 0},
        {"prefix_limit_tokens": 0.5},
        {"tool_s": 2},
    ):
        with pytest.raises(ValueError):
            Behavior(**config)
    with pytest.raises(ValueError, match="prefix"):
        base.vary(Behavior(prefix_limit_tokens=0))


@pytest.mark.parametrize(
    "bad",
    [
        "missing_wait",
        "missing_think",
        "boundary",
        "cycle",
        "no_sinks",
        "truncated",
        "no_length",
        "cross_turn",
    ],
)
def test_no_silent_repair(bad):
    data = small()
    if bad == "missing_wait":
        data.events[1].external_duration_us = None
    elif bad == "missing_think":
        data.turns[0].think_time_us = None
    elif bad == "boundary":
        data.events[0].boundary_predecessors = ["unknown"]
    elif bad == "cycle":
        data.edges.append(Edge(src="join", dst="a"))
    elif bad == "no_sinks":
        data.turns[0].sink_ids = []
    elif bad == "truncated":
        data.sessions[0].truncated = True
    elif bad == "no_length":
        data.requests[0].input_length = None
    else:
        data.edges.append(Edge(src="d", dst="e"))
    with pytest.raises(ValueError):
        compile_sessions(data)


def packed(tmp_path):
    data = CorpusData()
    payloads = {}
    for sid, ns in [("s1", "week"), ("s2", "week"), ("s3", "other")]:
        ids = [sid + "a", sid + "b"]
        data.sessions.append(Session(id=sid, turn_ids=[sid]))
        data.turns.append(
            Turn(id=sid, index=0, session_id=sid, event_ids=ids, root_ids=ids, sink_ids=ids)
        )
        for i, key in enumerate(ids):
            length = 65 if not i else 64
            data.events.append(
                Event(id=key, session_id=sid, turn_id=sid, type="llm_request", request_id=key)
            )
            data.requests.append(
                Request(
                    id=key,
                    session_id=sid,
                    turn_id=sid,
                    event_id=key,
                    input_sequence_id=key,
                    input_length=length,
                    output_length=2,
                )
            )
            data.sequences.append(
                Sequence(
                    id=key,
                    length=length,
                    unknown_tail_length=length - 64,
                    representation="symbolic",
                    payload_ref=key,
                )
            )
            payloads[key] = pack(ns, [7, 11, 12, 13])
    writer = CorpusWriter(tmp_path / "test", packed_prefix=True, metadata={"prefix_blocks": 24})
    for table in ("sessions", "turns", "events", "requests"):
        writer.write(table, getattr(data, table))
    writer.write_prefix_runs(data.sequences, payloads)
    return writer.finish()


def test_namespace_tail_grain_and_footprint(tmp_path):
    corpus = packed(tmp_path)
    plan = compile_sessions(corpus, page_tokens=32)

    def paths(view):
        return [e.pages for g in view.sessions for e in g.events]

    assert paths(plan) == [(1, 2), (1,), (1, 2), (1,), (3, 4), (3,)]
    assert plan.summary()["known_pages"] == 9
    assert plan.summary()["repeated_pages"] == 5
    assert plan.summary()["within_session_repeated_pages"] == 3
    isolated = plan.vary(Behavior(isolate_sessions=True))
    assert isolated.summary()["repeated_pages"] == 3
    limited = plan.vary(Behavior(prefix_limit_tokens=32))
    assert limited.summary()["repeated_pages"] == 4
    private = plan.vary(Behavior(prefix_limit_tokens=0))
    assert private.summary()["repeated_pages"] == 0
    for view in (limited, private, isolated):
        assert list(map(len, paths(view))) == [2, 1, 2, 1, 2, 1]
        assert view.summary()["input_tokens"] == 387
    with pytest.raises(ValueError, match="multiple"):
        plan.vary(Behavior(prefix_limit_tokens=31))
    for invalid in (0, True, 31):
        with pytest.raises(ValueError):
            compile_sessions(corpus, page_tokens=invalid)


def test_behavior_plot(tmp_path):
    from agentgen.api import plot_behavior
    from agentgen.behavior_plot import _samples

    plan = compile_sessions(small())
    assert _samples(plan) == ([5e-6, 9e-6], [7e-6], [2], [])
    plans = {"serial": Behavior(tool_lanes=1, tool_us=0)}
    target = tmp_path / "comparison.png"
    report = plot_behavior(plan, plans, target)
    assert target.read_bytes().startswith(b"\x89PNG")
    assert report["serial"]["tool_us"]["p90"] == 0
    assert report["source"]["max_sibling_tools"] == 2
    with pytest.raises(FileExistsError):
        plot_behavior(plan, plans, target)

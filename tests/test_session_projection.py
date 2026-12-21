"""Whole-session selection against fixed external clocks and event-indexed metrics."""

from dataclasses import replace
from itertools import combinations, permutations

import pytest

from agentgen.behavior import Behavior, SessionEvent, SessionGraph, SessionPlan
from agentgen.errors import AgentGenError
from agentgen.session_panel import select_sessions
from agentgen.session_projection import project_sessions


def example():
    graphs = []
    for i, name in enumerate(("aa", "bb", "cc", "dd")):
        start = SessionEvent(name + "0", 0, "llm_request", (), 0, 20 + i, 0)
        tools = tuple(
            SessionEvent(name + str(j + 1), 0, "external_tool", ((0, j),), 4 + j)
            for j in range(i + 1)
        )
        join = SessionEvent(
            name + "z", 1, "llm_request", tuple((j + 1, 2) for j in range(i + 1)), 0, 50, 5
        )
        graphs.append(SessionGraph(name, (start, *tools, join)))
    return SessionPlan(tuple(graphs), 512, "test")


def test_all_subsets_and_execution_orders():
    source = example()
    for order in permutations(source.sessions):
        full = replace(source, sessions=order)
        starts = (20, 20, 0, 500)
        for size in range(1, 5):
            for pick in combinations(source.sessions, size):
                remaining = tuple(g for g in source.sessions if g not in pick)
                sample = select_sessions(replace(source, sessions=pick + remaining), count=size)
                view = project_sessions(full, sample, starts)
                want = [i for i in range(4) if order[i] in pick]
                assert list(view.session_indices) == want
                assert view.starts_us == tuple(starts[i] for i in want)
                indices = [
                    j
                    for j, (sid, _) in enumerate((g.id, e) for g in order for e in g.events)
                    if sid in {g.id for g in pick}
                ]
                assert list(view.event_indices) == indices
                flat = [e for g in order for e in g.events]
                assert view.driver().events == tuple(flat[j] for j in indices)
                for scope, wanted in [
                    ("requests", [j for j in indices if flat[j].input_length]),
                    ("positive_output", [j for j in indices if flat[j].output_length]),
                    ("events", indices),
                ]:
                    assert view.values({j: -j for j in wanted}, scope=scope) == tuple(
                        -j for j in wanted
                    )
                    assert view.report()[scope] == len(wanted)


def test_fork_join_and_new_clock():
    source = example()
    view = project_sessions(source, select_sessions(source, count=1, offset=1), [0, 30, 40, 50])
    assert view.indices("requests") == (3, 6)
    assert view.indices("positive_output") == (6,)
    a, b = view.driver(), view.driver()
    assert a.initial == b.initial == ((0, 30),)
    assert a.complete(0, 34) == [(1, 34), (2, 35)]
    assert a.complete(1, 38) == []
    assert a.complete(2, 40) == [(3, 42)]
    a.complete(3, 47)
    assert a.remaining == 0 and b.remaining == 4
    assert b.complete(0, 50) == [(1, 50), (2, 51)]
    assert b.complete(1, 54, "failed") == []
    assert b.complete(2, 56) == []
    assert b.status[3] == "not_executed" and b.remaining == 0


@pytest.mark.parametrize("times", [None, (), (-1, 0, 0, 0), [1, True, 1, 1], [0, 0, 0, 2**63]])
def test_invalid_starts(times):
    plan = example()
    with pytest.raises(AgentGenError):
        project_sessions(plan, select_sessions(plan), times)


def test_provenance_and_complete_graph():
    source = example()
    sample = select_sessions(source, count=2)
    a, b, c, d = source.sessions
    for different in [
        replace(source, revision="other"),
        replace(source, page_tokens=256),
        replace(source, behavior=Behavior(tool_us=1)),
        replace(source, sessions=(a, b)),
        replace(source, sessions=(a, b, c, c)),
        replace(source, sessions=(replace(a, id="foreign"), b, c, d)),
        replace(source, sessions=(a, replace(b, events=b.events[:-1]), c, d)),
    ]:
        with pytest.raises(AgentGenError):
            project_sessions(different, sample, range(4))
    with pytest.raises(AgentGenError):
        project_sessions(source, replace(sample, session_key="other"), range(4))
    with pytest.raises(AgentGenError):
        project_sessions(
            source, replace(sample, plan=replace(sample.plan, sessions=(a, a))), range(4)
        )
    view = project_sessions(source, sample, range(4))
    with pytest.raises(AgentGenError) as exc:
        view.values({2: 1}, scope="positive_output")
    assert exc.value.status == "unavailable" and exc.value.details["missing"] == 1
    with pytest.raises(AgentGenError):
        view.indices("bad")
    with pytest.raises(AgentGenError):
        view.values({False: 0}, scope="events")


def test_filter_and_hash_binding():
    source = example()
    sample = select_sessions(source, context_limit=55)
    first = project_sessions(source, sample, range(4))
    assert first.report()["positive_output"] == 4
    changed = project_sessions(source, sample, [1, 1, 2, 3])
    assert first.report()["mapping_sha256"] != changed.report()["mapping_sha256"]
    a, b, c, d = source.sessions
    changed = replace(a, events=(replace(a.events[0], input_length=200), *a.events[1:]))
    source = replace(source, sessions=(changed, b, c, d))
    sample = select_sessions(source, context_limit=55, on_overflow="exclude_session")
    view = project_sessions(source, sample, range(4))
    assert view.session_indices == (1, 2, 3)
    assert view.indices("events") == tuple(range(3, 18))
    assert view.report()["positive_output"] == 3

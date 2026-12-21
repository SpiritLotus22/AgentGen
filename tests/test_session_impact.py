"""Independent longest-path enumeration and paired release-shift checks."""

import json
from dataclasses import replace
from random import Random

import pytest

from agentgen.behavior import SessionEvent, SessionGraph, SessionPlan
from agentgen.errors import AgentGenError
from agentgen.session_audit import EventTiming
from agentgen.session_impact import compare_session_traces, trace_session_run


def call(key, parents=(), output=1):
    return SessionEvent(key, 0, "llm_request", parents, 0, 9, output)


def pair():
    g = SessionGraph(
        "secret-session",
        (call("z", ((1, 4), (2, 2))), call("a"), call("b"), call("last", ((0, 2),))),
    )
    plan = SessionPlan((g,), 512, "test")

    def run(x, y, first):
        join = max(x + 4, y + 2)
        return [
            EventTiming("b", "completed", 0, y, y),
            EventTiming("a", "completed", 0, x, x),
            EventTiming("last", "completed", join + 16, join + 20, join + 18),
            EventTiming("z", "completed", join, join + 14, join + first),
        ]

    return plan, run(4, 12, 9), run(16, 5, 6)


def log(plan, records, key="private-key"):
    return trace_session_run(plan, [0], iter(records), external_key=key)


def test_same_earliest_token_is_different_from_same_latency():
    plan, a, b = pair()
    view = compare_session_traces(log(plan, a), log(plan, b))
    r = {v.event_id: v for v in view.requests}
    assert r["z"].ready_delta_us == 6
    assert r["z"].ttft_delta_us == -3 and r["z"].first_delta_us == 3
    assert r["last"].ttft_delta_us == 0 and r["last"].first_delta_us == 6
    assert r["b"].on_reference_path and not r["b"].on_candidate_path
    session = view.sessions[0]
    assert session.reference_path == ("b", "z", "last")
    assert session.candidate_path == ("a", "z", "last")
    assert session.span_delta_us == 6
    assert session.reference_path_delta_us == -7 and session.candidate_path_delta_us == 12
    report = view.report(threshold_us=3, slo_us=6)
    summary = report["impact"]
    assert summary["path_changed"] == 1
    assert summary["path_range"]["p90_us"] == 19
    assert summary["slo"] == {"gained": 2, "lost": 1, "both": 1, "neither": 0}
    assert summary["unchanged_ttft_later_first"] == summary["faster_ttft_later_first"] == 1
    assert summary["first"]["later"] == 3 and summary["span"]["later"] == 1
    assert "secret-session" not in repr(view)
    assert not any(t in json.dumps(report) for t in ("secret-session", "private-key", '"last"'))
    reverse = compare_session_traces(log(plan, b), log(plan, a))
    other = reverse.report(threshold_us=3, slo_us=6)["impact"]
    assert other["slower_ttft_earlier_first"] == other["unchanged_ttft_earlier_first"] == 1
    assert other["slo"]["lost"] == 2


def test_zero_output_on_path_contributes_to_span_only():
    g = SessionGraph("g", (call("z", output=0), call("x", ((0, 0),))))
    p = SessionPlan((g,), None, None)

    def records(t):
        return [EventTiming("z", "completed", 0, t), EventTiming("x", "completed", t, t + 5, t + 1)]

    view = compare_session_traces(log(p, records(5)), log(p, records(8)))
    assert len(view.requests) == 1
    assert view.sessions[0].span_delta_us == 3
    assert view.requests[0].first_delta_us == 3
    assert view.report(threshold_us=3, slo_us=0)["impact"]["slo"]["neither"] == 1


@pytest.mark.parametrize("change", ("missing", "cancelled", "failed"))
def test_no_complete_case_bias(change):
    plan, a, b = pair()
    if change == "missing":
        b[0] = replace(b[0], first_token_us=None)
    else:
        b[0] = EventTiming("b", change, 0, 2)
        b[2:] = [EventTiming(e.event_id, "not_executed") for e in b[2:]]
    view = compare_session_traces(log(plan, a), log(plan, b))
    assert not view.requests and not view.sessions
    report = view.report(threshold_us=1, slo_us=10)
    assert report["status"] == "unavailable" and report["impact"] is report["effects"] is None


def test_exogenous_mismatch_and_wrong_record():
    p, a, b = pair()
    with pytest.raises(AgentGenError, match="different"):
        compare_session_traces(log(p, a), log(p, b, "another"))
    with pytest.raises(AgentGenError):
        compare_session_traces(log(p, a), log(p, b).audit)
    with pytest.raises(AgentGenError):
        log(p, b[:-1])


@pytest.mark.parametrize("bad", [False, -1, 2**63, 1.2, "10", None])
def test_deadline(bad):
    p, a, b = pair()
    with pytest.raises(AgentGenError):
        compare_session_traces(log(p, a), log(p, b)).report(threshold_us=10, slo_us=bad)


def test_ties_choose_by_id_and_keep_terminal_zero_duration():
    g = SessionGraph("g", (call("b"), call("a"), call("z", ((0, 0), (1, 0))), call("zz")))
    p = SessionPlan((g,), None, None)
    events = [EventTiming(e.id, "completed", 0, 0, 0) for e in g.events]
    view = compare_session_traces(log(p, events), log(p, events[::-1]))
    assert view.sessions[0].reference_path == view.sessions[0].candidate_path == ("a", "z")
    assert view.report(threshold_us=1, slo_us=0)["impact"]["slo"]["both"] == 4


def test_permuted_multiple_sessions():
    p, a, b = pair()
    other = SessionGraph("other", (call("private-event"),))
    p = replace(p, sessions=(*p.sessions, other))
    q = replace(p, sessions=p.sessions[::-1])
    row = EventTiming("private-event", "completed", 7, 8, 7)
    left = trace_session_run(p, [0, 7], a + [row], external_key="same")
    right = trace_session_run(q, [7, 0], [row, *b], external_key="same")
    view = compare_session_traces(left, right)
    assert [v.span_delta_us for v in view.sessions] == [0, 6]
    assert (
        view.report(threshold_us=2, slo_us=5, estimator="linear")["impact"]["span"]["p90_us"] == 5.4
    )


def test_all_paths_oracle_with_tied_branches_and_several_sinks():
    rng = Random(127)
    # Different enumeration from the production backtrace. Keep every root-to-node path.
    for size in range(1, 12):
        for _ in range(16):
            paths = []
            graph = []
            for i in range(size):
                parents = tuple((k, rng.randrange(4)) for k in range(i) if rng.random() < 0.34)
                row = call(f"call-{i}", parents)
                graph.append(row)
                paths.append(
                    [(path + (i,), weight + d) for k, d in parents for path, weight in paths[k]]
                    or [((i,), 0)]
                )
            sinks = set(range(size)) - {p for e in graph for p, _ in e.parents}
            all_paths = [v for i in sinks for v in paths[i]]
            p = SessionPlan((SessionGraph("s", tuple(graph)),), None, "x")
            runs = []
            lengths = []
            for _ in range(2):
                cost = [rng.randrange(8) for _ in graph]

                def duration(item, cost=cost):
                    path, delay = item
                    return delay + sum(cost[j] for j in path)

                lengths.append(
                    {tuple(graph[j].id for j in path): duration((path, d)) for path, d in all_paths}
                )
                records = []
                for i, e in enumerate(graph):
                    end = max(map(duration, paths[i]))
                    records.append(EventTiming(e.id, "completed", end - cost[i], end, end))
                rng.shuffle(records)
                runs.append(log(p, records))
            x, y = lengths
            view = compare_session_traces(*runs)
            s = view.sessions[0]
            assert x[s.reference_path] == max(x.values())
            assert y[s.candidate_path] == max(y.values())
            assert s.span_delta_us == max(y.values()) - max(x.values())
            assert s.reference_path_delta_us == y[s.reference_path] - x[s.reference_path]
            assert s.candidate_path_delta_us == y[s.candidate_path] - x[s.candidate_path]
            assert s.reference_path_delta_us <= s.span_delta_us <= s.candidate_path_delta_us

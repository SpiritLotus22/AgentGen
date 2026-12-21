"""Independent timing examples. All values are integer microseconds."""

from dataclasses import replace
from random import Random

import numpy as np
import pytest

from agentgen.behavior import SessionEvent, SessionGraph, SessionPlan
from agentgen.errors import AgentGenError
from agentgen.session_audit import EventTiming, audit_session_run, compare_session_runs


def plan():
    # The sink appears before its parents in the input. The second root has no output.
    graph = SessionGraph(
        "task",
        (
            SessionEvent("sink", 1, "llm_request", ((2, 7), (3, 2)), 0, 15, 4),
            SessionEvent("call", 0, "llm_request", (), 0, 13, 8),
            SessionEvent("a", 0, "external_tool", ((1, 3),), 5),
            SessionEvent("b", 0, "external_tool", ((1, 4),), 13),
        ),
    )
    other = SessionGraph("zero", (SessionEvent("empty", 0, "llm_request", (), 0, 4, 0),))
    return SessionPlan((graph, other), 512, "rev")


def rows():
    return [
        EventTiming("b", "completed", 54, 67),
        EventTiming("sink", "completed", 69, 100, 89),
        EventTiming("call", "completed", 25, 50, 35),
        EventTiming("empty", "completed", 75, 85),
        EventTiming("a", "completed", 53, 58),
    ]


def checked(items, source=None):
    return audit_session_run(source or plan(), [25, 75], items, external_key="seed")


def test_full_dag_and_identity():
    ok = checked(rows())
    report = ok.report()
    assert ok.complete and report["zero_output"] == 1
    assert report["ttft"] == {"count": 2, "p50_us": 10, "p90_us": 20, "p99_us": 20}
    assert report["session"]["p90_us"] == 75
    assert report["event_status"] == {"completed": 5}
    assert ok.report(estimator="linear")["ttft"]["p90_us"] == 19
    reversed_plan = replace(plan(), sessions=plan().sessions[::-1])
    other = audit_session_run(reversed_plan, [75, 25], reversed(rows()), external_key="seed")
    assert ok == other
    pair = compare_session_runs(ok, other, threshold_us=1)
    assert pair["status"] == "ok" and pair["effects"]["within"] == 2
    assert not any(s in str(pair) for s in ("task", "sink", "empty", "seed"))


@pytest.mark.parametrize(
    "index,change",
    [
        (0, {"ready_us": 55}),
        (0, {"finish_us": 66}),
        (1, {"ready_us": 68}),
        (3, {"first_token_us": 80}),
        (4, {"first_token_us": 54}),
        (2, {"ready_us": 24}),
    ],
)
def test_impossible_clock(index, change):
    a = rows()
    a[index] = replace(a[index], **change)
    with pytest.raises(AgentGenError):
        checked(a)


@pytest.mark.parametrize(
    "args",
    [
        ("", "completed", 0, 1),
        ("x", "unknown", 0, 1),
        ("x", "completed", True, 2),
        ("x", "completed", -1, 1),
        ("x", "completed", 1, 2**63),
        ("x", "completed", 2, 2, 3),
        ("x", "failed", 7, 8, 6),
        ("x", "not_executed", 1),
        ("x", "cancelled", 1, 0),
    ],
)
def test_bad_event(args):
    with pytest.raises(AgentGenError):
        EventTiming(*args)


def test_missing_and_duplicate():
    with pytest.raises(AgentGenError) as e:
        checked(rows()[:-1])
    assert e.value.status == "unavailable" and e.value.details["missing"] == 1
    with pytest.raises(AgentGenError, match="duplicate"):
        checked(rows() + rows()[:1])
    with pytest.raises(AgentGenError, match="foreign"):
        checked(rows() + [EventTiming("extra", "not_executed")])
    a = rows()
    a[1] = replace(a[1], first_token_us=None)
    incomplete = checked(a)
    report = incomplete.report()
    assert not incomplete.complete and report["missing_first"] == 1
    assert report["completed_with_first"] == 1 and report["ttft"]["p90_us"] is None
    assert compare_session_runs(checked(rows()), incomplete, threshold_us=5)["effects"] is None


@pytest.mark.parametrize("state", ["failed", "cancelled"])
def test_failure_blocks_only_descendants(state):
    a = rows()
    a[4] = EventTiming("a", state, 53, 55)
    with pytest.raises(AgentGenError, match="predecessors"):
        checked(a)
    a[1] = EventTiming("sink", "not_executed")
    actual = checked(a)
    report = actual.report()
    assert report["completed_sessions"] == 1 and report["event_status"] == {
        "completed": 3,
        "not_executed": 1,
        state: 1,
    }
    assert compare_session_runs(checked(rows()), actual, threshold_us=1)["status"] == "unavailable"
    a[0] = EventTiming("b", "not_executed")
    with pytest.raises(AgentGenError):
        checked(a)


def test_mismatched_inputs_and_threshold():
    ok = checked(rows())
    a, b = plan().sessions
    modified = replace(a, events=(replace(a.events[0], pages=(331,)), *a.events[1:]))
    for item in (
        checked(rows(), replace(plan(), revision="changed")),
        checked(rows(), replace(plan(), sessions=(modified, b))),
        audit_session_run(plan(), [25, 75], rows(), external_key="other"),
    ):
        with pytest.raises(AgentGenError, match="different"):
            compare_session_runs(ok, item, threshold_us=2)
    for bad in (False, -1, 0, 3.1):
        with pytest.raises(AgentGenError):
            compare_session_runs(ok, ok, threshold_us=bad)
    with pytest.raises(AgentGenError):
        ok.report(estimator="bad")
    with pytest.raises(AgentGenError):
        audit_session_run(plan(), [25, 75], rows(), external_key="")


def test_quantile_of_differences_is_not_difference_of_quantiles():
    a = rows()
    a[1] = replace(a[1], first_token_us=79)
    a[2] = replace(a[2], first_token_us=45)
    pair = compare_session_runs(checked(rows()), checked(a), threshold_us=10)
    stats = pair["effects"]
    assert stats["ttft_p90_delta_us"] == 0
    assert stats["paired_ttft_delta"]["p90_us"] == 10
    assert [stats[k] for k in ("slower", "faster", "within")] == [1, 1, 0]


def test_unavailable_population_and_graph_errors():
    a, b = plan().sessions
    zero = replace(plan(), sessions=(b,))
    run = audit_session_run(zero, [75], rows()[3:4], external_key="seed")
    assert (
        run.complete and compare_session_runs(run, run, threshold_us=5)["status"] == "unavailable"
    )
    for target in [
        replace(plan(), sessions=(a, a)),
        replace(plan(), sessions=(a, replace(b, id="task"))),
    ]:
        with pytest.raises(AgentGenError):
            checked(rows(), target)
    for parent in (0, 3, -1):
        cycle = replace(b, events=(replace(b.events[0], parents=((parent, 0),)),))
        with pytest.raises(AgentGenError):
            checked(rows(), replace(plan(), sessions=(a, cycle)))


def test_finite_population_numpy_oracle():
    rng = Random(61203)
    for n in (1, 2, 3, 9, 10, 11, 17, 81, 100, 101, 499):
        graph = SessionGraph(
            "g",
            tuple(SessionEvent(f"event-{i}", 0, "llm_request", (), 0, 50, 10) for i in range(n)),
        )
        source = SessionPlan((graph,), None, None)
        runs = []
        arrays = []
        for _ in range(2):
            vals = np.array([rng.randrange(1000000) for _ in range(n)])
            arrays.append(vals)
            items = [
                EventTiming(e.id, "completed", 7, 1_000_007, int(x) + 7)
                for e, x in zip(graph.events, vals, strict=True)
            ]
            rng.shuffle(items)
            runs.append(audit_session_run(source, [7], items, external_key="same"))
        for label, method in (("nearest_rank", "inverted_cdf"), ("linear", "linear")):
            stats = compare_session_runs(*runs, threshold_us=200_000, estimator=label)["effects"]
            left, right = arrays
            assert stats["ttft_p90_delta_us"] == pytest.approx(
                np.quantile(right, 0.90, method=method) - np.quantile(left, 0.90, method=method)
            )
            for p in (50, 90, 99):
                assert stats["paired_ttft_delta"][f"p{p}_us"] == pytest.approx(
                    np.quantile(right - left, p / 100, method=method)
                )
            assert stats["slower"] == int(np.sum(right - left >= 200_000))
            assert stats["faster"] == int(np.sum(left - right >= 200_000))


def test_subtract_before_rounding_long_linear_quantiles():
    graph = SessionGraph(
        "session",
        tuple(SessionEvent(k, 0, "llm_request", (), 0, 1, 1) for k in ("a", "b")),
    )
    source = SessionPlan((graph,), None, None)
    end = 2**63 - 1

    def run(offset):
        items = [
            EventTiming(k, "completed", 0, end, end - 50 + 13 * i + offset)
            for i, k in enumerate(("a", "b"))
        ]
        return audit_session_run(source, [0], items, external_key="same")

    pair = compare_session_runs(run(0), run(1), threshold_us=1, estimator="linear")
    assert pair["effects"]["ttft_p90_delta_us"] == 1

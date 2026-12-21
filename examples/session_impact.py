"""A synthetic, two-branch session. Durations are illustrative integer seconds."""

import json

from agentgen.behavior import SessionEvent, SessionGraph, SessionPlan
from agentgen.session_audit import EventTiming
from agentgen.session_impact import compare_session_traces, trace_session_run

SECOND = 1_000_000


def example():
    graph = SessionGraph(
        "synthetic",
        (
            SessionEvent("root", 0, "llm_request", (), 0, 8, 2),
            SessionEvent("branch-a", 1, "llm_request", ((0, 0),), 0, 8, 2),
            SessionEvent("branch-b", 1, "llm_request", ((0, 0),), 0, 8, 2),
            SessionEvent("join", 2, "llm_request", ((1, 0), (2, 0)), 0, 8, 2),
            SessionEvent("last", 3, "llm_request", ((3, 0),), 0, 8, 2),
        ),
    )
    plan = SessionPlan((graph,), None, None)

    def run(intervals):
        log = [
            EventTiming(e.id, "completed", ready * SECOND, end * SECOND, first * SECOND)
            for e, (ready, first, end) in zip(graph.events, intervals, strict=True)
        ]
        return trace_session_run(plan, [0], log, external_key="synthetic-fork-v1")

    base = run([(0, 0, 1), (1, 2, 3), (1, 4, 7), (7, 10, 11), (11, 12, 13)])
    new = run([(0, 0, 1), (1, 8, 11), (1, 3, 5), (11, 12, 13), (13, 14, 15)])
    view = compare_session_traces(base, new)
    join = next(item for item in view.requests if item.event_id == "join")
    span = view.sessions[0]
    assert (join.ttft_delta_us, join.first_delta_us) == (-2 * SECOND, 2 * SECOND)
    assert span.span_delta_us == 2 * SECOND
    assert span.reference_path_delta_us == -4 * SECOND
    assert span.candidate_path_delta_us == 6 * SECOND
    return {
        "source": "synthetic",
        "join": {
            "ready_delta_us": join.ready_delta_us,
            "ttft_delta_us": join.ttft_delta_us,
            "first_delta_us": join.first_delta_us,
        },
        "session_bounds_us": [span.reference_path_delta_us, span.candidate_path_delta_us],
        "comparison": view.report(threshold_us=SECOND, slo_us=3 * SECOND),
    }


if __name__ == "__main__":
    print(json.dumps(example(), indent=2))

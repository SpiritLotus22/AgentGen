"""Replay a selected multi-agent DAG and independently verify readiness and joins."""

import json
import sys
from collections import defaultdict
from pathlib import Path

from agentgen.artifact import Artifact
from agentgen.replay import replay

artifact = Artifact(Path(sys.argv[1]))
data = artifact.load()
(session,) = data.sessions
assert len(data.requests) == 133 and len({r.agent_id for r in data.requests}) == 6
by_id = {e.id: e for e in data.events}
turns = {t.id: t for t in data.turns}
pred = defaultdict(list)
for edge in data.edges:
    pred[edge.dst].append((edge.src, edge.delay_us))


def peak(intervals):
    active = maximum = 0
    for _, delta in sorted((t, d) for a, b in intervals if b > a for t, d in [(a, 1), (b, -1)]):
        active += delta
        maximum = max(maximum, active)
    return maximum


report = {
    "observed_peak": peak((r.observed_start_us, r.observed_end_us) for r in data.requests),
    "events": len(by_id),
    "requests": len(data.requests),
    "turns": len(turns),
    "edges": len(data.edges),
    "multi_predecessor_nodes": sum(len(ps) > 1 for ps in pred.values()),
    "semantic_hash": artifact.manifest["semantic_hash"],
    "injected": [],
}
assert report["observed_peak"] == 2
for duration in [1000, 1000000]:
    run = replay(
        data, artifact.manifest["starts"], {r.id: duration for r in data.requests}, policy="session"
    )
    events = {e.id: e for e in run.events}
    assert set(events) == set(by_id)
    start = artifact.manifest["starts"][session.id]
    for tid in session.turn_ids:
        turn = turns[tid]
        for eid in turn.event_ids:
            event = events[eid]
            ready = max([start] + [events[p].finish_us + delay for p, delay in pred[eid]])
            cost = duration if by_id[eid].type == "llm_request" else by_id[eid].external_duration_us
            assert event.status == "completed"
            assert event.start_us == ready and event.finish_us == ready + cost
        end = max(events[eid].finish_us for eid in turn.event_ids)
        assert end == run.turn_finishes_us[tid]
        if tid != session.turn_ids[-1]:
            start = end + turn.think_time_us
    assert end == run.session_finishes_us[session.id]
    report["injected"].append(
        {
            "duration_us": duration,
            "peak": peak((e.start_us, e.finish_us) for e in events.values() if e.request_id),
            "elapsed_us": end - artifact.manifest["starts"][session.id],
        }
    )
print(json.dumps(report, indent=2))

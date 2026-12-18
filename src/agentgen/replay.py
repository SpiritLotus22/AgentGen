"""Deterministic CPU contract consumer, with injected model service times."""

from __future__ import annotations

import heapq
from collections.abc import Callable, Mapping
from typing import Literal

from pydantic import Field

from agentgen.graph import validate_graph
from agentgen.initial_state import (
    annotate_initial_state,
    replay_initial_state,
    selected_measurement_requests,
)
from agentgen.schema import CorpusData, Event, InitialStateRecipe, Model, Turn


class RuntimeEvent(Model):
    id: str
    request_id: str | None = None
    session_id: str | None = None
    turn_id: str | None = None
    scheduled_start_us: int | None = None
    start_us: int | None = None
    finish_us: int | None = None
    status: Literal["completed", "failed", "cancelled", "not_executed"]
    reason: str


class ReplayResult(Model):
    events: list[RuntimeEvent] = Field(default_factory=list)
    turn_finishes_us: dict[str, int | None] = Field(default_factory=dict)
    session_finishes_us: dict[str, int | None] = Field(default_factory=dict)
    metadata: dict = Field(default_factory=dict)


def replay(
    data: CorpusData,
    starts: Mapping[str, int],
    service_durations: Mapping[str, int] | Callable[[Event], int],
    *,
    policy: Literal["request", "session", "turn", "fixed_active"] = "session",
    failures: Mapping[str, str] | None = None,
    boundary_times: Mapping[str, int] | None = None,
    turn_conflict: Literal["queue", "reject", "allow"] = "queue",
    population: int | None = None,
    reentry_delay_us: int = 0,
    missing_think_policy: Literal["reject", "zero_synthetic"] = "reject",
    measurement_start_us: int | None = None,
    measurement_end_us: int | None = None,
    initial_state: InitialStateRecipe | dict | None = None,
) -> ReplayResult:
    """Replay request arrivals or fixed DAGs without model/resource simulation.

    Failures abort descendants; independent branches run to completion. Failed
    turns conservatively stop subsequent turns. Measurement boundaries label
    events but never silently remove slow unfinished requests; execution drains.
    """
    if policy not in {"request", "session", "turn", "fixed_active"}:
        raise ValueError("unknown replay policy")
    initial_state, boundary_times, measurement_start_us, measurement_end_us = replay_initial_state(
        data,
        initial_state,
        policy=policy,
        boundary_times=boundary_times,
        measurement_start_us=measurement_start_us,
        measurement_end_us=measurement_end_us,
    )
    if turn_conflict not in {"queue", "reject", "allow"} or missing_think_policy not in {
        "reject",
        "zero_synthetic",
    }:
        raise ValueError("unknown turn conflict or missing think policy")
    if any(not isinstance(t, int) or isinstance(t, bool) or t < 0 for t in starts.values()):
        raise ValueError("starts must be nonnegative integer microseconds")
    if (
        not isinstance(reentry_delay_us, int)
        or isinstance(reentry_delay_us, bool)
        or reentry_delay_us < 0
    ):
        raise ValueError("reentry delay must be nonnegative integer microseconds")
    if any(
        t is not None and (not isinstance(t, int) or isinstance(t, bool))
        for t in (measurement_start_us, measurement_end_us)
    ):
        raise ValueError("measurement bounds must be integer microseconds")
    failure_map = dict(failures or {})
    if any(status not in {"failed", "cancelled"} for status in failure_map.values()):
        raise ValueError("failure statuses must be failed or cancelled")
    finish: dict[str, int] = dict(boundary_times or {})
    if any(not isinstance(t, int) or isinstance(t, bool) or t < 0 for t in finish.values()):
        raise ValueError("boundary finish times must be nonnegative integer microseconds")
    statuses: dict[str, str] = {}
    result = ReplayResult(
        metadata={
            "time_unit": "us",
            "policy": policy,
            "service_time": "injected",
            "resource_model": "unlimited parallelism; no hardware prediction",
            "error_policy": "abort descendants, continue independent branches; abort subsequent turns",
            "drain_policy": "drain all scheduled work",
            "missing_think_policy": missing_think_policy,
        }
    )

    def finalize():
        _measurement(
            result,
            measurement_start_us,
            measurement_end_us,
            selected_measurement_requests(data, initial_state),
        )
        return annotate_initial_state(
            data, result, initial_state, measurement_start_us, measurement_end_us
        )

    def duration(event: Event) -> int:
        if event.type == "llm_request":
            if callable(service_durations):
                value = service_durations(event)
            elif event.id in service_durations:
                value = service_durations[event.id]
            elif event.request_id in service_durations:
                value = service_durations[event.request_id]
            else:
                raise ValueError(f"missing injected service duration for event {event.id}")
        elif event.type in {"barrier", "response_complete"}:
            value = event.external_duration_us if event.external_duration_us is not None else 0
        else:
            if event.external_duration_us is None:
                raise ValueError(f"missing executable external duration for {event.id}")
            value = event.external_duration_us
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError("durations must be nonnegative integer microseconds")
        return value

    event_map = {e.id: e for e in data.events}
    if len(event_map) != len(data.events):
        raise ValueError("duplicate event IDs")
    if len({r.id for r in data.requests}) != len(data.requests):
        raise ValueError("duplicate request IDs")
    if policy == "request":
        for request in sorted(data.requests, key=lambda r: (starts.get(r.id, -1), r.id)):
            if request.id not in starts:
                raise ValueError(f"missing exogenous request start for {request.id}")
            event = event_map.get(request.event_id) or Event(
                id=request.id,
                type="llm_request",
                request_id=request.id,
                session_id=request.session_id,
                turn_id=request.turn_id,
            )
            begin = starts[request.id]
            end = begin + duration(event)
            status = failure_map.get(event.id, failure_map.get(request.id, "completed"))
            result.events.append(
                RuntimeEvent(
                    id=event.id,
                    request_id=request.id,
                    session_id=request.session_id,
                    turn_id=request.turn_id,
                    scheduled_start_us=begin,
                    start_us=begin,
                    finish_us=end,
                    status=status,
                    reason="exogenous request timeline; no tool or think wait added",
                )
            )
        result.metadata["graph_policy"] = (
            "explicit open-loop projection; dependencies do not drive request times"
        )
        return finalize()
    if not data.sessions or not data.turns:
        raise ValueError("causal replay requires sessions and turns")
    # Validate the join before invoking the caller's service-time callback.
    llm_events = [e for e in data.events if e.type == "llm_request"]
    if len(llm_events) != len(data.requests):
        raise ValueError("causal replay requires one LLM event per request")
    for request in data.requests:
        event = event_map.get(request.event_id)
        if (
            event is None
            or event.type != "llm_request"
            or event.request_id != request.id
            or event.turn_id != request.turn_id
            or event.session_id != request.session_id
        ):
            raise ValueError("causal replay request and event membership mismatch")
    if any(edge.type == "time" for edge in data.edges):
        raise ValueError(
            "time annotation edges require conversion to explicit execution delays before replay"
        )
    turn_map = {t.id: t for t in data.turns}
    if len(turn_map) != len(data.turns) or len({s.id for s in data.sessions}) != len(data.sessions):
        raise ValueError("duplicate session or turn ID")
    if set(event_map) & set(finish):
        raise ValueError("boundary time cannot pre-complete an internal event")
    session_ids = {s.id for s in data.sessions}
    if any(t.session_id not in session_ids for t in data.turns):
        raise ValueError("turn refers to missing session")
    edges_by_destination: dict[str, list] = {}
    for edge in data.edges:
        if edge.type == "execution":
            if (
                edge.src in event_map
                and edge.dst in event_map
                and event_map[edge.src].session_id != event_map[edge.dst].session_id
            ):
                raise ValueError("cross-session execution dependencies require an explicit policy")
            edges_by_destination.setdefault(edge.dst, []).append(edge)

    def run_turn(turn: Turn, begin: int, already_aborted: bool) -> int | None:
        nodes = [event_map[eid] for eid in turn.event_ids if eid in event_map]
        if len(nodes) != len(turn.event_ids):
            raise ValueError(f"turn {turn.id} contains dangling event")
        if any(e.turn_id != turn.id or e.session_id != turn.session_id for e in nodes):
            raise ValueError("turn/event membership mismatch")
        node_ids = set(turn.event_ids)
        edges = [edge for eid in turn.event_ids for edge in edges_by_destination.get(eid, ())]
        declared_boundary = {p for e in nodes for p in e.boundary_predecessors}
        if not declared_boundary <= set(finish):
            raise ValueError("boundary predecessors require explicit completion times")
        graph = validate_graph(nodes, edges, set(finish))
        if turn.root_ids and set(turn.root_ids) != set(graph.roots):
            raise ValueError("declared turn roots differ from graph roots")
        if turn.sink_ids and set(turn.sink_ids) != set(graph.sinks):
            raise ValueError("declared turn sinks differ from graph sinks")
        if turn.completion_rule == "explicit":
            if turn.completion_event_id not in node_ids:
                raise ValueError("explicit completion event missing")
            if set(graph.sinks) != {turn.completion_event_id}:
                raise ValueError("explicit completion event must join all required branches")
            sinks = [turn.completion_event_id]
        else:
            sinks = list(graph.sinks)
        if not nodes:
            raise ValueError("empty turn has no explicit completion event")
        for eid in graph.topological_order:
            event = event_map[eid]
            pred = graph.predecessors[eid]
            aborted = already_aborted or any(
                statuses.get(p) in {"failed", "cancelled", "not_executed"} for p, _ in pred
            )
            if aborted:
                statuses[eid] = "not_executed"
                result.events.append(
                    RuntimeEvent(
                        id=eid,
                        request_id=event.request_id,
                        session_id=event.session_id,
                        turn_id=event.turn_id,
                        status="not_executed",
                        reason="failed/cancelled ancestor or prior turn",
                    )
                )
                continue
            boundary = [finish[p] for p in event.boundary_predecessors]
            ready = max([begin, *boundary, *(finish[p] + delay for p, delay in pred)])
            done = ready + duration(event)
            status = failure_map.get(eid, failure_map.get(event.request_id, "completed"))
            statuses[eid] = status
            finish[eid] = done
            result.events.append(
                RuntimeEvent(
                    id=eid,
                    request_id=event.request_id,
                    session_id=event.session_id,
                    turn_id=event.turn_id,
                    scheduled_start_us=begin,
                    start_us=ready,
                    finish_us=done,
                    status=status,
                    reason="dependency readiness and explicit external waits",
                )
            )
        completion = (
            max((finish[s] for s in sinks), default=begin)
            if all(statuses.get(s) == "completed" for s in sinks)
            else None
        )
        result.turn_finishes_us[turn.id] = completion
        return completion

    if policy == "fixed_active":
        if not isinstance(population, int) or isinstance(population, bool) or population < 1:
            raise ValueError("fixed_active requires positive population")
        available = [(0, user) for user in range(population)]
        heapq.heapify(available)
        result.metadata.update(
            population=population,
            fixed_active_policy="finite session queue assigned to earliest free user",
            reentry_delay_us=reentry_delay_us,
        )
    else:
        available = []
    listed_turns: set[str] = set()
    for session in data.sessions:
        session_result_start = len(result.events)
        turn_ids = session.turn_ids or [
            t.id
            for t in sorted(data.turns, key=lambda t: (t.index if t.index is not None else 0, t.id))
            if t.session_id == session.id
        ]
        if len(set(turn_ids)) != len(turn_ids) or listed_turns.intersection(turn_ids):
            raise ValueError("turn listed more than once")
        listed_turns.update(turn_ids)
        if any(tid not in turn_map or turn_map[tid].session_id != session.id for tid in turn_ids):
            raise ValueError("session/turn membership mismatch")
        if policy == "fixed_active":
            free, user = heapq.heappop(available)
            current = max(free, starts.get(session.id, 0))
        elif policy == "session":
            if session.id not in starts:
                raise ValueError(f"missing exogenous session start for {session.id}")
            current = starts[session.id]
        else:
            current = 0
        aborted = False
        previous: Turn | None = None
        for tid in turn_ids:
            turn = turn_map[tid]
            if previous is not None and not aborted:
                wait = previous.think_time_us
                if wait is None:
                    if missing_think_policy != "zero_synthetic":
                        raise ValueError(f"unknown think time after turn {previous.id}")
                    wait = 0
                current += wait
            if policy == "turn":
                if tid not in starts:
                    raise ValueError(f"missing exogenous turn start for {tid}")
                scheduled = starts[tid]
                if scheduled < current and previous is not None:
                    if turn_conflict == "reject":
                        raise ValueError("turn arrived before prior turn and think time completed")
                    if turn_conflict == "allow":
                        raise ValueError(
                            "overlapping turns require an independent-session/context scenario"
                        )
                current = max(scheduled, current) if turn_conflict == "queue" else scheduled
            completed = run_turn(turn, current, aborted)
            if completed is None:
                aborted = True
            else:
                current = completed
            previous = turn
        result.session_finishes_us[session.id] = None if aborted else current
        if policy == "fixed_active":
            # A failed session releases its user only after all independent branches settle.
            settled = max(
                (e.finish_us or 0 for e in result.events[session_result_start:]), default=current
            )
            heapq.heappush(available, (max(current, settled) + reentry_delay_us, user))
    if listed_turns != set(turn_map):
        raise ValueError("unlisted turns would be silently omitted")
    if {e.id for e in result.events} != set(event_map):
        raise ValueError("unassigned events would be silently omitted")
    return finalize()


def _measurement(
    result: ReplayResult,
    start: int | None,
    end: int | None,
    eligible_request_ids: set[str] | None = None,
) -> ReplayResult:
    if (start is not None and start < 0) or (
        end is not None and (end < 0 or (start is not None and end <= start))
    ):
        raise ValueError("invalid measurement window")
    measured = [
        e
        for e in result.events
        if e.request_id is not None
        and (eligible_request_ids is None or e.request_id in eligible_request_ids)
        and e.start_us is not None
        and (start is None or e.start_us >= start)
        and (end is None or e.start_us < end)
    ]
    result.metadata.update(
        measurement_start_us=start,
        measurement_end_us=end,
        measurement_population=(
            "offset-selected requests" if eligible_request_ids is not None else "requests"
        )
        + " started within [start,end); includes failures; drained afterwards",
        measurement_requests=len(measured),
        measurement_failures=sum(e.status != "completed" for e in measured),
        unfinished_at_measurement_end=sum(
            end is not None and e.finish_us is not None and e.finish_us > end for e in measured
        ),
    )
    return result

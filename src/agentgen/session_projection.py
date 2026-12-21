"""Observe selected sessions in a full run, or replay them on the same root clock."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, TypeVar

from .arrival import MAX_TIME_US
from .behavior import SessionPlan
from .errors import AgentGenError
from .session_driver import SessionDriver
from .session_panel import SessionPanel, _digest

T = TypeVar("T")
Scope = Literal["events", "requests", "positive_output"]


@dataclass(frozen=True, slots=True)
class SessionProjection:
    """Local positions map to the original driver, including non-request events."""

    plan: SessionPlan
    starts_us: tuple[int, ...]
    session_indices: tuple[int, ...]
    event_indices: tuple[int, ...]
    session_key: str

    def driver(self) -> SessionDriver:
        """Return a new, independent driver. Only the root starts are fixed."""
        return SessionDriver(self.plan, self.starts_us)

    def indices(self, scope: Scope) -> tuple[int, ...]:
        """Original event positions in local order for the chosen denominator."""
        if scope == "events":
            return self.event_indices
        if scope not in ("requests", "positive_output"):
            raise AgentGenError("unknown event scope")
        events = (e for g in self.plan.sessions for e in g.events)
        return tuple(
            i
            for i, event in zip(self.event_indices, events, strict=True)
            if event.kind == "llm_request" and (scope == "requests" or event.output_length > 0)
        )

    def values(self, by_event: Mapping[int, T], *, scope: Scope) -> tuple[T, ...]:
        """Select measurements keyed by original event index. Never impute missing records."""
        if not isinstance(by_event, Mapping) or any(type(i) is not int or i < 0 for i in by_event):
            raise AgentGenError("expected a mapping keyed by nonnegative event indices")
        indices = self.indices(scope)
        missing = sum(i not in by_event for i in indices)
        if missing:
            raise AgentGenError(
                "missing selected measurements",
                status="unavailable",
                details={"scope": scope, "missing": missing},
            )
        return tuple(by_event[i] for i in indices)

    def report(self) -> dict:
        """Summarize the selection and the position/clock map without exposing raw IDs."""
        return {
            "session_key": self.session_key,
            "mapping_sha256": _digest(
                [
                    self.session_key,
                    [g.id for g in self.plan.sessions],
                    self.session_indices,
                    self.event_indices,
                    self.starts_us,
                ]
            ),
            "sessions": len(self.session_indices),
            "events": len(self.event_indices),
            "requests": len(self.indices("requests")),
            "positive_output": len(self.indices("positive_output")),
        }


def project_sessions(
    population: SessionPlan, panel: SessionPanel, starts_us: Sequence[int]
) -> SessionProjection:
    """Map an unmodified panel onto its full population in actual driver order.

    The same compiled population can be permuted for execution. Match by session ID,
    verify each complete graph, then retain the execution order and original starts.
    """
    if not isinstance(population, SessionPlan) or not isinstance(panel, SessionPanel):
        raise AgentGenError("expected a population plan and a selected panel")
    graphs = population.sessions
    if not isinstance(starts_us, Sequence):
        raise AgentGenError("expected a sequence of starts")
    starts = tuple(starts_us)
    if len(starts) != len(graphs) or any(
        type(t) is not int or not 0 <= t <= MAX_TIME_US for t in starts
    ):
        raise AgentGenError("expected one valid start per population session")
    if (
        type(population) is not SessionPlan
        or type(panel.plan) is not SessionPlan
        or population.revision != panel.plan.revision
        or population.page_tokens != panel.plan.page_tokens
        or population.behavior != panel.plan.behavior
        or len(graphs) != panel.source_count
    ):
        raise AgentGenError("incompatible panel population")
    if len({g.id for g in graphs}) != len(graphs):
        raise AgentGenError("duplicate population session")
    chosen = {g.id: g for g in panel.plan.sessions}
    if not chosen or len(chosen) != len(panel.plan.sessions):
        raise AgentGenError("expected distinct selected sessions")
    if _digest([population.revision, list(chosen)]) != panel.session_key:
        raise AgentGenError("inconsistent panel selection key")
    positions = []
    events = []
    cursor = 0
    for i, graph in enumerate(graphs):
        if graph.id in chosen:
            if graph != chosen.pop(graph.id):
                raise AgentGenError("selected session graph changed")
            positions.append(i)
            events.extend(range(cursor, cursor + len(graph.events)))
        cursor += len(graph.events)
    if chosen:
        raise AgentGenError("selected session absent from population")
    return SessionProjection(
        replace(population, sessions=tuple(graphs[i] for i in positions)),
        tuple(starts[i] for i in positions),
        tuple(positions),
        tuple(events),
        panel.session_key,
    )

"""Inspect a pair of validated closed-loop traces on the same exogenous plan.

Trace and detail objects contain identifiers. Only report() emits aggregate diagnostics.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from .behavior import SessionGraph, SessionPlan
from .errors import AgentGenError
from .session_audit import (
    Estimator,
    EventTiming,
    SessionAudit,
    _quantiles,
    _time,
    audit_session_run,
    compare_session_runs,
)


@dataclass(frozen=True, slots=True)
class SessionTrace:
    """Validated in-memory log. Construct with trace_session_run."""

    audit: SessionAudit = field(repr=False)
    _graphs: tuple[SessionGraph, ...] = field(repr=False)
    records: tuple[EventTiming, ...] = field(repr=False)


def trace_session_run(
    plan: SessionPlan,
    starts_us: Sequence[int],
    records: Iterable[EventTiming],
    *,
    external_key: str,
) -> SessionTrace:
    """Validate once and retain immutable timings for multiple paired comparisons."""
    values = tuple(records)
    checked = audit_session_run(plan, starts_us, values, external_key=external_key)
    return SessionTrace(checked, tuple(plan.sessions), values)


@dataclass(frozen=True, slots=True)
class RequestChange:
    """Only positive-output requests. Times are candidate minus reference in us."""

    session_id: str = field(repr=False)
    event_id: str = field(repr=False)
    input_length: int
    reference_ttft_us: int
    candidate_ttft_us: int
    ready_delta_us: int
    first_delta_us: int
    on_reference_path: bool
    on_candidate_path: bool

    @property
    def ttft_delta_us(self) -> int:
        return self.candidate_ttft_us - self.reference_ttft_us


@dataclass(frozen=True, slots=True)
class SessionChange:
    """Two fixed-path duration changes bound the realized session span change."""

    session_id: str = field(repr=False)
    span_delta_us: int
    reference_path: tuple[str, ...] = field(repr=False)
    candidate_path: tuple[str, ...] = field(repr=False)
    reference_path_delta_us: int
    candidate_path_delta_us: int


def _path(graph: SessionGraph, stamps: dict[str, EventTiming]) -> tuple[str, ...]:
    # A session may have several sinks. Break exact ties deterministically by ID.
    parents = {parent for node in graph.events for parent, _ in node.parents}
    sinks = (node for i, node in enumerate(graph.events) if i not in parents)
    node = min(sinks, key=lambda e: (-stamps[e.id].finish_us, e.id))
    path = [node.id]
    while node.parents:
        parent, _ = min(
            node.parents,
            key=lambda edge: (
                -(stamps[graph.events[edge[0]].id].finish_us + edge[1]),
                graph.events[edge[0]].id,
                edge[1],
            ),
        )
        node = graph.events[parent]
        path.append(node.id)
    return tuple(reversed(path))


def _by_effect(values: Sequence[int], limit: int, estimator: Estimator) -> dict:
    return {
        **_quantiles(values, estimator),
        "later": sum(t >= limit for t in values),
        "earlier": sum(t <= -limit for t in values),
        "within": sum(abs(t) < limit for t in values),
    }


@dataclass(frozen=True, slots=True)
class SessionImpact:
    """ID-bearing details for local diagnosis. report() omits IDs and paths."""

    reference: SessionAudit = field(repr=False)
    candidate: SessionAudit = field(repr=False)
    requests: tuple[RequestChange, ...] = field(repr=False)
    sessions: tuple[SessionChange, ...] = field(repr=False)

    def report(
        self,
        *,
        threshold_us: int,
        slo_us: int,
        estimator: Estimator = "nearest_rank",
    ) -> dict:
        """Use inclusive TTFT SLO and inclusive absolute change thresholds."""
        if not _time(slo_us):
            raise AgentGenError("expected a nonnegative SLO in microseconds")
        pair = compare_session_runs(
            self.reference, self.candidate, threshold_us=threshold_us, estimator=estimator
        )
        out = {**pair, "slo_us": slo_us, "impact": None}
        if pair["status"] != "ok":
            return out
        req = self.requests
        sessions = self.sessions
        gained = sum(v.reference_ttft_us > slo_us >= v.candidate_ttft_us for v in req)
        lost = sum(v.reference_ttft_us <= slo_us < v.candidate_ttft_us for v in req)
        out["impact"] = {
            "slo": {
                "gained": gained,
                "lost": lost,
                "both": sum(max(v.reference_ttft_us, v.candidate_ttft_us) <= slo_us for v in req),
                "neither": sum(min(v.reference_ttft_us, v.candidate_ttft_us) > slo_us for v in req),
            },
            "ready": _by_effect([v.ready_delta_us for v in req], threshold_us, estimator),
            "first": _by_effect([v.first_delta_us for v in req], threshold_us, estimator),
            "unchanged_ttft_later_first": sum(
                v.ttft_delta_us == 0 and v.first_delta_us >= threshold_us for v in req
            ),
            "unchanged_ttft_earlier_first": sum(
                v.ttft_delta_us == 0 and v.first_delta_us <= -threshold_us for v in req
            ),
            "faster_ttft_later_first": sum(
                v.ttft_delta_us <= -threshold_us and v.first_delta_us >= threshold_us for v in req
            ),
            "slower_ttft_earlier_first": sum(
                v.ttft_delta_us >= threshold_us and v.first_delta_us <= -threshold_us for v in req
            ),
            "span": _by_effect([s.span_delta_us for s in sessions], threshold_us, estimator),
            "path_changed": sum(s.reference_path != s.candidate_path for s in sessions),
            "path_range": _quantiles(
                [s.candidate_path_delta_us - s.reference_path_delta_us for s in sessions],
                estimator,
            ),
        }
        return out


def compare_session_traces(reference: SessionTrace, candidate: SessionTrace) -> SessionImpact:
    """Recover release propagation and longest paths from two complete validated DAGs."""
    if not isinstance(reference, SessionTrace) or not isinstance(candidate, SessionTrace):
        raise AgentGenError("expected two session traces")
    a, b = reference.audit, candidate.audit
    if a.input_key != b.input_key:
        raise AgentGenError("different exogenous inputs")
    if not (a.complete and b.complete and a.positive_output):
        return SessionImpact(a, b, (), ())
    left = {v.event_id: v for v in reference.records}
    right = {v.event_id: v for v in candidate.records}
    requests = []
    sessions = []
    for g in sorted(reference._graphs, key=lambda item: item.id):
        base = _path(g, left)
        new = _path(g, right)
        old_ids, new_ids = set(base), set(new)
        span = right[new[-1]].finish_us - left[base[-1]].finish_us

        # Edges and root times are identical. Their delays cancel on a fixed path.
        def difference(path):
            return sum(
                (right[i].finish_us - right[i].ready_us) - (left[i].finish_us - left[i].ready_us)
                for i in path
            )

        lower, upper = difference(base), difference(new)
        if not lower <= span <= upper:
            raise AgentGenError("longest path changes disagree with session span")
        sessions.append(SessionChange(g.id, span, base, new, lower, upper))
        for e in g.events:
            if e.kind != "llm_request" or not e.output_length:
                continue
            x, y = left[e.id], right[e.id]
            requests.append(
                RequestChange(
                    g.id,
                    e.id,
                    e.input_length,
                    x.first_token_us - x.ready_us,
                    y.first_token_us - y.ready_us,
                    y.ready_us - x.ready_us,
                    y.first_token_us - x.first_token_us,
                    e.id in old_ids,
                    e.id in new_ids,
                )
            )
    return SessionImpact(a, b, tuple(requests), tuple(sessions))

"""Check external closed-loop results against an immutable SessionPlan."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from .arrival import MAX_TIME_US
from .behavior import SessionPlan
from .errors import AgentGenError
from .session_panel import _digest

Estimator = Literal["nearest_rank", "linear"]
Outcome = Literal["completed", "cancelled", "failed", "not_executed"]


def _time(value: int) -> bool:
    return type(value) is int and 0 <= value <= MAX_TIME_US


@dataclass(frozen=True, slots=True)
class EventTiming:
    """One planned event. ready_us is the request release before service queueing."""

    event_id: str
    status: Outcome
    ready_us: int | None = None
    finish_us: int | None = None
    first_token_us: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.event_id, str) or not self.event_id:
            raise AgentGenError("expected an event ID")
        if self.status == "not_executed":
            if any(x is not None for x in (self.ready_us, self.finish_us, self.first_token_us)):
                raise AgentGenError("unexecuted event has timestamps")
            return
        if self.status not in ("completed", "failed", "cancelled"):
            raise AgentGenError("unknown event status")
        if not _time(self.ready_us) or not _time(self.finish_us) or self.finish_us < self.ready_us:
            raise AgentGenError("invalid release or completion time")
        if self.first_token_us is not None and (
            not _time(self.first_token_us)
            or not self.ready_us <= self.first_token_us <= self.finish_us
        ):
            raise AgentGenError("first token outside the event interval")


def _percentile(ordered: Sequence[int], p: int, estimator: Estimator) -> Fraction:
    n = len(ordered)
    if estimator == "nearest_rank":
        return Fraction(ordered[(n * p - 1) // 100])
    left, rem = divmod((n - 1) * p, 100)
    if not rem:
        return Fraction(ordered[left])
    return Fraction((100 - rem) * ordered[left] + rem * ordered[left + 1], 100)


def _number(value: Fraction) -> int | float:
    return value.numerator if value.denominator == 1 else float(value)


def _quantiles(values: Sequence[int], estimator: Estimator) -> dict:
    if estimator not in ("nearest_rank", "linear"):
        raise AgentGenError("unknown quantile estimator")
    ordered = sorted(values)
    out = {"count": len(ordered)}
    for p in (50, 90, 99):
        out[f"p{p}_us"] = _number(_percentile(ordered, p, estimator)) if ordered else None
    return out


@dataclass(frozen=True, slots=True)
class SessionAudit:
    """Ordered by session and event ID. Report methods never include individual IDs."""

    input_key: str
    measurement_key: str
    sessions: int
    requests: int
    positive_output: int
    statuses: tuple[tuple[str, int], ...]
    missing_first: int
    _ttft_us: tuple[int, ...]
    _session_us: tuple[int, ...]

    @property
    def complete(self) -> bool:
        return self.sessions == len(self._session_us) and self.positive_output == len(self._ttft_us)

    def report(self, *, estimator: Estimator = "nearest_rank") -> dict:
        """Counts cover the full plan. Incomplete runs retain diagnostics only."""
        return {
            "input_key": self.input_key,
            "measurement_key": self.measurement_key,
            "sessions": self.sessions,
            "requests": self.requests,
            "positive_output": self.positive_output,
            "zero_output": self.requests - self.positive_output,
            "event_status": dict(self.statuses),
            "completed_sessions": len(self._session_us),
            "completed_with_first": len(self._ttft_us),
            "missing_first": self.missing_first,
            "complete": self.complete,
            "estimator": estimator,
            "ttft": _quantiles(self._ttft_us if self.complete else (), estimator),
            "session": _quantiles(self._session_us if self.complete else (), estimator),
        }


def audit_session_run(
    plan: SessionPlan,
    starts_us: Sequence[int],
    records: Iterable[EventTiming],
    *,
    external_key: str,
) -> SessionAudit:
    """Check the entire DAG independently of record order or SessionDriver state.

    external_key identifies the exogenous input fields outside the plan, shared by paired
    runs. The caller supplies it, e.g. a digest of candidates and random service draws.
    """
    if (
        not isinstance(plan, SessionPlan)
        or not isinstance(external_key, str)
        or not external_key.strip()
    ):
        raise AgentGenError("expected a session plan and an external input key")
    if (
        not isinstance(starts_us, Sequence)
        or not plan.sessions
        or len(starts_us) != len(plan.sessions)
    ):
        raise AgentGenError("expected one release time per session")
    if not all(_time(t) for t in starts_us):
        raise AgentGenError("invalid root time")
    if len({g.id for g in plan.sessions}) != len(plan.sessions):
        raise AgentGenError("duplicate session ID")
    seen = {}
    for r in records:
        if not isinstance(r, EventTiming) or r.event_id in seen:
            raise AgentGenError("invalid or duplicate event measurement")
        seen[r.event_id] = r
    ids = [e.id for g in plan.sessions for e in g.events]
    if len(ids) != len(set(ids)):
        raise AgentGenError("ambiguous event IDs in plan")
    expected = set(ids)
    if seen.keys() - expected:
        raise AgentGenError("foreign event measurement")
    if len(seen) != len(expected):
        raise AgentGenError(
            "missing event measurements",
            status="unavailable",
            details={"missing": len(expected) - len(seen)},
        )
    statuses = Counter(r.status for r in seen.values())
    sessions = []
    ttft = {}
    missing = calls = positive = 0
    keys = []
    records_key = []
    pairs = sorted(zip(plan.sessions, starts_us, strict=True), key=lambda pair: pair[0].id)
    for graph, start in pairs:
        events = graph.events
        if not events:
            raise AgentGenError("empty session")
        children = [[] for _ in events]
        pending = [len(e.parents) for e in events]
        ready = deque(i for i, n in enumerate(pending) if n == 0)
        stamps = [seen[e.id] for e in events]
        for child, event in enumerate(events):
            for parent, delay in event.parents:
                if type(parent) is not int or not 0 <= parent < len(events) or not _time(delay):
                    raise AgentGenError("invalid parent or edge delay")
                children[parent].append(child)
        checked = 0
        while ready:
            i = ready.popleft()
            event, row = events[i], stamps[i]
            checked += 1
            blocked = any(stamps[p].status != "completed" for p, _ in event.parents)
            if blocked != (row.status == "not_executed"):
                raise AgentGenError("execution status inconsistent with predecessors")
            if not blocked:
                release = max((stamps[p].finish_us + d for p, d in event.parents), default=start)
                if row.ready_us != release:
                    raise AgentGenError("release time disagrees with the execution graph")
                if (
                    event.kind != "llm_request"
                    and row.status == "completed"
                    and row.finish_us != release + event.wait_us
                ):
                    raise AgentGenError("external wait differs from the plan")
            request = event.kind == "llm_request"
            calls += int(request)
            if request and event.output_length > 0:
                positive += 1
                if row.status == "completed":
                    if row.first_token_us is None:
                        missing += 1
                    else:
                        ttft[event.id] = row.first_token_us - row.ready_us
            elif row.first_token_us is not None:
                raise AgentGenError("unexpected first token on a tool or zero-output request")
            for child in children[i]:
                pending[child] -= 1
                if not pending[child]:
                    ready.append(child)
        if checked != len(events):
            raise AgentGenError("cycle in execution graph")
        if all(r.status == "completed" for r in stamps):
            sessions.append(max(r.finish_us for r in stamps) - start)
        keys.append(
            _digest(
                [
                    graph.id,
                    start,
                    [
                        (
                            e.id,
                            e.kind,
                            e.turn,
                            e.parents,
                            e.wait_us,
                            e.input_length,
                            e.output_length,
                            e.pages,
                            e.turn_root,
                            e.wait_source,
                            e.think_source,
                        )
                        for e in events
                    ],
                ]
            )
        )
        records_key.append(
            _digest(
                [(r.event_id, r.status, r.ready_us, r.finish_us, r.first_token_us) for r in stamps]
            )
        )
    signature = _digest(
        [
            "session-audit-v1",
            plan.revision,
            plan.page_tokens,
            plan.behavior.model_dump(),
            external_key,
            keys,
        ]
    )
    return SessionAudit(
        signature,
        _digest([signature, records_key]),
        len(plan.sessions),
        calls,
        positive,
        tuple(sorted(statuses.items())),
        missing,
        tuple(ttft[k] for k in sorted(ttft)),
        tuple(sessions),
    )


def compare_session_runs(
    reference: SessionAudit,
    candidate: SessionAudit,
    *,
    threshold_us: int,
    estimator: Estimator = "nearest_rank",
) -> dict:
    """Candidate minus reference. Never drop failures to report an apparent win."""
    if not isinstance(reference, SessionAudit) or not isinstance(candidate, SessionAudit):
        raise AgentGenError("expected two audited runs")
    if not _time(threshold_us) or not threshold_us:
        raise AgentGenError("expected a positive integer threshold in microseconds")
    if reference.input_key != candidate.input_key:
        raise AgentGenError("different exogenous inputs")
    left, right = (r.report(estimator=estimator) for r in (reference, candidate))
    report = {
        "reference": left,
        "candidate": right,
        "threshold_us": threshold_us,
        "direction": "candidate_minus_reference",
    }
    if not (reference.complete and candidate.complete and reference.positive_output):
        return {**report, "status": "unavailable", "effects": None}
    # Preserve small differences even near the 64-bit clock limit.
    p90_delta = _percentile(sorted(candidate._ttft_us), 90, estimator) - _percentile(
        sorted(reference._ttft_us), 90, estimator
    )
    change = [b - a for a, b in zip(reference._ttft_us, candidate._ttft_us, strict=True)]
    session = [b - a for a, b in zip(reference._session_us, candidate._session_us, strict=True)]
    return {
        **report,
        "status": "ok",
        "effects": {
            "ttft_p90_delta_us": _number(p90_delta),
            "paired_ttft_delta": _quantiles(change, estimator),
            "paired_session_delta": _quantiles(session, estimator),
            "slower": sum(t >= threshold_us for t in change),
            "faster": sum(t <= -threshold_us for t in change),
            "within": sum(abs(t) < threshold_us for t in change),
        },
    }

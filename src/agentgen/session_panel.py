"""Whole-session selection and paired controls for a compiled, immutable cohort."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Literal

from .arrival import MAX_TIME_US
from .behavior import Behavior, SessionPlan
from .errors import AgentGenError
from .schema import canonical_json


def _digest(value) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _rank(seed, graph) -> tuple[str, str]:
    return _digest(["agentgen-session-order-1", seed, graph.id]), graph.id


def _scale(value) -> Fraction:
    # Interpret a decimal spelling exactly, including the shortest round-trip spelling
    # of a Python float. Reject bool, unbounded exponents and non-finite values.
    if type(value) not in (int, float, str, Fraction):
        raise AgentGenError("invalid wait multiplier")
    try:
        text = str(value).lower()
        if len(text) > 80:
            raise ValueError
        if "e" in text and abs(int(text.split("e", 1)[1])) > 100:
            raise ValueError
        factor = Fraction(text)
    except (ValueError, ZeroDivisionError) as exc:
        raise AgentGenError("invalid wait multiplier") from exc
    if factor < 0:
        raise AgentGenError("negative wait multiplier")
    return factor


def _duration(us: int, multiplier: Fraction) -> int:
    # Nonnegative nearest microsecond with half ties rounded upward.
    n, d = multiplier.numerator * us, multiplier.denominator
    rounded = (2 * n + d) // (2 * d)
    if rounded > MAX_TIME_US:
        raise AgentGenError("scaled duration out of range")
    return rounded


@dataclass(frozen=True, slots=True, kw_only=True)
class _ScaledPlan(SessionPlan):
    """A derived plan carries its multipliers even when absolute controls are empty."""

    tool_scale: Fraction
    think_scale: Fraction

    def vary(self, spec: Behavior) -> SessionPlan:
        raise AgentGenError("branch each behavior from the unmodified plan")

    def summary(self) -> dict:
        return {
            **SessionPlan.summary(self),
            "tool_scale": str(self.tool_scale),
            "think_scale": str(self.think_scale),
        }


@dataclass(frozen=True, slots=True)
class SessionCase:
    """A paired case. Only the driver consumes plan. Retain report() for provenance."""

    plan: SessionPlan
    tool_scale: Fraction
    think_scale: Fraction
    session_key: str
    changed_tools: int
    changed_transitions: int

    def report(self) -> dict:
        return {
            **SessionPlan.summary(self.plan),
            "session_key": self.session_key,
            "tool_scale": str(self.tool_scale),
            "think_scale": str(self.think_scale),
            "rounding": "nearest_us_half_up",
            "changed_tools": self.changed_tools,
            "changed_transitions": self.changed_transitions,
        }


@dataclass(frozen=True, slots=True)
class SessionPanel:
    """One preselected population for multiple independent experimental arms."""

    plan: SessionPlan
    seed: int | None
    offset: int
    context_limit: int | None
    on_overflow: str
    source_count: int
    excluded_sessions: int
    excluded_requests: int
    session_key: str

    def selection(self) -> dict:
        return {
            "revision": self.plan.revision,
            "selection": "source_order" if self.seed is None else "agentgen-session-order-1",
            "seed": self.seed,
            "offset": self.offset,
            "context_limit": self.context_limit,
            "on_overflow": self.on_overflow,
            "source_sessions": self.source_count,
            "excluded_sessions": self.excluded_sessions,
            "excluded_requests": self.excluded_requests,
            "selected_sessions": len(self.plan.sessions),
            "session_key": self.session_key,
        }

    def case(
        self,
        behavior: Behavior | None = None,
        *,
        tool_scale: float | str | Fraction = 1,
        think_scale: float | str | Fraction = 1,
    ) -> SessionCase:
        """Apply absolute controls and independent proportional waits, always from source."""
        spec = Behavior() if behavior is None else behavior
        if not isinstance(spec, Behavior):
            raise AgentGenError("expected Behavior controls")
        tool, think = _scale(tool_scale), _scale(think_scale)
        if (tool != 1 and spec.tool_us is not None) or (think != 1 and spec.think_us is not None):
            raise AgentGenError("choose a fixed wait or a scale for the same field")
        plan = self.plan.vary(spec)
        graphs = []
        tools = transitions = 0
        for original, graph in zip(self.plan.sessions, plan.sessions, strict=True):
            events = []
            changed = set()
            for before, event in zip(original.events, graph.events, strict=True):
                if event.kind == "external_tool":
                    if tool != 1:
                        event = replace(
                            event, wait_us=_duration(before.wait_us, tool), wait_source="synthetic"
                        )
                    tools += event.wait_us != before.wait_us
                if event.turn_root:
                    if think != 1:
                        # When a lane is imposed on root tools it adds a parent after
                        # the join. That edge stays at zero, with no extra think delay.
                        join = tuple((k, _duration(us, think)) for k, us in before.parents)
                        event = replace(
                            event,
                            parents=join + event.parents[len(join) :],
                            think_source="synthetic",
                        )
                    if event.parents[0][1] != before.parents[0][1]:
                        changed.add(event.turn)
                events.append(event)
            transitions += len(changed)
            graphs.append(replace(graph, events=tuple(events)))
        if think != 1 or tool != 1:
            plan = _ScaledPlan(
                tuple(graphs),
                plan.page_tokens,
                plan.revision,
                plan.behavior,
                tool_scale=tool,
                think_scale=think,
            )
        return SessionCase(plan, tool, think, self.session_key, tools, transitions)


def select_sessions(
    plan: SessionPlan,
    *,
    count: int | None = None,
    offset: int = 0,
    seed: int | None = None,
    context_limit: int | None = None,
    on_overflow: Literal["reject", "exclude_session"] = "reject",
) -> SessionPanel:
    """Take a deterministic slice without replacement. No implicit partial-session filter."""
    if isinstance(plan, _ScaledPlan) or plan.behavior != Behavior():
        raise AgentGenError("select the population before applying behavior controls")
    if seed is not None and (type(seed) is not int or seed < 0):
        raise AgentGenError("expected a nonnegative integer seed")
    if type(offset) is not int or offset < 0:
        raise AgentGenError("expected a nonnegative integer offset")
    if count is not None and (type(count) is not int or count < 1):
        raise AgentGenError("count must be a positive integer")
    if context_limit is not None and (type(context_limit) is not int or context_limit < 1):
        raise AgentGenError("context limit must be a positive integer")
    if on_overflow not in ("reject", "exclude_session"):
        raise AgentGenError("unknown context overflow policy")
    if len({g.id for g in plan.sessions}) != len(plan.sessions):
        raise AgentGenError("duplicate session in panel input")
    eligible = []
    excluded = calls = 0
    for graph in plan.sessions:
        if context_limit is not None and any(
            e.input_length + e.output_length > context_limit for e in graph.events
        ):
            excluded += 1
            calls += sum(e.kind == "llm_request" for e in graph.events)
        else:
            eligible.append(graph)
    if excluded and on_overflow == "reject":
        raise AgentGenError(
            "context limit exceeded",
            status="violated",
            details={"sessions": excluded, "requests": calls},
        )
    if seed is not None:
        eligible.sort(key=lambda g: _rank(seed, g))
    end = len(eligible) if count is None else offset + count
    if offset >= len(eligible) or end > len(eligible):
        raise AgentGenError(
            "insufficient eligible sessions",
            status="infeasible",
            details={
                "available": len(eligible),
                "offset": offset,
                "count": count,
                "excluded_sessions": excluded,
                "excluded_requests": calls,
            },
        )
    chosen = tuple(eligible[offset:end])
    session_key = _digest([plan.revision, [g.id for g in chosen]])
    return SessionPanel(
        replace(plan, sessions=chosen),
        seed,
        offset,
        context_limit,
        on_overflow,
        len(plan.sessions),
        excluded,
        calls,
        session_key,
    )

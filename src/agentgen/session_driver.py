"""Dependency releases for external event loops. All times are integer microseconds."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from .behavior import SessionPlan
from .errors import AgentGenError


class SessionDriver:
    """One execution of an immutable plan. Schedule the returned (index, ready_us) pairs.

    Consumers inject LLM completion times. For other events complete at ready_us
    plus wait_us. No queue, resource prediction or model execution is included.
    """

    def __init__(self, plan: SessionPlan, starts_us: Sequence[int]):
        if len(starts_us) != len(plan.sessions) or any(
            type(t) is not int or t < 0 for t in starts_us
        ):
            raise AgentGenError("expected one nonnegative integer start per session")
        self.events = tuple(e for graph in plan.sessions for e in graph.events)
        successors = [[] for _ in self.events]
        ready = []
        self.required = tuple(len(e.parents) for e in self.events)
        self._pending = list(self.required)
        self._earliest = [0] * len(self.events)
        self.status = ["pending"] * len(self.events)
        offset = 0
        for graph, start in zip(plan.sessions, starts_us, strict=True):
            for i, event in enumerate(graph.events, offset):
                if not event.parents:
                    ready.append((i, start))
                    self.status[i] = "released"
                    self._earliest[i] = start
                for src, delay in event.parents:
                    successors[offset + src].append((i, delay))
            offset += len(graph.events)
        self.initial = tuple(ready)
        self.successors = tuple(tuple(row) for row in successors)
        self.remaining = len(self.events)

    def complete(
        self,
        index: int,
        finish_us: int,
        status: Literal["completed", "failed", "cancelled"] = "completed",
    ) -> list[tuple[int, int]]:
        """Complete a released node once. Abort descendants on failure, retaining siblings."""
        if (
            type(index) is not int
            or not 0 <= index < len(self.events)
            or self.status[index] != "released"
        ):
            raise AgentGenError("expected a released event")
        event = self.events[index]
        start = self._earliest[index]
        if status not in ("completed", "failed", "cancelled"):
            raise AgentGenError("invalid completion status")
        if type(finish_us) is not int or finish_us < start:
            raise AgentGenError("completion precedes release or has invalid time")
        if (
            status == "completed"
            and event.kind != "llm_request"
            and finish_us != start + event.wait_us
        ):
            raise AgentGenError("external duration differs from plan")
        self.status[index] = status
        self.remaining -= 1
        if status != "completed":
            stack = [index]
            while stack:
                for child, _ in self.successors[stack.pop()]:
                    if self.status[child] == "pending":
                        self.status[child] = "not_executed"
                        self.remaining -= 1
                        stack.append(child)
            return []
        ready = []
        for child, delay in self.successors[index]:
            if self.status[child] == "pending":
                self._earliest[child] = max(self._earliest[child], finish_us + delay)
                self._pending[child] -= 1
                if self._pending[child] == 0:
                    self.status[child] = "released"
                    ready.append((child, self._earliest[child]))
        return ready

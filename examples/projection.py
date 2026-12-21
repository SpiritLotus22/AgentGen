"""Run from the checkout with python examples/projection.py. No external service."""

import json
from dataclasses import replace
from heapq import heapify, heappop, heappush
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from panel import synthetic

from agentgen.api import SessionDriver, compile_sessions
from agentgen.session_panel import select_sessions
from agentgen.session_projection import project_sessions


def clock(driver):
    """Unlimited parallel service to isolate the clock mapping."""
    queue = [(at, i) for i, at in driver.initial]
    heapify(queue)
    measured = {}
    while queue:
        at, i = heappop(queue)
        event = driver.events[i]
        if event.kind == "llm_request":
            end = at + 500_000
            measured[i] = (at, end)
        else:
            end = at + event.wait_us
        for child, start in driver.complete(i, end):
            heappush(queue, (start, child))
    assert driver.remaining == 0
    return measured


def main():
    with TemporaryDirectory() as folder:
        plan = compile_sessions(synthetic(Path(folder) / "example"), page_tokens=512)
    panel = select_sessions(plan, seed=7001, count=32)
    order = list(plan.sessions)
    Random(7002).shuffle(order)
    population = replace(plan, sessions=tuple(order))
    starts = [i * 250_000 for i in range(len(order))]
    view = project_sessions(population, panel, starts)
    full = clock(SessionDriver(population, starts))
    observed = view.values(full, scope="requests")
    standalone = clock(view.driver())
    # In this clock the missing background sessions cannot affect selected requests.
    assert observed == tuple(standalone[i] for i in sorted(standalone))
    print(
        json.dumps(
            {
                "synthetic": True,
                "full_sessions": len(order),
                "full_requests": len(full),
                "same_request_clocks": True,
                "projection": view.report(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

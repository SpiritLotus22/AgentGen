"""Offline audit of two synthetic schedules on exactly the same session graphs."""

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from panel import synthetic

from agentgen.api import compile_sessions
from agentgen.session_audit import EventTiming, audit_session_run, compare_session_runs
from agentgen.session_driver import SessionDriver


def schedule(plan, starts, *, shift):
    driver = SessionDriver(plan, starts)
    # Unlimited concurrency. Each side delays a different fifth of the LLM calls.
    jobs = list(driver.initial)
    ordinal = {}
    for i, event in enumerate(driver.events):
        if event.kind == "llm_request":
            ordinal[i] = len(ordinal)
    records = []
    for i, ready in jobs:
        event = driver.events[i]
        first = None
        if i in ordinal:
            first = ready + 500_000 + 2_000_000 * (ordinal[i] % 5 == shift)
            finish = first + 10_000 * (event.output_length - 1)
        else:
            finish = ready + event.wait_us
        records.append(EventTiming(event.id, "completed", ready, finish, first))
        jobs.extend(driver.complete(i, finish))
    assert driver.remaining == 0
    return records


def main():
    with TemporaryDirectory() as folder:
        plan = compile_sessions(synthetic(Path(folder) / "corpus"), page_tokens=512)
    starts = [i * 100_000 for i in range(len(plan.sessions))]

    def audit(rows):
        return audit_session_run(plan, starts, reversed(rows), external_key="synthetic-v1")

    left = audit(schedule(plan, starts, shift=0))
    rows = schedule(plan, starts, shift=1)
    comparison = compare_session_runs(left, audit(rows), threshold_us=1_000_000)
    assert comparison["effects"]["ttft_p90_delta_us"] == 0
    assert comparison["effects"]["slower"] == comparison["effects"]["faster"] == 45
    index = next(i for i, r in enumerate(rows) if r.first_token_us is not None)
    rows[index] = replace(rows[index], first_token_us=None)
    missing = compare_session_runs(left, audit(rows), threshold_us=1_000_000)
    assert missing["effects"] is None
    return {"source": "synthetic", "paired": comparison, "missing_first": missing["status"]}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))

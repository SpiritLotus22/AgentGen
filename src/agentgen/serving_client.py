"""Explicit, bounded replay with a caller-owned HTTP client."""

import asyncio
from collections import Counter
from pathlib import Path
from time import monotonic_ns

import httpx
from pydantic import ValidationError

from ._sse import send_stream
from .errors import AgentGenError
from .results import STREAM_FORMAT, STREAM_TIMING, RequestResult, RunHeader, _Plan, _save
from .serving import FORMAT, read_serving


def _usage(backend, body, reply):
    """Extract only counters. Never retain text, headers or raw error messages."""
    if backend == "sglang":
        info = reply["meta_info"]
        if info["id"] != body["rid"]:
            return {}, "response_id"
        reason = info["finish_reason"]["type"]
        cached = info.get("cached_tokens")
    else:
        if reply["id"] != "cmpl-" + body["request_id"]:
            return {}, "response_id"
        (choice,) = reply["choices"]
        reason = choice["finish_reason"]
        info = reply.get("usage")
        if info is None:
            info = {}
        details = info.get("prompt_tokens_details")
        cached = details.get("cached_tokens") if details is not None else None
    if reason not in ("stop", "length"):
        return {}, "finish_reason"
    return {
        "input_tokens": info.get("prompt_tokens"),
        "output_tokens": info.get("completion_tokens"),
        "cached_input_tokens": cached,
    }, None


async def _send(client, manifest, row, now):
    if manifest.get("stream"):
        return await send_stream(client, manifest["endpoint"], row, now)
    start = now()
    usage, failure = {}, None
    try:
        response = await client.post(manifest["endpoint"], json=row["body"], follow_redirects=False)
    except httpx.HTTPError:
        finish, failure = now(), "transport"
    else:
        finish = now()
        if not response.is_success:
            failure = "http_status"
        else:
            try:
                usage, failure = _usage(manifest["backend"], row["body"], response.json())
            except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
                failure = "invalid_response"
    fields = {"request_id": row["request_id"], "start_us": start, "finish_us": finish}
    try:
        event = RequestResult(**fields, status="failed" if failure else "completed", **usage)
    except ValidationError:
        return RequestResult(**fields, status="failed"), "invalid_usage"
    if event.input_tokens is not None and event.input_tokens != row["input_length"]:
        return event.model_copy(update={"status": "failed"}), "input_length_mismatch"
    if event.output_tokens is not None and event.output_tokens > row["output_length"]:
        return event.model_copy(update={"status": "failed"}), "budget_exceeded"
    return event, failure


async def _dispatch(client, manifest, rows, max_in_flight, clock, sleep):
    """Wait for absolute deadlines. Saturation delays dispatch without changing the plan."""
    slots = asyncio.Semaphore(max_in_flight)
    failures = Counter()
    events = {}
    origin = clock()

    def now():
        return (clock() - origin) // 1000

    async def submit(row):
        try:
            event, failure = await _send(client, manifest, row, now)
            events[event.request_id] = event
            if failure:
                failures[failure] += 1
        finally:
            slots.release()

    async with asyncio.TaskGroup() as group:
        for row in rows:
            while (wait := row["start_us"] - now()) > 0:
                await sleep(wait / 1_000_000)
            await slots.acquire()
            group.create_task(submit(row))
    return events, dict(failures)


async def run_serving(
    directory, destination, *, client: httpx.AsyncClient, run_id, kind, max_in_flight=16
):
    """POST to the client's configured service. No retries, redirects, or implicit client."""
    if kind not in ("measured", "synthetic"):
        raise AgentGenError("declare measured or synthetic for this run")
    if type(max_in_flight) is not int or max_in_flight < 1:
        raise AgentGenError("max_in_flight must be a positive integer")
    target = Path(destination)
    if (
        target.exists()
        or target.is_symlink()
        or target.resolve().is_relative_to(Path(directory).resolve())
    ):
        raise AgentGenError("choose a new results directory outside the serving bundle")
    m, rows = read_serving(directory)
    trace = m["trace"]
    header = RunHeader(
        workload_hash=trace["artifact_manifest_hash"],
        backend=m["backend"],
        kind=kind,
        tokenizer=trace["tokenizer"]["revision"],
        run_id=run_id,
        measurement_start_us=0,
    )
    plans = {
        r["request_id"]: _Plan(
            input_tokens=r["input_length"],
            output_tokens=r["output_length"],
            output_semantics=r["output_length_semantics"],
            scheduled_start_us=r["start_us"],
            eligible=True,
            primer=False,
        )
        for r in rows
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    events, failures = await _dispatch(client, m, rows, max_in_flight, monotonic_ns, asyncio.sleep)
    source = {
        "format": STREAM_FORMAT if m.get("stream") else FORMAT,
        "bundle_hash": m["manifest_hash"],
        "trace_hash": trace["manifest_hash"],
        "model": m["model"],
        "max_in_flight": max_in_flight,
        "failures": failures,
        "timing": STREAM_TIMING
        if m.get("stream")
        else "client POST to complete response, non-streaming",
    }
    return _save(target, header, plans, events, source)

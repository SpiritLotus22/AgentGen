"""Single-candidate SGLang and vLLM SSE. Retain only timings and verified counters."""

from dataclasses import dataclass, field

import httpx

from .errors import AgentGenError
from .results import _parse, _StreamResult


class _Rejected(Exception):
    """Only constant failure codes may leave the decoder."""


async def _events(response, now):
    # Split bytes before decoding. Unicode line separators inside JSON are not SSE delimiters.
    # Events delivered together have the same timestamp, regardless of JSON parsing cost.
    pending = bytearray()
    data = []
    async for block in response.aiter_bytes():
        timestamp = now()
        *lines, tail = block.split(b"\n")
        for line in lines:
            pending.extend(line)
            line = bytes(pending).removesuffix(b"\r")
            pending.clear()
            if line == b"data" or line.startswith(b"data:"):
                data.append(line[5:].removeprefix(b" "))
            elif not line and data:
                yield timestamp, b"\n".join(data)
                data.clear()
        pending.extend(tail)
    if pending or data:
        raise _Rejected("truncated")


@dataclass
class _Progress:
    row: dict
    start: int
    arrivals: list[tuple[int, int]] = field(default_factory=list)
    inputs: int | None = None
    cached: int | None = None
    finished: bool = False
    final_usage: bool = False

    @property
    def count(self):
        return self.arrivals[-1][1] if self.arrivals else 0

    def observe(self, time, info, cached, *, final=False):
        if info is None:
            raise _Rejected("missing_usage")
        inputs, total = info.get("prompt_tokens"), info.get("completion_tokens")
        if (
            type(inputs) is not int
            or type(total) is not int
            or total < self.count
            or (final and total != self.count)
            or (
                cached is not None
                and (
                    type(cached) is not int
                    or not 0 <= cached <= inputs
                    or self.cached not in (None, cached)
                )
            )
        ):
            raise _Rejected("invalid_usage")
        if inputs != self.row["input_length"]:
            raise _Rejected("input_length_mismatch")
        reported = info.get("total_tokens")
        if reported is not None and (type(reported) is not int or reported != inputs + total):
            raise _Rejected("invalid_usage")
        if total > self.row["output_length"]:
            raise _Rejected("budget_exceeded")
        self.inputs = inputs
        if cached is not None:
            self.cached = cached
        if total > self.count:
            self.arrivals.append((time - self.start, total))

    def accept(self, time, chunk):
        body = self.row["body"]
        if "error" in chunk or chunk.get("object") == "error":
            raise _Rejected("server_error")
        if "rid" in body:
            info = chunk["meta_info"]
            if info["id"] != body["rid"]:
                raise _Rejected("response_id")
            if self.finished:
                raise _Rejected("invalid_response")
            reason = info.get("finish_reason")
            if reason is not None:
                reason = reason["type"]
            cached = info.get("cached_tokens")
        else:
            if chunk["id"] != "cmpl-" + body["request_id"]:
                raise _Rejected("response_id")
            info = chunk.get("usage")
            details = info.get("prompt_tokens_details") if info is not None else None
            cached = details.get("cached_tokens") if details is not None else None
            if chunk["choices"] == []:
                if not self.finished or self.final_usage:
                    raise _Rejected("invalid_response")
                self.observe(time, info, cached, final=True)
                self.final_usage = True
                return
            (choice,) = chunk["choices"]
            index = choice["index"]
            if self.finished or type(index) is not int or index != 0:
                raise _Rejected("invalid_response")
            reason = choice.get("finish_reason")
        if reason in ("cancelled", "canceled"):
            raise _Rejected("cancelled")
        if reason not in (None, "stop", "length"):
            raise _Rejected("finish_reason")
        self.observe(time, info, cached)
        self.finished = reason is not None

    async def consume(self, response, now):
        if not response.is_success:
            raise _Rejected("http_status")
        if (
            response.headers.get("content-type", "").split(";")[0].strip().lower()
            != "text/event-stream"
        ):
            raise _Rejected("invalid_response")
        done = False
        async for time, data in _events(response, now):
            if done:
                raise _Rejected("invalid_response")
            if data == b"[DONE]":
                done = True
                continue
            try:
                self.accept(time, _parse(data, 1))
            except (
                AgentGenError,
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
                RecursionError,
            ) as exc:
                raise _Rejected("invalid_response") from exc
        if not done or not self.finished:
            raise _Rejected("truncated")
        if "request_id" in self.row["body"] and not self.final_usage:
            raise _Rejected("missing_usage")


async def send_stream(client, endpoint, row, now):
    state = _Progress(row, now())
    failure = None
    try:
        async with client.stream(
            "POST", endpoint, json=row["body"], follow_redirects=False
        ) as response:
            await state.consume(response, now)
    except _Rejected as exc:
        failure = exc.args[0]
    except httpx.TimeoutException:
        failure = "timeout"
    except httpx.HTTPError:
        failure = "transport"
    finish = now()
    status = "cancelled" if failure == "cancelled" else "failed" if failure else "completed"
    event = _StreamResult(
        request_id=row["request_id"],
        status=status,
        start_us=state.start,
        finish_us=finish,
        ttft_us=state.arrivals[0][0] if state.arrivals else None,
        input_tokens=state.inputs,
        cached_input_tokens=state.cached,
        output_tokens=None if failure else state.count,
        token_arrivals=state.arrivals,
        failure=failure,
    )
    return event, failure

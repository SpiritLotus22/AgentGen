"""Exact token projections, deadline scheduling and transport failure boundaries."""

import asyncio
import hashlib
import json

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from agentgen.api import (
    Artifact,
    LocalTokenizer,
    compare_results,
    export_serving,
    export_token_trace,
    ingest,
    read_results,
    read_serving,
    run_serving,
)
from agentgen.cli import main
from agentgen.errors import AgentGenError
from agentgen.schema import canonical_json
from agentgen.serving_client import _dispatch


@pytest.fixture
def inputs(tmp_path):
    return make_inputs(tmp_path, "and dog")


def make_inputs(tmp_path, solution):
    word = Tokenizer(models.WordLevel({"cat": 1, "dog": 2, "and": 3, "UNK": 0}, unk_token="UNK"))
    word.pre_tokenizer = pre_tokenizers.Whitespace()
    word.save(str(tmp_path / "tokenizer.json"))
    tok = LocalTokenizer(tmp_path, revision="fixture-v1")
    path = tmp_path / "source.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"task_id": str(i), "prompt": text, "canonical_solution": solution}
                for i, text in enumerate(["cat and cat", "cat and dog", "dog"])
            ]
        ),
        path,
    )
    data = ingest(
        "humaneval", path, tmp_path / "corpus", source_revision="fixture", tokenizer=tok
    ).load()
    starts = {r.id: t for r, t in zip(data.requests, [10, 10, 200], strict=True)}
    a = Artifact.write(tmp_path / "artifact", data, kind="portable", starts=starts)
    trace = tmp_path / "tokens"
    export_token_trace(a, trace, tokenizer=tok, mode="real")
    return a.path, trace


def prepare(inputs, dest, backend="sglang"):
    export_serving(*inputs, dest, backend=backend, model="served", context_limit=5)
    return dest


@pytest.mark.parametrize("backend", ["sglang", "vllm"])
def test_cli_real_inputs_and_portable_readback(inputs, tmp_path, backend, capsys):
    out = tmp_path / backend
    args = [
        "serving",
        *inputs,
        out,
        "--backend",
        backend,
        "--model",
        "served",
        "--context-limit",
        5,
        "--summary",
    ]
    assert main(list(map(str, args))) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["counts"] == {"requests": 3, "input_tokens": 7, "required_context": 5}
    inputs[0].rename(tmp_path / "moved")
    inputs[1].rename(tmp_path / "gone")
    assert main(["validate", str(out), "--summary"]) == 0
    m, rows = read_serving(out)
    assert [r["start_us"] for r in rows] == [10, 10, 200]
    assert rows[0]["request_id"] < rows[1]["request_id"]
    assert not any("text" in row or "input_ids" in row for row in rows)
    bodies = [row["body"] for row in rows]
    if backend == "sglang":
        assert m["endpoint"] == "/generate"
        ids = [b["input_ids"] for b in bodies]
        assert all(b["sampling_params"]["max_new_tokens"] == 2 for b in bodies)
    else:
        assert m["endpoint"] == "/v1/completions"
        ids = [b["prompt"] for b in bodies]
        assert all(
            b["model"] == "served" and b["add_special_tokens"] is False and b["max_tokens"] == 2
            for b in bodies
        )
    assert sorted(ids[:2]) == [[1, 3, 1], [1, 3, 2]] and ids[2] == [2]


def rewrite(folder, change):
    file = folder / "requests.jsonl"
    rows = list(map(json.loads, file.read_text().splitlines()))
    change(rows)
    file.write_text("".join(canonical_json(r) + "\n" for r in rows))
    path = folder / "manifest.json"
    m = json.loads(path.read_text())
    m.pop("manifest_hash")
    m["requests"].update(
        sha256=hashlib.sha256(file.read_bytes()).hexdigest(), bytes=file.stat().st_size
    )
    m["manifest_hash"] = hashlib.sha256(canonical_json(m).encode()).hexdigest()
    path.write_text(json.dumps(m))


@pytest.mark.parametrize(
    "change",
    [
        lambda rows: rows[0]["body"].update(prompt=[1, 2, 1]),
        lambda rows: rows[0]["body"].update(add_special_tokens=True),
        lambda rows: rows[0]["body"].update(max_tokens=1),
        lambda rows: rows[0]["body"].update(request_id="foreign"),
        lambda rows: rows[0].update(start_us=9),
        lambda rows: rows.reverse(),
    ],
)
def test_rehashed_wire_mutation_is_rejected(inputs, tmp_path, change):
    path = prepare(inputs, tmp_path / "bundle", "vllm")
    rewrite(path, change)
    with pytest.raises(AgentGenError):
        read_serving(path)


def test_fail_before_export_on_overflow_or_changed_trace(inputs, tmp_path):
    path = tmp_path / "out"
    with pytest.raises(AgentGenError, match="context_limit") as exc:
        export_serving(*inputs, path, backend="sglang", model="s", context_limit=4)
    assert exc.value.details["required_context"] == 5 and not path.exists()
    rewrite(inputs[1], lambda rows: rows[0].update(output_length=1))
    with pytest.raises(AgentGenError, match="budget"):
        prepare(inputs, path)
    assert not path.exists()


def reply(body):
    if "rid" in body:
        return {
            "meta_info": {
                "id": body["rid"],
                "finish_reason": {"type": "length"},
                "prompt_tokens": len(body["input_ids"]),
                "completion_tokens": 2,
                "cached_tokens": 0,
            }
        }
    return {
        "id": "cmpl-" + body["request_id"],
        "choices": [{"finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": len(body["prompt"]),
            "completion_tokens": 1,
            "prompt_tokens_details": {"cached_tokens": 1},
        },
    }


def execute(bundle, dest, handler, limit=2):
    async def go():
        async with httpx.AsyncClient(
            base_url="https://offline.invalid",
            trust_env=False,
            transport=httpx.MockTransport(handler),
        ) as client:
            return await run_serving(
                bundle, dest, client=client, kind="synthetic", run_id="test", max_in_flight=limit
            )

    return asyncio.run(go())


def test_paired_results_out_of_order_and_concurrency(inputs, tmp_path):
    def check_backend(backend):
        path = prepare(inputs, tmp_path / backend, backend)
        _, rows = read_serving(path)
        started = []
        completed = []
        release = asyncio.Event()

        async def handler(request):
            body = json.loads(request.content)
            i = len(started)
            started.append(body)
            if i == 0:
                await asyncio.wait_for(release.wait(), 2)
            else:
                release.set()
            completed.append(i)
            return httpx.Response(200, json=reply(body))

        out = tmp_path / (backend + "-out")
        report = execute(path, out, handler)
        assert started == [r["body"] for r in rows]
        assert completed[0] == 1 and len(completed) == 3
        assert report["status"] == "satisfied"
        assert report["summary"]["dispatch_lag_us"]["min"] >= 0
        _, saved = read_results(out)
        for r in saved:
            assert (
                r["derived"]["dispatch_lag_us"]
                == r["result"]["start_us"] - r["plan"]["scheduled_start_us"]
            )
        assert report["summary"]["metrics"]["ttft_us"]["valid_count"] == 0
        assert report["summary"]["metrics"]["tpot_us"]["valid_count"] == 0
        with pytest.raises(AgentGenError, match="new results"):
            execute(path, out, handler)
        assert len(started) == 3

    check_backend("sglang")
    check_backend("vllm")
    p = compare_results(tmp_path / "sglang-out", tmp_path / "vllm-out")
    assert p["paired_completed"] == 3
    assert p["delta"]["output_tokens"]["mean"] == -1
    assert p["paired_cache"]["delta_fraction"] == pytest.approx(3 / 7)


@pytest.mark.parametrize(
    "failure",
    [
        "http_status",
        "transport",
        "invalid_response",
        "response_id",
        "invalid_usage",
        "input_length_mismatch",
        "budget_exceeded",
        "finish_reason",
    ],
)
def test_failures_preserved_without_echoing_body(tmp_path, inputs, failure):
    path = prepare(inputs, tmp_path / "bundle")

    def handler(request):
        if failure == "http_status":
            return httpx.Response(429, text="private")
        if failure == "transport":
            raise httpx.ReadTimeout("private")
        if failure == "invalid_response":
            return httpx.Response(200, text="private")
        response = reply(json.loads(request.content))
        response["meta_info"].update(
            {
                "response_id": {"id": "private"},
                "invalid_usage": {"completion_tokens": True},
                "input_length_mismatch": {"prompt_tokens": 99},
                "budget_exceeded": {"completion_tokens": 3},
                "finish_reason": {"finish_reason": {"type": "abort", "message": "private"}},
            }[failure]
        )
        return httpx.Response(200, json=response)

    out = tmp_path / "result"
    assert execute(path, out, handler)["status"] == "partial"
    m, rows = read_results(out)
    assert m["source"]["failures"] == {failure: 3}
    assert m["summary"]["counts"]["failed"] == 3
    assert "private" not in json.dumps([m, rows])


def test_absolute_deadlines_with_saturation(inputs, tmp_path):
    m, rows = read_serving(prepare(inputs, tmp_path / "bundle"))
    elapsed = 0

    async def sleep(seconds):
        nonlocal elapsed
        deadline = elapsed + round(seconds * 1e6)
        await asyncio.sleep(0)
        elapsed = max(elapsed, deadline)

    class Client:
        async def post(self, endpoint, *, json, follow_redirects):
            nonlocal elapsed
            elapsed += 60
            return httpx.Response(200, json=reply(json))

    events, failures = asyncio.run(_dispatch(Client(), m, rows, 1, lambda: elapsed * 1000, sleep))
    assert not failures
    assert [events[r["request_id"]].start_us for r in rows] == [10, 70, 200]
    assert [events[r["request_id"]].start_us - r["start_us"] for r in rows] == [0, 60, 0]


def stream_bundle(inputs, path, backend="sglang"):
    export_serving(*inputs, path, backend=backend, model="served", context_limit=5, stream=True)
    return path


def frame(body, total, reason=None, *, final=False, cached=None):
    if "rid" in body:
        return {
            "meta_info": {
                "id": body["rid"],
                "finish_reason": {"type": reason} if reason else None,
                "prompt_tokens": len(body["input_ids"]),
                "completion_tokens": total,
                "cached_tokens": cached,
            }
        }
    usage = {"prompt_tokens": len(body["prompt"]), "completion_tokens": total}
    if cached is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached}
    return {
        "id": "cmpl-" + body["request_id"],
        "choices": [] if final else [{"index": 0, "finish_reason": reason, "text": ""}],
        "usage": usage,
    }


def sse(event):
    return b"data: " + json.dumps(event, ensure_ascii=False).encode() + b"\r\n\r\n"


DONE = b"data: [DONE]\n\n"


class Wire(httpx.AsyncByteStream):
    def __init__(self, pieces):
        self.pieces = pieces

    async def __aiter__(self):
        for piece in self.pieces:
            if isinstance(piece, Exception):
                raise piece
            yield piece


def streamed(pieces):
    return httpx.Response(
        200, headers={"Content-Type": "text/event-stream; charset=utf-8"}, stream=Wire(pieces)
    )


@pytest.mark.parametrize("backend", ["sglang", "vllm"])
def test_stream_clock_and_trailer_exclusion(inputs, tmp_path, backend, monkeypatch, capsys):
    bundle = tmp_path / backend
    args = [
        "serving",
        *inputs,
        bundle,
        "--backend",
        backend,
        "--model",
        "served",
        "--context-limit",
        5,
        "--stream",
        "--summary",
    ]
    assert main(list(map(str, args))) == 0
    assert json.loads(capsys.readouterr().out)["stream"] is True
    # All deadlines have elapsed after the first clock read. One slot serializes three attempts.
    origin = iter([0])
    clock = 1000
    monkeypatch.setattr("agentgen.serving_client.monotonic_ns", lambda: next(origin, clock * 1000))

    def pieces(body):
        nonlocal clock
        assert body["stream"] is True
        if backend == "vllm":
            assert body["stream_options"] == {"include_usage": True, "continuous_usage_stats": True}
        clock += 4
        yield b": ping\n\n" + sse(frame(body, 0))
        first = frame(body, 1)
        first["text"] = "private\u2028私"
        raw = sse(first).replace(b", ", b",\r\ndata: ", 1)
        # Split a UTF-8 character across reads. Event time is when the frame completes.
        part = raw.index("私".encode()) + 1
        clock += 2
        yield raw[:part]
        clock += 5
        yield raw[part:]
        clock += 20
        yield sse(frame(body, 2))
        clock += 12
        yield sse(frame(body, 2, "stop", cached=1))
        clock += 100
        if backend == "vllm":
            yield sse(frame(body, 2, final=True, cached=1))
        yield DONE
        clock += 10

    out = tmp_path / "out"
    execute(bundle, out, lambda req: streamed(pieces(json.loads(req.content))), limit=1)
    m, rows = read_results(out)
    assert m["status"] == "satisfied"
    assert "private" not in json.dumps([m, rows])
    for row in rows:
        assert row["result"]["token_arrivals"] == [[11, 1], [31, 2]]
        assert row["result"]["ttft_us"] == 11
        assert row["derived"]["last_token_us"] == 31
        assert row["derived"]["tpot_us"] == 20
        assert row["derived"]["latency_us"] == 153
    stats = m["summary"]
    assert stats["stream"]["itl_us"]["mean"] == 20
    assert stats["stream"]["ttft_by_cached_input"]["positive"]["valid_count"] == 3
    assert stats["cache"]["token_fraction"] == pytest.approx(3 / 7)
    assert stats["throughput"] == pytest.approx(
        {
            "span_us": 1459,
            "completed_requests_s": 3e6 / 1459,
            "input_tokens_s": 7e6 / 1459,
            "output_tokens_s": 6e6 / 1459,
        }
    )
    assert main(["validate", str(out), "--summary"]) == 0
    short = json.loads(capsys.readouterr().out)
    assert short["kind"] == "synthetic" and short["timings"]["ttft_us"]["p99"] == 11
    assert short["timings"]["itl_us"]["count"] == 3


def test_burst_and_single_token_coverage_pairing(inputs, tmp_path):
    for backend in ["sglang", "vllm"]:
        bundle = stream_bundle(inputs, tmp_path / backend, backend)
        numbers = iter([2, 1, 2])

        def handler(req, numbers=numbers):
            body = json.loads(req.content)
            n = next(numbers)
            frames = []
            if n == 2 and len(body.get("prompt", body.get("input_ids"))) == 1:
                frames.append(frame(body, 1))
            frames.append(frame(body, n, "stop", cached=0 if n == 1 else None))
            if "request_id" in body:
                frames.append(frame(body, n, final=True))
            return streamed([b"".join(map(sse, frames)) + DONE])

        out = tmp_path / (backend + "-result")
        stats = execute(bundle, out, handler, limit=1)["summary"]
        assert stats["metrics"]["ttft_us"]["valid_count"] == 3
        assert stats["metrics"]["tpot_us"]["valid_count"] == 1
        assert stats["stream"]["itl_us"]["coverage"] == 0.5
        assert stats["stream"]["inter_chunk_us"]["valid_count"] == 1
        assert stats["stream"]["inter_chunk_us"]["mean"] == 0
        assert stats["stream"]["ttft_by_cached_input"]["unknown"]["eligible_count"] == 2
        assert stats["stream"]["ttft_by_cached_input"]["zero"]["eligible_count"] == 1
    left = tmp_path / "sglang-result"
    diff = compare_results(left, tmp_path / "vllm-result")
    assert diff["paired_completed"] == 3
    assert diff["delta"]["tpot_us"]["valid_count"] == 1
    plain = prepare(inputs, tmp_path / "plain")
    execute(
        plain,
        tmp_path / "plain-result",
        lambda req: httpx.Response(200, json=reply(json.loads(req.content))),
    )
    with pytest.raises(AgentGenError, match="source format"):
        compare_results(left, tmp_path / "plain-result")


@pytest.mark.parametrize(
    "case, failure",
    [
        ("eof", "truncated"),
        ("no_stop", "truncated"),
        ("partial_done", "truncated"),
        ("error", "server_error"),
        ("bad_id", "response_id"),
        ("trailer_id", "response_id"),
        ("count_back", "invalid_usage"),
        ("wrong_total", "invalid_usage"),
        ("sum", "invalid_usage"),
        ("bad_cache", "invalid_usage"),
        ("bool", "invalid_usage"),
        ("over", "budget_exceeded"),
        ("length", "input_length_mismatch"),
        ("abort", "finish_reason"),
        ("cancelled", "cancelled"),
        ("no_tail", "missing_usage"),
        ("no_usage", "missing_usage"),
        ("late", "invalid_response"),
        ("double_key", "invalid_response"),
        ("timeout", "timeout"),
        ("disconnect", "transport"),
        ("unexpected_type", "invalid_response"),
        ("redirect", "http_status"),
    ],
)
def test_stream_failure_preserves_attempts(inputs, tmp_path, case, failure):
    path = stream_bundle(inputs, tmp_path / "input", "vllm")
    out = tmp_path / "out"

    def handler(req):
        b = json.loads(req.content)
        if case == "redirect":
            return httpx.Response(302, headers={"Location": "/private"})
        if case == "unexpected_type":
            return httpx.Response(200, json={"private": 1})
        last = frame(b, 2, "stop")
        trailer = frame(b, 2, final=True)
        if case == "bad_id":
            last.update(id="private")
        if case == "trailer_id":
            trailer.update(id="private")
        if case == "wrong_total":
            trailer["usage"].update(completion_tokens=1)
        if case == "sum":
            trailer["usage"].update(total_tokens=0)
        if case == "bad_cache":
            trailer["usage"].update(prompt_tokens_details={"cached_tokens": -1})
        if case == "length":
            last["usage"].update(prompt_tokens=100)
        if case == "no_usage":
            last["usage"] = None
        if case in ("bool", "over", "count_back"):
            last["usage"].update(completion_tokens={"bool": True, "over": 3, "count_back": 0}[case])
        if case in ("abort", "cancelled"):
            last["choices"][0]["finish_reason"] = case
        tail = {
            "timeout": [httpx.ReadTimeout("private")],
            "disconnect": [httpx.ReadError("private")],
            "error": [sse({"error": {"message": "private"}}), DONE],
            "double_key": [b'data: {"id":"private","id":"private"}\n\n'],
            "eof": [sse(last), sse(trailer)],
            "partial_done": [sse(last), sse(trailer), DONE[:-1]],
            "no_stop": [DONE],
            "no_tail": [sse(last), DONE],
            "late": [sse(last), sse(trailer), DONE, sse(last)],
        }.get(case, [sse(last), sse(trailer), DONE])
        return streamed([sse(frame(b, 1)), *tail])

    assert execute(path, out, handler)["status"] == "partial"
    m, rows = read_results(out)
    assert m["source"]["failures"] == {failure: 3}
    assert m["summary"]["counts"]["cancelled" if case == "cancelled" else "failed"] == 3
    assert m["summary"]["stream"]["interrupted_after_tokens"] == (
        0 if case in ("redirect", "unexpected_type") else 3
    )
    assert m["summary"]["metrics"]["ttft_us"]["valid_count"] == 0
    assert m["summary"]["throughput"]["output_tokens_s"] is None
    assert all(
        r["result"]["failure"] == failure and r["result"]["output_tokens"] is None for r in rows
    )
    assert "private" not in json.dumps([m, rows])


def test_stream_rehash_cannot_change_counts_or_wire_options(inputs, tmp_path):
    path = stream_bundle(inputs, tmp_path / "bundle", "vllm")
    out = tmp_path / "out"

    def handler(req):
        b = json.loads(req.content)
        return streamed([sse(frame(b, 1, "stop")), sse(frame(b, 1, final=True)), DONE])

    execute(path, out, handler)
    rewrite(
        path, lambda rows: rows[0]["body"]["stream_options"].update(continuous_usage_stats=False)
    )
    with pytest.raises(AgentGenError, match="declared projection"):
        read_serving(path)
    rewrite(out, lambda rows: rows[0]["result"]["token_arrivals"][0].__setitem__(1, 2))
    with pytest.raises(AgentGenError, match="stream measurements"):
        read_results(out)


def test_cache_groups_use_paired_differences_and_report_unknown(
    inputs, tmp_path, monkeypatch, capsys
):
    bundle = stream_bundle(inputs, tmp_path / "bundle")

    def run(name, samples):
        origin = iter([0])
        clock = 1000
        monkeypatch.setattr(
            "agentgen.serving_client.monotonic_ns", lambda: next(origin, clock * 1000)
        )
        samples = iter(samples)

        def handler(req):
            nonlocal clock
            delay, cached = next(samples)
            clock += delay
            return streamed([sse(frame(json.loads(req.content), 1, "stop", cached=cached)), DONE])

        execute(bundle, tmp_path / name, handler, limit=1)
        return tmp_path / name

    a = run("a", [(50, 0), (20, 1), (90, None)])
    b = run("b", [(30, 1), (60, 0), (80, 0)])
    assert main(["compare-runs", str(a), str(b), "--summary"]) == 0
    report = json.loads(capsys.readouterr().out)
    groups = report["paired_cache"]["ttft_delta_us_by_cache_change"]
    assert report["kind"] == "synthetic"
    assert groups["increased"] == {"mean": -20, "pairs": 1, "eligible": 1}
    assert groups["decreased"]["mean"] == 40
    assert groups["unknown"]["mean"] == -10
    assert groups["unchanged"]["mean"] is None


def test_partial_streams_zero_tokens_and_grouped_tokens(tmp_path, monkeypatch, capsys):
    sample = make_inputs(tmp_path, "and dog cat cat dog")
    path = tmp_path / "bundle"
    export_serving(*sample, path, backend="sglang", model="served", context_limit=8, stream=True)
    origin = iter([0])
    clock = 1000
    monkeypatch.setattr("agentgen.serving_client.monotonic_ns", lambda: next(origin, clock * 1000))
    attempts = iter(
        [[(1, None), (3, None), (4, None), (5, "stop")], [(0, "stop")], [(1, None), (2, "abort")]]
    )

    def pieces(body):
        nonlocal clock
        for i, (count, reason) in enumerate(next(attempts), 1):
            clock += 10 * i
            yield sse(frame(body, count, reason))
        yield DONE

    out = tmp_path / "run"
    execute(path, out, lambda req: streamed(pieces(json.loads(req.content))), limit=1)
    m, _ = read_results(out)
    stats = m["summary"]
    assert m["status"] == "partial"
    assert m["source"]["failures"] == {"finish_reason": 1}
    assert stats["stream"]["interrupted_after_tokens"] == 1
    assert stats["stream"]["itl_us"]["mean"] == 40
    assert stats["stream"]["itl_us"]["coverage"] == 0.25
    assert stats["stream"]["inter_chunk_us"]["mean"] == 30
    assert stats["metrics"]["tpot_us"]["mean"] == 22.5
    assert stats["metrics"]["ttft_us"]["coverage"] == 0.5
    assert stats["throughput"]["output_tokens_s"] == pytest.approx(5e6 / 1140)
    assert main(["validate", str(out), "--summary"]) == 2
    assert json.loads(capsys.readouterr().out)["failures"] == {"finish_reason": 1}

"""Read the public raw rows and stored tables independently, emitting aggregates only."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
import zstandard
from audit_sources import raw_records, sha

from agentgen.corpus import Corpus
from agentgen.replay import replay
from agentgen.schema import ExecutionProfile
from agentgen.validation import validate_data

try:
    from orjson import loads
except ImportError:
    from json import loads

ROOT = Path("data/raw/freeinference/cohort")
POOL = Path("data/processed")
PLAN = ROOT / "scale-20261216/plan.json"
BASE = ["agent-causal", "agent-extended", "agent-tail", "agent-observed"]


def check_release(plan_path=PLAN, *, extra=None):
    plan = json.loads(plan_path.read_text())
    picked = {
        (r["shard"], r["line"]): r["sha256"]
        for p in plan["partitions"].values()
        for r in p["selection"]
    }
    assert len(picked) == sum(x["sessions"] for x in plan["partitions"].values())
    if extra is not None:
        assert picked.keys().isdisjoint(extra)
        picked.update(extra)
        assert len(picked) == sum(item["lines"] for item in plan["sources"])
    matched = 0
    for i, item in enumerate(plan["sources"]):
        path = ROOT / item["path"]
        assert sha(path) == item["sha256"]
        with (
            path.open("rb") as src,
            io.BufferedReader(zstandard.ZstdDecompressor().stream_reader(src)) as data,
        ):
            j = 0
            while chunk := data.readline(1024**2):
                expected = picked.get((i, j))
                h = hashlib.sha256()
                while chunk:
                    if expected:
                        h.update(chunk)
                    if chunk.endswith(b"\n"):
                        break
                    chunk = data.readline(1024**2)
                if expected:
                    assert h.hexdigest() == expected
                    matched += 1
                j += 1
            assert j == item["lines"]
    assert matched == len(picked)
    print("release", len(plan["sources"]), matched)


def traverse(raw, depth=0):
    for row in raw["requests"]:
        yield raw["session_id"], row, depth
        for call in row.get("tool_calls", []):
            if call.get("subagent"):
                yield from traverse(call["subagent"], depth + 1)


def batches(c, table, cols=None):
    for batch in c.scan(table, columns=cols, batch_size=2048):
        yield from batch.to_pylist()


def audit_free():
    plan = json.loads(PLAN.read_text())
    top = set()
    seen = set()
    totals = Counter()
    for name in BASE:
        with gzip.open(ROOT / (name + ".jsonl.gz")) as stream:
            for line in stream:
                raw = loads(line)
                top.add(raw["session_id"])
                seen.update((sid, r["step"]) for sid, r, d in traverse(raw))
    assert (len(top), len(seen)) == (108, 1853)
    for name, spec in sorted(plan["partitions"].items()):
        c = Corpus(POOL / name)
        ds = next(c.rows("datasets"))
        path = Path(spec["raw"])
        assert sha(path) == ds["checksum"] == spec["sha256"]
        sessions = {s["source_id"]: s for s in c.rows("sessions")}
        seqs = {s["id"]: s for s in c.rows("sequences")}
        payload = {r["id"]: loads(r["content"]) for r in batches(c, "payloads")}
        reqs = {r["source_id"]: r for r in c.rows("requests")}
        assert len(reqs) == len(seqs) == len(payload) == spec["requests"]
        counts = Counter()
        checked = False
        with (
            path.open("rb") as f,
            io.BufferedReader(zstandard.ZstdDecompressor().stream_reader(f)) as stream,
        ):
            for line, chosen in zip(stream, spec["selection"], strict=True):
                assert hashlib.sha256(line).hexdigest() == chosen["sha256"]
                raw = loads(line)
                key = raw["session_id"]
                assert key not in top
                top.add(key)
                session = sessions.pop(key)
                assert session["metadata"]["source_week"] == raw["week"]
                assert len(session["turn_ids"]) == len({r["turn_index"] for r in raw["requests"]})
                counts["sessions"] += 1
                counts["multi_turn"] += int(len(session["turn_ids"]) > 1)
                counts["nested_sessions"] += int(chosen["nested"] > 0)
                for sid, r, depth in traverse(raw):
                    ident = (sid, r["step"])
                    assert ident not in seen
                    seen.add(ident)
                    row = reqs.pop(f"{sid}:{r['step']}")
                    assert row["session_id"] == session["id"] and row["agent_id"] == sid
                    assert row["model"] == r.get("model")
                    assert row["observed_arrival_us"] == r["start_ms"] * 1000
                    assert row["observed_end_us"] == r["end_ms"] * 1000
                    assert row["metadata"]["source_ttft_ms"] == r.get("ttft_ms")
                    assert row["metadata"]["source_provider"] == r.get("provider")
                    assert row["metadata"]["source_stream"] == r.get("stream")
                    assert row["output_length"] == (r.get("provider_tokens") or {}).get(
                        "completion"
                    )
                    assert row["source_input_length"] == (r.get("provider_tokens") or {}).get(
                        "prompt"
                    )
                    length = sum(r["role_tokens"].values())
                    assert row["input_length"] == length
                    seq = seqs.pop(row["input_sequence_id"])
                    assert seq["length"] == length
                    stored = payload.pop(seq["id"])
                    ns = f"freeinference:release:{plan['revision']}:week:{raw['week']}"
                    assert stored["namespace"] == ns
                    ids = np.asarray(r["block_ids"], dtype=np.int64)
                    assert int(seq["unknown_tail_length"]) == max(0, length - len(ids) * 16)
                    assert len(ids) <= (length + 15) // 16
                    # Direct range by range comparison against source integers, without
                    # calling the packer, decoder or the cumulative history index.
                    at = 0
                    for first, n in stored["runs"]:
                        assert n > 0 and np.array_equal(
                            ids[at : at + n], np.arange(first, first + n)
                        )
                        at += n
                    assert at == len(ids)
                    if not checked and 0 < len(ids) < 8000:
                        decoded = next(c.rows("sequences", ids=[seq["id"]], include_payload=True))
                        for i, (src, b) in enumerate(
                            zip(r["block_ids"], decoded["blocks"], strict=True)
                        ):
                            assert str(src) == b["identity"] and b["namespace"] == ns
                            assert b["token_count"] == min(16, length - i * 16)
                        checked = True
                    counts["requests"] += 1
                    counts["nested_requests"] += int(depth > 0)
                    counts["blocks"] += len(ids)
                    counts["runs"] += len(stored["runs"])
                    counts["tools"] += len(r.get("tool_calls", []))
                    counts["ttft"] += int(r.get("ttft_ms") is not None)
                    counts["isl_380k_band"] += int(361000 <= length <= 399000)
        assert checked and not sessions and not reqs and not payload and not seqs
        assert counts["blocks"] == spec["blocks"]
        assert (
            counts["tools"]
            == c.query("select count(*) from events where type='external_tool'")[0][0].as_py()
        )
        totals.update(counts)
        print(name, json.dumps(counts), flush=True)
    print("total", json.dumps(totals))


def check_chat():
    for spec in json.loads(Path("configs/datasets/chat-scale.json").read_text()):
        c = Corpus(spec["corpus"])
        raw = Path(spec["raw"])
        assert sha(raw) == spec["sha256"] == next(c.rows("datasets"))["checksum"]
        if spec["source"] == "burstgpt":
            first = raw.with_name("first-40000.csv").read_bytes()
            assert (
                sha(raw.with_name("first-40000.csv"))
                == next(Corpus(POOL / "burstgpt-40k").rows("datasets"))["checksum"]
            )
            data = first + raw.read_bytes().split(b"\n", 1)[1]
            assert hashlib.sha256(data).hexdigest() == spec["source_sha256"]
            assert (
                hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
                == json.loads(Path("data/source_metadata/burstgpt/metadata.json").read_text())[
                    "source_git_blob"
                ]
            )
            with raw.open(newline="") as stream:
                cols = [
                    "source_id",
                    "model",
                    "observed_arrival_us",
                    "input_length",
                    "output_length",
                    "metadata",
                ]
                for i, (src, row) in enumerate(
                    zip(csv.DictReader(stream), batches(c, "requests", cols), strict=True)
                ):
                    assert row["source_id"] == f"{raw.name}:{i}"
                    assert (
                        row["model"] == src["Model"]
                        and int(src["Timestamp"]) * 10**6 == row["observed_arrival_us"]
                    )
                    assert (
                        int(src["Request tokens"]) == row["input_length"]
                        and int(src["Response tokens"]) == row["output_length"]
                    )
                    assert loads(row["metadata"]) == {
                        "total_tokens": int(src["Total tokens"]),
                        "log_type": src["Log Type"],
                    }
            print("burstgpt", i + 1, flush=True)
        else:
            assert spec["row_groups"] == list(range(1, 10))
            sequences = iter(c.rows("sequences", include_payload=True))
            requests = iter(c.rows("requests"))
            n = 0
            for key, _, expected, payload, src in raw_records("wildchat", raw):
                row = next(requests)
                assert row["source_id"] == key and all(row[k] == v for k, v in expected.items())
                assert row["model"] == src.get("model")
                a, b = next(sequences), next(sequences)
                assert a["id"] == row["input_sequence_id"] and b["id"] == row["output_sequence_id"]
                assert a["messages"] == payload["input"] and b["text"] == payload["output"]
                n += 1
            assert next(requests, None) is None and next(sequences, None) is None
            print("wildchat", n, n * 2)


def check_replay(base=False, plan_path=PLAN):
    totals = Counter()
    plan = json.loads(plan_path.read_text())
    parts = plan["partitions"]
    if base:
        parts = {n: {"profile": "observed" if n == "agent-observed" else "causal"} for n in BASE}
    for name, part in sorted(parts.items()):
        data = Corpus(POOL / name).load(include_payload=False)
        errors = validate_data(data, ExecutionProfile(profiles=["session_dag"])).errors
        bad = {e["entity"] for e in errors if e["code"] == "incomplete_dependencies"}
        expected = {s.id for s in data.sessions}
        if part["profile"] == "causal":
            assert not errors
            # Exercise the dependency scheduler, independent of historical service durations.
            runs = replay(data, {s.id: 0 for s in data.sessions}, lambda _: 1000, policy="session")
            assert (
                set(runs.session_finishes_us) == expected
                and None not in runs.session_finishes_us.values()
            )
            assert len(runs.events) == len(data.events) and all(
                t.status == "completed" for t in runs.events
            )
            assert {t.request_id for t in runs.events if t.request_id} == {
                r.id for r in data.requests
            }
            by_id = {e.id: e for e in runs.events}
            assert all(
                by_id[e.dst].start_us >= by_id[e.src].finish_us + e.delay_us
                for e in data.edges
                if e.type == "execution"
            )
            totals.update(
                sessions=len(data.sessions),
                requests=len(data.requests),
                turns=len(data.turns),
                events=len(runs.events),
            )
        else:
            assert bad == expected
            totals.update(
                unavailable_sessions=len(expected), unavailable_requests=len(data.requests)
            )
        print(name, len(errors), flush=True)
    print(json.dumps(totals))


def check_scope(additional=None, *extra):
    """Cross-file cumulative identity evidence in each release week."""
    from agentgen.prefix_runs import RunIndex, pack

    index = RunIndex()
    for name in BASE:
        with gzip.open(ROOT / (name + ".jsonl.gz")) as stream:
            corpus = Corpus(POOL / name)
            sequences = iter(corpus.rows("sequences"))
            revision = next(corpus.rows("datasets"))["revision"]
            for line in stream:
                user_session = loads(line)
                ns = f"freeinference:release:{revision}:week:{user_session['week']}"
                for _, record, _ in traverse(user_session):
                    seq = next(sequences)
                    index.add(seq, json.dumps(pack(ns, record["block_ids"])))
            assert next(sequences, None) is None
    parts = json.loads(PLAN.read_text())["partitions"]
    if additional:
        for path in (additional, *extra):
            parts.update(json.loads(path.read_text())["partitions"])
    for name in sorted(parts):
        c = Corpus(POOL / name)
        for s, p in zip(c.rows("sequences"), batches(c, "payloads"), strict=True):
            assert p["id"] == s["id"]
            index.add(s, p["content"])
    index.finish()
    print(
        json.dumps(
            {
                "blocks": index.blocks,
                "namespaces": len({k[0] for k in index.starts}),
                "distinct_run_starts": len(index.starts),
            }
        )
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("checks require Python assertions")
    checks = {
        "release": check_release,
        "free": audit_free,
        "chat": check_chat,
        "replay": check_replay,
        "base": lambda: check_replay(base=True),
        "scope": check_scope,
    }
    parser = argparse.ArgumentParser()
    parser.add_argument("check", choices=checks)
    checks[parser.parse_args().check]()

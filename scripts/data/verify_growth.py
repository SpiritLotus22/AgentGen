"""Check new file ranges and Corpus against release bytes and semantic oracles."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import orjson
import zstandard
from audit_sources import sha
from verify_scale import (
    BASE,
    PLAN,
    POOL,
    ROOT,
    batches,
    check_release,
    check_replay,
    check_scope,
    traverse,
)

from agentgen.corpus import Corpus

NEW = ROOT / "growth-20261216/plan.json"
CONFIG = Path("configs/datasets/freeinference-growth.json")
RUNS = re.compile(rb'"block_ids":\{"runs":(\[.*?\])\}')


def restored_sha256(line):
    # Reconstruct original JSON with original separators. No call to the
    # ingestion codec. Work one request at a time even in 800+ MiB sessions.
    digest = hashlib.sha256()
    start = 0
    for match in RUNS.finditer(line):
        digest.update(line[start : match.start()])
        digest.update(b'"block_ids":[')
        for i, (first, n) in enumerate(orjson.loads(match[1])):
            if i:
                digest.update(b",")
            values = np.arange(n, dtype=np.int64) + first
            digest.update(orjson.dumps(values, option=orjson.OPT_SERIALIZE_NUMPY)[1:-1])
        digest.update(b"]")
        start = match.end()
    digest.update(line[start:])
    return digest.hexdigest()


def free(plan_path=NEW, *, previous=(), expected=(4225, 203636)):
    plan = json.loads(plan_path.read_text())
    seen = set()
    tops = set()
    for name in [
        *BASE,
        *(n for path in (PLAN, *previous) for n in json.loads(path.read_text())["partitions"]),
    ]:
        corp = Corpus(POOL / name)
        for s in batches(corp, "sessions", ["source_id"]):
            assert s["source_id"] not in tops
            tops.add(s["source_id"])
        for r in batches(corp, "requests", ["source_id"]):
            assert r["source_id"] not in seen
            seen.add(r["source_id"])
    assert (len(tops), len(seen)) == expected
    total = Counter()
    for name, spec in plan["partitions"].items():
        c = Corpus(POOL / name)
        raw = Path(spec["raw"])
        assert sha(raw) == spec["sha256"] == next(c.rows("datasets"))["checksum"]
        sessions = {s["source_id"]: s for s in c.rows("sessions")}
        reqs = {r["source_id"]: r for r in c.rows("requests")}
        seqs = {s["id"]: s for s in c.rows("sequences")}
        payloads = {p["id"]: orjson.loads(p["content"]) for p in batches(c, "payloads")}
        assert len(reqs) == len(seqs) == len(payloads) == spec["requests"]
        counts = Counter()
        with (
            raw.open("rb") as f,
            io.BufferedReader(zstandard.ZstdDecompressor().stream_reader(f)) as stream,
        ):
            for line, item in zip(stream, spec["selection"], strict=True):
                assert hashlib.sha256(line).hexdigest() == item["compact_line_sha256"]
                assert restored_sha256(line) == item["sha256"]
                src = orjson.loads(line)
                key = src["session_id"]
                assert key not in tops
                tops.add(key)
                s = sessions.pop(key)
                assert s["metadata"]["source_week"] == src["week"] == item["week"]
                assert (
                    len(s["turn_ids"])
                    == item["turns"]
                    == len({r["turn_index"] for r in src["requests"]})
                )
                counts.update(
                    sessions=1,
                    multi_turn=int(item["turns"] > 1),
                    nested_sessions=int(item["nested"] > 0),
                )
                nested = 0
                for sid, r, depth in traverse(src):
                    ident = f"{sid}:{r['step']}"
                    assert ident not in seen
                    seen.add(ident)
                    row = reqs.pop(ident)
                    assert row["session_id"] == s["id"] and row["agent_id"] == sid
                    assert row["model"] == r.get("model")
                    assert row["observed_arrival_us"] == r["start_ms"] * 1000
                    assert row["observed_end_us"] == r["end_ms"] * 1000
                    for field in ("ttft_ms", "provider", "stream"):
                        assert row["metadata"]["source_" + field] == r.get(field)
                    assert row["output_length"] == (r.get("provider_tokens") or {}).get(
                        "completion"
                    )
                    assert row["source_input_length"] == (r.get("provider_tokens") or {}).get(
                        "prompt"
                    )
                    length = sum(r["role_tokens"].values())
                    seq = seqs.pop(row["input_sequence_id"])
                    assert seq["length"] == row["input_length"] == length
                    p = payloads.pop(seq["id"])
                    assert (
                        p["namespace"]
                        == f"freeinference:release:{plan['revision']}:week:{src['week']}"
                    )
                    assert p["runs"] == r["block_ids"]["runs"]
                    n = sum(pair[1] for pair in p["runs"])
                    assert (
                        seq["unknown_tail_length"] == max(0, length - 16 * n)
                        and 16 * n < length + 16
                    )
                    for tool in r.get("tool_calls", []):
                        latency = tool.get("latency_ms")
                        if latency is not None and latency < 0:
                            assert spec["profile"] == "observed"
                            counts["negative_tool_latency"] += 1
                    nested += int(depth > 0)
                    counts.update(
                        requests=1,
                        blocks=n,
                        runs=len(p["runs"]),
                        tools=len(r.get("tool_calls", [])),
                        ttft=int(r.get("ttft_ms") is not None),
                        isl_ge_160k=int(length >= 160000),
                        isl_380k_band=int(361000 <= length <= 399000),
                    )
                assert nested == item["nested"]
                counts["nested_requests"] += nested
        assert not sessions and not reqs and not seqs and not payloads
        assert counts["blocks"] == spec["blocks"]
        assert (
            counts["tools"]
            == c.query("select count(*) from events where type='external_tool'")[0][0].as_py()
        )
        total.update(counts)
        print(name, json.dumps(counts), flush=True)
    assert len(tops) == (expected[0] if previous else 0) + sum(x["lines"] for x in plan["sources"])
    print("total", len(tops), len(seen), json.dumps(total))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    actions = {
        "release": lambda: check_release(NEW),
        "replay": lambda: check_replay(plan_path=NEW),
        "scope": lambda: check_scope(NEW),
        "free": free,
    }
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=actions)
    assert sha(NEW) == json.loads(CONFIG.read_text())["plan_sha256"]
    actions[parser.parse_args().action]()

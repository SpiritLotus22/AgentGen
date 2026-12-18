"""Raw-to-canonical checks for the 2026-12-16 expansion. Print only counts.

Use alongside verify_agent_cohort.py for the pre-existing FreeInference data.
No calls to source adapters and no dependence on their conversion helpers.
"""

import csv
import gzip
import hashlib
import json
from collections import Counter
from itertools import islice
from pathlib import Path

import duckdb
import pyarrow.parquet as pq
from audit_sources import raw_records, sha

from agentgen.corpus import Corpus


def scan(c, columns):
    for batch in c.scan(columns=columns, batch_size=4096):
        yield from batch.to_pylist()


def ordered(c, src, raw):
    columns = ["source_id", "input_length", "output_length", "observed_arrival_us"]
    if src == "azure":
        records = raw_records(src, raw)
        limit = c.manifest["metadata"]["ingestion_recipe"]["limit"]
        for a, (key, _, expect, _, _) in zip(scan(c, columns), islice(records, limit), strict=True):
            assert a == dict(source_id=key, **expect)
    else:
        with raw.open(newline="") as f:
            for index, (a, b) in enumerate(
                zip(scan(c, columns + ["model", "metadata"]), csv.DictReader(f), strict=True)
            ):
                assert a["source_id"] == f"{raw.name}:{index}"
                assert a["observed_arrival_us"] == int(b["Timestamp"]) * 1000000
                assert a["input_length"] == int(b["Request tokens"]) and a["output_length"] == int(
                    b["Response tokens"]
                )
                assert a["model"] == b["Model"]
                assert json.loads(a["metadata"]) == {
                    "log_type": b["Log Type"],
                    "total_tokens": int(b["Total tokens"]),
                }
                assert int(b["Total tokens"]) == a["input_length"] + a["output_length"]


def chutes(c, raw):
    with duckdb.connect(config={"memory_limit": "1500MB", "threads": 2}) as con:
        con.register("original", pq.ParquetFile(raw).read())
        con.register("canonical", c.dataset("requests"))
        count, unique, bad = con.execute("""
            SELECT count(*),count(distinct invocation_id),count(*) filter (where
            source_id is null or invocation_id is null or
            (it,ot,epoch_us(started_at),epoch_us(completed_at),cast(chute_id as varchar),ct,ttft)
            is distinct from (input_length,output_length,observed_arrival_us,observed_end_us,model,
                  cast(json_extract_string(metadata, '$.source_cached_tokens') as bigint),
                  cast(json_extract_string(metadata, '$.source_ttft') as double)))
            FROM original full outer join canonical on cast(invocation_id as varchar)=source_id
        """).fetchone()
        assert count == unique == c.manifest["counts"]["requests"] and bad == 0, (
            count,
            unique,
            bad,
        )


def structured(c, src, raw):
    columns = [
        "source_id",
        "session_id",
        "input_length",
        "output_length",
        "source_input_length",
        "input_length_exact",
        "observed_arrival_us",
        "observed_duration_us",
        "observed_end_us",
    ]
    rows = {r["source_id"]: r for r in scan(c, columns)}
    roots = {}
    payloads = {}
    for i, (key, root, expected, payload, _) in enumerate(raw_records(src, raw)):
        row = rows.pop(key)
        assert all(row[k] == v for k, v in expected.items())
        if root is not None:
            assert roots.setdefault(root, row["session_id"]) == row["session_id"] is not None
        if src == "wildchat" or i < 16:
            payloads[key] = payload
    assert not rows and len(roots) == len(set(roots.values())) == c.manifest["counts"].get(
        "sessions", 0
    )
    checked = 0
    for seq in c.rows("sequences", include_payload=True):
        key = seq["source_id"]
        if key not in payloads:
            continue
        if src == "wildchat":
            if seq["representation"] == "messages":
                assert seq["messages"] == payloads[key].pop("input")
            else:
                assert seq["text"] == payloads[key].pop("output")
            if not payloads[key]:
                del payloads[key]
        else:
            assert [b["identity"] for b in seq["blocks"]] == list(map(str, payloads.pop(key)))
        checked += 1
        if not payloads:
            break
    assert not payloads
    return checked


def trace(c, raw, members, seen, stats):
    sessions = {s["id"]: s["source_id"] for s in c.rows("sessions")}
    assert members.isdisjoint(sessions.values())
    members.update(sessions.values())
    columns = [
        "source_id",
        "session_id",
        "client_id",
        "harness",
        "model",
        "input_length",
        "output_length",
        "metadata",
        "observed_arrival_us",
        "turn_id",
        "input_sequence_id",
    ]
    lookup = {}
    for row in scan(c, columns):
        m = json.loads(row["metadata"])
        assert row["observed_arrival_us"] is row["turn_id"] is row["input_sequence_id"] is None
        key = row["source_id"]
        assert key not in seen
        seen.add(key)
        lookup[m["source_row"]] = (
            key,
            sessions[row["session_id"]],
            row["client_id"],
            row["harness"],
            row["model"],
            row["input_length"],
            row["output_length"],
            m["prefix_tokens"],
            m["newly_append_tokens"],
            m["source_turn_id"],
            m.get("reasoning_output_tokens"),
            m.get("claude_cache_read_input_tokens"),
            len(m["timing_events"]),
            len(m["tools"]),
            sum(t.get("tool_wall_latency_ms") is not None for t in m["tools"]),
        )
    digest = hashlib.sha256()
    with gzip.open(raw, "rb") as f:
        for i, line in enumerate(f):
            digest.update(line)
            b = json.loads(line)
            assert b["input_tokens_total"] == b["prefix_tokens"] + b["newly_append_tokens"]
            latencies = sum(t.get("tool_wall_latency_ms") is not None for t in b["tools"])
            assert lookup.pop(i) == (
                b["trace_key"],
                b["session_id"],
                b["user"],
                b["provider"],
                b["model"],
                b["input_tokens_total"],
                b["output_tokens"],
                b["prefix_tokens"],
                b["newly_append_tokens"],
                b.get("turn_id"),
                b.get("reasoning_output_tokens"),
                b.get("claude_cache_read_input_tokens"),
                len(b["timing_events"]),
                len(b["tools"]),
                latencies,
            )
            stats[b["provider"]] += 1
            stats["tools_with_wall_latency"] += latencies
            stats["tools"] += len(b["tools"])
            stats["events"] += len(b["timing_events"])
    assert not lookup
    return digest.digest()


def main():
    assert __debug__
    specs = json.loads(Path("configs/datasets/expansion.json").read_text())
    quickstart = json.loads(Path("configs/datasets/public_subsets.json").read_text())["sources"][0]
    specs.append(dict(quickstart, corpus="data/processed/quickstart-azure"))
    stats = Counter()
    members, seen = set(), set()
    shards = {}
    for spec in specs:
        path, src, raw = Path(spec["corpus"]), spec["source"], Path(spec["raw"])
        c = Corpus(path)
        assert sha(raw) == c.manifest["metadata"]["ingestion_recipe"]["raw_sha256"]
        counts = c.verify()["counts"]
        result = {"corpus": path.name, "requests": counts["requests"]}
        if src in ("azure", "burstgpt"):
            ordered(c, src, raw)
        elif src == "chutes":
            chutes(c, raw)
        elif src == "tracelab":
            shards[int(path.name[-2:])] = trace(c, raw, members, seen, stats)
        else:
            assert src in ("mooncake", "agentx", "bailian", "wildchat")
            result["checked_payloads"] = structured(c, src, raw)
        print(json.dumps(result), flush=True)
    # Confirm no release lines were lost or duplicated when splitting by session.
    release = Path("data/raw/tracelab/v0.0.2/syfi_coding_trace.jsonl.gz")
    assert sha(release) == "11ce51ec0a25e3d1d95b025bca2f7d1647e47571eb7cc968acd5fc64d4b4fb65"
    digests = [hashlib.sha256() for _ in range(16)]
    models, users = set(), set()
    with gzip.open(release, "rb") as f:
        for line in f:
            b = json.loads(line)
            idx = int(hashlib.sha256(b["session_id"].encode()).hexdigest()[:2], 16) % 16
            digests[idx].update(line)
            models.add(b["model"])
            users.add(b["user"])
    assert {i: d.digest() for i, d in enumerate(digests)} == shards
    assert len(members) == 8058 and len(seen) == 665453
    print(
        json.dumps(
            {
                "tracelab": stats,
                "sessions": len(members),
                "rounds": len(seen),
                "models": len(models),
                "users": len(users),
            }
        )
    )


if __name__ == "__main__":
    main()

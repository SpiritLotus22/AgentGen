"""Recover disjoint FreeInference sessions, including very large JSONL records.

The pinned files use compact decimal arrays. Keep the rest of each raw row
byte-for-byte. Fail closed on any encoding we cannot round-trip exactly.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import count, pairwise
from pathlib import Path

import numpy as np
import orjson
import zstandard
from agent_cohort import REVISION, ROOT, save_once, walk
from scale_freeinference import FROZEN, SCALE, catalog

from agentgen.download import file_sha256
from agentgen.prefix_runs import MAX_BLOCKS

GROW = ROOT / "growth-20261216"
MARKER = b'"block_ids":['
PLACEHOLDER = b'"block_ids":{"runs":'
CHUNK = 2**20
MAX_ARRAY = 24 * CHUNK
MAX_ROW = 64 * CHUNK


def selected():
    """Compute the exact complement in original (file, zero-based row) space."""
    if file_sha256(SCALE / "plan.json") != json.loads(FROZEN.read_text())["plan_sha256"]:
        raise ValueError("unexpected previous selection")
    plan = json.loads((SCALE / "plan.json").read_text())
    entries = catalog()
    if [dict(e, lines=r["lines"]) for e, r in zip(entries, plan["sources"], strict=True)] != plan[
        "sources"
    ]:
        raise ValueError("catalog changed")
    used = {(r["shard"], r["line"]) for p in plan["partitions"].values() for r in p["selection"]}
    files = {s["path"]: i for i, s in enumerate(entries)}
    for stem in ("selection", "extended", "tail"):
        prior = json.loads((ROOT / (stem + ".json")).read_text())
        for p in prior["partitions"].values():
            for row in p["selection"]:
                src = prior["sources"][row["shard"]]
                idx = files[src["url"].split("/" + REVISION + "/")[1]]
                if entries[idx]["sha256"] != src["sha256"]:
                    raise ValueError("unexpected prior source")
                used.add((idx, row["line"]))
    remaining = [
        (i, e, [j for j in range(e["lines"]) if (i, j) not in used])
        for i, e in enumerate(plan["sources"])
    ]
    if len(used) != 4225 or sum(len(t[2]) for t in remaining) != 806:
        raise ValueError("unexpected coverage")
    return remaining


def compact_array(buf):
    if not buf:
        return []
    with np.errstate(all="raise"):
        a = np.fromstring(buf, dtype=np.int64, sep=",")
    if not 0 < len(a) <= MAX_BLOCKS or a.min() < 0:
        raise ValueError("invalid block array")
    split = np.flatnonzero(np.diff(a) != 1) + 1
    boundaries = [0, *split.tolist(), len(a)]
    runs = [[int(a[i]), j - i] for i, j in pairwise(boundaries)]
    # Validate actual bytes against expansion of the intervals, not just length.
    checked = np.concatenate([np.arange(first, first + n, dtype=np.int64) for first, n in runs])
    if orjson.dumps(checked, option=orjson.OPT_SERIALIZE_NUMPY)[1:-1] != buf:
        raise ValueError("noncanonical or lossy block array")
    return runs


def compress_line(stream, first, *, chunk_size=CHUNK):
    buf = first
    result = bytearray()
    h = hashlib.sha256()
    size = count = blocks = 0
    current = first
    while current:
        h.update(current)
        size += len(current)
        final = current.endswith(b"\n")
        pos = 0
        while True:
            at = buf.find(MARKER, pos)
            if at < 0:
                end = len(buf) if final else max(pos, len(buf) - len(MARKER) + 1)
                result.extend(buf[pos:end])
                buf = buf[end:]
                break
            result.extend(buf[pos:at])
            start = at + len(MARKER)
            end = buf.find(b"]", start)
            if end < 0:
                if final or len(buf) - start > MAX_ARRAY:
                    raise ValueError("unterminated block array")
                buf = buf[at:]
                break
            if end - start > MAX_ARRAY:
                raise ValueError("oversized block array")
            runs = compact_array(buf[start:end])
            result.extend(PLACEHOLDER + orjson.dumps(runs) + b"}")
            count += 1
            blocks += sum(n for _, n in runs)
            pos = end + 1
        if len(result) > MAX_ROW:
            raise ValueError("metadata budget exceeded")
        if final:
            break
        current = stream.readline(chunk_size)
        buf += current
    result.extend(buf)
    if not count or not blocks:
        raise ValueError("no prefix identities")
    return result, {"sha256": h.hexdigest(), "bytes": size, "requests": count, "blocks": blocks}


def scan_file(task, directory=GROW):
    i, entry, indices = task
    raw_path = ROOT / entry["path"]
    if file_sha256(raw_path) != entry["sha256"]:
        raise ValueError("raw file checksum mismatch")
    index = directory / f"index-{i:02}.json"
    if index.exists():
        rows = json.loads(index.read_text())
        expected = indices if indices is not None else list(range(len(rows)))
        if [r["line"] for r in rows] != expected or any(
            file_sha256(cache(r, directory)) != r["compact_sha256"] for r in rows
        ):
            raise ValueError("stale session cache")
        return rows
    found = []
    with (
        raw_path.open("rb") as f,
        io.BufferedReader(zstandard.ZstdDecompressor().stream_reader(f)) as stream,
    ):
        for j in range(entry["lines"]) if indices is not None else count():
            first = stream.readline(CHUNK)
            if not first:
                if indices is None:
                    break
                raise ValueError("truncated source")
            if indices is not None and j not in indices:
                while first and not first.endswith(b"\n"):
                    first = stream.readline(CHUNK)
                continue
            data, meta = compress_line(stream, first)
            raw = orjson.loads(data)
            records = list(walk(raw))
            if (
                raw["week"] != raw_path.parent.parent.name
                or len(records) != meta["requests"]
                or sum(n for rec in records for _, n in rec["block_ids"]["runs"]) != meta["blocks"]
            ):
                raise ValueError("request coverage mismatch")
            row = dict(
                shard=i,
                line=j,
                week=raw["week"],
                nested=len(records) - len(raw["requests"]),
                turns=len({r["turn_index"] for r in raw["requests"]}),
                **meta,
            )
            compressed = zstandard.ZstdCompressor(level=2).compress(data)
            save_once(cache(row, directory), compressed)
            row["compact_sha256"] = hashlib.sha256(compressed).hexdigest()
            found.append(row)
        if stream.read(1):
            raise ValueError("unaccounted row")
    save_once(index, orjson.dumps(found))
    print("shard", i, len(found), sum(r["requests"] for r in found), flush=True)
    return found


def cache(row, directory=GROW):
    return directory / (row["sha256"] + ".zst")


def scan():
    GROW.mkdir(exist_ok=True)
    tasks = selected()
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for group in pool.map(scan_file, tasks) for r in group]
    save_once(GROW / "index.json", orjson.dumps(rows))
    print({k: sum(r[k] for r in rows) for k in ("requests", "nested", "turns", "blocks", "bytes")})
    print("largest", max(r["requests"] for r in rows), max(r["blocks"] for r in rows))


PIN = Path("configs/datasets/freeinference-growth.json")


def classify(row, directory=GROW):
    from agentgen.adapters.freeinference import FreeInferenceAdapter
    from agentgen.schema import ExecutionProfile
    from agentgen.validation import validate_data

    data = cache(row, directory).read_bytes()
    if hashlib.sha256(data).hexdigest() != row["compact_sha256"]:
        raise ValueError("mismatched frame")
    line = zstandard.decompress(data)
    row["compact_line_sha256"] = hashlib.sha256(line).hexdigest()
    raw = orjson.loads(line)
    adapter = FreeInferenceAdapter()
    ds = adapter.revision(cache(row, directory), REVISION)
    part = adapter._session(raw, ds, row["line"], packed_payloads={}, source_runs=True)
    part.datasets.append(ds)
    errors = validate_data(part, ExecutionProfile(profiles=["session_dag"])).errors
    if errors and validate_data(part).errors:
        raise ValueError(
            "invalid session structure", row["shard"], row["line"], {e["code"] for e in errors}
        )
    row["profile_errors"] = sorted({e["code"] for e in errors})
    return row


def plan():
    candidates = orjson.loads((GROW / "index.json").read_bytes())
    entries = selected()
    if [(r["shard"], r["line"]) for r in candidates] != [
        (i, j) for i, e, rows in entries for j in rows
    ]:
        raise ValueError("selection differs")
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(classify, candidates))
    write_plan(rows, entries, GROW, PIN, "fi-large", SCALE / "plan.json")


def write_plan(rows, entries, directory, pin, prefix, previous_plan):
    parts = {}
    for profile in ("causal", "observed"):
        batches = []
        total = 0
        for r in rows:
            if bool(r["profile_errors"]) != (profile == "observed"):
                continue
            if not batches or total + r["requests"] > 3600:
                batches.append([])
                total = 0
            batches[-1].append(r)
            total += r["requests"]
        for i, batch in enumerate(batches):
            name = f"{prefix}-{profile}-{i:02}"
            path = ROOT / (name + ".compact.jsonl.zst")
            save_once(path, b"".join(cache(row, directory).read_bytes() for row in batch))
            parts[name] = {
                "raw": str(path),
                "sha256": file_sha256(path),
                "profile": profile,
                "source_encoding": "block-runs-v1",
                "selection": batch,
                "sessions": len(batch),
                "requests": sum(r["requests"] for r in batch),
                "blocks": sum(r["blocks"] for r in batch),
            }
        group = [p for p in parts.values() if p["profile"] == profile]
        print(
            profile,
            len(group),
            {k: sum(p[k] for p in group) for k in ("requests", "sessions", "blocks")},
        )
    out = {
        "revision": REVISION,
        "license": "CC-BY-4.0",
        "line_numbering": "zero-based",
        "sources": [e for i, e, rows in entries],
        "partitions": parts,
    }
    save_once(directory / "plan.json", orjson.dumps(out, option=orjson.OPT_INDENT_2) + b"\n")
    frozen = {
        "revision": REVISION,
        "plan_sha256": file_sha256(directory / "plan.json"),
        "base_plan_sha256": file_sha256(previous_plan),
        "line_numbering": "zero-based",
        "sources": out["sources"],
        "partitions": {
            n: {
                "sha256": p["sha256"],
                "requests": p["requests"],
                "blocks": p["blocks"],
                "profile": p["profile"],
                "rows": [[r["shard"], r["line"]] for r in p["selection"]],
            }
            for n, p in parts.items()
        },
    }
    save_once(pin, orjson.dumps(frozen, option=orjson.OPT_INDENT_2) + b"\n")


def build(directory=GROW, pin=PIN, jobs=2):
    from scale_freeinference import build as ingest_partition

    if file_sha256(directory / "plan.json") != json.loads(pin.read_text())["plan_sha256"]:
        raise ValueError("unverified plan")
    parts = json.loads((directory / "plan.json").read_text())["partitions"]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(ingest_partition, parts.items()))


if __name__ == "__main__":
    actions = {"scan": scan, "plan": plan, "build": build}
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()

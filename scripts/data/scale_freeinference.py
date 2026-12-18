"""Grow the fixed public FreeInference cohort in whole, disjoint sessions."""

from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import zstandard
from agent_cohort import REVISION, ROOT, bounded_lines, save_once, shards, walk

from agentgen.adapters.base import AuditAccumulator, observed
from agentgen.adapters.freeinference import FreeInferenceAdapter
from agentgen.corpus import Corpus, CorpusWriter
from agentgen.download import download, file_sha256
from agentgen.prefix_runs import FORMAT
from agentgen.schema import ExecutionProfile
from agentgen.validation import validate_data

MIB = 1024**2
SCALE = ROOT / "scale-20261216"
SOURCES = Path("data/source_metadata/freeinference/hf_metadata.json")


def catalog():
    meta = json.loads(SOURCES.read_text())
    if (
        meta["revision"] != REVISION
        or meta["repo"] != "harvardMadsys/freeinference_agentic_trace"
        or "license:cc-by-4.0" not in meta["info"]["tags"]
    ):
        raise ValueError("catalog mismatch")
    prior = {p for _, p, _, _ in shards()}
    result = []
    for entry in meta["tree"]:
        rel = Path(entry["path"])
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError("unsafe path")
        if rel.parent.name != "traces" or not rel.name.endswith(".jsonl.zst"):
            continue
        if ROOT / rel not in prior and datetime.date.fromisoformat(rel.name[:10]).weekday() not in {
            1,
            3,
            5,
        }:
            continue
        if entry["size"] != entry["lfs"]["size"]:
            raise ValueError("inconsistent source file size")
        result.append({"path": str(rel), "bytes": entry["size"], "sha256": entry["lfs"]["oid"]})
    if len(result) != 58 or sum(r["bytes"] for r in result) > 170 * MIB:
        raise ValueError("unexpected shard count or size")
    return sorted(result, key=lambda x: x["path"])


def fetch(entry):
    path = ROOT / entry["path"]
    try:
        download(
            f"https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace/resolve/{REVISION}/{entry['path']}",
            path,
            expected_sha256=entry["sha256"],
            max_bytes=entry["bytes"],
            timeout=90,
        )
        if file_sha256(path) != entry["sha256"] or path.stat().st_size != entry["bytes"]:
            raise ValueError("unexpected file")
        print("ok", entry["path"], entry["bytes"], flush=True)
        return True
    except (OSError, ValueError) as e:
        print("failed", entry["path"], type(e).__name__, getattr(e, "code", None), flush=True)
        return False


try:
    import orjson

    decode = orjson.loads
except ImportError:
    decode = json.loads

PREVIOUS = ("agent-causal", "agent-observed", "agent-extended", "agent-tail")
LINE_LIMIT = 12 * MIB
FROZEN = Path("configs/datasets/freeinference-scale.json")


def old_ids():
    known = set()
    for name in PREVIOUS:
        with gzip.open(ROOT / f"{name}.jsonl.gz", "rb") as stream:
            for line in stream:
                sid = decode(line)["session_id"]
                if sid in known:
                    raise ValueError("overlap in previous partitions")
                known.add(sid)
    if len(known) != 108:
        raise ValueError("unexpected base selection")
    return known


def scan(entries):
    existing = old_ids()
    compressor = zstandard.ZstdCompressor(level=2)
    cache = SCALE / "sessions"
    cache.mkdir(parents=True, exist_ok=True)
    candidates = []
    seen = set()
    counts = Counter()
    for i, entry in enumerate(entries):
        path = ROOT / entry["path"]
        if file_sha256(path) != entry["sha256"]:
            raise ValueError("mismatched source")
        entry["lines"] = 0
        for j, line in bounded_lines(path, limit=LINE_LIMIT):
            entry["lines"] += 1
            if line is None:
                counts["over_line_limit"] += 1
                continue
            raw = decode(line)
            sid = raw["session_id"]
            if sid in existing:
                counts["already_imported"] += 1
                continue
            if sid in seen:
                counts["duplicate_top_level"] += 1
                continue
            seen.add(sid)
            records = list(walk(raw))
            if not records:
                counts["empty"] += 1
                continue
            blocks = sum(len(r.get("block_ids") or []) for r in records)
            if blocks > 1200000 or len(records) > 1000:
                counts["over_session_budget"] += 1
                continue
            lengths = [
                sum(r["role_tokens"].values())
                for r in records
                if r.get("role_tokens") and None not in r["role_tokens"].values()
            ]
            tools = [t for r in records for t in r.get("tool_calls", [])]
            row = {
                "shard": i,
                "line": j,
                "requests": len(records),
                "nested": len(records) - len(raw["requests"]),
                "blocks": blocks,
                "peak": max(lengths, default=0),
                "tools": len(tools),
                "turns": len({r["turn_index"] for r in raw["requests"]}),
                "missing_wait": sum(
                    t.get("latency_ms") is None and not t.get("subagent") for t in tools
                ),
                "week": raw["week"],
                "sha256": hashlib.sha256(line).hexdigest(),
            }
            if row["week"] != path.parent.parent.name:
                raise ValueError("unexpected week")
            candidates.append(row)
            stored = cache / (row["sha256"] + ".zst")
            if stored.exists():
                if zstandard.decompress(stored.read_bytes()) != line:
                    raise ValueError("cached line mismatch")
            else:
                save_once(stored, compressor.compress(line))
        print(i, entry["lines"], len(candidates), flush=True)
    if len(candidates) + sum(counts.values()) != sum(x["lines"] for x in entries):
        raise ValueError("line accounting")
    report = {
        "revision": REVISION,
        "license": "CC-BY-4.0",
        "sources": entries,
        "excluded": counts,
        "candidates": candidates,
    }
    save_once(SCALE / "index.json", (json.dumps(report, indent=2) + "\n").encode())
    print(counts, len(candidates), sum(r["requests"] for r in candidates), flush=True)


def read_session(row):
    line = zstandard.decompress((SCALE / "sessions" / (row["sha256"] + ".zst")).read_bytes())
    if hashlib.sha256(line).hexdigest() != row["sha256"]:
        raise ValueError("cached session mismatch")
    return line


def plan():
    index = json.loads((SCALE / "index.json").read_text())
    adapter = FreeInferenceAdapter()
    ds = adapter.revision(SCALE / "index.json", REVISION)
    groups = {}
    problems = Counter()
    rejected = []
    for ix, row in enumerate(index["candidates"]):
        raw = decode(read_session(row))
        # Classify timing and dependency coverage separately from block
        # verification. Full original payloads are used during ingestion.
        for rec in walk(raw):
            rec.pop("block_ids", None)
        try:
            data = adapter._session(raw, ds, row["line"])
        except ValueError as e:
            rejected.append(dict(row, reason=type(e).__name__))
            continue
        data.datasets.append(ds)
        failures = validate_data(data, ExecutionProfile(profiles=["session_dag"])).errors
        if failures:
            structural = validate_data(data).errors
            if structural:
                rejected.append(dict(row, reason=sorted({v["code"] for v in structural})))
                continue
        row["profile_errors"] = sorted({v["code"] for v in failures})
        problems.update(row["profile_errors"])
        key = "observed" if failures else "causal"
        groups.setdefault(key, []).append(row)
        if ix % 500 == 0:
            print("classified", ix + 1, flush=True)
    parts = {}
    for key, rows in groups.items():
        bulk = []
        count = 0
        for row in rows:
            if not bulk or count + row["requests"] > 4000:
                bulk.append([])
                count = 0
            bulk[-1].append(row)
            count += row["requests"]
        for i, selection in enumerate(bulk):
            name = f"fi-{key}-{i:02}"
            # A zstd frame per complete JSONL line makes the subset independently
            # replayable using the standard adapter and the same source version.
            path = ROOT / (name + ".jsonl.zst")
            save_once(
                path,
                b"".join(
                    (SCALE / "sessions" / (r["sha256"] + ".zst")).read_bytes() for r in selection
                ),
            )
            parts[name] = {
                "raw": str(path),
                "sha256": file_sha256(path),
                "selection": selection,
                "requests": sum(r["requests"] for r in selection),
                "sessions": len(selection),
                "blocks": sum(r["blocks"] for r in selection),
                "profile": key,
            }
        print(key, len(rows), sum(x["requests"] for x in rows), len(bulk), flush=True)
    report = {
        "revision": REVISION,
        "license": "CC-BY-4.0",
        "line_numbering": "zero-based",
        "sources": index["sources"],
        "excluded": index["excluded"],
        "rejected": rejected,
        "profile_errors": problems,
        "partitions": parts,
    }
    encoded = (json.dumps(report, indent=2) + "\n").encode()
    if hashlib.sha256(encoded).hexdigest() != json.loads(FROZEN.read_text())["plan_sha256"]:
        raise ValueError("source lines or profile assignments changed")
    save_once(SCALE / "plan.json", encoded)
    print("rejected", len(rejected), problems, flush=True)


def build(item):
    name, spec = item
    compact = spec.get("source_encoding") == "block-runs-v1"
    target = Path("data/processed") / name
    path = Path(spec["raw"])
    if file_sha256(path) != spec["sha256"]:
        raise ValueError("subset digest mismatch")
    adapter = FreeInferenceAdapter()
    dataset = adapter.revision(path, REVISION)
    dataset.adapter_version = "1.1+runs.2" if compact else "1.1+runs.1"
    if compact:
        dataset.metadata.update(
            source_encoding="block-runs-v1",
            original_rows=[
                {k: row[k] for k in ("shard", "line", "sha256")} for row in spec["selection"]
            ],
        )
    dataset.field_dictionary.update(
        ttft_ms="source TTFT in milliseconds",
        provider="anonymized provider",
        stream="source streaming flag",
    )
    if spec["profile"] == "observed":
        dataset.capabilities = [x for x in dataset.capabilities if "dag" not in x]
    recipe = {
        "source": adapter.name,
        "source_revision": REVISION,
        "adapter_version": dataset.adapter_version,
        "raw_sha256": dataset.checksum,
        "limit": None,
        "storage": FORMAT,
        "profile": spec["profile"],
    }
    if target.exists():
        corpus = Corpus(target)
        if corpus.manifest["metadata"]["ingestion_recipe"] != recipe:
            raise FileExistsError(target)
    else:
        audit = AuditAccumulator()
        writer = CorpusWriter(
            target,
            packed_prefix=True,
            metadata={"ingestion_recipe": recipe, "prefix_blocks": spec["blocks"]},
        )
        queues = {k: [] for k in ("requests", "sessions", "turns", "events", "edges", "sequences")}
        packed = {}

        def flush():
            for table, rows in queues.items():
                if table == "sequences":
                    writer.write_prefix_runs(rows, packed)
                    packed.clear()
                elif rows:
                    writer.write(table, rows)
                rows.clear()

        for (line, content), selected in zip(
            bounded_lines(path, limit=64 * MIB if compact else LINE_LIMIT),
            spec["selection"],
            strict=True,
        ):
            if (
                content is None
                or hashlib.sha256(content).hexdigest()
                != selected["compact_line_sha256" if compact else "sha256"]
            ):
                raise ValueError("source row mismatch")
            raw = decode(content)
            part = adapter._session(raw, dataset, line, packed_payloads=packed, source_runs=compact)
            if any(r.input_sequence_id is None for r in part.requests):
                raise ValueError("missing source prefix")
            by_source = {}

            def visit(agent, by_source=by_source):
                for record in agent["requests"]:
                    by_source[f"{agent['session_id']}:{record['step']}"] = record
                    for tool in record.get("tool_calls", []):
                        if tool.get("subagent"):
                            visit(tool["subagent"])

            visit(raw)
            for req in part.requests:
                record = by_source.pop(req.source_id)
                req.metadata.update(
                    source_ttft_ms=record.get("ttft_ms"),
                    source_provider=record.get("provider"),
                    source_stream=record.get("stream"),
                )
                if record.get("ttft_ms") is not None:
                    req.provenance["source_ttft_ms"] = observed(req.source_id)
            if by_source:
                raise ValueError("unmatched source record")
            audit.add(part)
            for table, rows in queues.items():
                rows.extend(getattr(part, table))
            if len(queues["requests"]) >= 1024:
                flush()
        flush()
        dataset.audit = audit.report()
        writer.write("datasets", [dataset])
        writer.metadata["audit"] = dataset.audit
        corpus = writer.finish()
    counts = corpus.verify()["counts"]
    if (
        any(counts.get(k) != spec[k] for k in ("requests", "sessions"))
        or counts["sequences"] != spec["requests"]
    ):
        raise ValueError("unexpected count")
    sidecar = {
        "dataset": next(corpus.rows("datasets")),
        "audit": corpus.manifest["metadata"]["audit"],
        "selection": {
            "limit_requested": None,
            "unit_boundary": "whole_session",
            "profile": spec["profile"],
        },
        "raw_path": str(path.resolve()),
    }
    save_once(
        target.with_suffix(".audit.json"),
        (json.dumps(sidecar, indent=2, ensure_ascii=False) + "\n").encode(),
    )
    print(name, spec["requests"], spec["blocks"], corpus.revision, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["catalog", "fetch", "scan", "plan", "build"])
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    entries = catalog()
    print(
        len(entries),
        sum(r["bytes"] for r in entries),
        sum(r["bytes"] for r in entries if not (ROOT / r["path"]).exists()),
        flush=True,
    )
    if args.action == "fetch":
        with ThreadPoolExecutor(max_workers=3) as pool:
            result = list(pool.map(fetch, entries))
        if not all(result):
            raise SystemExit(1)
    if args.action == "scan":
        scan(entries)
    if args.action == "plan":
        plan()
    if args.action == "build":
        from concurrent.futures import ProcessPoolExecutor

        if file_sha256(SCALE / "plan.json") != json.loads(FROZEN.read_text())["plan_sha256"]:
            raise ValueError("unverified plan")
        partitions = json.loads((SCALE / "plan.json").read_text())["partitions"]
        targets = [(n, partitions[n]) for n in args.only or sorted(partitions)]
        if args.jobs == 1:
            for item in targets:
                build(item)
        else:
            with ProcessPoolExecutor(max_workers=args.jobs) as pool:
                list(pool.map(build, targets))


if __name__ == "__main__":
    main()

"""Bounded, immutable FreeInference shards and whole-session research cohort."""

from __future__ import annotations

import json
from pathlib import Path

from agentgen.download import download, file_sha256

ROOT = Path("data/raw/freeinference/cohort")
REVISION = "1c66ec06dbe6c25e0810be1ae620cf591a5d21e0"
DAYS = (
    "05-17",
    "05-19",
    "05-20",
    "05-21",
    "06-04",
    "06-09",
    "06-12",
    "07-04",
    "07-11",
    "08-08",
    "08-29",
)


def shards():
    meta = json.loads(Path("data/source_metadata/freeinference/hf_metadata.json").read_text())
    if (
        meta["repo"] != "harvardMadsys/freeinference_agentic_trace"
        or meta["revision"] != REVISION
        or "license:cc-by-4.0" not in meta["info"]["tags"]
    ):
        raise ValueError("source catalog mismatch")
    selected = [
        t
        for t in meta["tree"]
        if "/traces/" in t["path"]
        and t["path"].endswith(tuple(f"/2026-{day}.jsonl.zst" for day in DAYS))
    ]
    if sum(t["size"] for t in selected) > 32 * 1024**2:
        raise ValueError("shard budget exceeded")
    for t in selected:
        yield (
            f"https://huggingface.co/datasets/{meta['repo']}/resolve/{REVISION}/{t['path']}",
            ROOT / t["path"],
            t["size"],
            t["lfs"]["oid"],
        )


def fetch():
    failures = []
    for url, path, size, sha in shards():
        try:
            result = download(url, path, max_bytes=size, expected_sha256=sha)
            print(path, result.bytes, result.sha256, flush=True)
        except (OSError, ValueError) as exc:
            failures.append((str(path), type(exc).__name__, getattr(exc, "code", None)))
    if failures:
        raise SystemExit(str(failures))


def walk(session):
    for request in session["requests"]:
        yield request
        for tool in request.get("tool_calls", []):
            if tool.get("subagent"):
                yield from walk(tool["subagent"])


def bounded_lines(path, limit=8 * 1024**2):
    """Skip oversized sessions in bounded chunks before parsing any JSON."""
    import io

    import zstandard

    with (
        path.open("rb") as f,
        io.BufferedReader(zstandard.ZstdDecompressor().stream_reader(f)) as stream,
    ):
        index = 0
        while line := stream.readline(limit + 1):
            if len(line) > limit:
                while line and not line.endswith(b"\n"):
                    line = stream.readline(limit)
                yield index, None
            else:
                yield index, line
            index += 1


def save_once(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(path)
        return
    with path.open("xb") as stream:
        stream.write(data)


def save_partition(name, selected, chunks):
    from agentgen.adapters import ingest

    subset = ROOT / f"{name}.jsonl.gz"
    save_once(subset, b"".join(chunks))
    corpus = ingest(
        "freeinference", subset, Path("data/processed") / name, source_revision=REVISION
    )
    corpus.verify()
    return {
        "subset_sha256": file_sha256(subset),
        "selection": selected,
        "counts": corpus.manifest["counts"],
        "revision": corpus.revision,
        "blocks": sum(row["blocks"] for row in selected),
    }


def build():
    import gzip
    from collections import Counter

    from agentgen.adapters import get_adapter
    from agentgen.schema import ExecutionProfile
    from agentgen.validation import validate_data

    adapter = get_adapter("freeinference")
    profile = ExecutionProfile(profiles=["prefix_session_dag"])
    excluded, issues = Counter(), Counter()
    candidates, manifest = [], []
    for url, path, size, sha in shards():
        if path.stat().st_size != size or file_sha256(path) != sha:
            raise ValueError(f"shard mismatch {path}")
        dataset = adapter.revision(path, REVISION)
        source = {"url": url, "bytes": size, "sha256": sha, "lines": 0}
        manifest.append(source)
        for index, line in bounded_lines(path):
            source["lines"] += 1
            if line is None:
                excluded["line_over_8MiB"] += 1
                continue
            raw = json.loads(line)
            requests = list(walk(raw))
            blocks = sum(len(r.get("block_ids") or []) for r in requests)
            if blocks > 125000 or len(requests) > 200:
                excluded["over_125000_blocks_or_200_requests"] += 1
                continue
            data = adapter._session(raw, dataset, index)
            data.datasets.append(dataset)
            base_errors = validate_data(data).errors
            if base_errors:
                excluded["structural_failure"] += 1
                issues.update({e["code"] for e in base_errors})
                continue
            errors = sorted({e["code"] for e in validate_data(data, profile).errors})
            row = {
                "shard": len(manifest) - 1,
                "line": index,
                "blocks": blocks,
                "requests": len(requests),
                "nested": len(requests) - len(raw["requests"]),
                "profile_errors": errors,
            }
            candidates.append(
                (row, raw["session_id"], gzip.compress(line, compresslevel=1, mtime=0))
            )
        print(path.name, source["lines"], len(candidates), flush=True)
    # Whole rows only. Reserve room for rare nested traces before filling with
    # small sessions. Keep observational-only sessions in their own partition.
    seen = set()
    report = {
        "sources": manifest,
        "revision": REVISION,
        "license": "CC-BY-4.0",
        "line_numbering": "zero-based",
        "partitions": {},
        "excluded": excluded,
        "issues": issues,
    }
    for name, causal, budget in [
        ("agent-causal", True, 1700000),
        ("agent-observed", False, 900000),
    ]:
        items = [
            (row, key, buf) for row, key, buf in candidates if bool(row["profile_errors"]) != causal
        ]
        items.sort(key=lambda t: (not t[0]["nested"], t[0]["blocks"]))
        selected, chunks, used = [], [], 0
        for row, key, buf in items:
            if key in seen:
                excluded["duplicate_session"] += 1
            elif used + row["blocks"] > budget or len(selected) >= 180:
                excluded[f"{name}_budget"] += 1
            else:
                seen.add(key)
                selected.append(row)
                chunks.append(buf)
                used += row["blocks"]
        if not selected:
            continue
        partition = save_partition(name, selected, chunks)
        report["partitions"][name] = partition
        print(name, partition["counts"], used, sum(bool(x["nested"]) for x in selected), flush=True)
    if sum(s["lines"] for s in manifest) != sum(excluded.values()) + len(seen):
        raise ValueError("line accounting mismatch")
    save_once(ROOT / "selection.json", (json.dumps(report, indent=2) + "\n").encode())
    print(excluded, issues, flush=True)


def extend():
    """Revisit oversized Sessions for rare nested or long-context evidence."""
    import gzip
    from collections import Counter

    from agentgen.adapters import get_adapter
    from agentgen.schema import ExecutionProfile
    from agentgen.validation import validate_data

    base = json.loads((ROOT / "selection.json").read_text())
    profile = ExecutionProfile(profiles=["prefix_session_dag"])
    adapter = get_adapter("freeinference")
    excluded, errors = Counter(), Counter()
    candidates = []
    seen = set()
    for name in base["partitions"]:
        with gzip.open(ROOT / f"{name}.jsonl.gz", "rt") as stream:
            seen.update(json.loads(line)["session_id"] for line in stream)
    for shard, (_, path, _, sha) in enumerate(shards()):
        if file_sha256(path) != sha or base["sources"][shard]["sha256"] != sha:
            raise ValueError("source mismatch")
        dataset = adapter.revision(path, REVISION)
        for index, line in bounded_lines(path, limit=24 * 1024**2):
            if not line:
                excluded["over_24MiB"] += 1
                continue
            raw = json.loads(line)
            requests = list(walk(raw))
            blocks = sum(len(r.get("block_ids") or []) for r in requests)
            nested = len(requests) - len(raw["requests"])
            peak = max(sum(r["role_tokens"].values()) for r in requests)
            if len(line) <= 8 * 1024**2 and blocks <= 125000 and len(requests) <= 200:
                excluded["already_screened"] += 1
            elif not nested and peak < 120000:
                excluded["neither_nested_nor_long"] += 1
            elif blocks > 600000 or len(requests) > 500:
                excluded["over_600000_blocks_or_500_requests"] += 1
            else:
                data = adapter._session(raw, dataset, index)
                data.datasets.append(dataset)
                failed = validate_data(data, profile).errors
                if failed:
                    excluded["profile_failure"] += 1
                    errors.update({x["code"] for x in failed})
                    continue
                row = {
                    "shard": shard,
                    "line": index,
                    "requests": len(requests),
                    "nested": nested,
                    "blocks": blocks,
                    "max_isl": peak,
                    "profile_errors": [],
                }
                candidates.append(
                    (row, raw["session_id"], gzip.compress(line, compresslevel=1, mtime=0))
                )
        print(path.name, len(candidates), flush=True)
    selected, chunks, used = [], [], 0
    # Reserve one slot for the longest context, then maximize nested coverage.
    candidates.sort(key=lambda x: (not x[0]["nested"], x[0]["blocks"]))
    if candidates:
        longest = max(candidates, key=lambda x: x[0]["max_isl"])
        candidates.remove(longest)
        candidates.insert(0, longest)
    for row, key, buf in candidates:
        if key in seen:
            excluded["duplicate_session"] += 1
        elif used + row["blocks"] > 2400000:
            excluded["total_budget"] += 1
        else:
            selected.append(row)
            seen.add(key)
            chunks.append(buf)
            used += row["blocks"]
    print(excluded, errors, selected, flush=True)
    if sum(x["lines"] for x in base["sources"]) != len(selected) + sum(excluded.values()):
        raise ValueError("line accounting mismatch")
    if not selected:
        raise ValueError("no eligible additional sessions")
    name = "agent-extended"
    partition = save_partition(name, selected, chunks)
    report = {
        "sources": base["sources"],
        "revision": REVISION,
        "license": "CC-BY-4.0",
        "line_numbering": "zero-based",
        "partitions": {name: partition},
        "excluded": excluded,
        "issues": errors,
    }
    save_once(ROOT / "extended.json", (json.dumps(report, indent=2) + "\n").encode())


def tail():
    """Pinned smallest whole session hitting the 380k ±5% band in a 24 MiB line scan."""
    import gzip

    from agentgen.adapters import get_adapter
    from agentgen.schema import ExecutionProfile
    from agentgen.validation import validate_data

    sources = list(shards())
    url, path, size, sha = sources[12]
    if (
        file_sha256(path) != sha
        or sha != "36bcc29cd9c54e730e0c0313e053c2acaaa07be02c9d5405f09be2bb314e46c0"
    ):
        raise ValueError("unexpected tail source")
    line = next(line for i, line in bounded_lines(path, limit=24 * 1024**2) if i == 64)
    raw = json.loads(line)
    adapter = get_adapter("freeinference")
    ds = adapter.revision(path, REVISION)
    data = adapter._session(raw, ds, 64)
    data.datasets.append(ds)
    check = validate_data(data, ExecutionProfile(profiles=["prefix_session_dag"]))
    hits = sum(361000 <= r.input_length <= 399000 for r in data.requests)
    if check.errors or len(data.requests) != 47 or hits != 33:
        raise ValueError("unexpected target coverage")
    row = {
        "shard": 0,
        "line": 64,
        "requests": 47,
        "nested": 47 - len(raw["requests"]),
        "blocks": sum(len(s.blocks) for s in data.sequences),
        "profile_errors": [],
    }
    partition = save_partition("agent-tail", [row], [gzip.compress(line, compresslevel=1, mtime=0)])
    report = {
        "sources": [{"url": url, "bytes": size, "sha256": sha}],
        "revision": REVISION,
        "license": "CC-BY-4.0",
        "line_numbering": "zero-based",
        "partitions": {"agent-tail": partition},
        "selection": "purposive single Session, ISL in [361000,399000] for 33 requests",
    }
    save_once(ROOT / "tail.json", (json.dumps(report, indent=2) + "\n").encode())
    print(partition)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch", action="store_true", help="download and verify pinned shards first"
    )
    parser.add_argument(
        "--extended", action="store_true", help="also scan a larger per-session tier"
    )
    parser.add_argument("--tail", action="store_true", help="add one pinned 380k-support Session")
    args = parser.parse_args()
    if args.fetch:
        fetch()
    if args.tail:
        tail()
    if not args.tail or args.extended:
        build()
    if args.extended:
        extend()

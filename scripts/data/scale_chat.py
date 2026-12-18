"""Disjoint continuations of the BurstGPT and WildChat public inputs."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq
from agent_cohort import save_once
from fetch_wildchat_subset import RangeReader

from agentgen.adapters import ingest
from agentgen.download import file_sha256

BURST = json.loads(Path("data/source_metadata/burstgpt/metadata.json").read_text())
WILD = json.loads(Path("configs/datasets/wildchat_source.json").read_text())
PINS = Path("configs/datasets/chat-scale.json")


def burst():
    folder = Path("data/raw/burstgpt") / BURST["revision"]
    first = folder / "first-40000.csv"
    if file_sha256(first) != BURST["selected_sha256"]:
        raise ValueError("first 40000 rows differ")
    target = folder / "after-40000.csv"
    base = first.read_bytes()
    header = base.splitlines(keepends=True)[0]
    total = BURST["source_bytes"]
    if not target.exists():
        request = urllib.request.Request(
            BURST["url"],
            headers={"Accept-Encoding": "identity", "Range": f"bytes={len(base)}-{total - 1}"},
        )
        with urllib.request.urlopen(request, timeout=90) as response:
            if (
                response.status != 206
                or response.headers.get("Content-Range") != f"bytes {len(base)}-{total - 1}/{total}"
            ):
                raise ValueError("invalid BurstGPT range")
            suffix = response.read(total - len(base) + 1)
    else:
        saved = target.read_bytes()
        if not saved.startswith(header):
            raise ValueError("header mismatch")
        suffix = saved[len(header) :]
    original = base + suffix
    if (
        len(original) != total
        or hashlib.sha1(f"blob {total}\0".encode() + original).hexdigest()
        != BURST["source_git_blob"]
    ):
        raise ValueError("release blob mismatch")
    save_once(target, header + suffix)
    return {
        "source": "burstgpt",
        "raw": str(target),
        "revision": BURST["revision"],
        "corpus": "data/processed/burstgpt-after-40k",
        "sha256": file_sha256(target),
        "source_sha256": hashlib.sha256(original).hexdigest(),
        "source_bytes": total,
        "range_inclusive": [len(base), total - 1],
        "first_data_row_one_based": 40001,
        "rows": len(suffix.splitlines()),
    }


class Reader(RangeReader):
    def __init__(self):
        # RangeReader checks status, full size and If-Match on every read.
        io.RawIOBase.__init__(self)
        self.url = WILD["source_url"]
        self.etag = WILD["source_etag"]
        self.size = WILD["source_bytes"]
        self.position = self.transferred = 0
        self.max_bytes = 44 * 1024**2
        self.ranges = []


def wild():
    target = Path("data/raw/wildchat") / WILD["source_revision"] / "row-groups-00001-00009.parquet"
    evidence = target.with_suffix(".ranges.json")
    groups = list(range(1, 10))
    if not target.exists():
        reader = Reader()
        parquet = pq.ParquetFile(reader)
        if (
            parquet.metadata.num_rows != WILD["source_total_rows"]
            or parquet.metadata.row_group(0).num_rows != WILD["selected_rows"]
        ):
            raise ValueError("WildChat first group mismatch")
        table = parquet.read_row_groups(groups, columns=WILD["selected_columns"], use_threads=False)
        buf = io.BytesIO()
        pq.write_table(table, buf, compression="zstd")
        payload = buf.getvalue()
        spec = {
            "source": "wildchat",
            "raw": str(target),
            "revision": WILD["source_revision"],
            "corpus": "data/processed/wildchat-rg1-9",
            "sha256": hashlib.sha256(payload).hexdigest(),
            "source_etag": reader.etag,
            "rows": len(table),
            "first_conversation_one_based": 1001,
            "row_groups": groups,
            "http_bytes": reader.transferred,
            "ranges": reader.ranges,
        }
        save_once(evidence, (json.dumps(spec, indent=2) + "\n").encode())
        save_once(target, payload)
    spec = json.loads(evidence.read_text())
    if (
        spec["row_groups"] != groups
        or spec["source_etag"] != WILD["source_etag"]
        or file_sha256(target) != spec["sha256"]
    ):
        raise ValueError("WildChat projection mismatch")
    return spec


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["fetch", "build"])
    args = parser.parse_args()
    if args.action == "fetch":
        plans = [burst(), wild()]
        save_once(PINS, (json.dumps(plans, indent=2) + "\n").encode())
    else:
        plans = json.loads(PINS.read_text())
    for spec in plans:
        if file_sha256(spec["raw"]) != spec["sha256"]:
            raise ValueError("subset mismatch")
        print(spec["source"], spec["rows"], spec["sha256"], flush=True)
        if args.action == "build":
            corpus = ingest(
                spec["source"], spec["raw"], spec["corpus"], source_revision=spec["revision"]
            )
            counts = corpus.verify()["counts"]
            if counts["requests" if spec["source"] == "burstgpt" else "sessions"] != spec["rows"]:
                raise ValueError("source rows lost")
            print(json.dumps(counts), flush=True)

"""Bounded continuations of AgentX, Bailian and the pinned Qwen tokenizer."""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from agent_cohort import save_once

from agentgen.download import download, file_sha256

PINS = Path("configs/datasets/growth.json")
TOKEN = json.loads(Path("configs/datasets/tokenizer.json").read_text())["tokenizer"]
AGENT = json.loads(Path("data/source_metadata/agentx/metadata.json").read_text())
PREV = next(
    r
    for r in json.loads(Path("configs/datasets/expansion.json").read_text())
    if r["source"] == "agentx"
)
OLD = Path(PREV["raw"])
NEXT = OLD.with_name("continuation-30m.jsonl")
BUDGET = 30 * 1024**2


def source_files():
    base = json.loads(Path("data/source_metadata/bailian/lfs-pointers.json").read_text())
    rev = base["revision"]
    for p in base["pointers"]:
        name = p["upstream_path"]
        if name not in ("qwen_traceB_blksz_16.jsonl", "qwen_coder_blksz_16.jsonl"):
            continue
        yield {
            "path": str(Path("data/raw/bailian") / rev / name),
            "url": f"https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/{rev}/{name}",
            "sha256": p["oid"].removeprefix("sha256:"),
            "bytes": p["size"],
        }
    yield from TOKEN["files"]


def fetch():
    files = list(source_files())
    total = sum(x["bytes"] for x in files) + BUDGET
    if (
        total > 256 * 1024**2
        or len(files) != 7
        or TOKEN["license"] != "Apache-2.0"
        or "license:apache-2.0" not in AGENT["info"]["tags"]
        or AGENT["revision"] != PREV["revision"]
        or file_sha256(OLD) != PREV["sha256"]
        or not OLD.read_bytes().endswith(b"\n")
    ):
        raise ValueError("wrong source or budget")
    print("planned", total, flush=True)
    for p in files:
        res = download(
            p["url"], p["path"], max_bytes=p["bytes"], expected_sha256=p["sha256"], timeout=120
        )
        if res.bytes != p["bytes"]:
            raise ValueError("truncated download")
        print(p["path"], res.bytes, flush=True)
    source = next(e for e in AGENT["tree"] if e["path"] == "traces.jsonl")
    start = OLD.stat().st_size
    end = start + BUDGET - 1
    url = (
        f"https://huggingface.co/datasets/{AGENT['repo']}/resolve/{AGENT['revision']}/traces.jsonl"
    )
    if not NEXT.exists():
        req = urllib.request.Request(
            f"{url}?agentgen_range={start}-{end}",
            headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
        )
        with urllib.request.urlopen(req, timeout=100) as response:
            if (
                response.status != 206
                or response.getheader("Content-Range") != f"bytes {start}-{end}/{source['size']}"
            ):
                raise ValueError("source range differs")
            chunk = response.read(BUDGET + 1)
            if len(chunk) != BUDGET:
                raise ValueError("truncated range")
            chunk = chunk[: chunk.rfind(b"\n") + 1]
            if not chunk:
                raise ValueError("no complete session")
            save_once(NEXT, chunk)
    print(NEXT, NEXT.stat().st_size, len(NEXT.read_bytes().splitlines()), file_sha256(NEXT))
    if PINS.exists():
        for spec in json.loads(PINS.read_text()):
            if file_sha256(spec["raw"]) != spec["sha256"]:
                raise ValueError("source digest differs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["fetch", "agentx", "coder", "traceb"])
    args = parser.parse_args()
    if args.action == "fetch":
        fetch()
    else:
        from build_expansion import build

        specs = json.loads(PINS.read_text())
        build(specs[["agentx", "coder", "traceb"].index(args.action)])

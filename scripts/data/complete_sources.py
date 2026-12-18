"""Fixed public extensions for AgentX, Bailian Thinking and RAGPulse."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

from agent_cohort import save_once
from grow_sources import AGENT, NEXT, OLD, PREV

from agentgen.download import download, file_sha256

EXTRA = Path("configs/datasets/complete-sources.json")
RAG = json.loads(Path("data/source_metadata/ragpulse/metadata.json").read_text())
RAGDIR = Path("data/raw/ragpulse") / RAG["revision"]
B_REV = "5f7439c51ec248a0c585f7d90a41a6f57773b912"
THINK = Path("data/raw/bailian") / B_REV / "qwen_thinking_blksz_16.jsonl"
SIZE = 27901454
DIGEST = "41ac36d9d1b54d084eeb6b05e9d142ba9d02f8bf79cfc9fff418d8ab7cdee906"
TAIL = OLD.with_name("v7-last-complete.jsonl")
LIMIT = 7 * 1024**2


def blob(buf):
    return hashlib.sha1(f"blob {len(buf)}\0".encode() + buf).hexdigest()


def fetch():
    data = [p for p in RAG["files"] if p["path"].startswith("data/")]
    total = sum(p["bytes"] for p in data) + SIZE + LIMIT
    if total > 80 * 1024**2 or len(data) != 6 or RAG["license"] != "MIT":
        raise ValueError("source catalog or budget mismatch")
    print("maximum bytes", total, flush=True)
    RAGDIR.mkdir(parents=True, exist_ok=True)
    for p in data:
        target = RAGDIR / Path(p["path"]).name
        if target.exists():
            buf = target.read_bytes()
        else:
            url = (
                "https://raw.githubusercontent.com/flashserve/RAGPulse/"
                + RAG["revision"]
                + "/"
                + p["path"]
            )
            with urllib.request.urlopen(url, timeout=70) as response:
                buf = response.read(p["bytes"] + 1)
        if len(buf) != p["bytes"] or blob(buf) != p["blob"]:
            raise ValueError("wrong RAGPulse file", p["path"])
        save_once(target, buf)
        print(target.name, len(buf), file_sha256(target), flush=True)
    pointer = (
        f"version https://git-lfs.github.com/spec/v1\noid sha256:{DIGEST}\nsize {SIZE}\n".encode()
    )
    if blob(pointer) != "55e92753f87dc9cc36849bc9285bdc45d5cc7153":
        raise ValueError("wrong Thinking pointer")
    url = f"https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/{B_REV}/{THINK.name}"
    result = download(url, THINK, expected_sha256=DIGEST, max_bytes=SIZE, timeout=120)
    print(THINK.name, result.bytes, result.sha256, flush=True)
    earlier = next(
        x
        for x in json.loads(Path("configs/datasets/growth.json").read_text())
        if x["source"] == "agentx"
    )
    if (
        file_sha256(OLD) != PREV["sha256"]
        or file_sha256(NEXT) != earlier["sha256"]
        or not NEXT.read_bytes().endswith(b"\n")
        or AGENT["revision"] != earlier["revision"]
        or "license:apache-2.0" not in AGENT["info"]["tags"]
    ):
        raise ValueError("incorrect prior range")
    start = OLD.stat().st_size + NEXT.stat().st_size
    prior_end = start
    size = next(f["size"] for f in AGENT["tree"] if f["path"] == "traces.jsonl")
    start, end = size - LIMIT, size - 1
    if start <= prior_end:
        raise ValueError("overlapping selection")
    if not TAIL.exists():
        url = f"https://huggingface.co/datasets/{AGENT['repo']}/resolve/{AGENT['revision']}/traces.jsonl?agentgen_range={start}-{end}"
        req = urllib.request.Request(
            url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        )
        with urllib.request.urlopen(req, timeout=100) as response:
            if (
                response.status != 206
                or response.getheader("Content-Range") != f"bytes {start}-{end}/{size}"
            ):
                raise ValueError("range mismatch")
            buf = response.read(LIMIT + 1)
        if len(buf) != LIMIT or b"\n" not in buf[:-1]:
            raise ValueError("no full session or range truncated")
        complete = buf[buf.index(b"\n") + 1 :]
        for row in complete.splitlines():
            json.loads(row)
        if (
            EXTRA.exists()
            and hashlib.sha256(complete).hexdigest()
            != json.loads(EXTRA.read_text())["agentx"]["sha256"]
        ):
            raise ValueError("different source continuation")
        save_once(TAIL, complete)
    print(TAIL.name, size - TAIL.stat().st_size, TAIL.stat().st_size, file_sha256(TAIL), flush=True)
    if EXTRA.exists():
        for spec in json.loads(EXTRA.read_text()).values():
            if file_sha256(spec["raw"]) != spec["sha256"]:
                raise ValueError("unexpected file digest")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["fetch", "agentx", "bailian", "ragpulse"])
    args = parser.parse_args()
    if args.action == "fetch":
        fetch()
    else:
        from build_expansion import build

        build(json.loads(EXTRA.read_text())[args.action])

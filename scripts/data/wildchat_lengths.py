"""Measure pinned WildChat histories on Qwen without modifying source observations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from agent_cohort import save_once
from grow_sources import TOKEN
from jinja2.sandbox import ImmutableSandboxedEnvironment

from agentgen.content import LocalTokenizer
from agentgen.corpus import Corpus
from agentgen.download import file_sha256

ROOT = Path("data/derived/wildchat-qwen")
PINS = (Path("configs/datasets/expansion.json"), Path("configs/datasets/chat-scale.json"))
SCHEMA = pa.schema(
    [
        ("corpus", pa.string()),
        ("request_id", pa.string()),
        ("session_id", pa.string()),
        ("target_isl", pa.int64()),
        ("target_osl", pa.int64()),
        ("previous_input_lcp", pa.int64()),
        ("input_sha256", pa.string()),
        ("output_sha256", pa.string()),
    ]
)


def tokenizer():
    for item in TOKEN["files"]:
        if file_sha256(item["path"]) != item["sha256"]:
            raise ValueError("mismatched tokenizer")
    return LocalTokenizer(
        Path(TOKEN["files"][0]["path"]).parent,
        revision=TOKEN["repository"] + "@" + TOKEN["revision"],
    )


def expected_prompt(messages):
    # Independent serialization for the plain chat roles in these two shards.
    if not messages or any(x["role"] not in {"user", "assistant", "system"} for x in messages):
        raise ValueError("unknown chat role or missing history")
    header = (
        ""
        if messages[0]["role"] == "system"
        else (
            "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
        )
    )
    return (
        header
        + "".join(
            "<|im_start|>" + x["role"] + "\n" + x["content"] + "<|im_end|>\n" for x in messages
        )
        + "<|im_start|>assistant\n"
    )


def digest(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<u4").tobytes()).hexdigest()


def common(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def measure(row, tok, render):
    name = row["corpus"]
    c = Corpus(Path("data/processed") / name)
    if c.revision != row["corpus_revision"]:
        raise ValueError("unexpected WildChat corpus revision")
    prior = None
    prior_ids = None
    seen = set()
    seqs = iter(c.rows("sequences", include_payload=True))
    for i, req in enumerate(c.rows("requests")):
        a, b = next(seqs), next(seqs)
        if (
            a["id"] != req["input_sequence_id"]
            or b["id"] != req["output_sequence_id"]
            or req["input_length"] is not None
            or req["output_length"] is not None
        ):
            raise ValueError("wrong pair or unexpected source length")
        prompt = render(messages=a["messages"], tools=None, add_generation_prompt=True)
        if prompt != expected_prompt(a["messages"]):
            raise ValueError("unexpected prompt template")
        ids = tok.encode(prompt).ids
        out = tok.encode(b["text"]).ids
        if i % 250 == 0 and ids != tok.apply_chat_template(a["messages"]):
            raise ValueError("tokenizer API mismatch")
        sid = req["session_id"]
        if sid != prior:
            if sid in seen:
                raise ValueError("session order")
            seen.add(sid)
        yield {
            "corpus": name,
            "request_id": req["id"],
            "session_id": sid,
            "target_isl": len(ids),
            "target_osl": len(out),
            "previous_input_lcp": common(prior_ids, ids) if sid == prior else None,
            "input_sha256": digest(ids),
            "output_sha256": digest(out),
        }
        prior, prior_ids = sid, ids
        if (i + 1) % 2000 == 0:
            print(name, i + 1, flush=True)
    if next(seqs, None) is not None or len(seen) != row["sessions"]:
        raise ValueError("unmatched sequences or sessions")


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    tok = tokenizer()
    render = (
        ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        .from_string(tok.template)
        .render
    )
    inputs = {}
    for path in PINS:
        for spec in json.loads(path.read_text()):
            if spec["source"] != "wildchat":
                continue
            corpus = Corpus(spec["corpus"])
            recipe = corpus.manifest["metadata"]["ingestion_recipe"]
            if (
                recipe["source"] != "wildchat"
                or recipe["source_revision"] != spec["revision"]
                or recipe["raw_sha256"] != spec["sha256"]
                or recipe["limit"] is not None
            ):
                raise ValueError("unexpected WildChat data source")
            name = corpus.path.name
            inputs[name] = {
                "corpus": name,
                "corpus_revision": corpus.revision,
                "requests": corpus.manifest["counts"]["requests"],
                "sessions": corpus.manifest["counts"]["sessions"],
            }
    rows = [x for r in inputs.values() for x in measure(r, tok, render)]
    if len(rows) != len({r["request_id"] for r in rows}) or len(rows) != sum(
        r["requests"] for r in inputs.values()
    ):
        raise ValueError("request coverage mismatch")
    table = pa.Table.from_pylist(rows, schema=SCHEMA)
    output = pa.BufferOutputStream()
    pq.write_table(table, output, compression="zstd")
    path = ROOT / "lengths.parquet"
    save_once(path, output.getvalue().to_pybytes())
    if not pq.read_table(path).equals(table):
        raise ValueError("round trip failed")
    summary = {
        "path": str(path),
        "sha256": file_sha256(path),
        "tokenizer": tok.manifest,
        "inputs": {n: r["corpus_revision"] for n, r in inputs.items()},
        "input_serialization": "chat template with generation prompt",
        "output_serialization": "text without special tokens",
        "provenance": "derived",
        "tokens_digest": "SHA256 over little-endian uint32",
        "requests": len(rows),
        "sessions": len({x["session_id"] for x in rows}),
    }
    for field in ("target_isl", "target_osl", "previous_input_lcp"):
        vals = sorted(x[field] for x in rows if x[field] is not None)
        summary[field] = {
            "n": len(vals),
            "zero": vals.count(0),
            "p50": vals[(len(vals) - 1) // 2],
            "p99": vals[(len(vals) * 99 - 1) // 100],
            "maximum": vals[-1],
        }
    summary["input_over_32768"] = sum(x["target_isl"] > 32768 for x in rows)
    save_once(ROOT / "summary.json", (json.dumps(summary, indent=2) + "\n").encode())
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

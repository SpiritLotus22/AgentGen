"""Check public inputs, including full block lists. Never print request contents."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import struct
from collections import Counter
from pathlib import Path

import orjson
import pyarrow.parquet as pq
from audit_sources import raw_records, sha
from verify_scale import batches

from agentgen.corpus import Corpus

PINS = Path("configs/datasets/growth.json")


def check_source(spec):
    name = spec["source"]
    raw = Path(spec["raw"])
    c = Corpus(spec["corpus"])
    ds = next(c.rows("datasets"))
    assert ds["checksum"] == spec["sha256"] == sha(raw)
    assert ds["revision"] == spec["revision"]
    old_roots = set()
    if name == "agentx":
        prev = next(
            x
            for x in json.loads(Path("configs/datasets/expansion.json").read_text())
            if x["source"] == name
        )
        assert sha(Path(prev["raw"])) == prev["sha256"]
        offset = Path(prev["raw"]).stat().st_size
        if "source_bytes" in spec:
            earlier = next(x for x in json.loads(PINS.read_text()) if x["source"] == name)
            assert offset == earlier["start_byte"]
            assert sha(Path(earlier["raw"])) == earlier["sha256"]
            assert offset + earlier["bytes"] < spec["start_byte"]
            assert spec["start_byte"] + spec["bytes"] == spec["source_bytes"]
            old_roots.update(x["source_id"] for x in Corpus(earlier["corpus"]).rows("sessions"))
        else:
            assert offset == spec["start_byte"]
        assert raw.stat().st_size == spec["bytes"] and raw.read_bytes().endswith(b"\n")
        old_roots.update(x["source_id"] for x in Corpus(prev["corpus"]).rows("sessions"))
    sessions = {x["source_id"]: x["id"] for x in batches(c, "sessions", ["id", "source_id"])}
    assert len(sessions) == spec["sessions"] and old_roots.isdisjoint(sessions)
    expected = {}
    stats = Counter()
    for key, root, fields, ids, rec in raw_records(name, raw):
        assert key not in expected and str(root) in sessions
        prefix = hashlib.sha256(orjson.dumps(ids)).digest()
        expected[key] = (str(root), fields, prefix, len(ids), rec.get("parent_chat_id"))
        stats.update(
            requests=1,
            blocks=len(ids),
            nested=int(name == "agentx" and "/" in key),
            parent_links=int(name == "bailian" and rec["parent_chat_id"] != -1),
        )
    assert len(expected) == spec["requests"]
    cols = [
        "source_id",
        "session_id",
        "input_sequence_id",
        "input_length",
        "output_length",
        "source_input_length",
        "input_length_exact",
        "observed_arrival_us",
        "observed_duration_us",
        "metadata",
    ]
    width = 16 if name == "bailian" else 64
    seqs = batches(c, "sequences", ["id", "length", "unknown_tail_length"])
    payloads = (p for b in c.scan("payloads", batch_size=16) for p in b.to_pylist())
    matched = set()
    for req, seq, packed in zip(batches(c, "requests", cols), seqs, payloads, strict=True):
        root, fields, prefix, count, parent = expected.pop(req["source_id"])
        assert req["session_id"] == sessions[root]
        matched.add(root)
        assert all(req[k] == v for k, v in fields.items())
        length = req["input_length"]
        assert seq["length"] == length and seq["unknown_tail_length"] == max(
            0, length - count * width
        )
        assert req["input_sequence_id"] == packed["id"] == seq["id"]
        if name == "bailian":
            assert orjson.loads(req["metadata"])["parent_chat_id"] == parent
            ns, kind, scope = ds["id"], "content", "global"
        else:
            ns, kind, scope = ds["id"] + ":session:" + root, "cumulative_prefix", "private"
        # The regular payload container holds the encoded Sequence columns.
        blocks = orjson.loads(orjson.loads(packed["content"])["blocks"])
        assert count == len(blocks)
        assert all(
            b["namespace"] == ns
            and b["hash_kind"] == kind
            and b["scope"] == scope
            and b["token_count"] == min(width, length - width * i)
            for i, b in enumerate(blocks)
        )
        assert prefix == hashlib.sha256(orjson.dumps([int(b["identity"]) for b in blocks])).digest()
    assert not expected and matched == sessions.keys()
    print(Path(spec["corpus"]).name, len(matched), json.dumps(stats), flush=True)


def check_wildchat():
    from wildchat_lengths import ROOT, tokenizer

    from agentgen.content import tokenize_data
    from agentgen.selection import load_selected

    summary = json.loads((ROOT / "summary.json").read_text())
    path = Path(summary["path"])
    assert sha(path) == summary["sha256"]
    tok = tokenizer()
    assert tok.manifest == summary["tokenizer"]
    rng = random.Random(20261216)
    rows = pq.read_table(path).to_pylist()
    assert len(rows) == len({r["request_id"] for r in rows}) == summary["requests"]
    for name, revision in summary["inputs"].items():
        c = Corpus(Path("data/processed") / name)
        assert c.revision == revision
        pool = {r["request_id"]: r for r in rows if r["corpus"] == name}
        seen = set()
        for x in batches(c, "requests", ["id", "session_id", "input_length", "output_length"]):
            assert x["id"] not in seen
            seen.add(x["id"])
            assert x["input_length"] is None and x["output_length"] is None
            assert pool[x["id"]]["session_id"] == x["session_id"]
        assert seen == pool.keys()
        chosen = rng.sample(sorted({r["session_id"] for r in pool.values()}), 12)
        chosen.append(max(pool.values(), key=lambda r: r["target_isl"])["session_id"])
        ids = [key for key, r in pool.items() if r["session_id"] in chosen]
        real = load_selected(c, ids)
        converted, report = tokenize_data(real, tok)
        assert report["status"] == "satisfied" and len(converted.requests) == len(ids)
        seqs = {seq.id: seq.tokens for seq in converted.sequences}
        previous = {}
        for req in converted.requests:
            line = pool[req.id]
            for side, tag in (("input", "target_isl"), ("output", "target_osl")):
                tokens = seqs[getattr(req, side + "_sequence_id")]
                assert len(tokens) == line[tag] == getattr(req, "actual_" + side + "_length")
                assert (
                    hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()
                    == line[side + "_sha256"]
                )
            prev = previous.get(req.session_id)
            current = seqs[req.input_sequence_id]
            lcp = (
                None
                if prev is None
                else next(
                    (i for i, (a, b) in enumerate(zip(prev, current)) if a != b),
                    min(len(prev), len(current)),
                )
            )
            assert lcp == line["previous_input_lcp"]
            previous[req.session_id] = current
        print(name, len(pool), len(previous), len(ids), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["agentx", "coder", "traceb", "wildchat"])
    action = parser.parse_args().action
    if action == "wildchat":
        check_wildchat()
    else:
        check_source(json.loads(PINS.read_text())[["agentx", "coder", "traceb"].index(action)])

"""Check derived questions against raw passages and the saved token traces offline."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer
from verify_radix import pairs_and_pages, reference

from agentgen.api import Artifact, read_radix_order, read_token_trace


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def raw_source(report):
    (source,) = [
        d
        for d in json.loads(Path("configs/datasets/text.json").read_text())
        if d["corpus"] == "data/processed/squad-validation"
    ]
    path = Path(source["raw"])
    assert sha(path) == report["source_sha256"] == source["sha256"]
    by_id = {}
    titles = defaultdict(dict)
    for r in pq.read_table(path).to_pylist():
        assert r["id"] not in by_id
        by_id[r["id"]] = r
        titles[r["title"]].setdefault(r["context"], r["id"])
    pin = json.loads(Path("configs/datasets/tokenizer.json").read_text())["tokenizer"]
    (file,) = [item for item in pin["files"] if Path(item["path"]).name == "tokenizer.json"]
    tok_path = Path(file["path"])
    assert sha(tok_path) == report["tokenizer"]["tokenizer_sha256"] == file["sha256"]
    tokenizer = Tokenizer.from_file(str(tok_path))
    return by_id, titles, tokenizer


def check_inputs(folder, item, source):
    by_id, titles, tokenizer = source
    artifact = Artifact(folder / "artifact")
    data = artifact.load()
    assert artifact.validate_targets()["status"] == "satisfied"
    seqs = {s.id: s for s in data.sequences}
    requests = {r.id: r for r in data.requests}
    meta, rows = read_token_trace(folder / "tokens")
    assert meta["artifact_manifest_hash"] == artifact.manifest["manifest_hash"]
    assert meta["manifest_hash"] == item["trace_hash"]
    assert meta["mode"] == "real" and meta["runtime_cache_hit"] is None
    assert {r["request_id"] for r in rows} == requests.keys()
    assert len(rows) == item["requests"] == len({r.source_id for r in data.requests})
    inputs = {}
    fixed = []
    rotations = defaultdict(Counter)
    for row in rows:
        rid = row["request_id"]
        req = requests[rid]
        raw = by_id[req.source_id]
        seq = seqs[req.input_sequence_id]
        passages = titles[raw["title"]]
        offset = req.metadata["rotation"]
        rotations[raw["title"]][offset] += 1
        head = req.metadata.get("head_paragraphs", 0)
        assert seq.provenance["text"].parameters.get("head_paragraphs", 0) == head
        assert seq.provenance["text"].parameters["rotation"] == offset
        order = list(passages)
        assert 0 <= head < len(order) and 0 <= offset < len(order) - head
        tail = order[head:]
        order[head:] = tail[offset:] + tail[:offset]
        assert seq.provenance["text"].parameters["passage_ids"] == list(passages.values())
        prompt = "\n\n".join(order) + f"\n\nQuestion: {raw['question']}\nAnswer:"
        answer = raw["answers"]["text"][0]
        start = sum(len(s) + 2 for s in order[: order.index(raw["context"])])
        assert req.metadata["answer_start"] == start + raw["answers"]["answer_start"][0]
        assert seq.text == prompt and prompt.startswith(answer, req.metadata["answer_start"])
        assert seqs[req.output_sequence_id].text == answer
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        assert ids == row["input_ids"] == seq.tokens
        assert len(ids) == row["input_length"] == req.planned_input_length
        assert len(tokenizer.encode(answer, add_special_tokens=False).ids) == row["output_length"]
        assert req.observed_arrival_us is None and req.input_length is req.output_length is None
        assert row["start_us"] == artifact.manifest["starts"][rid]
        fixed.append(
            (
                req.source_id,
                rid,
                req.group_id,
                row["start_us"],
                row["input_length"],
                row["output_length"],
            )
        )
        inputs[rid] = ids
    return fixed, rotations, inputs


def check(root):
    report = json.loads((root / "experiment.json").read_text())
    assert report["status"] == "satisfied" and report["points"]
    source = raw_source(report)
    base = None
    results = []
    for item in report["points"]:
        folder = root / item["directory"]
        fixed, rotations, inputs = check_inputs(folder, item, source)
        assert len(rotations) == report["population"]["selected_titles"]
        for counts in rotations.values():
            assert counts.total() == report["population"]["questions_per_title"]
            assert counts[0] == 1 + item["repeats_per_document"]
            assert all(n == 1 for x, n in counts.items() if x != 0)
        if base is None:
            base = fixed
        assert base == fixed
        study = json.loads((folder / "orders/manifest.json").read_text())
        assert study["manifest_hash"] == item["order_hash"]
        size = study["page_size"]
        pairs, pages, parents, potential = pairs_and_pages(inputs, size, None)
        total = sum(map(len, inputs.values()))
        assert potential == item["reusable_tokens"] == study["reusable_tokens_unbounded"]
        assert total == item["input_tokens"]
        assert item["actual"] == potential / total
        assert abs(potential / total - item["target"]) <= report["absolute_tolerance"]
        checks = 0
        for name in ("scheduled", "grouped", "round_robin", "shuffled"):
            ordered = read_radix_order(folder / "tokens", folder / "orders", name)
            ids = [row["request_id"] for row in ordered]
            for j, cap in enumerate(item["capacities_pages"]):
                matched, evicted = reference(ids, pages, parents, cap)
                stat = study["orders"][name]["reference"][j]
                assert cap == stat["capacity_pages"] and evicted == stat["evicted_pages"]
                assert matched * size == stat["matched_tokens"] == item["reference"][name][j]
                checks += 1
        results.append(
            {
                "target": item["target"],
                "actual": potential / total,
                "requests": len(inputs),
                "pairs": len(pairs) // 2,
                "reference_checks": checks,
            }
        )
    return {"status": "passed", "seed": report["seed"], "points": results}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    print(json.dumps([check(root) for root in parser.parse_args().runs], indent=2))

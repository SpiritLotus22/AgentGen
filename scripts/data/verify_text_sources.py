"""Read original Parquet and stored payloads independently of the import adapters."""

import hashlib
import json
from collections import Counter
from itertools import islice
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parquet(path, columns):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=columns):
        yield from batch.to_pylist()


def check(spec, tok, hashes):
    raw, folder = Path(spec["raw"]), Path(spec["corpus"])
    manifest = json.loads((folder / "manifest.json").read_text())
    recipe = manifest["metadata"]["ingestion_recipe"]
    assert sha(raw) == recipe["raw_sha256"] == spec["sha256"]
    assert recipe["source_revision"] == spec["revision"]
    assert recipe["tokenizer"]["tokenizer_sha256"] == hashes["tokenizer.json"]
    assert recipe["tokenizer"]["config_sha256"] == hashes["tokenizer_config.json"]

    def scan(table, columns):
        for part in manifest["tables"][table]:
            path = folder / part["path"]
            assert sha(path) == part["sha256"]
            yield from parquet(path, columns)

    requests = scan(
        "requests",
        [
            "source_id",
            "input_sequence_id",
            "output_sequence_id",
            "group_id",
            "input_length",
            "output_length",
            "planned_input_length",
            "planned_output_length",
            "actual_input_length",
            "actual_output_length",
            "observed_arrival_us",
        ],
    )
    seqs = scan("payloads", ["id", "content"])
    qa = spec["source"] == "squad"
    rows = parquet(
        raw,
        ["context", "question", "answers", "id"]
        if qa
        else ["task_id", "prompt", "canonical_solution"],
    )
    groups = {}
    sizes = Counter()
    totals = Counter()
    pairs = zip(rows, requests, strict=True)
    while chunk := list(islice(pairs, 256)):
        texts = []
        for row, req in chunk:
            assert req["input_length"] is req["output_length"] is req["observed_arrival_us"] is None
            if qa:
                assert row["id"] == req["source_id"]
                context = row["context"]
                digest = hashlib.sha256(context.encode()).digest()
                gid = req["group_id"]
                assert gid and groups.setdefault(digest, gid) == gid
                sizes[gid] += 1
                ref = row["answers"]["text"][0]
                start = row["answers"]["answer_start"][0]
                assert context[start : start + len(ref)] == ref
                texts.extend([f"{context}\n\nQuestion: {row['question']}\nAnswer:", ref])
            else:
                assert row["task_id"] == req["source_id"] and req["group_id"] is None
                texts.extend([row["prompt"], row["canonical_solution"]])
        encodings = tok.encode_batch(texts, add_special_tokens=False)
        for i, (_, req) in enumerate(chunk):
            totals["requests"] += 1
            for j, side in enumerate(("input", "output")):
                payload = next(seqs)
                assert payload["id"] == req[side + "_sequence_id"]
                value = json.loads(payload["content"])
                ids = encodings[2 * i + j].ids
                assert value["text"] == texts[2 * i + j] and ids == json.loads(value["tokens"])
                assert (
                    len(ids)
                    == req["planned_" + side + "_length"]
                    == req["actual_" + side + "_length"]
                )
                totals["input_tokens" if not j else "reference_tokens"] += len(ids)
    assert next(seqs, None) is None and len(groups) == len(sizes)
    assert totals["requests"] == manifest["counts"]["requests"]
    return dict(
        corpus=str(folder),
        revision=manifest["revision"],
        source=spec["revision"],
        raw_sha256=spec["sha256"],
        **totals,
        groups=len(sizes) if qa else None,
        multi_question_groups=sum(n > 1 for n in sizes.values()) if qa else None,
    )


def main():
    if not __debug__:
        raise RuntimeError("run without -O")
    pin = json.loads(Path("configs/datasets/tokenizer.json").read_text())["tokenizer"]
    hashes = {Path(f["path"]).name: f["sha256"] for f in pin["files"]}
    directory = Path("data/tokenizers") / pin["repository"].split("/")[-1] / pin["revision"]
    for name, digest in hashes.items():
        assert sha(directory / name) == digest
    tok = Tokenizer.from_file(str(directory / "tokenizer.json"))
    assert tok.truncation is None and tok.padding is None
    specs = json.loads(Path("configs/datasets/text.json").read_text())
    results = [check(s, tok, hashes) for s in specs]
    print(
        json.dumps(
            {
                "status": "passed",
                "tokenizer": pin["revision"],
                "hashes": hashes,
                "corpora": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

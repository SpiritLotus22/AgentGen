"""Independent text and pairing checks for the pinned SQuAD validation experiment."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify(parent, families):
    sources = read(Path("configs/datasets/text.json"))
    (spec,) = [s for s in sources if s["corpus"] == "data/processed/squad-validation"]
    raw = Path(spec["raw"])
    assert sha(raw.read_bytes()) == spec["sha256"]
    rows = pq.read_table(raw).to_pylist()
    pin = read(Path("configs/datasets/tokenizer.json"))["tokenizer"]
    directory = Path("data/tokenizers") / pin["repository"].split("/")[-1] / pin["revision"]
    for item in pin["files"]:
        assert sha((directory / Path(item["path"]).name).read_bytes()) == item["sha256"]
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    assert tokenizer.padding is tokenizer.truncation is None
    source = read(parent / "manifest.json")
    queries = {}
    docs = {}
    for r in read(parent / "data.json")["requests"]:
        row = rows[r["metadata"]["source_row"]]
        assert row["id"] == r["source_id"]
        key = sha(row["context"].encode())
        docs[key] = row["context"]
        queries[r["id"]] = (key, row["question"], row["answers"]["text"][0])
    reference = {}
    checked = 0
    results = []
    for folder in families:
        manifest = read(folder / "manifest.json")
        assert manifest["parent_manifest_hash"] == source["manifest_hash"]
        config = manifest["config"]
        head = config["system_prompt"]
        starts = {}
        paired = {}
        required = {"gold_first", "hot_first", "shuffled"}
        assert required <= manifest["arms"].keys()
        for name in manifest["arms"]:
            root = folder / name
            records = read(root / "artifact/data.json")["requests"]
            assigned = {r["id"]: r["metadata"]["rag"]["documents"] for r in records}
            tokens = [
                json.loads(line)
                for line in (root / "tokens/requests.jsonl").read_bytes().splitlines()
            ]
            assert len(queries) == len(records) == len(tokens)
            assert set(assigned) == set(queries) == {t["request_id"] for t in tokens}
            freq = Counter(key for group in assigned.values() for key in group)
            assert (
                len(set.intersection(*(set(group) for group in assigned.values())))
                >= config["shared_documents"]
            )
            for t in tokens:
                rid = t["request_id"]
                gold, question, answer = queries[rid]
                keys = assigned[rid]
                assert gold in keys and len(set(keys)) == len(keys) == config["top_k"]
                if name == "gold_first":
                    assert keys[0] == gold
                if name == "hot_first":
                    assert [freq[k] for k in keys] == sorted((freq[k] for k in keys), reverse=True)
                sections = [head] if head else []
                sections.extend(f"Document:\n{docs[k]}" for k in keys)
                sections.append(f"Question: {question}\nAnswer:")
                prompt = "\n\n".join(sections)
                ids = tokenizer.encode(prompt, add_special_tokens=False).ids
                assert ids == t["input_ids"] and len(ids) == t["input_length"]
                assert (
                    len(tokenizer.encode(answer, add_special_tokens=False).ids)
                    == t["output_length"]
                )
                pair = (sorted(keys), len(ids), t["output_length"])
                assert paired.setdefault(rid, pair) == pair
                assert starts.setdefault(rid, t["start_us"]) == t["start_us"]
                # Locality may reassign slots but must not change any prompt, ID or answer budget.
                signature = (sha(prompt.encode()), t["output_length"])
                assert reference.setdefault((name, rid), signature) == signature
                checked += 1
        assert sorted(starts.values()) == sorted(source["starts"].values())
        source_order = sorted(queries, key=source["starts"].get)
        grouped = {}
        for rid in source_order:
            grouped.setdefault(queries[rid][0], []).append(rid)
        expected = source_order
        if config["locality"] == "clustered":
            expected = [rid for group in grouped.values() for rid in group]
        if config["locality"] == "interleaved":
            expected = [
                group[i]
                for i in range(max(map(len, grouped.values())))
                for group in grouped.values()
                if i < len(group)
            ]
        assert sorted(queries, key=starts.get) == expected
        if config["locality"] == "original":
            assert starts == source["starts"]
        results.append(
            {
                "family": manifest["manifest_hash"],
                "locality": config["locality"],
                "input_tokens_per_arm": sum(n for _, n, _ in paired.values()),
                "reassigned_requests": sum(starts[k] != source["starts"][k] for k in starts),
            }
        )
    return {
        "status": "passed",
        "raw_sha256": spec["sha256"],
        "requests": len(queries),
        "documents": len(docs),
        "prompts_checked": checked,
        "families": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument(
        "families",
        type=Path,
        nargs="+",
        help="same retrieval and seed, optionally different locality",
    )
    args = parser.parse_args()
    print(json.dumps(verify(args.parent, args.families), indent=2))

"""Pairwise LCP oracle and an independent scan over resident leaves, for bounded examples."""

import argparse
import hashlib
import json
from collections import Counter
from itertools import pairwise
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from agentgen.artifact import Artifact
from agentgen.corpus import Corpus


def rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def digest(values):
    return hashlib.sha256(np.asarray(values, dtype="<u4").tobytes()).hexdigest()


def lcp(x, y):
    return next((i for i, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y)))


def pairs_and_pages(inputs, size, symbolic):
    # No sorting and no trie. A maximal earlier LCP identifies a request
    # whose complete shared pages can be reused, then allocate fresh pages.
    pair = {}
    pages = {}
    parent = {}
    potential = 0
    for rid, ids in inputs.items():
        prev, longest = None, 0
        for other in pages:
            value = lcp(ids, inputs[other])
            pair[rid, other] = pair[other, rid] = value
            if symbolic:
                expected = 0
                for left, right in zip(symbolic[rid], symbolic[other]):
                    if (left.hash_kind, left.namespace, left.identity, left.token_count) != (
                        right.hash_kind,
                        right.namespace,
                        right.identity,
                        right.token_count,
                    ):
                        break
                    expected += left.token_count
                assert expected == value
            if value > longest:
                prev, longest = other, value
        potential += longest
        path = pages[prev][: longest // size] if prev is not None else []
        while len(path) < len(ids) // size:
            new = len(parent) + 1
            parent[new] = path[-1] if path else 0
            path.append(new)
        pages[rid] = path
    return pair, pages, parent, potential


def reference(order, pages, parent, cap, *, measured=None):
    resident = {}
    degree = Counter()
    leaves = set()
    matched = evicted = t = 0
    for rid in order:
        path = pages[rid][:cap]
        pinned = set(path)
        if measured is None or rid in measured:
            matched += len(pinned & resident.keys())
        for page in path:
            if page not in resident:
                if len(resident) == cap:
                    victim = min(leaves - pinned, key=resident.get)
                    del resident[victim]
                    leaves.remove(victim)
                    p = parent[victim]
                    degree[p] -= 1
                    if degree[p] == 0 and p:
                        leaves.add(p)
                    evicted += 1
                leaves.add(page)
                leaves.discard(parent[page])
                degree[parent[page]] += 1
            resident[page] = t
            t += 1
    return matched, evicted


def check(name, directory):
    folder = directory / "tokens"
    artifact = Artifact(directory / "artifact")
    data = artifact.load()
    trace = json.loads((folder / "manifest.json").read_text())
    assert trace["artifact_manifest_hash"] == artifact.manifest["manifest_hash"]
    items = rows(folder / "requests.jsonl")
    requests = {r.id: r for r in data.requests}
    inputs = {item["request_id"]: item["input_ids"] for item in items}
    assert len(items) == len(inputs) == len(requests) and inputs.keys() == requests.keys()
    seqs = {s.id: s for s in data.sequences}
    symbolic = {}
    wild = {}
    if name == "wildchat":
        wild = {
            r["request_id"]: r
            for r in pq.read_table("data/derived/wildchat-qwen/lengths.parquet").to_pylist()
        }
    if name in ("train", "squad"):
        corpus = Corpus("data/processed/squad-" + ("train" if name == "train" else "validation"))
        by_group = {}
        for batch in corpus.scan(columns=["id", "group_id"]):
            for row in batch.to_pylist():
                by_group.setdefault(row["group_id"], set()).add(row["id"])
        assert len(artifact.manifest["selection"]) == 64
        groups_present = {frozenset(v) for v in by_group.values()}
        assert all(
            frozenset(x["source_request_ids"]) in groups_present
            for x in artifact.manifest["selection"]
        )
    for row in items:
        rid = row["request_id"]
        r = requests[rid]
        n = r.planned_input_length if r.planned_input_length is not None else r.input_length
        m = r.planned_output_length if r.planned_output_length is not None else r.output_length
        ids = inputs[rid]
        assert len(ids) == n == row["input_length"] and m == row["output_length"]
        assert min(ids) >= 0 and max(ids) < 151665
        if name in {"mooncake", "azure"}:
            assert max(ids) < 151643
        if name == "mooncake":
            symbolic[rid] = seqs[r.input_sequence_id].blocks
        if trace["mode"] == "real":
            assert ids == seqs[r.input_sequence_id].tokens
        if name == "wildchat":
            prior = wild[r.metadata["canonical_id"]]
            assert (
                digest(ids) == prior["input_sha256"]
                and digest(seqs[r.output_sequence_id].tokens) == prior["output_sha256"]
            )
            assert row["start_us"] is None and trace["requires_artifact_for_dependencies"]
        else:
            assert row["start_us"] == artifact.manifest["starts"][rid]
    result = {
        "rows": len(items),
        "sessions": len(data.sessions),
        "tokens": sum(map(len, inputs.values())),
        "trace_hash": trace["manifest_hash"],
        "artifact_hash": trace["artifact_manifest_hash"],
        "profile": trace["mode"],
        "reference_checks": 0,
        "checked_pairs": 0,
    }
    if name == "wildchat":
        return result
    study = directory / "orders"
    report = json.loads((study / "manifest.json").read_text())
    assert trace["manifest_hash"] == report["token_trace_hash"]
    size = report["page_size"]
    pair, pages, parent, potential = pairs_and_pages(inputs, size, symbolic)
    result["checked_pairs"] = len(pair) // 2
    assert potential == report["reusable_tokens_unbounded"]
    assert len(parent) == report["distinct_pages"]
    assert (sum(map(len, pages.values())) - len(parent)) * size == report[
        "reusable_full_page_tokens_unbounded"
    ]
    groups = {}
    for rid, ids in inputs.items():
        groups.setdefault(tuple(ids[: report["prefix_tokens"]]), []).append(rid)
    assert len(groups) == report["prefix_groups"]
    expected = {
        "scheduled": list(inputs),
        "grouped": [x for group in groups.values() for x in group],
        "round_robin": [
            g[i]
            for i in range(max(map(len, groups.values())))
            for g in groups.values()
            if i < len(g)
        ],
        "shuffled": sorted(
            inputs,
            key=lambda x: hashlib.sha256((str(report["seed"]) + "/" + x).encode()).hexdigest(),
        ),
    }
    assert report["orders"].keys() == expected.keys()
    for label, metrics in report["orders"].items():
        slots = rows(study / (label + ".jsonl"))
        order = [slot["request_id"] for slot in slots]
        assert [s["start_us"] for s in slots] == sorted(artifact.manifest["starts"].values())
        assert order == expected[label] and sorted(order) == sorted(inputs)
        assert sum(pair[x, y] for x, y in pairwise(order)) == metrics["adjacent_lcp_sum"]
        for c in metrics["reference"]:
            matched, evicted = reference(order, pages, parent, c["capacity_pages"])
            assert matched * size == c["matched_tokens"] and evicted == c["evicted_pages"]
            assert matched * size / result["tokens"] == c["matched_input_fraction"]
            result["reference_checks"] += 1
    result["radix"] = report
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "name", choices=("squad", "train", "humaneval", "azure", "mooncake", "wildchat")
    )
    parser.add_argument(
        "directory", type=Path, help="directory containing artifact, tokens and orders"
    )
    args = parser.parse_args()
    print(json.dumps(check(args.name, args.directory), indent=2))

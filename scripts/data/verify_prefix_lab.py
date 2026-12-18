"""Independent, bounded checks on actual token trees and every scheduled time window."""

import argparse
import json
import math
from collections import Counter, defaultdict
from os.path import commonprefix
from pathlib import Path

from verify_rag import read, verify


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def tree(rows, expected):
    nodes = [rows]
    for level in expected["levels"]:
        children = []
        depths = []
        for group in nodes:
            depth = len(commonprefix([row["input_ids"] for row in group]))
            depths.append(depth)
            edges = defaultdict(list)
            for row in group:
                edges[row["input_ids"][depth]].append(row)
            assert len(edges) == level["fanout"]
            children.extend(edges.values())
        assert sorted(depths) == sorted(level["fork_depths_tokens"])
        nodes = children
    assert sorted(map(len, nodes)) == sorted(expected["leaf_requests"])
    return {frozenset(row["request_id"] for row in node) for node in nodes}


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def check_order(rows, path, point):
    manifest = read(path / "manifest.json")
    cfg, actual = manifest["config"], manifest["actual"]
    assert point["schedule_hash"] == manifest["manifest_hash"]
    schedule = records(path / "schedule.jsonl")
    order = [r["request_id"] for r in schedule]
    times = [r["start_us"] for r in schedule]
    assert sorted(order) == sorted(r["request_id"] for r in rows)
    assert times == sorted(r["start_us"] for r in rows)
    ids = {r["request_id"]: r["input_ids"] for r in rows}
    keys = [tuple(ids[r][: cfg["prefix_tokens"]]) for r in order]
    distances = []
    for i, key in enumerate(keys):
        before = keys[:i][::-1]
        if key in before:
            distances.append(len(set(before[: before.index(key)])))
    histogram = dict(Counter(map(str, distances)))
    assert histogram == actual["distance_counts"] == point["distance_counts"]
    assert p95(distances) == actual["p95_reuse_distance"] == point["distance_p95"]
    if cfg.get("distance_counts"):
        assert histogram == cfg["distance_counts"]
    if cfg.get("p95_reuse_distance"):
        lo, hi = cfg["p95_reuse_distance"]
        assert lo <= p95(distances) <= hi

    size = cfg["page_size"]
    prefixes = {
        rid: {tuple(seq[:n]) for n in range(size, len(seq) + 1, size)} for rid, seq in ids.items()
    }
    window = cfg["working_set"]
    samples = []
    for t in sorted(set(times)):
        union = set()
        for rid, start in zip(order, times, strict=True):
            if t - window["window_us"] < start <= t:
                union.update(prefixes[rid])
        samples.append(len(union) * size)
    expected = {
        "windows": len(samples),
        "p95_tokens": p95(samples),
        "peak_tokens": max(samples),
        "mean_tokens": sum(samples) / len(samples),
        "over_capacity_windows": sum(x > size * cfg["capacity_pages"] for x in samples),
    }
    assert expected == actual["working_set"] == {k: point[k] for k in expected}
    for key in ("p95_tokens", "peak_tokens"):
        if window.get(key):
            lo, hi = window[key]
            assert lo <= expected[key] <= hi
    return len(samples)


def check(qa, family, lab):
    report = verify(qa, [family])
    m = read(family / "manifest.json")
    trees = {"tree_" + "x".join(map(str, shape)): shape for shape in m["config"]["prefix_trees"]}
    points = read(lab / "summary.json")["points"]
    assert set(points) == set(trees) | {"small", "medium", "large", "distance_2", "distance_5"}
    leaves = None
    windows = 0
    for name, point in points.items():
        arm = name if name in trees else "tree_6"
        rows = records(family / arm / "tokens/requests.jsonl")
        assert point["trace_hash"] == m["arms"][arm]["trace_hash"]
        if name in trees:
            expected = m["arms"][arm]["tree"]
            assert [v["fanout"] for v in expected["levels"]] == trees[name]
            partition = tree(rows, expected)
            if leaves is None:
                leaves = partition
            assert leaves == partition
            assert records(lab / name / "schedule.jsonl") == [
                {"start_us": r["start_us"], "request_id": r["request_id"]} for r in rows
            ]
        windows += check_order(rows, lab / name, point)
    return {**report, "trees": len(trees), "windows": windows, "orders": len(points)}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("qa", "family", "lab"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.qa, args.family, args.lab), indent=2))

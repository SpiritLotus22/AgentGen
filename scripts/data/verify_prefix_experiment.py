"""Cross-check paired document experiments from raw text and exported schedules."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations, pairwise
from pathlib import Path

from verify_document_sweep import check_inputs, raw_source
from verify_radix import pairs_and_pages, reference

from agentgen.api import read_prefix_order


def selection(titles, seed, n, queries):
    def rank(key):
        data = json.dumps([seed, key], separators=(",", ":"), ensure_ascii=False).encode()
        return hashlib.sha256(data).digest()

    eligible = [t for t in titles if len(titles[t]) >= queries]
    return {
        q
        for t in sorted(eligible, key=rank)[:n]
        for q in sorted(titles[t].values(), key=rank)[:queries]
    }


def structure(fixed, inputs, by_id, layout, cfg, measured):
    groups = defaultdict(list)
    keys = {}
    for q, rid, *_ in fixed:
        groups[by_id[q]["title"]].append(rid)
        keys[rid] = tuple(inputs[rid][: cfg["prefix_tokens"]])
        assert len(keys[rid]) == cfg["prefix_tokens"]
    assert len(groups) == cfg["documents"]
    expected = sorted(layout["branch_counts"], reverse=True)
    pairs, pages, parent, potential = pairs_and_pages(inputs, cfg["page_size"], None)
    total = sum(map(len, inputs.values()))
    assert measured["shared_input_fraction"] == potential / total
    assert measured["reusable_tokens_unbounded"] == potential
    assert measured["hot_counts"] == sorted(expected * len(groups), reverse=True)
    assert measured["top1_request_fraction"] == expected[0] / len(inputs)
    seen = set()
    for group, anchor in zip(groups.values(), measured["anchors"], strict=True):
        # Title membership comes from the raw source, independent of the token grouping.
        (tag,) = {keys[r][: cfg["anchor_tokens"]] for r in group}
        assert tag not in seen
        seen.add(tag)
        depth = min(pairs[a, b] for a, b in combinations(group, 2))
        counts = Counter(inputs[r][depth] for r in group)
        assert sorted(counts.values(), reverse=True) == expected
        assert sorted(Counter(keys[r] for r in group).values(), reverse=True) == expected
        assert abs(depth - layout["depth_tokens"]) <= layout["tolerance_tokens"]
        assert anchor == {
            "requests": len(group),
            "branch_depth_tokens": depth,
            "fanout": len(expected),
        }
    return keys, pages, parent


def locality(sequence, slots, window, actual):
    positions = defaultdict(list)
    for i, key in enumerate(sequence):
        positions[key].append(i)
    spans = [(a, b) for visits in positions.values() for a, b in pairwise(visits)]
    distances = [len(set(sequence[a + 1 : b])) for a, b in spans]
    ages = [slots[b] - slots[a] for a, b in spans]
    reverse = [slots[-1 - a] - slots[-1 - b] for a, b in spans]
    n = len(ages)
    assert len(positions) == actual["cold"] and n == actual["reuses"]
    assert actual["distance_counts"] == dict(Counter(map(str, distances)))
    assert actual["mean_reuse_distance"] == (sum(distances) / n if n else None)
    assert actual["mean_age_us"] == (sum(ages) / n if n else None)
    for kind, values in [
        ("within_window_fraction", ages),
        ("reverse_within_window_fraction", reverse),
    ]:
        assert actual[kind] == (sum(v <= window for v in values) / n if n else None)


def check(root):
    experiment = json.loads((root / "experiment.json").read_text())
    assert experiment["status"] == "satisfied"
    cfg = experiment["config"]
    source = raw_source(experiment)
    by_id, titles, _ = source
    query_ids = selection(
        titles, experiment["seed"], cfg["documents"], sum(cfg["layouts"][0]["branch_counts"])
    )
    plans = [(layout, None) for layout in cfg["layouts"]]
    plans.extend((cfg["layouts"][0], goal) for goal in cfg.get("schedules", []))
    baseline = None
    data = {}
    results = []
    for item, (layout, goal) in zip(experiment["points"], plans, strict=True):
        assert item["name"] == (goal or layout)["name"]
        assert item["status"] == "satisfied" and item["paired"]
        folder = root / item["data"]
        control = root / item["directory"] / "control"
        report = json.loads((control / "manifest.json").read_text())
        assert report == item["control"] and report["status"] == "satisfied"
        assert report["token_trace_hash"] == item["trace"]["trace_hash"]
        if not goal:
            fixed, rotations, inputs = check_inputs(folder, item["trace"], source)
            assert all(
                sorted(c.values()) == sorted(layout["branch_counts"]) for c in rotations.values()
            )
            assert {f[0] for f in fixed} == query_ids
            assert sum(map(len, inputs.values())) == item["trace"]["input_tokens"]
            if baseline is None:
                baseline = fixed
            assert fixed == baseline
            keys, pages, parent = structure(fixed, inputs, by_id, layout, cfg, report["structure"])
            data[folder] = inputs, keys, pages, parent, report["structure"]
        else:
            assert item["data"] == experiment["points"][0]["data"]
            inputs, keys, pages, parent, observed = data[folder]
            assert observed == report["structure"]
            for name, bounds in goal.items():
                if name != "name" and bounds is not None:
                    assert bounds[0] <= report["actual"][name] <= bounds[1]
        slots = [row[3] for row in baseline]
        original = [row[1] for row in baseline]
        locality([keys[r] for r in original], slots, cfg["within_us"], report["baseline"])
        paired = goal is not None and goal.get("reverse_within_window_fraction") is not None
        assert paired == (report["reverse"] is not None)
        forward = [
            json.loads(line)["request_id"]
            for line in (control / "schedule.jsonl").read_text().splitlines()
        ]
        for reverse in [False, True] if paired else [False]:
            view = report["reverse"] if reverse else report
            rows = read_prefix_order(folder / "tokens", control, reverse=reverse)
            order = [row["request_id"] for row in rows]
            assert sorted(order) == sorted(inputs)
            assert [r["start_us"] for r in rows] == slots == sorted(slots)
            assert all(row["input_ids"] == inputs[row["request_id"]] for row in rows)
            if not goal:
                assert order == original
            if reverse:
                assert order == forward[::-1]
                assert view["actual"]["distance_counts"] == report["actual"]["distance_counts"]
            else:
                assert order == forward
            locality([keys[r] for r in order], slots, cfg["within_us"], view["actual"])
            matches, evictions = reference(order, pages, parent, cfg["capacity_pages"])
            tokens = matches * cfg["page_size"]
            assert view["reference"] == {
                "evicted_pages": evictions,
                "matched_tokens": tokens,
                "matched_input_fraction": tokens / sum(map(len, inputs.values())),
            }
            results.append(
                {
                    "point": item["name"],
                    "reverse": reverse,
                    "requests": len(rows),
                    "mean_distance": view["actual"]["mean_reuse_distance"],
                    "within": view["actual"]["within_window_fraction"],
                    "matched_tokens": tokens,
                }
            )
    return {"seed": experiment["seed"], "status": "passed", "traces": len(data), "orders": results}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    print(json.dumps([check(root) for root in parser.parse_args().runs], indent=2))

"""Independent verification for bounded cache studies using pairwise input LCPs.

The compressed oracle stores an unordered table of intervals. It has no radix
tree, role in candidate generation or access to SGLang or its eviction decisions.
"""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from verify_radix import pairs_and_pages, reference

from agentgen.api import read_token_trace


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def manifest(path):
    value = json.loads((path / "manifest.json").read_text())
    assert value.pop("manifest_hash") == digest(value)
    return value


def records(root, spec):
    path = root / spec["path"]
    raw = path.read_bytes()
    assert len(raw) == spec["bytes"] and hashlib.sha256(raw).hexdigest() == spec["sha256"]
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == spec["rows"]
    return rows


def load_inputs(case, meta):
    source, rows = read_token_trace(case["trace"])
    assert source["mode"] == meta["mode"]
    assert source["manifest_hash"] == meta["token_trace_hash"]
    assert len(rows) == meta["requests"] and meta["name"] == case["name"]
    if case["order"] == "chat":
        from verify_chat import chat_inputs

        root = Path(case["schedule_dir"])
        family = manifest(root)
        assert digest(family) == meta["family_hash"]
        schedule = records(root, family["arms"][case["arm"]]["schedule"])
        assert digest([(r["request_id"], r["start_us"]) for r in schedule]) == meta["order_sha256"]
        return chat_inputs(case, meta, source, rows, family, schedule)
    assert source["independent_requests"] and not source["requires_artifact_for_dependencies"]
    assert source["driver"] == "request"
    inputs = {r["request_id"]: r["input_ids"] for r in rows}
    slots = sorted(r["start_us"] for r in rows)
    kind = case["order"]
    if kind == "scheduled":
        order = [
            r["request_id"] for r in sorted(rows, key=lambda r: (r["start_us"], r["request_id"]))
        ]
    else:
        path = Path(case["schedule_dir"])
        info = manifest(path)
        assert info["token_trace_hash"] == source["manifest_hash"]
        if kind in ("controlled", "reverse"):
            assert info["status"] == "satisfied"
            spec = info["schedule"]
        else:
            spec = info["orders"][kind]["schedule"]
        scheduled = records(path, spec)
        order = [r["request_id"] for r in scheduled]
        assert [r["start_us"] for r in scheduled] == slots
        if kind == "reverse":
            assert info["reverse"] is not None
            order.reverse()
    assert sorted(order) == sorted(inputs)
    assert digest(list(zip(order, slots, strict=True))) == meta["order_sha256"]
    return {r: inputs[r] for r in order}


@dataclass(frozen=True)
class Segment:
    owner: str
    lo: int
    hi: int
    slot: int
    age: int


def compressed(order, pairs, pages, size, cap):
    """Use page-level LCPs to locate splits and logical epochs to rank leaves."""
    segments = {}
    cursor = 0
    events = []
    h = hashlib.sha256()
    for step, rid in enumerate(order, 1):
        path = pages[rid][:cap]
        touched = []
        hit = 0
        # Visits refresh the original compressed edge, including a surviving
        # suffix on split. The subsequent insertion refreshes the prefix.
        for key, seg in list(segments.items()):
            overlap = min(seg.hi, len(path), pairs[rid, seg.owner] // size)
            if overlap <= seg.lo:
                continue
            first = Segment(seg.owner, seg.lo, overlap, seg.slot, 3 * step + 1)
            segments[path[overlap - 1]] = first
            touched.append(first)
            hit = max(hit, overlap)
            if overlap < seg.hi:
                segments[key] = Segment(
                    seg.owner, overlap, seg.hi, seg.slot + (overlap - seg.lo) * size, 3 * step
                )
        assert sum(s.hi - s.lo for s in touched) == hit
        for s in sorted(touched, key=lambda x: x.lo):
            h.update(np.arange(s.slot, s.slot + (s.hi - s.lo) * size, dtype="<i8").tobytes())
        before = sum(s.hi - s.lo for s in segments.values())
        need = max(0, before + len(path) - hit - cap)
        freed = []
        released = 0
        while released < need:
            internal = {pages[s.owner][s.lo - 1] for s in segments.values() if s.lo}
            choices = [
                key for key, s in segments.items() if key not in internal and s.age != 3 * step + 1
            ]
            victim = segments.pop(min(choices, key=lambda k: segments[k].age))
            released += victim.hi - victim.lo
            freed.append([victim.slot, (victim.hi - victim.lo) * size])
        if len(path) > hit:
            segments[path[-1]] = Segment(rid, hit, len(path), cursor, 3 * step + 2)
            cursor += (len(path) - hit) * size
        events.append(
            {
                "matched": hit * size,
                "requested_eviction": need * size,
                "freed": freed,
                "resident": (before - released + len(path) - hit) * size,
            }
        )
    return events, h.hexdigest()


def check(root):
    study = manifest(root)
    assert study["status"] == "satisfied" and study["runtime_cache_hit"] is None
    assert study["format"] == "agentgen-cache-study-1"
    cfg = study["config"]
    receipts = records(root, study["events"])
    points = study["points"]
    index = requests = writes = 0
    for case, meta in zip(cfg["cases"], study["cases"], strict=True):
        inputs = load_inputs(case, meta)
        probes = {key for key in inputs if not case.get("write_replies") or key[1] == "prompt"}
        total = sum(len(inputs[k]) for k in probes)
        assert total == meta["input_tokens"] and len(probes) == meta["requests"]
        for size in cfg["page_sizes"]:
            pairs, pages, parent, _ = pairs_and_pages(inputs, size, None)
            full = sum(map(len, pages.values()))
            for budget in cfg["capacities_tokens"]:
                point = points[index]
                receipt = receipts[index]
                for obj in (point, receipt):
                    assert (
                        obj["case"] == case["name"]
                        and obj["page_size"] == size
                        and obj["capacity_tokens"] == budget
                    )
                cap = full if budget is None else budget // size
                expected, sha = compressed(inputs, pairs, pages, size, cap)
                assert expected == receipt["events"], (case["name"], size, budget, "events")
                assert sha == receipt["matched_slots_sha256"]
                hits, evictions = reference(inputs, pages, parent, cap, measured=probes)
                counts = [
                    e["matched"] for k, e in zip(inputs, expected, strict=True) if k in probes
                ]
                matched = sum(counts)
                if case["order"] == "chat":
                    spans = meta["history_spans"]
                    prior = sum(min(p, n) for (p, _), n in zip(spans, counts, strict=True))
                    both = sum(min(p + q, n) for (p, q), n in zip(spans, counts, strict=True))
                    assert point["history"] == {
                        "prior_prompt_tokens": sum(p for p, _ in spans),
                        "prior_reply_tokens": sum(q for _, q in spans),
                        "matched_prior_prompt_tokens": prior,
                        "matched_prior_reply_tokens": both - prior,
                    }
                    if case["write_replies"]:
                        assert point["capacity_clipped_writes"] == sum(
                            len(pages[k]) > cap for k in inputs.keys() - probes
                        )
                freed = sum(count for e in expected for _, count in e["freed"])
                assert hits * size == point["reference_matched_tokens"]
                assert hits * size / total == point["reference_fraction"]
                assert evictions * size == point["reference_evicted_tokens"]
                assert matched == point["sglang_matched_tokens"]
                assert matched / total == point["sglang_fraction"]
                assert matched - hits * size == point["difference_tokens"]
                assert freed == point["sglang_evicted_tokens"]
                assert (
                    freed - sum(e["requested_eviction"] for e in expected)
                    == point["sglang_excess_evicted_tokens"]
                )
                assert (
                    point["partial_tail_tokens"]
                    == total - sum(len(pages[k]) for k in probes) * size
                )
                assert point["capacity_clipped_requests"] == sum(
                    len(pages[k]) > cap for k in probes
                )
                assert point["admitted_tokens"] == size * sum(
                    min(len(pages[k]), cap) for k in probes
                )
                if budget is None:
                    assert sum(e["matched"] for e in expected) == (full - len(parent)) * size
                requests += len(probes)
                writes += len(expected) - len(probes)
                index += 1
    assert index == len(points) == len(receipts)
    return {
        "status": "passed",
        "directory": str(root),
        "points": index,
        "request_events": requests,
        "write_events": writes,
    }


def examples(python):
    """Hand-counted sequences that distinguish edge LRU from whole-page LRU."""
    from agentgen.cache_study import _receive, _worker

    results = []
    with _worker(python) as (proc, _):
        for name, inputs, cap, hits, page_hits in [
            ("overshoot", [[1, 2, 3, 4], [9], [1, 2, 3, 4]], 4, [0, 0, 0], 3),
            ("split", [[1, 2], [4], [1, 3], [1, 2]], 3, [0, 0, 1, 2], 2),
        ]:
            job = {"inputs": inputs, "page_sizes": [1], "capacities_tokens": [cap]}
            proc.stdin.write(json.dumps(job) + "\n")
            proc.stdin.flush()
            receipt = _receive(proc)
            rows = dict(enumerate(inputs))
            pairs, pages, parent, _ = pairs_and_pages(rows, 1, None)
            expected, sha = compressed(rows, pairs, pages, 1, cap)
            assert [e["matched"] for e in receipt["events"]] == hits
            assert expected == receipt["events"] and sha == receipt["matched_slots_sha256"]
            assert reference(rows, pages, parent, cap)[0] == page_hits
            results.append({"case": name, "sglang_matches": hits, "page_matches": page_hits})
    return results


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", type=Path, nargs="+")
    parser.add_argument("--python", help="also run two pinned SGLang hand examples")
    args = parser.parse_args()
    result = {"studies": [check(d) for d in args.studies]}
    if args.python:
        result["examples"] = examples(args.python)
    print(json.dumps(result, indent=2))

"""Paired request orders and a serial, input-only page trie reference."""

import hashlib
import json
from collections import Counter, defaultdict, deque
from heapq import heappop, heappush
from itertools import pairwise
from pathlib import Path

from ._bundle import _publish, _staging, _write_rows, read_manifest, verify_file
from .errors import AgentGenError
from .token_trace import read_token_trace


def _lcp(left, right):
    for i, (a, b) in enumerate(zip(left, right, strict=False)):
        if a != b:
            return i
    return min(len(left), len(right))


def _round_robin(groups):
    queue = deque(deque(g) for g in groups)
    while queue:
        group = queue.popleft()
        yield group.popleft()
        if group:
            queue.append(group)


def _placements(rows, k, seed):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[tuple(row["input_ids"][:k])].append(i)
    interleaved = list(_round_robin(groups.values()))

    def key(i):
        return hashlib.sha256(f"{seed}/{rows[i]['request_id']}".encode()).digest()

    scheduled = list(range(len(rows)))
    return {
        "scheduled": scheduled,
        "grouped": [i for g in groups.values() for i in g],
        "round_robin": interleaved,
        "shuffled": sorted(scheduled, key=key),
    }, len(groups)


def _page_paths(inputs, size):
    edges, paths = {}, []
    parents = [0]
    for ids in inputs:
        node = 0
        path = []
        for start in range(0, len(ids) - size + 1, size):
            key = (node, tuple(ids[start : start + size]))
            if key not in edges:
                edges[key] = len(parents)
                parents.append(node)
            node = edges[key]
            path.append(node)
        paths.append(path)
    return paths, parents


def _cold_lru(paths, parents, order, capacity, *, measure_stride=1):
    """Retain up to capacity leading pages. Only unpinned leaves may be evicted.

    A parent's recency is its last actual access, even when it becomes a leaf
    again. Stale heap entries have an old timestamp or a non-leaf node.
    Interleaved reply writes update state but only prompt accesses score.
    """
    leaves = []
    children = Counter()
    last = {}
    matched = evictions = clock = 0
    for step, i in enumerate(order):
        path = paths[i][:capacity]
        if not path:
            continue
        for node in path:
            clock += 1
            if node in last:
                matched += step % measure_stride == 0
            else:
                parent = parents[node]
                if len(last) == capacity:
                    while True:
                        stamp, victim = heappop(leaves)
                        if last.get(victim) == stamp and not children[victim] and victim != parent:
                            break
                    del last[victim]
                    ancestor = parents[victim]
                    children[ancestor] -= 1
                    if ancestor and not children[ancestor]:
                        heappush(leaves, (last[ancestor], ancestor))
                    evictions += 1
                children[parent] += 1
            last[node] = clock
        if not children[path[-1]]:
            heappush(leaves, (clock, path[-1]))
    return matched, evictions


def _independent_trace(trace):
    source, rows = read_token_trace(trace)
    if (
        source["independent_requests"] is not True
        or source["driver"] != "request"
        or source["requires_artifact_for_dependencies"] is not False
        or any(r.get("session_id") is not None or r.get("turn_id") is not None for r in rows)
    ):
        raise AgentGenError(
            "reordering requires independent request arrivals", status="unavailable"
        )
    rows.sort(key=lambda r: (r["start_us"], r["request_id"]))
    return source, rows


def study_radix(
    trace, destination, *, prefix_tokens=64, page_size=16, capacities=(0, 16, 64, 256), seed=0
):
    """Change only request placement in the original ordered timestamp slots."""
    capacities = list(capacities)
    if (
        any(type(n) is not int or n < 1 for n in (prefix_tokens, page_size))
        or type(seed) is not int
        or not capacities
        or any(type(c) is not int or c < 0 for c in capacities)
        or len(set(capacities)) != len(capacities)
    ):
        raise AgentGenError(
            "integer seed, positive prefix/page sizes and distinct nonnegative capacities required"
        )
    source, rows = _independent_trace(trace)
    orders, groups = _placements(rows, prefix_tokens, seed)
    inputs = [r["input_ids"] for r in rows]
    paths, parents = _page_paths(inputs, page_size)
    total = source["total_input_tokens"]
    potential = sum(_lcp(a, b) for a, b in pairwise(sorted(inputs)))
    branching = Counter(parents[1:])
    full_pages = sum(map(len, paths))
    manifest = {
        "format": "agentgen-radix-1",
        "token_trace_hash": source["manifest_hash"],
        "mode": source["mode"],
        "requests": len(rows),
        "page_size": page_size,
        "capacities_pages": capacities,
        "prefix_tokens": prefix_tokens,
        "prefix_groups": groups,
        "seed": seed,
        "shuffle": "ascending sha256(utf8(decimal seed + '/' + request_id))",
        "schedule": "same sorted microsecond slots; file order breaks ties",
        "policy": "cold serial leaf LRU; pin leading full pages up to capacity; no partial pages or decode",
        "input_tokens": total,
        "reusable_tokens_unbounded": potential,
        "reusable_fraction_unbounded": potential / total,
        "distinct_pages": len(parents) - 1,
        "page_branch_points_including_root": sum(n > 1 for n in branching.values()),
        "reusable_full_page_tokens_unbounded": (full_pages - len(parents) + 1) * page_size,
        "runtime_cache_hit": None,
        "orders": {},
    }
    path, staging = _staging(destination)
    for name, order in orders.items():
        schedule = _write_rows(
            staging,
            name,
            (
                {"request_id": rows[index]["request_id"], "start_us": rows[slot]["start_us"]}
                for slot, index in enumerate(order)
            ),
        )
        lcp = sum(_lcp(inputs[a], inputs[b]) for a, b in pairwise(order))
        metrics = {
            "schedule": schedule,
            "adjacent_lcp_sum": lcp,
            "adjacent_lcp_mean": lcp / (len(order) - 1) if len(order) > 1 else None,
            "reference": [],
        }
        for capacity in capacities:
            matched, evictions = _cold_lru(paths, parents, order, capacity)
            metrics["reference"].append(
                {
                    "capacity_pages": capacity,
                    "matched_tokens": matched * page_size,
                    "matched_input_fraction": matched * page_size / total,
                    "evicted_pages": evictions,
                }
            )
        manifest["orders"][name] = metrics
    return _publish(path, staging, manifest)


def read_radix_order(trace, study, order):
    """Join a verified schedule to its original payloads in replay order."""
    source, rows = _independent_trace(trace)
    folder = Path(study)
    manifest = read_manifest(folder, "agentgen-radix-1")
    if (
        manifest.get("token_trace_hash") != source["manifest_hash"]
        or manifest.get("mode") != source["mode"]
        or manifest.get("requests") != len(rows)
        or type(manifest.get("seed")) is not int
        or type(manifest.get("prefix_tokens")) is not int
        or manifest["prefix_tokens"] < 1
    ):
        raise AgentGenError("invalid study or mismatched trace")
    orders, groups = _placements(rows, manifest["prefix_tokens"], manifest["seed"])
    if order not in orders:
        raise AgentGenError("unknown radix order")
    entries = manifest.get("orders")
    if not isinstance(entries, dict) or not isinstance(entries.get(order), dict):
        raise AgentGenError("missing radix order")
    indices = _read_schedule(folder, order, entries[order].get("schedule"), rows)
    if groups != manifest.get("prefix_groups") or indices != orders[order]:
        raise AgentGenError("schedule differs from declared radix order", status="violated")
    return [dict(rows[i], start_us=rows[slot]["start_us"]) for slot, i in enumerate(indices)]


def _read_schedule(folder, order, spec, rows):
    file = verify_file(folder, spec, filename=f"{order}.jsonl", rows=len(rows))
    with file.open(encoding="utf-8") as stream:
        slots = [json.loads(line) for line in stream]
    lookup = {r["request_id"]: i for i, r in enumerate(rows)}
    if (
        len(slots) != len(rows)
        or any(
            not isinstance(s, dict)
            or set(s) != {"request_id", "start_us"}
            or type(s["start_us"]) is not int
            or s["start_us"] != row["start_us"]
            or not isinstance(s["request_id"], str)
            for s, row in zip(slots, rows, strict=True)
        )
        or {s["request_id"] for s in slots} != lookup.keys()
    ):
        raise AgentGenError("invalid request permutation or time slots")
    return [lookup[s["request_id"]] for s in slots]

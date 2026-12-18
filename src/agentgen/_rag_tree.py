"""Assign stable request groups to paths and check the actual token forks."""

from collections import Counter, defaultdict
from math import prod

from ._bundle import _digest
from .errors import AgentGenError
from .radix import _lcp


def tree_name(shape):
    return "tree_" + "x".join(map(str, shape))


def _leaves(request_ids, shape, seed):
    count = prod(shape)
    if count > len(request_ids):
        raise AgentGenError(
            "more requested leaves than requests",
            status="proven_infeasible",
            details={"leaves": count, "requests": len(request_ids)},
        )
    ranked = sorted(request_ids, key=lambda rid: _digest([seed, "leaf", rid]))
    return {rid: i % count for i, rid in enumerate(ranked)}


def tree_orders(shape, seed, common, baseline):
    """Use one shared passage per level, followed by all remaining passages."""
    leaves = _leaves(baseline, shape, seed)
    shared = set(common)
    orders = {}
    for rid, leaf in leaves.items():
        available = list(common)
        path = []
        stride = prod(shape)
        for width in shape:
            stride //= width
            path.append(available.pop((leaf // stride) % width))
        orders[rid] = path + available + [doc for doc in baseline[rid] if doc not in shared]
    return orders


def measure_tree(rows, shape, seed):
    """Every intended child must occupy exactly one distinct outgoing token edge."""
    inputs = {r["request_id"]: r["input_ids"] for r in rows}
    leaves = _leaves(inputs, shape, seed)
    levels = []
    parent_count = 1
    stride = prod(shape)
    for width in shape:
        stride //= width
        groups = defaultdict(list)
        for rid, leaf in leaves.items():
            parent, child = divmod(leaf // stride, width)
            groups[parent].append((child, inputs[rid]))
        depths = []
        for index in range(parent_count):
            group = groups[index]
            members = [ids for _, ids in group]
            depth = _lcp(min(members), max(members))
            edges = {(child, ids[depth] if len(ids) > depth else None) for child, ids in group}
            tokens = {token for _, token in edges}
            if None in tokens or len(edges) != width or len(tokens) != width:
                raise AgentGenError(
                    "tokenized passages do not realize the requested tree",
                    status="violated",
                    details={
                        "arm": tree_name(shape),
                        "level": len(levels),
                        "parent": index,
                        "depth_tokens": depth,
                        "expected": width,
                        "actual": len(tokens),
                    },
                )
            depths.append(depth)
        levels.append({"fanout": width, "fork_depths_tokens": depths})
        parent_count *= width
    counts = Counter(leaves.values())
    return {
        "levels": levels,
        "leaf_requests": [counts[i] for i in range(parent_count)],
        "leaf_assignment_hash": _digest(leaves),
    }

"""Execution DAG validation and explicitly defined structural statistics."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

from agentgen.schema import Edge, Event


@dataclass(frozen=True)
class GraphInfo:
    topological_order: tuple[str, ...]
    roots: tuple[str, ...]
    sinks: tuple[str, ...]
    predecessors: dict[str, tuple[tuple[str, int], ...]]
    successors: dict[str, tuple[str, ...]]
    external_predecessors: tuple[str, ...]


def validate_graph(
    nodes: Iterable[str | Event],
    edges: Iterable[Edge | tuple[str, str]],
    satisfied_predecessors: set[str] | None = None,
) -> GraphInfo:
    """Validate execution edges; external sources require explicit boundary evidence.

    Context and time annotation edges are not interpreted as execution edges.
    Input order provides a deterministic tie policy, not evidence of causality.
    """
    ids = [n if isinstance(n, str) else n.id for n in nodes]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate event ID")
    known = set(ids)
    boundary = set(satisfied_predecessors or ())
    if known & boundary:
        raise ValueError("boundary predecessor is also an internal event")
    predecessors: dict[str, list[tuple[str, int]]] = {n: [] for n in ids}
    successors: dict[str, list[str]] = {n: [] for n in ids}
    seen: set[tuple[str, str]] = set()
    external: set[str] = set()
    for edge in edges:
        if isinstance(edge, Edge):
            if edge.type != "execution":
                continue
            src, dst, delay = edge.src, edge.dst, edge.delay_us
        else:
            src, dst = edge
            delay = 0
        if (src, dst) in seen:
            raise ValueError(f"duplicate execution edge: {src} -> {dst}")
        seen.add((src, dst))
        if dst not in known:
            raise ValueError(f"dangling execution destination: {dst}")
        if src not in known and src not in boundary:
            raise ValueError(f"dangling execution predecessor: {src}")
        if src == dst:
            raise ValueError(f"execution cycle at {src}")
        predecessors[dst].append((src, delay))
        if src in known:
            successors[src].append(dst)
        else:
            external.add(src)
    indegree = {n: sum(src in known for src, _ in predecessors[n]) for n in ids}
    queue = deque(n for n in ids if indegree[n] == 0)
    order: list[str] = []
    while queue:
        current = queue.popleft()
        order.append(current)
        for successor in successors[current]:
            indegree[successor] -= 1
            if not indegree[successor]:
                queue.append(successor)
    if len(order) != len(ids):
        raise ValueError("execution graph contains a cycle")
    return GraphInfo(
        tuple(order),
        tuple(n for n in ids if not any(src in known for src, _ in predecessors[n])),
        tuple(n for n in ids if not successors[n]),
        {n: tuple(v) for n, v in predecessors.items()},
        {n: tuple(v) for n, v in successors.items()},
        tuple(sorted(external)),
    )


def graph_metrics(
    nodes: Iterable[str | Event],
    edges: Iterable[Edge | tuple[str, str]],
    satisfied_predecessors: set[str] | None = None,
) -> dict:
    """Depth counts nodes; width is max topological level size, not antichain width."""
    graph = validate_graph(nodes, edges, satisfied_predecessors)
    levels: dict[str, int] = {}
    for node in graph.topological_order:
        levels[node] = 1 + max(
            (levels[p] for p, _ in graph.predecessors[node] if p in levels), default=0
        )
    frequencies: dict[int, int] = {}
    for level in levels.values():
        frequencies[level] = frequencies.get(level, 0) + 1
    return {
        "node_count": len(levels),
        "edge_count": sum(len(v) for v in graph.predecessors.values()),
        "depth_nodes": max(levels.values(), default=0),
        "max_level_width": max(frequencies.values(), default=0),
        "width_definition": "maximum node count at longest-path-from-root level; not maximum antichain",
        "branch_count": sum(len(v) > 1 for v in graph.successors.values()),
        "root_count": len(graph.roots),
        "sink_count": len(graph.sinks),
        "external_predecessor_count": len(graph.external_predecessors),
    }


def dependency_closure(
    selected: Iterable[str], edges: Iterable[Edge], direction: str = "ancestors"
) -> set[str]:
    """Return the transitive closure without dropping selected nodes."""
    if direction not in {"ancestors", "descendants"}:
        raise ValueError("direction must be ancestors or descendants")
    neighbors: dict[str, list[str]] = {}
    for edge in edges:
        if edge.type != "execution":
            continue
        key, value = (edge.dst, edge.src) if direction == "ancestors" else (edge.src, edge.dst)
        neighbors.setdefault(key, []).append(value)
    closure = set(selected)
    queue = deque(closure)
    while queue:
        for neighbor in neighbors.get(queue.popleft(), ()):
            if neighbor not in closure:
                closure.add(neighbor)
                queue.append(neighbor)
    return closure

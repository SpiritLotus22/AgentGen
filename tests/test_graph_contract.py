import json
from pathlib import Path

import pytest

from agentgen.graph import dependency_closure, graph_metrics, validate_graph
from agentgen.schema import Edge

CASES = {
    c["id"]: c for c in json.loads(Path("tests/fixtures/reference_cases.json").read_text())["cases"]
}


def test_cycle_and_parallel_independent_vectors():
    bad = CASES["cycle_graph"]
    with pytest.raises(ValueError, match="cycle"):
        validate_graph(bad["nodes"], bad["edges"])
    case = CASES["parallel_dag"]["turn1"]
    graph = validate_graph([n["id"] for n in case["nodes"]], case["edges"])
    assert graph.roots == ("r1",)
    assert graph.sinks == ("r2",)
    metrics = graph_metrics([n["id"] for n in case["nodes"]], case["edges"])
    assert metrics["depth_nodes"] == 4
    assert metrics["max_level_width"] == 2
    assert metrics["branch_count"] == 1


def test_graph_rejects_dangling_duplicate_and_requires_boundary():
    with pytest.raises(ValueError, match="dangling"):
        validate_graph(["b"], [("a", "b")])
    with pytest.raises(ValueError, match="duplicate"):
        validate_graph(["a", "a"], [])
    with pytest.raises(ValueError, match="duplicate"):
        validate_graph(["a", "b"], [("a", "b"), ("a", "b")])
    graph = validate_graph(["b"], [("a", "b")], {"a"})
    assert graph.external_predecessors == ("a",)
    assert graph.topological_order == ("b",)


def test_context_edges_do_not_create_execution_dependency():
    graph = validate_graph(["a", "b"], [Edge(src="a", dst="b", type="context")])
    assert graph.roots == ("a", "b")
    assert dependency_closure(["b"], [Edge(src="a", dst="b")]) == {"a", "b"}

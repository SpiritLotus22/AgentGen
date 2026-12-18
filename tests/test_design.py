"""Finite design checks with hand-counted capacities and path identities."""

import json
import statistics

import pytest

from agentgen.api import (
    Artifact,
    Constraint,
    Corpus,
    CorpusData,
    SamplingUnit,
    TargetSpec,
    calibrate,
    compile_design,
    solve,
    sweep,
)
from agentgen.cli import main
from agentgen.errors import AgentGenError
from agentgen.schema import DatasetRevision, Request, Sequence, Session


def source(tmp_path, *, sessions=False, payload=False):
    d = CorpusData(
        datasets=[
            DatasetRevision(
                id="d",
                revision="v",
                adapter="fixture",
                adapter_version="1",
                source_url="synthetic:fixture",
                redistribution_allowed=True,
            )
        ]
    )
    for i in range(8):
        n = 100 if sessions else 10 + i
        d.requests.append(
            Request(
                id=f"r{i}",
                dataset_id="d",
                input_length=n,
                input_length_exact=True,
                output_length=5 + i,
                agent_id=f"a{i % 2}",
                session_id=f"s{i // 4}" if sessions else None,
                input_sequence_id=f"i{i}" if payload else None,
            )
        )
        if payload:
            d.sequences.append(
                Sequence(
                    id=f"i{i}",
                    dataset_id="d",
                    length=n,
                    representation="tokens",
                    tokens=[i] * n,
                    tokenizer="fixture",
                )
            )
    if sessions:
        d.sessions = [Session(id=f"s{i}", dataset_id="d") for i in range(2)]
    return [str(Corpus.write(tmp_path / "corpus", d).path)]


def test_bin_certificate_full_denominator_only():
    units = [SamplingUnit(str(i), [{"id": str(i), "x": i, "y": i}]) for i in range(20)]
    c = Constraint(
        feature="x",
        estimator="joint_histogram",
        target=[0.5, 0, 0, 0.5],
        options={"features": ["x", "y"], "edges": [[0, 19, 20], [0, 19, 20]]},
    )
    result = solve(units, TargetSpec(10, count_unit="request", constraints=[c]))
    assert result.status == "proven_infeasible"
    assert result.diagnostics["bin"] == [1, 1]
    assert result.diagnostics["required_at_least"] == 5
    assert result.diagnostics["capacity_at_most"] == 1
    replacement = TargetSpec(
        10, count_unit="request", constraints=[c], with_replacement=True, max_copies=5
    )
    assert solve(units, replacement).status == "satisfied"
    c.absolute_tolerance = 0.4
    assert solve(units, TargetSpec(10, count_unit="request", constraints=[c])).status == "satisfied"
    c.absolute_tolerance = 0
    c.min_coverage = 0.2
    for i in range(8):
        units[i].records[0]["x"] = None
    assert solve(units, TargetSpec(10, count_unit="request", constraints=[c])).status == "satisfied"


def test_conditional_histogram_and_atomic_session_denominator():
    c = Constraint(
        feature="x",
        estimator="histogram",
        condition={"y": 1},
        target=[0.5, 0.5],
        options={"edges": [0, 1, 2]},
    )
    rows = [{"id": str(i), "x": int(i == 1), "y": int(i < 2)} for i in range(8)]
    result = solve([SamplingUnit("s", rows)], TargetSpec(8, count_unit="request", constraints=[c]))
    assert result.status == "satisfied"


def test_compile_goal_and_conflicting_units():
    spec = compile_design(
        {
            "sources": ["unused"],
            "requests": 90,
            "session": {"mean_requests": 30},
            "input_length": {"p99.9": 55},
            "joint": {"isl_osl_correlation": {"target": -0.3, "absolute_tolerance": 0.01}},
        }
    )
    assert spec.target["sampling_unit"] == "session" and spec.target["count_unit"] == "request"
    assert spec.target["constraints"][0]["p"] == pytest.approx(0.999)
    assert spec.target["constraints"][-1]["unit"] == "session"
    for invalid in (
        {"sessions": 3},
        {"selection": {"count": 5}},
        {"input_length": {"median": 1}},
        {"prefix": {"shared_input_fraction": 0.5}},
        {"requests": True},
    ):
        with pytest.raises(ValueError):
            compile_design({"sources": ["unused"], "requests": 90, **invalid})


def test_project_shift_select_and_recheck(tmp_path):
    design = {
        "sources": source(tmp_path),
        "requests": 4,
        "input_length": {"mean": 112.5},
        "recipes": [[], [{"method": "length_shift", "input_delta": 100}]],
    }
    dry = calibrate(design, tmp_path / "dry", dry_run=True)
    assert dry["attempts"][1]["candidate_scope"]["planned_support"]["input_length"]["min"] == 110
    assert not (tmp_path / "dry").exists()
    r = calibrate(design, tmp_path / "artifact")
    assert [a["status"] for a in r["attempts"]] == ["proven_infeasible", "satisfied"]
    artifact = Artifact(r["artifact"])
    data = artifact.load()
    assert sum(x.planned_input_length for x in data.requests) == 450
    assert sum(x.input_length for x in data.requests) == 50
    assert all(x.provenance["planned_input_length"].state == "synthetic" for x in data.requests)
    data.requests[0].planned_input_length += 1
    assert artifact.validate_targets(data)["status"] == "violated"
    with pytest.raises(AgentGenError):
        calibrate(design, tmp_path / "artifact")


def test_known_payload_prefix_injection_and_length_safety(tmp_path):
    d = {
        "sources": source(tmp_path, payload=True),
        "requests": 8,
        "input_length": {"mean": 23.5},
        "recipes": [
            [
                {
                    "method": "inject_prefix",
                    "prefix": {
                        "id": "new",
                        "length": 10,
                        "representation": "tokens",
                        "tokens": [1] * 10,
                        "tokenizer": "fixture",
                    },
                }
            ]
        ],
    }
    assert calibrate(d, tmp_path / "inject")["status"] == "satisfied"
    d["recipes"] = [[{"method": "length_shift", "input_delta": 10}]]
    assert calibrate(d, tmp_path / "unsafe")["status"] == "invalid_spec"
    d["recipes"] = [[{"method": "output_resize", "length": 10}]]
    assert calibrate(d, tmp_path / "unknown")["status"] == "invalid_spec"


def test_symbolic_reuse_independent_path_counts_and_reload(tmp_path):
    # 2 sessions x 4 requests x 100 tokens. Two roots allow 80 cross-session
    # tokens while total shared tokens remain 400.
    d = {
        "sources": source(tmp_path, sessions=True),
        "sessions": 2,
        "session": {"mean_agents": 2, "mean_requests": 4},
        "prefix": {
            "mode": "synthetic_fixed_input",
            "shared_input_fraction": 0.5,
            "cross_session_share": 0.2,
            "absolute_tolerance": 0,
        },
        "execution": {"profiles": ["prefix_open_loop"]},
    }
    r = calibrate(d, tmp_path / "prefix")
    assert r["status"] == "satisfied"
    artifact = Artifact(r["artifact"])
    data = artifact.load()
    global_ids = set()
    session_ids = set()
    sequences = {s.id: s for s in data.sequences}
    for request in data.requests:
        path = []
        seq = sequences[request.input_sequence_id]
        for b in seq.blocks:
            path.append(b.identity)
            for j in range(b.token_count):
                global_ids.add((tuple(path), j))
                session_ids.add((request.session_id, tuple(path), j))
        assert seq.length == 100
    assert len(global_ids) == 400 and len(session_ids) == 480
    assert artifact.validate_targets()["prefix_design"]["runtime_cache_hit"] == "unknown"
    data.sequences[0].blocks[0].identity = "changed"
    assert artifact.validate_targets(data)["status"] == "violated"
    d["prefix"]["shared_input_fraction"] = 1
    assert calibrate(d, tmp_path / "miss")["status"] == "search_exhausted"
    assert not (tmp_path / "miss").exists()
    d["execution"]["context_policy"] = "live_output"
    assert calibrate(d, tmp_path / "live")["status"] == "invalid_spec"


@pytest.mark.parametrize("mode", ["marginals", "joint"])
def test_preservation_fixed_reference_across_disjoint_sets(mode, tmp_path):
    d = {
        "sources": source(tmp_path),
        "requests": 4,
        "preserve": {
            "mode": mode,
            "input_edges": [0, 14, 100],
            "output_edges": [0, 9, 100],
            "absolute_tolerance": 0,
        },
    }
    r = sweep({"base": d, "replicates": 3, "selection_mode": "disjoint"}, tmp_path / "run")
    assert [x["status"] for x in r["points"]] == ["satisfied", "satisfied", "unavailable"]
    assert r["status"] == "partial" and r["shortlist"] == [0, 1]
    assert r["pairs"][0]["common_source_requests"] == 0
    assert r["pairs"][0]["same_driver_and_start_multiset"]
    for index in (0, 1):
        a = Artifact(tmp_path / "run" / f"point-{index:04d}")
        assert a.validate_targets()["effective_target_validation"]["status"] == "satisfied"
        assert sum(r.input_length >= 14 for r in a.load().requests) == 2
    d["preserve"]["input_edges"] = [0, 11]
    assert calibrate(d, tmp_path / "outside")["status"] == "invalid_spec"


def test_sweep_cli_fixed_and_partial(tmp_path, capsys):
    cfg = {
        "base": {
            "sources": source(tmp_path),
            "requests": 4,
            "input_length": {"mean": 13.5},
            "arrival": {"process": "poisson", "rate": 1, "seed": 7},
        },
        "grid": {"arrival.rate": [1, 2], "input_length.mean": [13.5, 100]},
        "selection_mode": "fixed",
        "maximize": "input_ks",
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    assert main(["sweep", str(path), str(tmp_path / "family")]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads((tmp_path / "family" / "sweep.json").read_text())
    assert report["shortlist"] == [0, 2]
    assert (
        report["pairs"][0]["input_ks"] == 0
        and not report["pairs"][0]["same_driver_and_start_multiset"]
    )
    assert report["points"][1]["status"] == "violated"
    cfg["max_points"] = 3
    with pytest.raises(AgentGenError):
        sweep(cfg, tmp_path / "excess")


def test_correlation_moment_guidance_matches_independent_recompute():
    rows = [{"id": str(i), "x": i % 10, "y": i // 10} for i in range(100)]
    units = [SamplingUnit(x["id"], [x]) for x in rows]
    c = Constraint(
        feature="x",
        estimator="pearson",
        target=-0.35,
        absolute_tolerance=0.08,
        options={"features": ["x", "y"]},
    )
    result = solve(units, TargetSpec(50, count_unit="request", constraints=[c], seed=901))
    assert result.status == "satisfied" and result.diagnostics["pearson_moment_trials"] > 0
    selected = [r for r in rows if r["id"] in result.counts]
    assert (
        -0.43
        <= statistics.correlation([r["x"] for r in selected], [r["y"] for r in selected])
        <= -0.27
    )


def test_discrete_quantile_gap_and_reservoir_downgrade(tmp_path):
    d = {
        "sources": source(tmp_path),
        "target": {
            "count": 3,
            "constraints": [
                {"feature": "input_length", "estimator": "quantile", "p": 0.99, "target": 13.5}
            ],
        },
    }
    from agentgen.api import construct

    x = construct(d, tmp_path / "full")
    assert x["status"] == "proven_infeasible"
    assert x["selection_result"]["diagnostics"]["nearest_above"] == 14
    d.update(max_metadata_requests=2, candidate_limit=5)
    assert construct(d, tmp_path / "bounded")["status"] == "search_exhausted"


def test_length_map_half_up_and_originals(tmp_path):
    d = {
        "sources": source(tmp_path),
        "requests": 8,
        "recipes": [
            [
                {
                    "method": "length_map",
                    "side": "input",
                    "quantum": 10,
                    "knots": [[10, 100], [14, 120], [17, 150]],
                }
            ]
        ],
    }
    result = calibrate(d, tmp_path / "counterfactual")
    data = Artifact(result["artifact"]).load()
    observed = sorted((r.input_length, r.planned_input_length) for r in data.requests)
    assert observed == list(zip(range(10, 18), [100, 110, 110, 120, 120, 130, 140, 150]))
    d["recipes"][0][0]["knots"] = [[11, 100], [17, 150]]
    assert calibrate(d, tmp_path / "out")["status"] == "invalid_spec"


def test_calibrate_cli_and_repeated_realization(tmp_path, capsys):
    d = {"sources": source(tmp_path), "requests": 4, "selection": {"seed": 5}}
    cfg = tmp_path / "design.json"
    cfg.write_text(json.dumps(d))
    assert main(["calibrate", str(cfg), str(tmp_path / "first")]) == 0
    first = json.loads(capsys.readouterr().out)
    assert calibrate(d, tmp_path / "second")["semantic_hash"] == first["semantic_hash"]


def test_sweep_one_axis_drift_and_failure_isolation(tmp_path):
    d = {"sources": source(tmp_path), "requests": 4, "input_length": {"mean": 13.5}}
    cfg = {"base": d, "grid": {"input_length.mean": [11.5, 13.5, 40]}}
    r = sweep(cfg, tmp_path / "scan")
    assert r["status"] == "partial"
    contrast = r["one_axis_comparisons"]["input_length.mean"]
    assert contrast["contrasts"] == contrast["same_external_times"] == 1
    assert contrast["max_abs_metric_change"]["input_length_mean"] == 2
    assert r["points"][2]["status"] == "proven_infeasible"


def test_failed_pearson_band_never_certifies_infeasibility():
    rows = [SamplingUnit(str(i), [{"x": i, "y": i}]) for i in range(20)]
    c = Constraint(feature="x", estimator="pearson", target=-1, options={"features": ["x", "y"]})
    result = solve(rows, TargetSpec(10, count_unit="request", constraints=[c], candidate_budget=1))
    assert result.status == "search_exhausted"
    assert result.diagnostics["reason"] == "candidate_budget"


def test_sweep_invalid_design_value_keeps_both_valid_neighbors(tmp_path):
    base = {"sources": source(tmp_path), "requests": 4}
    result = sweep({"base": base, "grid": {"requests": [2, 0, 1]}}, tmp_path / "grid")
    assert result["status"] == "partial"
    assert [p["status"] for p in result["points"]] == ["satisfied", "invalid_spec", "satisfied"]
    assert [(p["left"], p["right"]) for p in result["pairs"]] == [(0, 2)]


def test_sweep_unknown_selection_option_does_not_abort_later_points(tmp_path):
    base = {"sources": source(tmp_path), "requests": 2, "selection": {}}
    config = {"base": base, "grid": {"selection": [{"typo": True}, {"seed": 4}]}}
    result = sweep(config, tmp_path / "grid")
    assert [p["status"] for p in result["points"]] == ["invalid_spec", "satisfied"]

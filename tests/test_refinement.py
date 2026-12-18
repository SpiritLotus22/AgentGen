"""Independent checks for the feasible selection and whole-unit refinement."""

import json
from itertools import combinations_with_replacement, product

import pytest
from pydantic import ValidationError

from agentgen.api import (
    Artifact,
    Constraint,
    Corpus,
    CorpusData,
    Design,
    Refine,
    SamplingUnit,
    TargetSpec,
    WorkloadSpec,
    compile_design,
    construct,
    explain,
    fidelity_report,
    generate,
    validate_selection,
)
from agentgen.cli import main
from agentgen.errors import AgentGenError
from agentgen.refinement import (
    OBJECTIVES,
    _Marginal,
    _population,
    refine_selection,
    verify_refinement,
)
from agentgen.schema import DatasetRevision, Request, TimeInfo


def corpus(tmp_path, *, missing=False, mixed=False, clock=False):
    source = DatasetRevision(
        id="fixture",
        revision="v",
        adapter="test",
        adapter_version="1",
        source_url="urn:synthetic",
        redistribution_allowed=True,
    )
    rows = [
        Request(
            id=f"r{i}",
            dataset_id="fixture",
            input_length=2 * i + 1,
            output_length=None if missing and i == 2 else (i * 5) % 13 + 1,
            output_length_semantics="generated_source_tokens",
            tokenizer="b" if mixed and i == 2 else "a",
            observed_arrival_us=(i // 2) ** 2 + 10,
            time_info=TimeInfo(clock_domain="z" if clock and i == 2 else "shared"),
        )
        for i in range(12)
    ]
    return Corpus.write(tmp_path / "source", CorpusData(datasets=[source], requests=rows)).path


def config(src):
    return {
        "sources": [str(src)],
        "target": {"count": 6, "min_unique": 6, "seed": 9},
        "arrival": {"process": "recorded", "alignment": "zero"},
        "refine": {"metrics": sorted(OBJECTIVES), "budget": 80},
    }


def test_distances_against_literal_empirical_distributions():
    samples = [x for n in (1, 2, 3, 4) for x in combinations_with_replacement([0, 1, 8], n)]
    for a, b in product(samples, repeat=2):
        x = [v for v in a for _ in b]
        y = [v for v in b for _ in a]
        got = _Marginal(a).distances(b, ["ks", "w1", "mean", "p95", "p99", "p999"])
        assert got["ks"] == max(
            abs(sum(k <= v for k in x) - sum(k <= v for k in y)) for v in set(x + y)
        ) / len(x)
        assert got["w1"] == sum(abs(i - j) for i, j in zip(x, y, strict=True)) / len(x)
        assert got["mean"] == abs(sum(x) - sum(y)) / len(x)
        assert got["p99"] == abs(max(a) - max(b))
    huge = 2**54
    assert _Marginal([huge]).distances([huge + 1], ["ks", "w1", "mean"]) == {
        "ks": 1,
        "w1": 1,
        "mean": 1,
    }


def test_matches_published_fidelity_and_repeats(tmp_path):
    src = corpus(tmp_path)
    cfg = config(src)
    normal = {k: v for k, v in cfg.items() if k != "refine"}
    assert "refine" not in WorkloadSpec.model_validate(normal).model_dump()
    base = generate(normal, tmp_path / "base")
    result = generate(cfg, tmp_path / "one")
    repeat = generate(cfg, tmp_path / "two")
    assert result["status"] == "satisfied"
    assert result["semantic_hash"] == repeat["semantic_hash"]
    diag = result["selection_result"]["diagnostics"]["refinement"]
    assert diag["baseline_counts"] == base["selection_result"]["counts"]
    assert sum(diag["outcomes"].values()) == diag["tried"] <= 80
    assert diag["materialized_check"] == "passed"
    for which, path in (("before", "base"), ("after", "one")):
        metrics = fidelity_report(src, tmp_path / path)["metrics"]
        assert set(diag[which]) == OBJECTIVES
        for key in OBJECTIVES:
            assert diag[which][key] == pytest.approx(abs(metrics[key]["delta"]), abs=1e-14)
            assert diag["after"][key] <= diag["before"][key]
    artifact = Artifact(tmp_path / "one")
    assert artifact.validate_targets()["status"] == "satisfied"
    assert artifact.manifest["plan"]["selection_solver"]["refinement"] == diag
    assert len(set(result["selection_result"]["counts"])) == 6


def units():
    return [SamplingUnit(str(i), [{"id": str(i), "input_length": i}]) for i in (1, 2, 3, 4, 5)]


def test_single_swap_hits_known_optimum_and_no_gain_keeps_baseline():
    target = TargetSpec(count=1)
    policy = Refine(metrics=["input_length.mean"], budget=100)
    data = units()
    original = validate_selection(data, {"1": 1}, target)
    best, _ = refine_selection(data, target, original, policy)
    assert best.counts == {"3": 1}
    diag = best.diagnostics["refinement"]
    assert diag["status"] == "improved" and diag["final_score"] == 0
    unchanged, _ = refine_selection(
        data, target, validate_selection(data, {"3": 1}, target), policy
    )
    assert unchanged.counts == best.counts
    assert unchanged.diagnostics["refinement"]["status"] == "unchanged"
    assert unchanged.diagnostics["refinement"]["tried"] == 0


@pytest.mark.parametrize("hard", [True, False])
def test_preexisting_constraint_blocks_better_marginal(hard):
    target = TargetSpec(
        count=1,
        constraints=[Constraint(feature="input_length", estimator="mean", target=1, hard=hard)],
    )
    data = units()
    selected = validate_selection(data, {"1": 1}, target)
    best, _ = refine_selection(
        data, target, selected, Refine(metrics=["input_length.mean"], budget=60)
    )
    assert best.counts == {"1": 1}
    assert (
        best.diagnostics["refinement"]["outcomes"]["constraints" if hard else "soft_regression"] > 0
    )


def test_zero_drift_cannot_be_traded_away():
    data = units()
    for u in data:
        u.records[0]["output_length"] = 5 if u.id == "1" else 2 if u.id in ("2", "3") else 8
    target = TargetSpec(count=1)
    selected = validate_selection(data, {"1": 1}, target)
    best, _ = refine_selection(
        data,
        target,
        selected,
        Refine(metrics=["input_length.mean", "output_length.mean"], budget=60),
    )
    assert best.counts == {"1": 1}
    assert best.diagnostics["refinement"]["after"] == {
        "input_length.mean": 2,
        "output_length.mean": 0,
    }


def test_shared_requests_count_once_in_reference():
    a, b = units()[:2]
    window = SamplingUnit("w", a.records + b.records)
    assert len(_population([a, b, window])) == 2


def test_session_exchange_and_multiplicity_limits():
    data = [
        SamplingUnit(str(i), [{"id": f"{i}-{j}", "input_length": i} for j in range(2)])
        for i in (1, 2, 3)
    ]
    target = TargetSpec(
        count=4,
        sampling_unit="session",
        count_unit="request",
        with_replacement=True,
        max_copies=1,
        min_unique=2,
    )
    selected = validate_selection(data, {"1": 1, "2": 1}, target)
    assert selected.status == "satisfied"
    best, _ = refine_selection(
        data, target, selected, Refine(metrics=["input_length.mean"], budget=100)
    )
    assert best.counts == {"1": 1, "3": 1}


def test_recomputed_on_final_timestamps_and_values():
    data = units()
    for i, u in enumerate(data):
        u.records[0]["observed_arrival_us"] = i
    target = TargetSpec(count=2)
    best, objectives = refine_selection(
        data,
        target,
        validate_selection(data, {"1": 1, "2": 1}, target),
        Refine(metrics=["interarrival_us.mean"], budget=1),
    )
    final = CorpusData(requests=[Request(id="a"), Request(id="b")])
    with pytest.raises(AgentGenError, match="materialized"):
        verify_refinement(final, {"a": 0, "b": 2}, objectives, best.diagnostics["refinement"])


@pytest.mark.parametrize(
    "field,value",
    [
        ("budget", 0),
        ("budget", True),
        ("budget", 10001),
        ("metrics", []),
        ("metrics", ["joint.typo"]),
        ("metrics", ["joint.tv", "joint.tv"]),
        ("metrics", ["prefix.peak_tokens"]),
    ],
)
def test_invalid_configuration(field, value):
    with pytest.raises(ValidationError):
        Refine.model_validate({"metrics": ["source.tv"], field: value})


@pytest.mark.parametrize("option", ["missing", "mixed", "clock", "reservoir"])
def test_incomplete_or_incompatible_inputs_are_not_accepted(tmp_path, option):
    cfg = config(corpus(tmp_path, **({option: True} if option != "reservoir" else {})))
    if option == "reservoir":
        cfg.update(max_metadata_requests=5, candidate_limit=7)
    assert explain(cfg)["status"] == "unavailable"
    with pytest.raises(AgentGenError) as exc:
        generate(cfg, tmp_path / "out")
    assert exc.value.status == "unavailable" and not (tmp_path / "out").exists()


def test_failure_status_for_infeasible_and_undefined(tmp_path):
    cfg = config(corpus(tmp_path))
    cfg["target"].update(count=20, min_unique=20)
    result = generate(cfg, tmp_path / "impossible")
    assert result["status"] == "proven_infeasible" and not (tmp_path / "impossible").exists()
    cfg["target"].update(count=1, min_unique=1)
    with pytest.raises(AgentGenError, match="undefined"):
        generate(cfg, tmp_path / "undefined")
    assert not (tmp_path / "undefined").exists()


@pytest.mark.parametrize(
    ("field", "value"),
    [("base", "unrelated"), ("relative", True), ("event_semantics", "completion")],
)
def test_recorded_refinement_needs_compatible_clocks(tmp_path, field, value):
    data = Corpus(corpus(tmp_path)).load()
    setattr(data.requests[0].time_info, field, value)
    source = Corpus.write(tmp_path / "mixed", data)
    with pytest.raises(AgentGenError) as exc:
        generate(config(source.path), tmp_path / "out")
    assert exc.value.status == "unavailable"
    assert not (tmp_path / "out").exists()


def test_design_and_cli_summary(tmp_path, capsys):
    src = corpus(tmp_path)
    design = Design(
        sources=[str(src)], requests=4, refine=Refine(metrics=["input_length.w1"], budget=30)
    )
    assert compile_design(design).refine == design.refine
    path = tmp_path / "config.json"
    path.write_text(design.model_dump_json())
    out = tmp_path / "result"
    args = ["generate", str(path), str(out), "--summary"]
    assert main([*args, "--dry-run"]) == 0
    planned = json.loads(capsys.readouterr().out)
    assert planned["attempts"][0]["refinement"]["requests"] == 12 and not out.exists()
    assert main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["attempts"][0]["refinement"]["materialized_check"] == "passed"
    assert main(args) == 2


def test_unsupported_policies_reject_before_selection(tmp_path):
    cfg = config(corpus(tmp_path))
    for update in [
        {"sampling_method": "random"},
        {"allow_approximate": True},
        {"transforms": [{"method": "output_resize", "length": 2}]},
        {"arrival": {"process": "poisson"}},
        {"arrival": {"process": "recorded", "recorded_us": [1, 2, 3]}},
    ]:
        with pytest.raises(AgentGenError):
            generate({**cfg, **update}, tmp_path / "out")
    with pytest.raises(AgentGenError, match="frozen"):
        construct(cfg, tmp_path / "out", frozen={"r1": 1})


def test_soft_histogram_does_not_trade_violations_between_bins():
    data = units()
    # Moving mass from bin 1 to 2 keeps the maximum deviation at one,
    # but worsens the second bin. Only bin 2 would improve the mean.
    target = TargetSpec(
        count=1,
        constraints=[
            Constraint(
                feature="input_length",
                estimator="histogram",
                options={"edges": [0, 2, 5, 6]},
                target=[0, 0, 1],
                hard=False,
            )
        ],
    )
    selected = validate_selection(data, {"1": 1}, target)
    best, _ = refine_selection(
        data, target, selected, Refine(metrics=["input_length.mean"], budget=50)
    )
    assert best.counts == {"1": 1}
    assert best.diagnostics["refinement"]["outcomes"]["soft_regression"] > 0


def test_reference_scope_tracks_filter_and_excludes_other_rows(tmp_path):
    src = corpus(tmp_path)
    cfg = config(src)
    cfg["filters"] = {"input_length": [1, 3, 5, 7, 9, 11]}
    cfg["refine"] = {"metrics": ["input_length.ks", "input_length.p99"]}
    out = generate(cfg, tmp_path / "sample")
    assert out["candidate_scope"]["refinement"]["requests"] == 6
    diag = out["selection_result"]["diagnostics"]["refinement"]
    assert diag["before"] == diag["after"] == {"input_length.ks": 0, "input_length.p99": 0}
    assert diag["stop"] == "zero_drift"

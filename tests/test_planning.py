import json
from itertools import combinations

import pytest

from agentgen.api import Artifact, Corpus, CorpusData, catalog, explain, generate
from agentgen.cli import main
from agentgen.errors import AgentGenError
from agentgen.schema import DatasetRevision, Provenance, Request, Sequence


@pytest.fixture
def data(tmp_path):
    dataset = DatasetRevision(
        id="d", revision="1", adapter="test", adapter_version="1", source_url="test"
    )
    requests = [
        Request(id=f"r{i}", dataset_id="d", input_length=x, output_length=10, task="chat")
        for i, x in enumerate([1, 3, 5, 100])
    ]
    requests[0].input_sequence_id = "s"
    requests[0].observed_arrival_us = 0
    requests[1].input_sequence_id = "t"
    requests[1].task = "rag"
    seqs = [
        Sequence(
            id="s",
            dataset_id="d",
            representation="text",
            text="private",
            provenance={"text": Provenance(state="observed")},
        ),
        Sequence(
            id="t",
            dataset_id="d",
            representation="tokens",
            tokens=[0, 1, 2],
            length=3,
            tokenizer="fixture",
        ),
    ]
    return str(
        Corpus.write(
            tmp_path / "c", CorpusData(datasets=[dataset], requests=requests, sequences=seqs)
        ).path
    )


def test_same_request_coverage_and_missing_fields(data, tmp_path, capsys):
    assert catalog(tmp_path, has=["text", "prefix"])["matching_requests"] == 0
    assert catalog(tmp_path, has=["text"], min_context=2)["matching_requests"] == 0
    assert catalog(tmp_path, has=["text", "arrival"], scenario="chat")["matching_requests"] == 1
    assert catalog(tmp_path, has=["prefix"], scenario="rag")["matching_requests"] == 1
    assert catalog(tmp_path, has=["agent"])["matching_requests"] == 0
    assert (
        main(
            [
                "catalog",
                "--data-dir",
                str(tmp_path),
                "--has",
                "text",
                "--has",
                "arrival",
                "--details",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["corpora"][0]["path"] == data
    assert result["corpora"][0]["source"] is None
    assert result["sources"][0]["coverage"]["tokens"] == 1
    assert "private" not in json.dumps(result)
    with pytest.raises(AgentGenError):
        catalog(tmp_path, has=["unknown"])
    with pytest.raises(AgentGenError):
        catalog(tmp_path, min_context=True)


def test_explain_exact_mean_extremes_and_no_search(data, tmp_path, monkeypatch):
    from agentgen import construction

    monkeypatch.setattr(construction, "solve", lambda *args: pytest.fail("planner ran solver"))
    before = set(tmp_path.iterdir())
    for n in (1, 2, 3, 4):
        means = [sum(x) / n for x in combinations([1, 3, 5, 100], n)]
        for goal in [min(means), max(means), max(means) + 1]:
            report = explain({"sources": [data], "requests": n, "input_length": {"mean": goal}})
            check = report["attempts"][0]["constraints"][0]
            if goal <= 100:
                assert check["finite_mean_bounds"] == [min(means), max(means)]
            assert report["status"] == ("planned" if goal <= max(means) else "proven_infeasible")
    assert set(tmp_path.iterdir()) == before


def test_planner_distinguishes_candidate_population(data):
    target = {
        "count": 5,
        "constraints": [{"feature": "input_length", "estimator": "mean", "target": 101}],
    }
    spec = {"sources": [data], "target": target}
    full = explain(spec)
    assert full["status"] == "proven_infeasible"
    assert full["attempts"][0]["candidate_obstacles"][0]["capacity_at_most"] == 4
    sample = explain({**spec, "max_metadata_requests": 2, "candidate_limit": 1})
    assert sample["status"] == "unavailable"
    assert not sample["attempts"][0]["candidate_scope"]["complete_search_population"]
    assert (
        explain({**spec, "transforms": [{"method": "time", "scale": 1}]})["status"] == "unavailable"
    )
    target.update(with_replacement=True)
    target["constraints"][0]["hard"] = False
    assert explain(spec)["status"] == "planned"


def test_conditions_missing_quantile_and_counts(data):
    design = {"sources": [data], "requests": 2}
    assert explain({**design, "filters": {"model": "missing"}})["status"] == "unavailable"
    assert explain({**design, "input_length": {"p90": 4}})["status"] == "proven_infeasible"
    c = {"feature": "input_length", "estimator": "mean", "target": 3, "condition": {"task": "rag"}}
    attempt = explain({**design, "constraints": [c]})["attempts"][0]
    assert attempt["constraints"][0]["valid"] == 1
    assert "finite_mean_bounds" not in attempt["constraints"][0]
    assert (
        explain({**design, "constraints": [{**c, "allowed_provenance": ["observed"]}]})["status"]
        == "unavailable"
    )
    assert (
        explain(
            {**design, "requests": 8, "selection": {"with_replacement": True, "max_copies": 2}}
        )["status"]
        == "planned"
    )


def test_explain_and_generate_design_seed(tmp_path, capsys):
    from agentgen.api import ingest

    path = tmp_path / "source.csv"
    path.write_text("TIMESTAMP,ContextTokens,GeneratedTokens\n2024-01-01T00:00:00,2,4\n")
    source = ingest("azure", path, tmp_path / "azure", source_revision="v")
    spec = {
        "sources": [str(source.path)],
        "requests": 1,
        "input_length": {"mean": 12},
        "recipes": [[], [{"method": "length_shift", "input_delta": 10}]],
    }
    plan = explain(spec)
    assert [p["status"] for p in plan["attempts"]] == ["proven_infeasible", "planned"]
    assert plan["status"] == "planned"
    config = tmp_path / "test.json"
    config.write_text(json.dumps(spec))
    assert main(["generate", str(config), str(tmp_path / "out"), "--seed", "19"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "satisfied"
    recipe = Artifact(tmp_path / "out").manifest["plan"]["spec"]
    assert recipe["target"]["seed"] == recipe["arrival"]["seed"] == 19
    assert generate(spec, tmp_path / "dry", dry_run=True)["status"] == "planned"
    assert not (tmp_path / "dry").exists()
    assert "selection" not in spec
    config.write_text(json.dumps({**spec, "recipes": [[]]}))
    assert main(["explain", str(config)]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "proven_infeasible"


def test_revision_bound_index_matches_direct_scan(data, tmp_path):
    import shutil

    import pyarrow.parquet as pq

    index = tmp_path / "index"
    options = {"min_context": 2, "has": ["tokens", "prefix"], "scenario": "rag", "details": True}
    direct = catalog(tmp_path, **options)
    built = catalog(tmp_path, index=index, **options)
    assert built.pop("index")["built"] is True
    assert built == {k: v for k, v in direct.items() if k != "index"}
    assert not (
        {"id", "source_id", "text_content", "input_ids", "payload_ref"}
        & set(pq.read_schema(index / "coverage.parquet").names)
    )
    assert catalog(tmp_path, index=index, has=["text"])["matching_requests"] == 1
    shutil.copytree(data, tmp_path / "copy")
    result = catalog(tmp_path, index=index, **options)
    assert result["matching_requests"] == 2 and result["matching_corpora"] == 2
    assert result["index"]["built"] is False
    with (index / "coverage.parquet").open("ab") as f:
        f.write(b"invalid")
    with pytest.raises(AgentGenError, match="stale or corrupt"):
        catalog(tmp_path, index=index)


def test_index_never_ignores_new_revision(data, tmp_path):
    index = tmp_path / "index"
    catalog(tmp_path, index=index)
    new = Corpus(data).load()
    new.requests[2].input_length = 6
    Corpus.write(tmp_path / "new", new)
    with pytest.raises(AgentGenError, match="stale or corrupt"):
        catalog(tmp_path, index=index)


def test_incompatible_intervals_require_identical_populations(data):
    a = {"name": "a", "feature": "input_length", "estimator": "mean", "target": 4}
    b = {**a, "name": "b", "target": 6}

    def plan(right):
        return explain({"sources": [data], "requests": 2, "constraints": [a, right]})

    report = plan(b)
    assert report["status"] == "proven_infeasible"
    assert report["attempts"][0]["candidate_obstacles"][0]["constraints"] == ["a", "b"]
    assert plan({**b, "hard": False})["status"] == "planned"
    assert plan({**b, "condition": {"task": "chat"}})["status"] == "planned"
    assert plan({**b, "absolute_tolerance": 2})["status"] == "planned"


def test_mixed_directory_recognizes_real_exports_but_rejects_corruption(data, tmp_path):

    artifact = Artifact.write(
        tmp_path / "artifact",
        Corpus(data).load(),
        sources=[Corpus(data)],
        starts={f"r{i}": i for i in range(4)},
    )
    assert catalog(tmp_path)["matching_requests"] == 4
    manifest = artifact.path / "manifest.json"
    report = json.loads(manifest.read_text())
    report["manifest_hash"] = "wrong"
    manifest.write_text(json.dumps(report))
    with pytest.raises(AgentGenError, match="invalid corpus manifest"):
        catalog(tmp_path)

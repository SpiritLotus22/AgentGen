"""Selection identity and distribution semantics across construction and plotting."""

import json
import subprocess
import sys

import pytest

from agentgen.artifact import Artifact
from agentgen.construction import construct
from agentgen.corpus import Corpus
from agentgen.errors import AgentGenError
from agentgen.exploration import selection_report
from agentgen.schema import Block, CorpusData, DatasetRevision, Request, Sequence


def source(tmp_path):
    data = CorpusData(
        datasets=[
            DatasetRevision(
                id="d",
                revision="fixture-1",
                adapter="test",
                adapter_version="1",
                source_url="fixture",
                license="CC0",
                redistribution_allowed=True,
            )
        ],
        sequences=[
            Sequence(
                id=f"q{i}",
                length=x,
                blocks=[
                    Block(identity=f"b{i}", namespace="fixture", token_count=x, scope="global")
                ],
            )
            for i, x in enumerate([2, 4, 6])
        ],
        requests=[
            Request(
                id=f"r{i}",
                dataset_id="d",
                input_length=x,
                output_length=1,
                input_sequence_id=f"q{i}",
                observed_arrival_us=i,
            )
            for i, x in enumerate([2, 4, 6])
        ],
    )
    return Corpus.write(tmp_path / "source", data)


def make(tmp_path, *, transforms=(), count=2):
    corpus = source(tmp_path)
    spec = {
        "sources": [str(corpus.path)],
        "kind": "portable",
        "target": {"count": count, "seed": 9, "with_replacement": False},
        "arrival": {"process": "poisson", "rate": 2},
        "transforms": list(transforms),
    }
    result = construct(spec, tmp_path / "artifact")
    assert result["status"] == "satisfied"
    return corpus, Artifact(result["artifact"])


def test_actual_pool_selection_and_transform_are_separate(tmp_path):
    transform = {
        "method": "inject_prefix",
        "prefix": {
            "id": "extra",
            "length": 3,
            "blocks": [{"identity": "shared", "namespace": "injected", "token_count": 3}],
        },
    }
    _, artifact = make(tmp_path, transforms=[transform])
    report = selection_report(artifact, capacities=[0, 1, 2, 8])
    assert artifact.manifest["plan"]["candidate_pool"]["sources"][0]["request_ids"] == [
        "r0",
        "r1",
        "r2",
    ]
    before = report["layers"][1]["rows"]
    final = report["layers"][2]["rows"]
    assert sorted(r["input_length"] for r in final) == sorted(r["input_length"] + 3 for r in before)
    assert sum(r["selected_count"] for r in report["layers"][0]["rows"]) == 2
    assert report["counts"]["selected_unique_source_requests"] == 2
    assert report["cache_layers"][2]["prefix_lcp"] == [0, 3]
    assert report["cache_layers"][2]["capacities"]["0"]["miss_ratio"] == 1


def test_background_cap_does_not_drop_selected_rows_or_claim_cache_population(tmp_path):
    _, artifact = make(tmp_path, count=1)
    report = selection_report(artifact, max_rows=1)
    assert len(report["layers"][0]["rows"]) == 1
    assert len(report["layers"][1]["rows"]) == len(report["layers"][2]["rows"]) == 1
    assert report["candidate_scope"]["populations"][0]["eligible_requests"] == 3
    assert report["cache_layers"][0]["status"] == "unavailable"


def test_legacy_artifact_labels_source_background_without_rerunning_sampler(tmp_path):
    _, artifact = make(tmp_path)
    plan = {k: v for k, v in artifact.manifest["plan"].items() if k != "candidate_pool"}
    legacy = Artifact.write(
        tmp_path / "legacy",
        artifact.load(),
        kind="portable",
        plan=plan,
        starts=artifact.manifest["starts"],
        selection=artifact.manifest["selection"],
    )
    report = selection_report(legacy, prefix=False)
    assert report["candidate_scope"]["kind"] == "source_background_not_saved_candidates"
    assert report["layers"][0]["label"] == "Source background"


def test_missing_source_keeps_unknown_original_occurrences(tmp_path):
    corpus, artifact = make(tmp_path)
    corpus.path.rename(tmp_path / "moved-source")
    report = selection_report(artifact, prefix=False)
    assert report["counts"]["source_occurrences_available"] == 0
    assert len(report["layers"][1]["rows"]) == 2
    assert all(row["input_length"] is None for row in report["layers"][1]["rows"])
    assert len(report["layers"][2]["rows"]) == 2
    restored = selection_report(artifact, sources=[tmp_path / "moved-source"], prefix=False)
    assert restored["counts"]["source_occurrences_available"] == 2


@pytest.mark.parametrize(
    "option,value",
    [
        ("max_rows", 0),
        ("max_rows", True),
        ("max_prefix_blocks", 0),
        ("capacities", [-1]),
        ("capacities", [1.5]),
    ],
)
def test_invalid_visualization_budget_rejected(tmp_path, option, value):
    _, artifact = make(tmp_path)
    with pytest.raises(AgentGenError):
        selection_report(artifact, **{option: value})


def test_visualize_cli_writes_figure_and_auditable_membership(tmp_path):
    pytest.importorskip("matplotlib")
    _, artifact = make(tmp_path)
    path = tmp_path / "selection.svg"
    process = subprocess.run(
        [sys.executable, "-m", "agentgen", "visualize", str(artifact.path), str(path)],
        check=False,
        text=True,
        capture_output=True,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    assert json.loads(process.stdout)["status"] == "satisfied"
    report = json.loads(path.with_suffix(".svg.json").read_text())["report"]
    assert len(report["membership"]) == 2
    assert path.read_text().startswith("<?xml")


def test_repeated_source_occurrences_keep_unique_background_and_cold_access(tmp_path):
    corpus = source(tmp_path)
    spec = {
        "sources": [str(corpus.path)],
        "filters": {"id": "r0"},
        "kind": "portable",
        "target": {"count": 2, "seed": 9, "with_replacement": True},
        "arrival": {"process": "poisson", "rate": 2},
    }
    made = construct(spec, tmp_path / "copies")
    assert made["status"] == "satisfied"
    report = selection_report(made["artifact"], capacities=[0, 1])
    assert report["counts"]["background_rows"] == 1
    assert report["counts"]["selected_unique_source_requests"] == 1
    assert [r["input_length"] for r in report["layers"][1]["rows"]] == [2, 2]
    assert report["cache_layers"][2]["prefix_lcp"] == [0, 2]
    assert report["cache_layers"][2]["reuse_distance"] == [None, 0]
    assert report["cache_layers"][2]["capacities"]["1"]["miss_ratio"] == 0.5


def test_generate_cli_opt_in_figure_and_dry_run(tmp_path):
    pytest.importorskip("matplotlib")
    corpus = source(tmp_path)
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "sources": [str(corpus.path)],
                "target": {"count": 1},
                "arrival": {"process": "poisson", "rate": 1},
            }
        )
    )
    figure = tmp_path / "generated.png"
    command = [
        sys.executable,
        "-m",
        "agentgen",
        "generate",
        str(config),
        str(tmp_path / "generated"),
        "--figure",
        str(figure),
    ]
    dry = subprocess.run([*command, "--dry-run"], check=False, text=True, capture_output=True)
    assert dry.returncode == 0 and not figure.exists()
    actual = subprocess.run(command, check=False, text=True, capture_output=True)
    assert actual.returncode == 0, actual.stdout + actual.stderr
    assert figure.is_file()
    assert json.loads(actual.stdout)["figure"]["path"] == str(figure)

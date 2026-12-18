import json
import os
import subprocess
import sys

import pytest


def invoke(*args, env=None):
    result = subprocess.run(
        [sys.executable, "-m", "agentgen", *map(str, args)],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert result.stdout.strip(), result.stderr
    return result, json.loads(result.stdout)


@pytest.fixture
def imported(tmp_path):
    raw = tmp_path / "fixture.csv"
    raw.write_text(
        "TIMESTAMP,ContextTokens,GeneratedTokens\n"
        + "".join(f"2024-01-01 00:00:0{i}.000000,{100 + 10 * i},{20 + i}\n" for i in range(5))
    )
    corpus = tmp_path / "corpus"
    process, report = invoke(
        "import", "azure", raw, corpus, "--revision", "synthetic-cli-fixture-v1"
    )
    assert process.returncode == 0 and report["counts"]["requests"] == 5
    spec = {
        "sources": [str(corpus)],
        "target": {
            "count": 3,
            "count_unit": "request",
            "seed": 7,
            "constraints": [
                {
                    "feature": "input_length",
                    "estimator": "mean",
                    "target": 120,
                    "absolute_tolerance": 20,
                }
            ],
        },
        "arrival": {"process": "recorded", "alignment": "zero"},
    }
    config = tmp_path / "config.json"
    config.write_text(json.dumps(spec))
    return corpus, config, spec


def test_cli_import_query_decimal_stats_report(imported, tmp_path):
    corpus, _, _ = imported
    report_path = tmp_path / "query.json"
    process, report = invoke(
        "query",
        corpus,
        "SELECT count(*) AS n, sum(input_length) AS total FROM requests",
        "--report",
        report_path,
    )
    assert process.returncode == 0, process.stderr
    assert report["rows"] == [{"n": 5, "total": 600}]
    assert json.loads(report_path.read_text()) == report
    process, report = invoke("stats", corpus)
    assert process.returncode == 0
    assert report["statistics"]["statistics"]["input_length"]["mean"] == 120


def test_cli_dry_run_seed_and_no_artifact(imported, tmp_path):
    _, config, _ = imported
    destination = tmp_path / "dry"
    process, report = invoke("generate", config, destination, "--dry-run", "--seed", 23)
    assert process.returncode == 0 and report["status"] == "planned"
    assert report["spec"]["target"]["seed"] == report["spec"]["arrival"]["seed"] == 23
    assert report["payload_loaded"] is False and not destination.exists()


def test_cli_query_exact_fractional_decimal_and_column_types(imported):
    corpus, _, _ = imported
    process, report = invoke(
        "query",
        corpus,
        "SELECT CAST('0.125' AS DECIMAL(12,3)) AS fraction, DATE '2024-01-01' AS day",
    )
    assert process.returncode == 0
    assert report["rows"] == [{"fraction": "0.125", "day": "2024-01-01"}]
    assert report["columns"][0] == {"name": "fraction", "arrow_type": "decimal128(12, 3)"}


@pytest.mark.parametrize("sql", ["SELCT 1", "SELECT nonexistent_feature FROM requests"])
def test_cli_sql_errors_are_machine_readable(imported, sql):
    corpus, _, _ = imported
    process, report = invoke("query", corpus, sql)
    assert process.returncode != 0 and report["status"] == "invalid_spec"
    assert "Traceback" not in process.stderr


def test_cli_generate_validate_seed_reproduction_and_markdown(imported, tmp_path):
    _, config, _ = imported
    hashes = []
    for i in range(2):
        destination = tmp_path / f"artifact-{i}"
        process, report = invoke("generate", config, destination, "--seed", 17)
        assert process.returncode == 0 and report["status"] == "satisfied", report
        hashes.append(report["semantic_hash"])
        process, checked = invoke(
            "validate", destination, "--report", tmp_path / f"validation-{i}.md"
        )
        assert process.returncode == 0 and checked["target_validation"]["status"] == "satisfied"
        assert (tmp_path / f"validation-{i}.md").read_text().startswith("# AgentGen report")
    assert hashes[0] == hashes[1]


@pytest.mark.parametrize("format", ["canonical", "portable", "aiperf"])
def test_cli_export_success_exit_and_consumable_output(imported, tmp_path, format):
    _, config, _ = imported
    artifact = tmp_path / "artifact"
    process, generated = invoke("generate", config, artifact)
    assert process.returncode == 0, generated
    destination = tmp_path / "export"
    process, report = invoke("export", artifact, destination, "--format", format)
    assert process.returncode == 0 and report["status"] == "satisfied", report
    manifest = json.loads((destination / "manifest.json").read_text())
    assert (
        manifest["format"]
        == {
            "canonical": "agentgen-stream-1",
            "portable": "agentgen-artifact-1",
            "aiperf": "agentgen-aiperf-1",
        }[format]
    )
    if format == "canonical":
        from agentgen.exporters import read_canonical_requests

        assert len(list(read_canonical_requests(destination))) == 3
    elif format == "portable":
        process, checked = invoke("validate", destination)
        assert process.returncode == 0, checked


@pytest.mark.parametrize(
    "args,status",
    [
        ([], "invalid_spec"),
        (["generate"], "invalid_spec"),
        (["inspect", "/no-such-agentgen-corpus"], "unavailable"),
    ],
)
def test_cli_argument_and_path_failures_are_machine_readable(args, status):
    process, report = invoke(*args)
    assert process.returncode != 0 and report["status"] == status
    assert "Traceback" not in process.stderr


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("invalid", "invalid_spec"),
        ("infeasible", "proven_infeasible"),
        ("budget", "search_exhausted"),
    ],
)
def test_cli_bad_target_states_nonzero_without_artifact(imported, tmp_path, mode, expected):
    _, config, spec = imported
    if mode == "invalid":
        spec["target"]["count"] = -1
    elif mode == "infeasible":
        spec["target"]["constraints"][0]["target"] = 999999
    else:
        spec["target"]["time_limit_s"] = 0
    config.write_text(json.dumps(spec))
    destination = tmp_path / "rejected"
    process, report = invoke("generate", config, destination)
    assert process.returncode != 0 and report["status"] == expected, report
    assert not destination.exists()


def test_cli_data_directory_environment(imported):
    corpus, _, _ = imported
    env = dict(os.environ, AGENTGEN_DATA_DIR=str(corpus.parent))
    process, report = invoke("list", env=env)
    assert process.returncode == 0
    assert any(row["path"] == str(corpus) for row in report["corpora"])
    assert {row["name"] for row in report["adapters"]} == {
        "azure",
        "mooncake",
        "bailian",
        "wildchat",
        "agentx",
        "freeinference",
        "local",
        "chutes",
        "tracelab",
        "burstgpt",
        "ragpulse",
        "squad",
        "humaneval",
    }


def test_local_summary_reads_manifests_only(imported, tmp_path):
    from shutil import copyfile

    corpus, _, _ = imported
    for name in (".aborted.partial-1", "second-copy"):
        folder = tmp_path / name
        folder.mkdir()
        copyfile(corpus / "manifest.json", folder / "manifest.json")
    process, report = invoke("list", "--summary", "--data-dir", tmp_path)
    assert process.returncode == 0
    expected = {"corpora": 2, "distinct_revisions": 1, "requests": 10, "sessions": 0, "turns": 0}
    assert report["totals"] == expected
    assert report["sources"] == [dict(expected, source="azure")]
    process, report = invoke("list", "--data-dir", tmp_path, "--source", "wildchat")
    assert process.returncode == 0
    assert report["corpora"] == [] and [a["name"] for a in report["adapters"]] == ["wildchat"]
    process, report = invoke("validate", tmp_path / "second-copy")
    assert process.returncode != 0


def test_summary_never_silently_omits_corrupt_corpus(imported, tmp_path):
    corpus, _, _ = imported
    manifest = corpus / "manifest.json"
    spec = json.loads(manifest.read_text())
    spec["counts"]["requests"] += 1
    manifest.write_text(json.dumps(spec))
    process, report = invoke("list", "--data-dir", tmp_path, "--summary")
    assert process.returncode != 0
    assert report["status"] == "unavailable"
    assert str(manifest) in report["message"] and "totals" not in report


def test_bad_yaml_has_location_without_echoing_content(tmp_path):
    path = tmp_path / "broken.yaml"
    path.write_text("sensitive: [do-not-print\n")
    process, report = invoke("generate", path, tmp_path / "output")
    assert process.returncode != 0
    assert report["status"] == "invalid_spec" and "line" in report["message"]
    assert "do-not-print" not in process.stdout and "Traceback" not in process.stderr


def test_report_figure_link_is_relative_to_markdown(tmp_path, monkeypatch):
    from agentgen.analysis import write_report

    monkeypatch.chdir(tmp_path)
    doc = tmp_path / "reports" / "overview.md"
    report = {"statistics": {"figure": {"path": "assets/test #1.svg"}}}
    write_report(report, doc)
    assert "![Workload statistics](../assets/test%20%231.svg)" in doc.read_text()
    assert report["statistics"]["figure"]["path"] == "assets/test #1.svg"


@pytest.mark.parametrize("malformed", [False, True])
def test_bad_local_tokenizer_returns_json_error(tmp_path, malformed):
    if malformed:
        (tmp_path / "tokenizer.json").write_text("not json")
    process, report = invoke(
        "token-trace",
        "unused",
        tmp_path / "output",
        "--mode",
        "real",
        "--tokenizer-dir",
        tmp_path,
        "--tokenizer-revision",
        "fixture",
    )
    assert process.returncode != 0
    assert report["status"] == ("invalid_spec" if malformed else "unavailable")
    assert "tokenizer.json" in report["message"] and "Traceback" not in process.stderr


def test_example_runs_twice_offline_in_clean_directory(tmp_path):
    from pathlib import Path

    from agentgen.api import read_canonical_requests

    example = Path(__file__).resolve().parents[1] / "examples" / "quickstart.py"
    outputs = set()
    for _ in range(2):
        run = subprocess.run(
            [sys.executable, str(example)], cwd=tmp_path, capture_output=True, text=True, check=True
        )
        result = json.loads(run.stdout)
        assert result["source"] == "synthetic"
        directory = tmp_path / result["directory"]
        outputs.add(directory.resolve())
        requests = list(read_canonical_requests(directory / "canonical"))
        assert sorted(r["request"]["input_length"] for r in requests) == [256] * 4 + [768] * 4
        assert len({r["request"]["id"] for r in requests}) == 8
    assert len(outputs) == 2

"""Regression checks for the CLI as used from a terminal or a pipeline."""

import io
import json
from contextlib import redirect_stdout

import pytest

from agentgen.cli import main


def invoke(*args, tty=False, code=0):
    output = io.StringIO()
    output.isatty = lambda: tty
    with redirect_stdout(output):
        actual = main([str(a) for a in args])
    assert actual == code, output.getvalue()[:320]
    return json.loads(output.getvalue())


@pytest.fixture
def config(tmp_path):
    raw = tmp_path / "test.csv"
    raw.write_text(
        "TIMESTAMP,ContextTokens,GeneratedTokens\n"
        + "".join(f"2024-01-01 00:00:0{i}.000000,{10 + i},{i}\n" for i in range(4))
    )
    corpus = tmp_path / "corpus"
    invoke("import", "azure", raw, corpus, "--revision", "test")
    path = tmp_path / "design.json"
    path.write_text(
        json.dumps(
            {
                "sources": [str(corpus)],
                "target": {"count": 4},
                "arrival": {"process": "recorded", "alignment": "zero"},
            }
        )
    )
    return path


@pytest.mark.parametrize("kind", ["same", "symlink", "hardlink", "unrelated", "dangling"])
def test_report_never_overwrites_files_even_on_failure(tmp_path, kind):
    config = tmp_path / "broken.json"
    original = "private: [unclosed"
    config.write_text(original)
    path = tmp_path / "report.json"
    if kind == "same":
        path = config
    elif kind == "symlink":
        path.symlink_to(config)
    elif kind == "hardlink":
        path.hardlink_to(config)
    elif kind == "dangling":
        path.symlink_to(tmp_path / "other")
    else:
        path.write_text("keep")
    result = invoke("explain", config, "--report", path, code=2)
    assert config.read_text() == original
    assert not (tmp_path / "other").exists()
    if kind == "unrelated":
        assert path.read_text() == "keep"
    assert "new" in result["message"].lower()


@pytest.mark.parametrize(
    "kind", ["manifest", "inside", "auto", "auto-explicit", "nested", "figure", "sidecar", "alias"]
)
def test_preflight_prevents_partial_outputs(tmp_path, config, kind):
    dest = tmp_path / "out"
    folder = tmp_path / "corpus"
    manifest = folder / "manifest.json"
    old = manifest.read_bytes()
    report = tmp_path / "custom.json"
    args = []
    if kind == "manifest":
        report = manifest
    elif kind == "inside":
        report = folder / "new.json"
    elif kind == "auto":
        (tmp_path / "out.report.json").write_text("keep")
    elif kind == "auto-explicit":
        report = tmp_path / "out.report.json"
    elif kind == "nested":
        report = dest / "manifest.json"
    else:
        figure = tmp_path / "plot.svg"
        args = ["--figure", figure]
        if kind == "alias":
            report = tmp_path / "plot.svg.json"
        else:
            (figure if kind == "figure" else tmp_path / "plot.svg.json").write_text("keep")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    invoke("generate", config, dest, *args, "--report", report, code=2)
    assert not dest.exists()
    assert manifest.read_bytes() == old
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_failure_writes_only_new_report_with_action(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "user.yaml").write_text("sources: [data/processed/quickstart-azure]\nrequests: 2\n")
    report = tmp_path / "error.json"
    result = invoke(
        "generate", tmp_path / "user.yaml", tmp_path / "out", "--report", report, code=2
    )
    assert result == json.loads(report.read_text())
    assert result["status"] == "unavailable"
    assert "bash examples/azure.sh" in json.dumps(result)
    assert "agentgen list" in json.dumps(result)


def test_terminal_and_machine_reports(config, tmp_path):
    full = tmp_path / "full.json"
    artifact = tmp_path / "a"
    compact = invoke("generate", config, artifact, "--report", full, tty=True)
    long = json.loads(full.read_text())
    assert long["actual"]["population_count"] == compact["requests"] == 4
    assert compact["mean_input_tokens"] == 11.5 and compact["mean_output_tokens"] == 1.5
    assert "selection_result" in long and "selection_result" not in compact
    assert compact["artifact"] == long["artifact"]
    assert compact["status"] == long["status"] == "satisfied"
    assert invoke("validate", artifact, "--full", tty=True) == invoke("validate", artifact)
    summary = invoke("validate", artifact, "--summary")
    assert summary["target_status"] == "satisfied"
    assert "finite_selection" not in json.dumps(summary)
    assert "events" not in invoke("replay", artifact, "--service-us", 7, tty=True)
    assert invoke("replay", artifact, "--service-us", 7, "--summary")["events_total"] == 4
    assert (
        invoke("generate", config, tmp_path / "b", "--dry-run", "--summary")["status"] == "planned"
    )


def test_explain_and_generate_failures_keep_actionable_details(config, tmp_path):
    spec = json.loads(config.read_text())
    spec["target"]["count"] = 20
    config.write_text(json.dumps(spec))
    plan = invoke("explain", config, "--summary", code=2)
    assert plan["status"] == "proven_infeasible"
    assert "capacity_at_most" in json.dumps(plan)
    result = invoke("generate", config, tmp_path / "a", "--summary", code=2)
    assert result["status"] == "proven_infeasible"
    assert "agentgen explain" in json.dumps(result)
    assert not (tmp_path / "a").exists()


def test_directory_and_automatic_files_are_protected(config, tmp_path):
    corpus = tmp_path / "corpus"
    result = invoke("prepare", config, corpus / "nested", code=2)
    assert "bundle" in result["message"]
    audit = tmp_path / "copy.audit.json"
    audit.write_text("keep")
    invoke(
        "import", "azure", tmp_path / "test.csv", tmp_path / "copy", "--revision", "test", code=2
    )
    assert audit.read_text() == "keep" and not (tmp_path / "copy").exists()
    result = invoke("generate", config, str(tmp_path / "run") + "/", "--summary")
    assert result["requests"] == 4
    assert (tmp_path / "run.report.json").is_file()
    assert not (tmp_path / "run" / ".report.json").exists()


def test_no_implicit_overwrite_for_new_report(tmp_path):
    from agentgen.analysis import write_report

    path = tmp_path / "created-by-another-writer.json"
    path.write_text("keep")
    with pytest.raises(FileExistsError):
        write_report({"status": "satisfied"}, path, exclusive=True)
    assert path.read_text() == "keep"

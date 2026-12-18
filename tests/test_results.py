"""Hand-checked record alignment, units, coverage and paired comparisons."""

import hashlib
import json

import pytest

from agentgen.api import (
    Artifact,
    CorpusData,
    ExecutionProfile,
    InitialStateRecipe,
    export_canonical,
)
from agentgen.cli import main
from agentgen.errors import AgentGenError
from agentgen.schema import Request, canonical_json


def invoke(capsys, *args, code=0):
    rc = main([str(a) for a in args])
    output = capsys.readouterr().out
    assert rc == code, output[:250]
    return json.loads(output)


def make_workload(folder, initial=None):
    data = CorpusData(
        requests=[
            Request(id="a", input_length=6, planned_input_length=8, output_length=4),
            Request(id="b", input_length=12, output_length=2),
            Request(id="c", input_length=3, output_length=1),
        ]
    )
    return Artifact.write(
        folder,
        data,
        kind="portable",
        starts={"a": 0, "b": 5, "c": 20},
        profile=ExecutionProfile(initial_state=initial),
    )


@pytest.fixture
def artifact(tmp_path):
    return make_workload(tmp_path / "artifact")


def records():
    return [
        {
            "request_id": "b",
            "status": "completed",
            "start_us": 10,
            "finish_us": 130,
            "ttft_us": 20,
            "input_tokens": 12,
            "output_tokens": 3,
            "cached_input_tokens": 0,
        },
        {
            "request_id": "c",
            "status": "completed",
            "start_us": 70,
            "finish_us": 100,
            "ttft_us": 25,
            "input_tokens": 3,
            "output_tokens": 1,
        },
        {
            "request_id": "a",
            "status": "completed",
            "start_us": 0,
            "finish_us": 100,
            "ttft_us": 10,
            "input_tokens": 9,
            "output_tokens": 4,
            "cached_input_tokens": 6,
        },
    ]


def log_file(path, header, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in [header, *rows]))
    return path


def test_cli_handoff_and_readback(artifact, tmp_path, capsys):
    before = (artifact.path / "manifest.json").read_bytes()
    header = invoke(
        capsys,
        "results-header",
        artifact.path,
        "--backend",
        "my-runner",
        "--run-id",
        "first",
        "--kind",
        "synthetic",
    )
    assert header["workload_hash"] == artifact.manifest["manifest_hash"]
    raw = log_file(tmp_path / "run.jsonl", header, records())
    out = tmp_path / "result"
    summary = invoke(capsys, "results", artifact.path, raw, out, "--summary")
    assert summary["counts"]["completed"] == 3
    assert (artifact.path / "manifest.json").read_bytes() == before
    raw.unlink()
    artifact.path.rename(tmp_path / "gone")
    out.rename(tmp_path / "moved")
    out = tmp_path / "moved"
    assert invoke(capsys, "validate", out)["status"] == "satisfied"
    from agentgen.api import read_results

    manifest, rows = read_results(out)
    assert [r["request_id"] for r in rows] == ["a", "b", "c"]
    assert rows[0]["plan"]["input_tokens"] == 8
    assert [r["derived"]["input_delta"] for r in rows] == [1, 0, 0]
    assert [r["derived"]["output_delta"] for r in rows] == [0, 1, 0]
    assert [r["derived"]["tpot_us"] for r in rows] == [30, 50, None]
    summary = manifest["summary"]
    assert summary["metrics"]["tpot_us"]["valid_count"] == 2
    assert summary["metrics"]["latency_us"]["quantiles"]["0.5"] == 100
    assert summary["metrics"]["latency_us"]["quantiles"]["0.99"] == 120
    assert summary["cache"]["known_requests"] == 2
    assert summary["cache"]["token_fraction"] == pytest.approx(6 / 21)
    assert summary["throughput"]["completed_requests_s"] == pytest.approx(3e6 / 130)
    assert summary["throughput"]["output_tokens_s"] == pytest.approx(8e6 / 130)


def test_pairwise_missing_failures_and_unknown_are_distinct(artifact, tmp_path, capsys):
    from agentgen.api import compare_results, import_results, read_results, results_header

    header = results_header(artifact, backend="f", run_id="one", kind="synthetic")
    lhs, rhs = tmp_path / "l", tmp_path / "r"
    left = records()
    left[0].update(status="failed")
    right = records()[1:]
    right[0].update(status="cancelled")
    right[1].update(ttft_us=15, finish_us=80)
    for i, (path, rows) in enumerate([(lhs, left), (rhs, right)]):
        raw = log_file(tmp_path / f"{i}.jsonl", {**header, "run_id": str(i)}, rows)
        assert import_results(artifact.path, raw, path)["status"] == "partial"
    report, rows = read_results(rhs)
    assert report["summary"]["counts"]["missing"] == report["summary"]["counts"]["cancelled"] == 1
    assert rows[1]["result"] is None
    assert report["summary"]["throughput"]["output_tokens_s"] is None
    pair = compare_results(lhs, rhs)
    assert pair["paired_completed"] == 1 and pair["status"] == "partial"
    assert pair["delta"]["ttft_us"]["mean"] == 5
    assert pair["delta"]["latency_us"]["mean"] == -20
    assert pair["delta"]["tpot_us"]["mean"] == pytest.approx(-25 / 3)
    assert invoke(capsys, "compare-runs", lhs, rhs, code=2) == pair


@pytest.mark.parametrize(
    "mutation",
    [
        "duplicate",
        "stranger",
        "mismatch",
        "ttft",
        "negative",
        "boolean",
        "cache",
        "fraction",
        "bad-field",
        "time",
        "duplicate-key",
    ],
)
def test_invalid_inputs_never_publish(artifact, tmp_path, mutation):
    from agentgen.api import import_results, results_header

    rows = records()
    header = results_header(artifact.path, backend="x", run_id="a", kind="measured")
    if mutation == "duplicate":
        rows.append(rows[0])
    elif mutation == "stranger":
        rows[0]["request_id"] = "not-here"
    elif mutation == "mismatch":
        header["workload_hash"] = "0" * 64
    elif mutation != "duplicate-key":
        rows[0].update(
            {
                "ttft": {"ttft_us": 121},
                "negative": {"ttft_us": -1},
                "boolean": {"output_tokens": True},
                "cache": {"cached_input_tokens": 13},
                "fraction": {"output_tokens": 3.1},
                "bad-field": {"raw_prompt": "private"},
                "time": {"finish_us": 1},
            }[mutation]
        )
    log = log_file(tmp_path / "input", header, rows)
    if mutation == "duplicate-key":
        log.write_text(log.read_text().replace('"ttft_us": 20', '"ttft_us": 30, "ttft_us": 20'))
    with pytest.raises(AgentGenError) as error:
        import_results(artifact.path, log, tmp_path / "out")
    assert "private" not in str(error.value) and not (tmp_path / "out").exists()


def test_window_warmup_drain_and_missing_lengths(tmp_path):
    from agentgen.api import import_results, results_header

    recipe = InitialStateRecipe(
        mode="warmup", measurement_start_us=10, measurement_end_us=70, primer_request_ids=["a"]
    )
    a = make_workload(tmp_path / "w", recipe)
    header = results_header(a.path, backend="r", run_id="1", kind="synthetic")
    rows = records()
    rows[2].update(finish_us=10)
    del rows[0]["output_tokens"]
    m = import_results(a.path, log_file(tmp_path / "data", header, rows), tmp_path / "ok")
    s = m["summary"]
    assert s["measured_completed"] == 1 and s["drained"] == 1
    assert s["metrics"]["latency_us"]["mean"] == 120
    assert s["throughput"]["span_us"] == 120
    assert s["throughput"]["output_tokens_s"] is None
    rows[2]["finish_us"] = 11
    with pytest.raises(AgentGenError):
        import_results(a.path, log_file(tmp_path / "data", header, rows), tmp_path / "no")


def test_canonical_and_replay_results(artifact, tmp_path, capsys):
    from agentgen.api import compare_results, read_results

    source = tmp_path / "stream"
    export_canonical(artifact, source)
    for d, n in [(source, "a"), (artifact.path, "b")]:
        invoke(capsys, "replay", d, "--service-us", 7, "--results", tmp_path / n)
        report, rows = read_results(tmp_path / n)
        assert report["header"]["kind"] == "cpu_replay"
        assert rows[0]["derived"]["latency_us"] == 7
        assert report["summary"]["metrics"]["ttft_us"]["mean"] is None
        assert report["summary"]["throughput"]["output_tokens_s"] is None
    with pytest.raises(AgentGenError):
        compare_results(tmp_path / "a", tmp_path / "b")


def test_rehashed_summary_and_derived_values_are_recomputed(artifact, tmp_path, capsys):
    dest = tmp_path / "out"
    invoke(capsys, "replay", artifact.path, "--service-us", 5, "--results", dest)
    path = dest / "manifest.json"
    m = json.loads(path.read_text())
    m.pop("manifest_hash")
    m["summary"]["measured_completed"] = 777
    m["manifest_hash"] = hashlib.sha256(canonical_json(m).encode()).hexdigest()
    path.write_text(json.dumps(m))
    assert invoke(capsys, "validate", dest, code=2)["status"] != "satisfied"


def test_common_cache_coverage_and_paired_percentiles(artifact, tmp_path, capsys):
    from agentgen.api import import_results, results_header

    header = results_header(artifact.path, backend="runner", run_id="a", kind="synthetic")
    right = records()
    del right[0]["cached_input_tokens"]
    right[0]["finish_us"] = 110
    right[1].update(cached_input_tokens=3, finish_us=270)
    right[2].update(cached_input_tokens=8, input_tokens=10)
    paths = [tmp_path / "l", tmp_path / "r"]
    for path, data in zip(paths, (records(), right), strict=True):
        log = log_file(path.with_suffix(".jsonl"), {**header, "run_id": path.name}, data)
        import_results(artifact.path, log, path)
    result = invoke(capsys, "compare-runs", *paths)
    cache = result["paired_cache"]
    assert cache["left"]["known_requests"] == 1
    assert cache["delta_fraction"] == pytest.approx(8 / 10 - 6 / 9)
    assert result["delta"]["cached_input_tokens"]["missing_count"] == 2
    # Paired deltas are -20, 170, 0. Subtracting marginal p95s would give 80.
    assert result["delta"]["latency_us"]["quantiles"]["0.95"] == 170
    assert result["throughput"]["right"]["completed_requests_s"] == pytest.approx(3e6 / 270)


def test_header_file_partial_and_no_observations(artifact, tmp_path, capsys):
    log, out = tmp_path / "input.jsonl", tmp_path / "result"
    args = [
        "results-header",
        artifact.path,
        "--kind",
        "synthetic",
        "--backend",
        "a",
        "--run-id",
        "1",
        "--report",
    ]
    header = invoke(capsys, *args, log)
    assert json.loads(log.read_text()) == header
    invoke(capsys, *args, log, code=2)
    invoke(capsys, *args, tmp_path / "not.md", code=2)
    assert not (tmp_path / "not.md").exists()
    with log.open("a") as stream:
        stream.write('{"request_id":"a","status":"not_executed"}\n')
    result = invoke(capsys, "results", artifact.path, log, out, "--summary", code=2)
    assert result["counts"]["not_executed"] == 1 and result["counts"]["missing"] == 2
    assert result["cache"]["cached_tokens"] is None
    assert result["means"]["latency_us"] is None
    assert invoke(capsys, "validate", out, "--summary", code=2)["outcomes"] == result["counts"]


def test_exclusive_window_boundary_affects_pair_coverage(artifact, tmp_path, capsys):
    from agentgen.api import import_results, results_header

    header = results_header(
        artifact.path, backend="r", run_id="a", kind="synthetic", measurement_end_us=70
    )
    rows = records()
    for name, start in [("left", 70), ("right", 69)]:
        rows[1]["start_us"] = start
        raw = log_file(tmp_path / "log", {**header, "run_id": name}, rows)
        assert import_results(artifact.path, raw, tmp_path / name)["status"] == "satisfied"
    result = invoke(
        capsys, "compare-runs", tmp_path / "left", tmp_path / "right", "--summary", code=2
    )
    assert result["paired_completed"] == 2
    assert result["left_only_completed"] == 0 and result["right_only_completed"] == 1


def test_provenance_cannot_be_relabelled_via_header(artifact, tmp_path, capsys):
    dest = tmp_path / "out"
    invoke(capsys, "replay", artifact.path, "--service-us", 5, "--results", dest)
    path = dest / "manifest.json"
    m = json.loads(path.read_text())
    m.pop("manifest_hash")
    m["header"]["kind"] = "measured"
    m["manifest_hash"] = hashlib.sha256(canonical_json(m).encode()).hexdigest()
    path.write_text(json.dumps(m))
    assert "source" in invoke(capsys, "validate", dest, code=2)["message"]

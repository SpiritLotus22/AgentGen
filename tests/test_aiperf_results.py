"""Independent checks for the AIPerf records -> projected workload join."""

import hashlib
import json

import pytest

from agentgen.api import CorpusData, compare_results, export_aiperf, list_corpora, read_results
from agentgen.cli import main
from agentgen.errors import AgentGenError
from agentgen.schema import Request, canonical_json


def export(path, *, last="second", bind=True):
    # Both requests have the same lengths. ID is the only trustworthy join key.
    data = CorpusData(
        requests=[Request(id=k, input_length=32, output_length=8) for k in ("first", last)]
    )
    export_aiperf(data, path, starts={"first": 0, last: 1000}, bind_results=bind)
    return [
        json.loads(line)["session_id"]
        for line in (path / "requests.jsonl").read_text().splitlines()
    ]


def metric(value, unit="tokens"):
    return {"value": value, "unit": unit}


def record(sid, start=1_800_000_000_000_000_981):
    return {
        "metadata": {
            "conversation_id": sid,
            "turn_index": 0,
            "session_num": 22,
            "worker_id": "one",
            "record_processor_id": "test",
            "benchmark_phase": "profiling",
            "request_start_ns": start,
            "request_end_ns": start + 6_000_000,
        },
        "metrics": {
            "request_latency": metric(4.0005, "ms"),
            "time_to_first_token": metric(1.000499, "ms"),
            "usage_prompt_tokens": metric(35),
            "usage_completion_tokens": metric(4),
            "usage_prompt_cache_read_tokens": metric(10),
            "input_sequence_length": metric(30),
            "output_sequence_length": metric(7),
        },
    }


def write(path, events):
    path.write_text("".join(json.dumps(row) + "\n" for row in events))
    return path


def ingest(folder, events, name="out", **kwargs):
    from agentgen.api import import_aiperf_results

    return import_aiperf_results(
        folder / "export",
        write(folder / "log", events),
        folder / name,
        backend="demo",
        run_id=name,
        kind="synthetic",
        **kwargs,
    )


def test_unordered_and_warmup_with_content_latency(tmp_path):
    a, b = export(tmp_path / "export")
    warmup = record(a)
    warmup["metadata"]["benchmark_phase"] = "warmup"
    second = record(b)
    second["metrics"]["usage_completion_tokens"] = metric(1)
    output = ingest(tmp_path, [warmup, second, record(a)])
    assert output["status"] == "satisfied"
    manifest, rows = read_results(tmp_path / "out")
    assert manifest["source"]["warmup_records"] == 1
    assert (
        manifest["source"]["sha256"] == hashlib.sha256((tmp_path / "log").read_bytes()).hexdigest()
    )
    assert [r["request_id"] for r in rows] == ["first", "second"]
    assert [r["derived"]["output_delta"] for r in rows] == [-4, -7]
    assert rows[0]["derived"]["input_delta"] == 3
    assert rows[0]["result"]["start_us"] == 1_800_000_000_000_000
    assert rows[0]["derived"]["latency_us"] == 4001
    assert rows[0]["result"]["ttft_us"] == 1000
    assert rows[0]["derived"]["tpot_us"] == pytest.approx(3001 / 3)
    assert rows[1]["derived"]["tpot_us"] is None
    assert manifest["summary"]["cache"]["token_fraction"] == pytest.approx(10 / 35)
    assert manifest["summary"]["throughput"]["span_us"] == 4001
    assert not list_corpora(tmp_path)


def test_keep_missing_separate_do_not_fallback(tmp_path):
    a, _ = export(tmp_path / "export")
    e = record(a)
    for tag in ("usage_completion_tokens", "request_latency"):
        del e["metrics"][tag]
    result = ingest(tmp_path, [e])
    assert result["status"] == "partial" and result["summary"]["counts"]["missing"] == 1
    _, rows = read_results(tmp_path / "out")
    assert rows[0]["result"]["output_tokens"] is None and rows[0]["derived"]["latency_us"] is None
    assert rows[1]["result"] is None
    client = ingest(tmp_path, [e], "client", token_source="sequence")
    assert client["summary"]["metrics"]["output_tokens"]["mean"] == 7
    assert client["summary"]["cache"]["token_fraction"] is None
    with pytest.raises(AgentGenError, match="token"):
        compare_results(tmp_path / "out", tmp_path / "client")


def test_cli_error_and_cancelled_do_not_copy_diagnostics(tmp_path, capsys):
    a, b = export(tmp_path / "export")
    failed, cancelled = record(a), record(b)
    failed["error"] = {"message": "private text"}
    cancelled["metadata"]["was_cancelled"] = True
    cancelled["error"] = {"message": "private text"}
    args = [
        "aiperf-results",
        tmp_path / "export",
        write(tmp_path / "profile_export.jsonl", [failed, cancelled]),
        tmp_path / "out",
        "--backend",
        "demo",
        "--run-id",
        "abc",
        "--kind",
        "synthetic",
        "--summary",
    ]
    assert main(list(map(str, args))) == 2
    msg = capsys.readouterr().out
    summary = json.loads(msg)
    assert summary["counts"]["failed"] == summary["counts"]["cancelled"] == 1
    assert summary["measured_completed"] == 0
    assert "private text" not in msg
    for path in (tmp_path / "out").iterdir():
        assert "private text" not in path.read_text()


@pytest.mark.parametrize(
    "bad",
    [
        "legacy",
        "other",
        "duplicate",
        "turn",
        "unit",
        "negative",
        "fraction",
        "clock",
        "longer",
        "phase",
        "phase_mix",
        "boolean",
        "cancellation",
        "unknown",
        "missing_id",
        "missing_units",
        "duplicate_key",
    ],
)
def test_reject_ambiguous_or_invalid_records(tmp_path, bad):
    from agentgen.api import import_aiperf_results

    a, b = export(tmp_path / "export", bind=bad != "legacy")
    row = record(a)
    batch = [row, record(b)]
    meta = row["metadata"]
    if bad == "other":
        other, _ = export(tmp_path / "other", last="unrelated")
        assert a != other
        meta["conversation_id"] = other
    elif bad == "duplicate":
        batch.append(record(a))
    elif bad == "turn":
        meta["turn_index"] = 1
    elif bad == "phase":
        meta["benchmark_phase"] = "unknown"
    elif bad == "phase_mix":
        meta["profiling_index"] = 0
        batch[1]["metadata"]["profiling_index"] = 1
    elif bad == "unknown":
        meta["conversation_id"] = "untrusted"
    elif bad == "missing_id":
        del meta["conversation_id"]
    elif bad == "clock":
        meta["request_end_ns"] = meta["request_start_ns"] - 1
    elif bad == "boolean":
        meta["was_cancelled"] = "false"
    elif bad == "cancellation":
        meta["cancellation_time_ns"] = meta["request_end_ns"]
    elif bad == "unit":
        row["metrics"]["request_latency"] = metric(4, "s")
    elif bad == "negative":
        row["metrics"]["usage_completion_tokens"] = metric(-1)
    elif bad == "fraction":
        row["metrics"]["usage_completion_tokens"] = metric(1.5)
    elif bad == "longer":
        row["metrics"]["request_latency"] = metric(7, "ms")
    elif bad == "missing_units":
        del row["metrics"]["usage_prompt_tokens"]["unit"]
    path = write(tmp_path / "log", batch)
    if bad == "duplicate_key":
        path.write_text(
            path.read_text().replace('"turn_index": 0', '"turn_index": 0,"turn_index": 0')
        )
    with pytest.raises(AgentGenError):
        import_aiperf_results(
            tmp_path / "export",
            path,
            tmp_path / "out",
            backend="test",
            run_id="1",
            kind="synthetic",
        )
    assert not (tmp_path / "out").exists()


def test_swapped_mapping_rejected_even_with_rehashed_files(tmp_path):
    bundle = tmp_path / "export"
    a, b = export(bundle)
    table = bundle / "mapping.jsonl"
    mapping = list(map(json.loads, table.read_text().splitlines()))
    mapping[0]["request_id"], mapping[1]["request_id"] = "second", "first"
    write(table, mapping)
    path = bundle / "manifest.json"
    m = json.loads(path.read_text())
    m.pop("manifest_hash")
    m["files"]["mapping"].update(
        bytes=table.stat().st_size, sha256=hashlib.sha256(table.read_bytes()).hexdigest()
    )
    m["manifest_hash"] = hashlib.sha256(canonical_json(m).encode()).hexdigest()
    path.write_text(json.dumps(m))
    with pytest.raises(AgentGenError):
        ingest(tmp_path, [record(a), record(b)])


@pytest.mark.integration
def test_pinned_native_model_display_units_and_identity(tmp_path):
    from aiperf.common.models.dataset_models import Conversation
    from aiperf.common.models.record_models import MetricRecordInfo
    from aiperf.dataset.loader.models import MooncakeTrace
    from aiperf.metrics.metric_dicts import MetricRecordDict
    from aiperf.metrics.metric_registry import MetricRegistry

    from agentgen.api import import_aiperf_results

    bundle = tmp_path / "export"
    export(bundle)
    log = tmp_path / "profile_export.jsonl"
    lines = (bundle / "requests.jsonl").read_text().splitlines()
    with log.open("w") as stream:
        for i, line in enumerate(reversed(lines)):
            trace = MooncakeTrace.model_validate_json(line)
            conversation = Conversation(session_id=trace.session_id)
            metadata = record(conversation.metadata().conversation_id)["metadata"]
            metrics = MetricRecordDict(
                {
                    "request_latency": 1_860_000,
                    "time_to_first_token": 1_500_000,
                    "usage_prompt_tokens": 32,
                    "usage_completion_tokens": 4 + i,
                }
            ).to_display_dict(MetricRegistry)
            native = MetricRecordInfo(metadata=metadata, metrics=metrics)
            print(native.model_dump_json(exclude_none=True), file=stream)
    dest = tmp_path / "result"
    import_aiperf_results(bundle, log, dest, backend="fixture", run_id="1", kind="synthetic")
    report, rows = read_results(dest)
    assert report["summary"]["metrics"]["ttft_us"]["mean"] == 1500
    assert [r["derived"]["tpot_us"] for r in rows] == [90, 120]

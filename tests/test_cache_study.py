"""Small hand oracles for the external cache consumer contract."""

import hashlib
import io
import json
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from agentgen import cache_study
from agentgen.api import CacheStudy, control_prefix, study_cache
from agentgen.cli import main
from agentgen.errors import AgentGenError
from agentgen.exporters import _digest, _publish, _write_rows
from agentgen.token_trace import FORMAT

MATRIX = {
    "cases": [{"name": "test", "trace": "trace"}],
    "page_sizes": [1],
    "capacities_tokens": [4],
}


@pytest.mark.parametrize(
    "override",
    [
        {"cases": []},
        {"cases": MATRIX["cases"] * 2},
        {"cases": [{"name": "x", "trace": "t", "order": "controlled"}]},
        {"cases": [{"name": "x", "trace": "t", "schedule_dir": "dir"}]},
        {"page_sizes": [0]},
        {"page_sizes": [1, 1]},
        {"page_sizes": [3]},
        {"capacities_tokens": [None, None]},
        {"capacities_tokens": [True]},
        {"capacities_tokens": [-2]},
        {"capacities_pages": [8]},
        {"python": "untrusted"},
    ],
)
def test_spec_rejects_ambiguous_matrix(override):
    with pytest.raises(ValidationError):
        CacheStudy.model_validate(MATRIX | override)


def trace(tmp_path, independent=True):
    staging = tmp_path / "staging"
    staging.mkdir()
    inputs = [[1, 2, 3, 4], [9], [1, 2, 3, 4]]
    rows = [
        {"request_id": str(i), "start_us": i, "input_ids": ids, "input_length": len(ids)}
        for i, ids in enumerate(inputs)
    ]
    _publish(
        tmp_path / "tokens",
        staging,
        {
            "format": FORMAT,
            "requests": _write_rows(staging, "requests", rows),
            "mode": "symbolic",
            "total_input_tokens": 9,
            "driver": "request",
            "independent_requests": independent,
            "requires_artifact_for_dependencies": not independent,
        },
    )
    return MATRIX | {"cases": [{"name": "test", "trace": str(tmp_path / "tokens")}]}


def receipt():
    # With four slots, the one-token request releases the entire first edge.
    return {
        "page_size": 1,
        "capacity_tokens": 4,
        "matched_slots_sha256": hashlib.sha256(b"").hexdigest(),
        "events": [
            {"matched": 0, "requested_eviction": 0, "freed": [], "resident": 4},
            {"matched": 0, "requested_eviction": 1, "freed": [[0, 4]], "resident": 1},
            {"matched": 0, "requested_eviction": 1, "freed": [[4, 1]], "resident": 4},
        ],
    }


def use_receipt(monkeypatch, result):
    @contextmanager
    def fixture(_):
        yield (
            SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(json.dumps(result) + "\n")),
            {"fixture": True},
        )

    monkeypatch.setattr(cache_study, "_worker", fixture)


def test_published_receipt_does_not_copy_inputs(tmp_path, monkeypatch):
    use_receipt(monkeypatch, receipt())
    out = tmp_path / "study"
    spec = trace(tmp_path)
    report = study_cache(spec, out)
    assert report["runtime_cache_hit"] is None
    (point,) = report["points"]
    assert point["reference_matched_tokens"] == 3
    assert point["sglang_matched_tokens"] == 0
    assert point["sglang_excess_evicted_tokens"] == 3
    assert report["events"]["rows"] == 1
    assert "input_ids" not in (out / "events.jsonl").read_text()
    assert report.pop("manifest_hash") == _digest(report)
    with pytest.raises(AgentGenError, match="exists"):
        study_cache(spec, out)


@pytest.mark.parametrize(
    "change", ["budget", "short", "missing_free", "internal", "slot", "resident", "digest", "hit"]
)
def test_corrupt_backend_receipt_never_published(change, tmp_path, monkeypatch):
    bad = receipt()
    if change == "budget":
        bad["capacity_tokens"] = 5
    elif change == "short":
        bad["events"].pop()
    elif change == "missing_free":
        bad["events"][1]["freed"] = []
    elif change == "internal":
        bad["events"][1]["freed"] = [[0, 1]]
    elif change == "slot":
        bad["events"][2]["freed"] = [[0, 1]]
    elif change == "resident":
        bad["events"][1]["resident"] = 2
    elif change == "digest":
        bad["matched_slots_sha256"] = "invalid"
    else:
        bad["events"][2]["matched"] = 3
    use_receipt(monkeypatch, bad)
    with pytest.raises(AgentGenError) as exc:
        study_cache(trace(tmp_path), tmp_path / "none")
    assert exc.value.status == "violated"
    assert not (tmp_path / "none").exists()


def test_partial_page_and_capacity_accounting():
    result = {
        "page_size": 2,
        "capacity_tokens": 2,
        "matched_slots_sha256": hashlib.sha256(np.array([0, 1], dtype="<i8").tobytes()).hexdigest(),
        "events": [
            {"matched": 0, "requested_eviction": 0, "freed": [], "resident": 2},
            {"matched": 2, "requested_eviction": 0, "freed": [], "resident": 2},
        ],
    }
    point = cache_study._point(
        {"name": "test", "input_tokens": 8},
        [[1, 2, 3, 4, 5], [1, 2, 6]],
        [[1, 2], [1]],
        [0, 0, 1],
        2,
        2,
        result,
    )
    assert point["capacity_clipped_requests"] == 1
    assert point["partial_tail_tokens"] == 2
    assert point["admitted_tokens"] == 4
    assert point["reference_fraction"] == point["sglang_fraction"] == 0.25


def test_dependency_rejected_before_worker_start(tmp_path):
    with pytest.raises(AgentGenError, match="independent"):
        study_cache(trace(tmp_path, False), tmp_path / "dest", python=tmp_path / "missing")


def test_verified_order_required(tmp_path):
    spec = trace(tmp_path)
    ctrl = tmp_path / "control"
    control_prefix(
        tmp_path / "tokens", {"anchor_tokens": 0, "prefix_tokens": 1, "within_us": 1}, ctrl
    )
    spec["cases"][0].update(order="controlled", schedule_dir=str(ctrl))
    (ctrl / "schedule.jsonl").write_text("")
    with pytest.raises(AgentGenError, match="checksum"):
        study_cache(spec, tmp_path / "dest", python=tmp_path / "missing")


def test_cli_no_silent_fallback(tmp_path, capsys):
    cfg = tmp_path / "spec.json"
    cfg.write_text(json.dumps(trace(tmp_path)))
    assert (
        main(
            ["cache-study", str(cfg), str(tmp_path / "none"), "--python", str(tmp_path / "missing")]
        )
        == 2
    )
    assert json.loads(capsys.readouterr().out)["status"] == "unavailable"
    assert not (tmp_path / "none").exists()

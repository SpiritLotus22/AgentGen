import json
import shutil
import subprocess
import sys

import pytest

from agentgen.artifact import Artifact
from agentgen.errors import AgentGenError
from agentgen.exporters import (
    export_aiperf,
    export_canonical,
    load_canonical,
    read_canonical_requests,
    read_canonical_table,
)
from agentgen.replay import replay
from agentgen.schema import (
    Block,
    ContextRelation,
    CorpusData,
    DatasetRevision,
    Edge,
    Event,
    ExecutionProfile,
    Request,
    Sequence,
    Session,
    Turn,
)


def rows(path, name="requests"):
    return [json.loads(line) for line in (path / f"{name}.jsonl").read_text().splitlines()]


def independent():
    return CorpusData(
        requests=[
            Request(id="late", input_length=7, output_length=2, observed_duration_us=99999999),
            Request(id="early", input_length=9, output_length=4),
        ]
    )


def prefix_data():
    seqs = [
        Sequence(
            id="x",
            length=6,
            representation="symbolic",
            blocks=[
                Block(identity="root", namespace="A", token_count=4, hash_kind="cumulative_prefix"),
                Block(identity="tail", namespace="A", token_count=2, hash_kind="cumulative_prefix"),
            ],
        ),
        Sequence(
            id="y",
            length=8,
            representation="symbolic",
            blocks=[
                Block(identity="root", namespace="A", token_count=4, hash_kind="cumulative_prefix"),
                Block(
                    identity="other", namespace="A", token_count=4, hash_kind="cumulative_prefix"
                ),
            ],
        ),
        Sequence(
            id="z",
            length=4,
            representation="symbolic",
            blocks=[
                Block(identity="root", namespace="B", token_count=4, hash_kind="cumulative_prefix")
            ],
        ),
    ]
    return CorpusData(
        sequences=seqs,
        requests=[
            Request(id=s.id, input_sequence_id=s.id, input_length=s.length, output_length=3)
            for s in seqs
        ],
    )


def causal():
    return CorpusData(
        sessions=[Session(id="s", turn_ids=["t"])],
        turns=[Turn(id="t", session_id="s", event_ids=["a", "wait", "b"])],
        requests=[
            Request(
                id="a", session_id="s", turn_id="t", event_id="a", input_length=3, output_length=2
            ),
            Request(
                id="b", session_id="s", turn_id="t", event_id="b", input_length=3, output_length=2
            ),
        ],
        events=[
            Event(id="a", type="llm_request", session_id="s", turn_id="t", request_id="a"),
            Event(
                id="wait",
                type="external_tool",
                session_id="s",
                turn_id="t",
                external_duration_us=7000,
            ),
            Event(id="b", type="llm_request", session_id="s", turn_id="t", request_id="b"),
        ],
        edges=[Edge(src="a", dst="wait"), Edge(src="wait", dst="b")],
    )


def test_canonical_stream_roundtrip_and_moved_bundle(tmp_path):
    data = independent()
    starts = {"late": 12001, "early": 0}
    target = tmp_path / "export"
    manifest = export_canonical(data, target, starts=starts)
    assert manifest["dropped"] == []
    moved = tmp_path / "moved"
    shutil.move(target, moved)
    read = list(read_canonical_requests(moved))
    assert [(r["request"]["id"], r["external_start_us"]) for r in read] == [
        ("early", 0),
        ("late", 12001),
    ]
    loaded, loaded_starts, profile = load_canonical(moved)
    assert {r.id: r.model_dump() for r in loaded.requests} == {
        r.id: r.model_dump() for r in data.requests
    }
    assert loaded_starts == starts
    result = replay(loaded, loaded_starts, {"early": 50000, "late": 100}, policy="request")
    assert [(r.start_us, r.finish_us) for r in result.events] == [(0, 50000), (12001, 12101)]
    assert profile.output_policy == "fixed_length_for_reference_simulation"
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from agentgen.exporters import load_canonical; d,s,p=load_canonical(sys.argv[1]); assert len(d.requests)==2 and s=={'early':0,'late':12001}",
            str(moved),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert child.returncode == 0, child.stderr


def test_canonical_graph_and_context_contract(tmp_path):
    data = causal()
    data.sequences = [Sequence(id="p", length=3), Sequence(id="q", length=3)]
    data.contexts = [
        ContextRelation(source_sequence_id="p", target_sequence_id="q", policy="retain_all")
    ]
    export_canonical(data, tmp_path / "out", starts={"s": 1000}, arrival_driver="session")
    loaded, starts, _ = load_canonical(tmp_path / "out")
    assert len(list(read_canonical_table(tmp_path / "out", "contexts"))) == 1
    assert all(r["external_start_us"] is None for r in read_canonical_requests(tmp_path / "out"))
    result = replay(loaded, starts, {"a": 2000, "b": 3000})
    assert {r.id: (r.start_us, r.finish_us) for r in result.events} == {
        "a": (1000, 3000),
        "wait": (3000, 10000),
        "b": (10000, 13000),
    }


def test_canonical_portable_license_and_corruption(tmp_path):
    data = independent()
    data.datasets.append(
        DatasetRevision(
            id="d",
            revision="1",
            adapter="fixture",
            adapter_version="1",
            source_url="fixture://test",
        )
    )
    with pytest.raises(AgentGenError, match="redistribution"):
        export_canonical(data, tmp_path / "denied", starts={"early": 0, "late": 1000})
    data.datasets[0].redistribution_allowed = True
    export_canonical(data, tmp_path / "ok", starts={"early": 0, "late": 1000})
    with (tmp_path / "ok" / "requests.jsonl").open("a") as stream:
        stream.write("{}\n")
    with pytest.raises(AgentGenError, match="checksum"):
        list(read_canonical_requests(tmp_path / "ok"))


def test_aiperf_length_order_units_and_no_duration_reuse(tmp_path):
    export = tmp_path / "out"
    manifest = export_aiperf(independent(), export, starts={"late": 12000, "early": 0})
    assert rows(export) == [
        {"input_length": 9, "output_length": 4, "session_id": "agentgen-request-0", "timestamp": 0},
        {
            "input_length": 7,
            "output_length": 2,
            "session_id": "agentgen-request-1",
            "timestamp": 12,
        },
    ]
    assert manifest["output_policy"] == "live_generation"
    assert manifest["profile"]["output_policy"] == "live_generation"
    assert manifest["source_profile"]["output_policy"] == "fixed_length_for_reference_simulation"
    assert manifest["validation"]["status"] == "not_verified"
    assert [r["request_id"] for r in rows(export, "mapping")] == ["early", "late"]


def test_aiperf_prefix_shared_and_isolated_namespace(tmp_path):
    manifest = export_aiperf(
        prefix_data(), tmp_path / "out", starts={"x": 0, "y": 1000, "z": 2000}, mode="prefix"
    )
    output = rows(tmp_path / "out")
    assert output[0]["hash_ids"][0] == output[1]["hash_ids"][0]
    assert output[0]["hash_ids"][0] != output[2]["hash_ids"][0]
    assert len({i for row in output for i in row["hash_ids"]}) == 4
    assert manifest["block_size"] == 4
    assert {r["token_count"] for r in rows(tmp_path / "out", "prefix_mapping")} == {2, 4}


def test_aiperf_unknown_tail_and_mixed_grain_rejected(tmp_path):
    data = prefix_data()
    seq = data.sequences[0]
    data.sequences[0] = Sequence(
        id=seq.id, length=6, representation="symbolic", blocks=seq.blocks[:1], unknown_tail_length=2
    )
    with pytest.raises(AgentGenError, match="unknown tails"):
        export_aiperf(data, tmp_path / "out", starts={"x": 0, "y": 1000, "z": 2000}, mode="prefix")
    data = prefix_data()
    with pytest.raises(AgentGenError, match="block_size"):
        export_aiperf(
            data,
            tmp_path / "grain",
            starts={"x": 0, "y": 1000, "z": 2000},
            mode="prefix",
            block_size=5,
        )


def test_aiperf_cumulative_identity_conflict_rejected(tmp_path):
    data = prefix_data()
    data.sequences[1].blocks[0].identity = "different-root"
    data.sequences[1].blocks[1].identity = "shared-tail"
    data.sequences[0] = Sequence(
        id="x",
        length=8,
        representation="symbolic",
        blocks=[
            Block(identity="root", namespace="A", token_count=4, hash_kind="cumulative_prefix"),
            Block(
                identity="shared-tail", namespace="A", token_count=4, hash_kind="cumulative_prefix"
            ),
        ],
    )
    data.requests[0].input_length = 8
    with pytest.raises(AgentGenError, match="inconsistent cumulative"):
        export_aiperf(data, tmp_path / "out", starts={"x": 0, "y": 1000, "z": 2000}, mode="prefix")


def test_aiperf_content_loss_requires_consent(tmp_path):
    data = CorpusData(
        requests=[Request(id="r", input_length=2, output_length=1, input_sequence_id="s")],
        sequences=[
            Sequence(
                id="s", length=2, representation="tokens", tokenizer="fixture-v1", tokens=[10, 20]
            )
        ],
    )
    with pytest.raises(AgentGenError, match="allow_lossy"):
        export_aiperf(data, tmp_path / "bad", starts={"r": 0})
    manifest = export_aiperf(data, tmp_path / "ok", starts={"r": 0}, allow_lossy=True)
    assert any("source content" in loss for loss in manifest["dropped"])


def test_aiperf_graph_requires_explicit_schedule_and_projection(tmp_path):
    data = causal()
    with pytest.raises(AgentGenError, match="starts"):
        export_aiperf(data, tmp_path / "missing", starts={"s": 0}, allow_lossy=True)
    with pytest.raises(AgentGenError, match="allow_lossy"):
        export_aiperf(data, tmp_path / "reject", starts={"a": 0, "b": 1000})
    manifest = export_aiperf(data, tmp_path / "ok", starts={"a": 0, "b": 1000}, allow_lossy=True)
    assert manifest["dropped"]
    assert rows(tmp_path / "ok")[1]["timestamp"] == 1
    assert rows(tmp_path / "ok")[0]["session_id"] != rows(tmp_path / "ok")[1]["session_id"]


def test_aiperf_artifact_driver_cannot_be_silently_reinterpreted(tmp_path):
    art = Artifact.write(
        tmp_path / "art",
        causal(),
        starts={"s": 0},
        plan={"arrival": {"driver": "session"}},
        profile=ExecutionProfile(profiles=[]),
    )
    with pytest.raises(AgentGenError, match="starts"):
        export_aiperf(art, tmp_path / "bad", allow_lossy=True)
    export_aiperf(art, tmp_path / "ok", starts={"a": 0, "b": 1000}, allow_lossy=True)


@pytest.mark.parametrize(
    "policy", ["backend_fixed_length", "fixed_length_for_reference_simulation"]
)
def test_aiperf_fixed_generation_is_not_api_guarantee(tmp_path, policy):
    with pytest.raises(AgentGenError, match="fixed output length"):
        export_aiperf(
            independent(), tmp_path / "out", starts={"early": 0, "late": 1000}, output_policy=policy
        )


@pytest.mark.parametrize(
    "side,value",
    [("input_length", 0), ("output_length", 0), ("input_length", None), ("output_length", None)],
)
def test_aiperf_missing_and_zero_not_rewritten(tmp_path, side, value):
    data = independent()
    setattr(data.requests[0], side, value)
    with pytest.raises(AgentGenError):
        export_aiperf(data, tmp_path / "out", starts={"early": 0, "late": 1000})


def test_aiperf_submillisecond_precision_loss_is_explicit(tmp_path):
    with pytest.raises(AgentGenError, match="allow_lossy"):
        export_aiperf(independent(), tmp_path / "bad", starts={"early": 0, "late": 1001})
    manifest = export_aiperf(
        independent(), tmp_path / "ok", starts={"early": 0, "late": 1001}, allow_lossy=True
    )
    assert rows(tmp_path / "ok")[1]["timestamp"] == 1.001
    assert any("millisecond" in loss for loss in manifest["dropped"])


@pytest.mark.integration
def test_aiperf_actual_pinned_parser_accepts_export(tmp_path):
    for name, data, mode in [
        ("length", independent(), "length"),
        ("prefix", prefix_data(), "prefix"),
    ]:
        path = tmp_path / name
        export_aiperf(
            data, path, starts={r.id: i * 1000 for i, r in enumerate(data.requests)}, mode=mode
        )
        report_path = tmp_path / f"{name}-parser.json"
        result = subprocess.run(
            [
                sys.executable,
                "scripts/verify_aiperf.py",
                str(path),
                "--source",
                "aiperf",
                "--report",
                str(report_path),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        report = json.loads(report_path.read_text())
        assert report["status"] == "PASS"
        assert report["rows"] == len(data.requests)
        assert report["negative_controls_rejected"] == 3


@pytest.mark.parametrize("damage", ["table", "bytes", "driver", "unit", "internal_wait_policy"])
def test_stream_rejects_inconsistent_bundle_even_if_rehashed(tmp_path, damage):
    from agentgen.exporters import _digest

    path = tmp_path / "export"
    manifest = export_canonical(independent(), path, starts={"early": 0, "late": 1000})
    if damage == "table":
        del manifest["files"]["events"]
    elif damage == "bytes":
        manifest["files"]["requests"]["bytes"] += 1
    else:
        manifest["timing"][damage] = "unknown"
    del manifest["manifest_hash"]
    manifest["manifest_hash"] = _digest(manifest)
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(AgentGenError):
        list(read_canonical_requests(path))


def test_each_canonical_read_verifies_every_file_once(tmp_path, monkeypatch):
    from pathlib import Path

    path = tmp_path / "export"
    manifest = export_canonical(independent(), path, starts={"early": 0, "late": 1000})
    checks = []
    original = Path.open

    def counted(file, mode="r", *args, **kwargs):
        if mode == "rb" and file.parent == path:
            checks.append(file.name)
        return original(file, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", counted)
    expected = sorted(record["path"] for record in manifest["files"].values())
    load_canonical(path)
    assert sorted(checks) == expected
    checks.clear()
    assert len(list(read_canonical_requests(path))) == 2
    assert sorted(checks) == expected

"""Downstream consumer tests. Input Artifact and source Corpus are moved away first."""

import hashlib
import json

import pytest

from agentgen.cli import main
from agentgen.construction import construct
from agentgen.corpus import Corpus
from agentgen.errors import AgentGenError
from agentgen.exporters import export_canonical, load_canonical
from agentgen.schema import (
    CorpusData,
    DatasetRevision,
    Event,
    ExecutionProfile,
    Request,
    Session,
    Turn,
)


def invoke(capsys, *args, expected=0):
    rc = main(list(map(str, args)))
    capture = capsys.readouterr()
    assert rc == expected, capture.out[:300]
    return json.loads(capture.out)


@pytest.fixture
def exported(tmp_path):
    d = DatasetRevision(
        id="test",
        revision="r1",
        adapter="fixture",
        adapter_version="1",
        source_url="urn:fixture",
        redistribution_allowed=True,
    )
    data = CorpusData(
        datasets=[d],
        requests=[
            Request(
                id=str(i),
                dataset_id="test",
                input_length=n,
                output_length=2,
                observed_arrival_us=100 + 3 * i,
                observed_duration_us=999,
            )
            for i, n in enumerate([5, 7, 9])
        ],
    )
    source = Corpus.write(tmp_path / "source", data)
    artifact = tmp_path / "artifact"
    result = construct(
        {
            "sources": [str(source.path)],
            "sampling_method": "random",
            "target": {
                "count": 3,
                "constraints": [{"feature": "input_length", "estimator": "mean", "target": 7}],
            },
            "arrival": {"process": "recorded", "alignment": "zero"},
        },
        artifact,
    )
    assert result["status"] == "satisfied"
    dest = tmp_path / "stream"
    export_canonical(artifact, dest)
    source.path.rename(tmp_path / "moved-corpus")
    artifact.rename(tmp_path / "moved-artifact")
    return dest


def test_standalone_canonical_cli_and_api(exported, capsys):
    report = invoke(capsys, "validate", exported)
    assert report["status"] == report["target_validation"]["status"] == "satisfied"
    assert report["target_validation"]["constraints"][0]["observed"] == 7
    assert report["profile_checked"] is True
    assert report["integrity"]["status"] == "satisfied"
    assert invoke(capsys, "inspect", exported)["manifest"]["format"] == "agentgen-stream-1"
    assert invoke(capsys, "audit", exported)["datasets"][0]["revision"] == "r1"
    stats = invoke(capsys, "stats", exported)["statistics"]
    assert stats["features"]["input_length"]["mean"] == 7
    assert stats["arrival"]["unit"] == "request"
    assert invoke(capsys, "compare", exported, exported)["status"] == "satisfied"
    from agentgen import api

    assert api.validate_canonical(exported) == report
    data, starts, profile = api.load_canonical(exported)
    assert profile.profiles == ["length_open_loop"]
    assert sorted(starts.values()) == [0, 3, 6]
    assert len(list(api.read_canonical_table(exported, "requests"))) == len(data.requests) == 3


def test_cli_cpu_replay_constant_and_mapping(exported, tmp_path, capsys):
    result = invoke(capsys, "replay", exported, "--service-us", 13)["runtime"]
    assert [(e["start_us"], e["finish_us"]) for e in result["events"]] == [
        (0, 13),
        (3, 16),
        (6, 19),
    ]
    assert result["metadata"]["service_time"] == "injected"
    assert result["metadata"]["constant_service_us"] == 13
    path = tmp_path / "durations.json"
    path.write_text(json.dumps({e["request_id"]: 13 for e in result["events"]}))
    assert invoke(capsys, "replay", exported, path)["runtime"]["events"] == result["events"]
    for args in [[], ["--service-us", -1], [path, "--service-us", 0]]:
        assert invoke(capsys, "replay", exported, *args, expected=2)["status"] == "invalid_spec"


def test_session_starts_and_tool_wait_are_applied_once(tmp_path, capsys):
    data = CorpusData(
        sessions=[Session(id="s", turn_ids=["t"])],
        turns=[Turn(id="t", session_id="s", event_ids=["e", "wait"])],
        events=[
            Event(
                id="wait",
                type="external_tool",
                external_duration_us=17,
                session_id="s",
                turn_id="t",
            ),
            Event(id="e", request_id="r", type="llm_request", session_id="s", turn_id="t"),
        ],
        requests=[
            Request(
                id="r", event_id="e", session_id="s", turn_id="t", input_length=2, output_length=1
            )
        ],
        edges=[{"src": "wait", "dst": "e"}],
    )
    dest = tmp_path / "session"
    export_canonical(
        data,
        dest,
        starts={"s": 3},
        arrival_driver="session",
        profile=ExecutionProfile(profiles=["session_dag"]),
    )
    report = invoke(capsys, "validate", dest)
    assert report["target_validation"]["status"] == "not_applicable"
    result = invoke(capsys, "replay", dest, "--service-us", 5)["runtime"]
    assert result["metadata"]["policy"] == "session"
    assert result["session_finishes_us"] == {"s": 25}
    assert invoke(capsys, "explore", dest, "--session", "s")["session"]["id"] == "s"


def test_normalized_only_not_reported_as_executable(tmp_path, capsys):
    dest = tmp_path / "normalized"
    export_canonical(CorpusData(requests=[Request(id="r")]), dest, starts={"r": 0})
    report = invoke(capsys, "validate", dest)
    assert report["profile_checked"] is False
    assert report["target_validation"]["status"] == "not_applicable"
    assert invoke(capsys, "replay", dest, "--service-us", 0, expected=2)["status"] == "unavailable"


def reseal(path, manifest):
    manifest.pop("manifest_hash")
    raw = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    manifest["manifest_hash"] = hashlib.sha256(raw).hexdigest()
    (path / "manifest.json").write_text(json.dumps(manifest))


@pytest.mark.parametrize("tamper", ["requests", "arrivals", "construction", "profile"])
def test_resealed_bundle_cannot_claim_previous_success(exported, tamper, capsys):
    manifest = json.loads((exported / "manifest.json").read_text())
    if tamper in ("requests", "arrivals"):
        info = manifest["files"][tamper]
        path = exported / info["path"]
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["input_length" if tamper == "requests" else "start_us"] += 1
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        info.update(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    elif tamper == "construction":
        del manifest["origin"]["construction"]
    else:
        manifest["output_policy"] = "live_generation"
    reseal(exported, manifest)
    with pytest.raises(AgentGenError):
        load_canonical(exported)
    assert invoke(capsys, "validate", exported, expected=2)["status"] != "satisfied"
    assert (
        invoke(capsys, "replay", exported, "--service-us", 1, expected=2)["status"] != "satisfied"
    )

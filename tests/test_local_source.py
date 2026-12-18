"""User-owned input never implies a measurement or a grant to redistribute."""

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from agentgen.api import Artifact, generate, ingest
from agentgen.errors import AgentGenError
from agentgen.exporters import export_canonical

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("suffix", ["csv", "jsonl"])
def test_local_example_is_reproducible_without_network(tmp_path, suffix):
    raw = ROOT / "examples" / f"requests.{suffix}"
    corpus = ingest("local", raw, tmp_path / "local", source_revision="v1")
    dataset = corpus.load().datasets[0]
    assert dataset.checksum == hashlib.sha256(raw.read_bytes()).hexdigest()
    assert not dataset.redistribution_allowed
    assert dataset.audit["requests"] == 6
    assert ingest("local", raw, corpus.path, source_revision="v1").revision == corpus.revision
    spec = yaml.safe_load((ROOT / "configs/workloads/local.yaml").read_text())
    spec["sources"] = [str(corpus.path)]
    dest = tmp_path / "sample"
    assert generate(spec, dest)["status"] == "satisfied"
    data = Artifact(dest).load()
    assert len(data.requests) == 4
    assert sorted(r.input_length for r in data.requests) == [256, 256, 768, 768]
    assert all(r.provenance["input_length"].state == "synthetic" for r in data.requests)
    with pytest.raises(AgentGenError, match="redistribution"):
        export_canonical(dest, tmp_path / "denied")
    assert not (tmp_path / "denied").exists()


def test_local_missing_unknown_and_recorded(tmp_path):
    raw = tmp_path / "r.csv"
    raw.write_text(
        "id,input_length,output_length,observed_arrival_us,provenance\nA,8,0,0,observed\nB,9,,,\n"
    )
    corpus = ingest("local", raw, tmp_path / "c", source_revision="r")
    a, b = sorted(corpus.load().requests, key=lambda r: r.source_id)
    assert a.output_length == a.observed_arrival_us == 0
    assert a.provenance["observed_arrival_us"].state == "observed"
    assert b.output_length is b.observed_arrival_us is None
    assert b.provenance["input_length"].state == "unknown"
    assert b.provenance["output_length"].state == "unknown"
    assert a.actual_output_length is None
    assert a.output_length_exact is None
    selected = ingest("local", raw, tmp_path / "only-a", source_revision="r", limit=1)
    assert selected.manifest["counts"]["requests"] == 1


@pytest.mark.parametrize(
    "rows,reason",
    [
        ("", "empty"),
        ("{}\n", "fields"),
        ("[]\n", "object"),
        ('{"id":"secret","input_length":true,"output_length":2}', "input_length"),
        ('{"id":"secret","input_length":1.0,"output_length":2}', "input_length"),
        ('{"id":"secret","input_length":-1,"output_length":2}', "input_length"),
        ('{"id":"secret","input_length":1,"output_length":2,"output_length":9}', "duplicate"),
        ('{"id":"secret","input_length":1,"output_length":2,"prompt":"secret"}', "fields"),
        ('{"id":"secret","input_length":1,"output_length":2,"provenance":"bogus"}', "provenance"),
        ('{"id":"secret",bad}', "JSON"),
        ('{"id":"secret","input_length":2,"output_length":3}\n' * 2, "duplicate"),
    ],
)
def test_local_bad_record_does_not_publish_or_log_payload(tmp_path, rows, reason):
    raw = tmp_path / "bad.jsonl"
    raw.write_text(rows)
    target = tmp_path / "out"
    with pytest.raises(AgentGenError, match=reason) as error:
        ingest("local", raw, target, source_revision="r")
    assert "secret" not in json.dumps(error.value.as_dict())
    assert not target.exists() and not (tmp_path / "out.audit.json").exists()


@pytest.mark.parametrize(
    "content",
    [
        "id,input_length,input_length,output_length\na,1,1,1",
        "id,input_length,output_length\na,1,1,extra",
        "id,input_length,output_length\na,1",
        "id,input_length,output_length\na,1,2.5",
        "id,input_length,output_length\na,1,2\n\n",
    ],
)
def test_csv_rejects_malformed_or_unaccounted_records(tmp_path, content):
    raw = tmp_path / "bad.csv"
    raw.write_text(content)
    with pytest.raises(AgentGenError, match="line"):
        ingest("local", raw, tmp_path / "out", source_revision="r")

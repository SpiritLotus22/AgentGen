"""Independent small/large stored-IR counterexamples; no validator supplies expectations."""

import hashlib
import json
import os
import shutil

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from agentgen.corpus import Corpus, CorpusWriter
from agentgen.schema import (
    ContextRelation,
    DatasetRevision,
    Edge,
    Event,
    Request,
    Sequence,
    SequenceSpan,
    Session,
    Turn,
)


@pytest.fixture(scope="module")
def stored_base(tmp_path_factory):
    path = tmp_path_factory.mktemp("storage-independent") / "valid"
    writer = CorpusWriter(path, batch_size=25000)
    writer.write(
        "datasets",
        [
            DatasetRevision(
                id="d",
                dataset_id="independent-review",
                revision="1",
                adapter="test",
                adapter_version="1",
                source_url="synthetic://storage-review",
                license="CC0",
            )
        ],
    )
    writer.write(
        "requests",
        [
            Request(
                id="r",
                dataset_id="d",
                session_id="s1",
                turn_id="t1",
                event_id="e1",
                input_sequence_id="base",
                input_length=3,
                output_length=0,
            )
        ],
    )
    # 100,001 actual rows, emitted in bounded Arrow batches rather than Request objects.
    for start in range(0, 100000, 25000):
        writer.write_requests_batch(
            pa.table({"id": [f"pad-{i}" for i in range(start, start + 25000)]})
        )
    writer.write(
        "sessions", [Session(id="s1", turn_ids=["t1", "t2"]), Session(id="s2", turn_ids=["t3"])]
    )
    writer.write(
        "turns",
        [
            Turn(
                id="t1", session_id="s1", event_ids=["e1", "e2"], root_ids=["e1"], sink_ids=["e2"]
            ),
            Turn(id="t2", session_id="s1", event_ids=["e3"], root_ids=["e3"], sink_ids=["e3"]),
            Turn(id="t3", session_id="s2", event_ids=["e4"], root_ids=["e4"], sink_ids=["e4"]),
        ],
    )
    writer.write(
        "events",
        [
            Event(id="e1", type="llm_request", request_id="r", session_id="s1", turn_id="t1"),
            Event(id="e2", type="barrier", session_id="s1", turn_id="t1"),
            Event(id="e3", type="barrier", session_id="s1", turn_id="t2"),
            Event(id="e4", type="barrier", session_id="s2", turn_id="t3"),
        ],
    )
    writer.write("edges", [Edge(src="e1", dst="e2"), Edge(src="e2", dst="e3")])
    writer.write(
        "sequences",
        [
            Sequence(id="base", length=3, tokens=[10, 20, 30], representation="tokens"),
            Sequence(id="copy", length=3, tokens=[10, 20, 30], representation="tokens"),
            Sequence(
                id="composite",
                length=3,
                parts=[SequenceSpan(sequence_id="base", stop=3)],
                representation="composite",
            ),
        ],
    )
    writer.write(
        "contexts",
        [
            ContextRelation(
                source_sequence_id="base", target_sequence_id="copy", policy="retain_all"
            )
        ],
    )
    return writer.finish().path


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest(path, value):
    value.pop("revision", None)
    value["revision"] = hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    (path / "manifest.json").write_text(json.dumps(value))


def _stored_case(stored_base, tmp_path, large, case):
    path = tmp_path / "corpus"
    shutil.copytree(stored_base, path, copy_function=os.link)
    # Replace the hardlinked manifest rather than modifying the shared baseline.
    manifest = json.loads((path / "manifest.json").read_text())
    (path / "manifest.json").unlink()
    if not large:
        manifest["tables"]["requests"] = manifest["tables"]["requests"][:1]
        manifest["counts"]["requests"] = 1

    def change(table, mutation):
        shard = manifest["tables"][table][0]
        file = path / shard["path"]
        original = pq.read_table(file)
        rows = original.to_pylist()
        mutation(rows)
        file.unlink()
        pq.write_table(pa.Table.from_pylist(rows, schema=original.schema), file)
        shard.update(rows=len(rows), bytes=file.stat().st_size, sha256=_hash(file))
        manifest["counts"][table] = sum(x["rows"] for x in manifest["tables"][table])

    if case == "bad_root":
        change("turns", lambda rows: rows[0].update(root_ids='["e2"]'))
    elif case == "bad_sink":
        change("turns", lambda rows: rows[0].update(sink_ids='["e1"]'))
    elif case == "empty_roots_sinks":
        change("turns", lambda rows: rows[0].update(root_ids="[]", sink_ids="[]"))
    elif case == "dangling_root":
        change("turns", lambda rows: rows[0].update(root_ids='["absent"]'))
    elif case == "empty_request_reference":
        change("requests", lambda rows: rows[0].update(session_id=""))
    elif case == "empty_sequence_reference":
        change("requests", lambda rows: rows[0].update(input_sequence_id=""))
    elif case == "cross_session_edge":
        change("edges", lambda rows: rows[1].update(dst="e4"))
    elif case == "cross_turn_membership":
        change("events", lambda rows: rows[1].update(turn_id="t2"))
    elif case == "backward_turn_edge":
        # e3 -> e1 is acyclic after deleting e2 -> e3, but reverses ordered Turns.
        change("edges", lambda rows: rows[1].update(src="e3", dst="e1"))
    elif case == "negative_event_interval":
        change("events", lambda rows: rows[1].update(observed_start_us=10, observed_end_us=9))
    elif case == "negative_turn_interval":
        change("turns", lambda rows: rows[0].update(observed_start_us=10, observed_end_us=9))
    elif case == "negative_session_interval":
        change("sessions", lambda rows: rows[0].update(observed_start_us=10, observed_end_us=9))
    elif case == "execution_cycle":
        change("edges", lambda rows: rows.append(dict(rows[0], src="e2", dst="e1")))
    elif case == "duplicate_edge":
        change("edges", lambda rows: rows.append(dict(rows[0])))
    elif case == "undeclared_boundary":
        change("edges", lambda rows: rows[1].update(src="outside", dst="e3"))
    elif case == "declared_boundary":
        change("edges", lambda rows: rows[1].update(src="outside", dst="e3"))
        change("events", lambda rows: rows[2].update(boundary_predecessors='["outside"]'))
    elif case == "internal_boundary":
        change("events", lambda rows: rows[2].update(boundary_predecessors='["e2"]'))
    elif case == "empty_boundary":
        change("edges", lambda rows: rows[1].update(src="", dst="e3"))
        change("events", lambda rows: rows[2].update(boundary_predecessors='[""]'))
    elif case == "composite_cycle":
        change(
            "sequences",
            lambda rows: rows[2].update(parts='[{"sequence_id":"composite","start":0,"stop":3}]'),
        )
    elif case == "composite_out_of_bounds":
        change(
            "sequences",
            lambda rows: rows[2].update(parts='[{"sequence_id":"base","start":0,"stop":4}]'),
        )
    elif case == "composite_wrong_length":
        change("sequences", lambda rows: rows[2].update(length=2))
    elif case == "composite_empty_reference":
        change(
            "sequences",
            lambda rows: rows[2].update(parts='[{"sequence_id":"","start":0,"stop":3}]'),
        )
    elif case == "context_out_of_bounds":
        change("contexts", lambda rows: rows[0].update(source_stop=4))
    elif case == "context_unequal_spans":
        change("contexts", lambda rows: rows[0].update(source_stop=2, target_stop=3))
    elif case == "context_content_mismatch":

        def payload(rows):
            value = json.loads(rows[1]["content"])
            value["tokens"] = json.dumps([10, 20, 99])
            rows[1]["content"] = json.dumps(value)

        change("payloads", payload)
    elif case == "malformed_payload_tokens":

        def payload(rows):
            value = json.loads(rows[1]["content"])
            value["tokens"] = [10, 20, 99]
            rows[1]["content"] = json.dumps(value)

        change("payloads", payload)
    elif case == "null_context_reference":
        change("contexts", lambda rows: rows[0].update(source_sequence_id=None, policy="unknown"))
    elif case == "invalid_context_policy":
        change("contexts", lambda rows: rows[0].update(policy="invented"))
    elif case == "invalid_event_type":
        change("events", lambda rows: rows[1].update(type="invented"))
    elif case == "null_request_semantics":
        change(
            "requests", lambda rows: rows[0].update(input_length=None, input_length_semantics=None)
        )
    elif case == "invalid_request_provenance":
        change(
            "requests",
            lambda rows: rows[0].update(provenance='{"input_length":{"state":"invented"}}'),
        )
    elif case == "manifest_count_understates":
        manifest["counts"]["requests"] = 1
    elif case != "valid":
        raise AssertionError(case)
    _manifest(path, manifest)
    return Corpus(path, memory_limit="256MB", threads=4)


INVALID_CASES = [
    "bad_root",
    "bad_sink",
    "dangling_root",
    "empty_request_reference",
    "empty_sequence_reference",
    "cross_session_edge",
    "cross_turn_membership",
    "backward_turn_edge",
    "negative_event_interval",
    "negative_turn_interval",
    "negative_session_interval",
    "execution_cycle",
    "duplicate_edge",
    "undeclared_boundary",
    "internal_boundary",
    "empty_boundary",
    "composite_cycle",
    "composite_out_of_bounds",
    "composite_wrong_length",
    "composite_empty_reference",
    "context_out_of_bounds",
    "context_unequal_spans",
    "context_content_mismatch",
    "malformed_payload_tokens",
    "null_context_reference",
    "invalid_context_policy",
    "invalid_event_type",
    "null_request_semantics",
    "invalid_request_provenance",
]


@pytest.mark.parametrize("large", [False, True], ids=["small", "100001-requests"])
@pytest.mark.parametrize("case", INVALID_CASES)
def test_invalid_stored_structure_rejected(stored_base, tmp_path, large, case):
    corpus = _stored_case(stored_base, tmp_path, large, case)
    assert corpus.manifest["counts"]["requests"] == (100001 if large else 1)
    with pytest.raises(ValueError):
        corpus.validate_structure()


@pytest.mark.parametrize("large", [False, True], ids=["small", "100001-requests"])
@pytest.mark.parametrize("case", ["valid", "empty_roots_sinks", "declared_boundary"])
def test_valid_stored_structure_accepted(stored_base, tmp_path, large, case):
    corpus = _stored_case(stored_base, tmp_path, large, case)
    assert corpus.validate_structure()["status"] == "satisfied"


def test_large_validation_does_not_load_request_objects(stored_base, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("large validation called Corpus.load")

    monkeypatch.setattr(Corpus, "load", forbidden)
    assert (
        Corpus(stored_base, memory_limit="256MB", threads=4).validate_structure()["status"]
        == "satisfied"
    )


def test_external_kahn_fallback_uses_real_memory_budget(stored_base):
    from agentgen.storage_validation import validate_large_metadata

    report = validate_large_metadata(Corpus(stored_base, memory_limit="32MB", threads=1))
    assert report["status"] == "satisfied"
    assert {graph["graph"]: graph["strategy"] for graph in report["graphs"]} == {
        "execution": "external_Kahn",
        "composite": "external_Kahn",
    }


def test_manifest_count_cannot_disable_large_corpus_guard(stored_base, tmp_path):
    # The Parquet shards still contain 100,001 rows and their hashes are valid.
    # A self-consistent manifest checksum does not establish a truthful count.
    with pytest.raises(ValueError):
        _stored_case(stored_base, tmp_path, True, "manifest_count_understates")

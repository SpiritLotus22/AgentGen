import pyarrow as pa
import pytest

from agentgen.corpus import Corpus, CorpusWriter
from agentgen.errors import AgentGenError
from agentgen.schema import (
    CorpusData,
    DatasetRevision,
    Edge,
    Event,
    ExecutionProfile,
    Request,
    Sequence,
)
from agentgen.validation import validate_data


def example():
    return CorpusData(
        datasets=[
            DatasetRevision(
                id="source",
                revision="r1",
                adapter="test",
                adapter_version="1",
                source_url="test://observed",
                license="CC0",
                redistribution_allowed=True,
            )
        ],
        requests=[
            Request(
                id="r1",
                dataset_id="source",
                input_length=3,
                output_length=0,
                input_sequence_id="i1",
                input_length_exact=True,
            )
        ],
        sequences=[
            Sequence(
                id="i1", length=3, tokens=[7, 8, 9], representation="tokens", tokenizer="test@1"
            )
        ],
    )


def test_unknown_is_not_zero_and_uncached_is_not_full():
    data = CorpusData(requests=[Request(id="missing", uncached_input_length=4, output_length=0)])
    report = validate_data(data, ExecutionProfile())
    assert report.status == "violated"
    assert [e["code"] for e in report.errors] == ["missing_length"]
    assert data.requests[0].input_length is None
    assert data.requests[0].output_length == 0


def test_exact_length_and_schema_version():
    with pytest.raises(ValueError, match="length mismatch"):
        Sequence(id="a", length=3, tokens=[11, 12, 13, 14])
    with pytest.raises(ValueError, match="unsupported schema"):
        CorpusData(schema_version="999")
    with pytest.raises(ValueError, match="vocabulary"):
        Sequence(id="a", length=1, tokens=[10], vocab_size=10)


def test_duplicate_dangling_and_cycles():
    data = CorpusData(
        requests=[Request(id="a"), Request(id="a", input_sequence_id="missing")],
        events=[Event(id="x", type="barrier"), Event(id="y", type="barrier")],
        edges=[Edge(src="x", dst="y"), Edge(src="y", dst="x")],
    )
    codes = {e["code"] for e in validate_data(data).errors}
    assert {"duplicate_id", "dangling_reference", "cycle"} <= codes


def test_roundtrip_projected_query_separate_payload_and_idempotence(tmp_path):
    data = example()
    corpus = Corpus.write(tmp_path / "corpus", data, batch_size=1)
    assert corpus.load() == data
    rows = list(corpus.scan(columns=["id", "input_length", "output_length"]))
    assert rows[0].to_pylist() == [{"id": "r1", "input_length": 3, "output_length": 0}]
    assert next(corpus.rows("sequences"))["tokens"] is None
    assert corpus.query("SELECT sum(input_length) AS n FROM requests").to_pylist() == [{"n": 3}]
    assert Corpus.write(tmp_path / "corpus", data).revision == corpus.revision
    with pytest.raises(AgentGenError, match="different data"):
        Corpus.write(tmp_path / "corpus", CorpusData(requests=[Request(id="other")]))
    with pytest.raises(AgentGenError, match="single SELECT"):
        corpus.query("DELETE FROM requests")
    with pytest.raises(AgentGenError, match="SQL query failed"):
        corpus.query("SELECT * FROM read_csv('/etc/passwd')")


def test_missing_or_corrupt_shard_fails(tmp_path):
    corpus = Corpus.write(tmp_path / "corpus", example())
    shard = next((corpus.path / "requests").glob("*.parquet"))
    shard.write_bytes(b"broken")
    with pytest.raises(AgentGenError, match="corrupt"):
        Corpus(corpus.path)


def test_columnar_length_only_no_fake_sessions(tmp_path):
    with CorpusWriter(tmp_path / "columnar", batch_size=2) as writer:
        writer.write_requests_batch(
            pa.table(
                {"id": ["a", "b", "c"], "input_length": [1, 2, 3], "output_length": [0, None, 4]}
            )
        )
    corpus = Corpus(tmp_path / "columnar")
    assert corpus.manifest["counts"]["requests"] == 3
    assert len(corpus.manifest["tables"]["requests"]) == 2
    assert "sessions" not in corpus.manifest["counts"]
    assert corpus.query("SELECT count(output_length) AS valid FROM requests").to_pylist() == [
        {"valid": 2}
    ]
    assert corpus.load().requests[1].output_length is None


def test_failed_writer_does_not_publish(tmp_path):
    target = tmp_path / "never-published"
    with pytest.raises(ValueError), CorpusWriter(target) as writer:
        writer.write("requests", [{"id": "bad", "input_length": -1}])
    assert not target.exists()

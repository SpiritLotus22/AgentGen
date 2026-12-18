"""Independent minimal counterexamples for the two new public schemas."""

import json

import pytest

from agentgen.adapters import ingest


def test_burstgpt_missing_and_zero(tmp_path):
    raw = tmp_path / "sample.csv"
    raw.write_text(
        "Timestamp,Model,Request tokens,Response tokens,Total tokens,Log Type\n0,m,0,0,0,API log\n1,x,7,2,9,Conversation log\n"
    )
    corpus = ingest("burstgpt", raw, tmp_path / "corpus", source_revision="test")
    corpus.verify()
    rows = list(corpus.rows("requests"))
    assert [(r["input_length"], r["output_length"], r["observed_arrival_us"]) for r in rows] == [
        (0, 0, 0),
        (7, 2, 1_000_000),
    ]
    assert [r["metadata"]["log_type"] for r in rows] == ["API log", "Conversation log"]
    for r in rows:
        assert all(
            r[k] is None
            for k in ["status", "session_id", "observed_duration_us", "input_sequence_id"]
        )


@pytest.mark.parametrize("bad", ["7,2,10,API log", "7,,7,API log", "7,2,9,API log,extra"])
def test_burstgpt_reject_inconsistent(tmp_path, bad):
    raw = tmp_path / "bad.csv"
    raw.write_text(
        f"Timestamp,Model,Request tokens,Response tokens,Total tokens,Log Type\n0,m,{bad}\n"
    )
    with pytest.raises(ValueError, match="BurstGPT"):
        ingest("burstgpt", raw, tmp_path / "corpus", source_revision="test")
    assert not (tmp_path / "corpus").exists()


def round_record(sid, key):
    return {
        "trace_key": key,
        "session_id": sid,
        "provider": "claude",
        "user": "u",
        "model": "m",
        "input_tokens_total": 12,
        "prefix_tokens": 10,
        "newly_append_tokens": 2,
        "output_tokens": 3,
        "reasoning_output_tokens": 2,
        "turn_id": "t",
        "claude_cache_read_input_tokens": 4,
        "timing_events": [
            {"event_type": "tool_call", "timestamp": "2026-01-01T00:00:00Z", "content": "omit"}
        ],
        "tools": [
            {
                "tool_name": "test",
                "tool_wall_latency_ms": 0,
                "arguments": "omit",
                "command_skeleton": "omit",
            }
        ],
    }


def test_tracelab_discontinuous_session(tmp_path):
    raw = tmp_path / "input.jsonl"
    raw.write_text(
        "".join(
            json.dumps(round_record(s, k)) + "\n" for s, k in [("a", "1"), ("b", "2"), ("a", "3")]
        )
    )
    corpus = ingest("tracelab", raw, tmp_path / "corpus", limit=1, source_revision="test")
    counts = corpus.verify()["counts"]
    assert counts["requests"] == 2 and counts["sessions"] == 1
    rows = list(corpus.rows("requests"))
    assert [r["source_id"] for r in rows] == ["1", "3"]
    assert {r["session_id"] for r in rows} == {next(corpus.rows("sessions"))["id"]}
    for r in rows:
        assert (r["input_length"], r["output_length"]) == (12, 3)
        assert all(
            r[k] is None
            for k in ["input_sequence_id", "observed_arrival_us", "observed_duration_us", "turn_id"]
        )
        meta = r["metadata"]
        assert meta["claude_cache_read_input_tokens"] == 4 and meta["prefix_tokens"] == 10
        assert meta["tools"] == [{"tool_name": "test", "tool_wall_latency_ms": 0}]
        assert "omit" not in json.dumps(meta)


@pytest.mark.parametrize(
    "change",
    [
        {"prefix_tokens": 11},
        {"newly_append_tokens": -1, "prefix_tokens": 13},
        {"provider": "codex"},
        {"user": "other"},
    ],
)
def test_tracelab_invalid_session(tmp_path, change):
    raw = tmp_path / "bad.jsonl"
    raw.write_text(
        json.dumps(round_record("a", "1")) + "\n" + json.dumps(round_record("a", "2") | change)
    )
    with pytest.raises(ValueError, match="TraceLab"):
        ingest("tracelab", raw, tmp_path / "corpus", source_revision="test")
    assert not (tmp_path / "corpus").exists()


@pytest.mark.parametrize("grain", ["request", "session"])
def test_independent_rounds_need_no_repeated_graph_scan(tmp_path, monkeypatch, grain):
    from agentgen import selection

    raw = tmp_path / "trace.jsonl"
    raw.write_text(
        "".join(
            json.dumps(round_record(s, k)) + "\n" for s, k in [("a", "1"), ("b", "2"), ("a", "3")]
        )
    )
    data = ingest("tracelab", raw, tmp_path / "corpus", source_revision="test").load()

    def unexpected(*args):
        pytest.fail("rebuilt the dependency index for independent records")

    monkeypatch.setattr(selection, "dependency_request_closure", unexpected)
    units = selection.units_from_data(data, grain)
    assert sorted(len(u.records) for u in units) == ([1, 1, 1] if grain == "request" else [1, 2])
    assert sorted(r["id"] for u in units for r in u.records) == sorted(r.id for r in data.requests)
    assert all(u.metadata["closure_added_request_ids"] == [] for u in units)

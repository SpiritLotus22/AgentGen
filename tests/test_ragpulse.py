import json

import pytest

from agentgen.adapters import ingest
from agentgen.errors import AgentGenError
from agentgen.schema import ExecutionProfile
from agentgen.selection import units_from_data
from agentgen.validation import validate_data


def trace(session="a", time="0", length=10):
    return {
        "session_id": session,
        "timestamp": time,
        "input_length": length,
        "output_length": 0,
        "hash_ids": {
            "sys_prompt": [1],
            "passages_ids": [2, 1, 2],
            "history": [],
            "user_input": [1],
            "web_search": [],
        },
    }


def corpus(tmp_path, records, **kwargs):
    raw = tmp_path / "0_trace.jsonl"
    raw.write_text("".join(json.dumps(r) + "\n" for r in records))
    return ingest("ragpulse", raw, tmp_path / "out", source_revision="fixture", **kwargs).load()


def test_ragpulse_observations_and_whole_session_limit(tmp_path):
    data = corpus(tmp_path, [trace(), trace("b"), trace("a", "2", 11)], limit=1)
    assert len(data.sessions) == 1 and data.sessions[0].source_id == "a"
    assert [r.observed_arrival_us for r in data.requests] == [0, 2_000_000]
    assert [r.source_id for r in data.requests] == ["0_trace.jsonl:0", "0_trace.jsonl:2"]
    for r in data.requests:
        assert r.output_length == 0 and r.observed_end_us is None
        assert r.metadata["hash_ids"] == trace()["hash_ids"]
        assert r.session_id == data.sessions[0].id and r.input_sequence_id is None
        assert r.time_info.resolution_us == 1_000_000
    assert not data.turns and not data.sequences and not data.edges
    for mode in ("prefix_open_loop", "session_dag"):
        assert validate_data(data, ExecutionProfile(profiles=[mode])).errors


def test_interleaved_sessions_remain_complete_after_filtering(tmp_path):
    data = corpus(tmp_path, [trace(), trace("b"), trace("a", "2", 11)])
    assert sorted(len(g.records) for g in units_from_data(data, "session")) == [1, 2]
    sid = data.sessions[0].id
    [group] = units_from_data(data, "session", filters={"session_id": [sid]})
    assert group.id == sid and len(group.records) == 2
    with pytest.raises(AgentGenError, match="violates request filter"):
        units_from_data(data, "session", filters={"input_length": 10})


@pytest.mark.parametrize(
    "change",
    [
        {"timestamp": "-1"},
        {"timestamp": "0.5"},
        {"timestamp": None},
        {"input_length": True},
        {"output_length": None},
        {"session_id": ""},
        {"hash_ids": {}},
        {"hash_ids": trace()["hash_ids"] | {"history": [None]}},
    ],
)
def test_ragpulse_invalid(tmp_path, change):
    with pytest.raises(ValueError, match="invalid RAGPulse"):
        corpus(tmp_path, [trace() | change])
    assert not (tmp_path / "out").exists()

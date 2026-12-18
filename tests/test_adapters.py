"""Hand-built raw records verify adapter semantics independently of parsers."""

import json
from datetime import UTC, datetime

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from agentgen.adapters import get_adapter, ingest
from agentgen.adapters.base import microseconds
from agentgen.schema import ExecutionProfile
from agentgen.validation import validate_data


def parse(tmp_path, name, rows, filename="source.jsonl", limit=None):
    path = tmp_path / filename
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    adapter = get_adapter(name)
    revision = adapter.revision(path, "fixture-v1")
    data = list(adapter.batches(path, revision, limit=limit))
    return revision, data


def test_azure_zero_missing_precision_and_idempotence(tmp_path):
    raw = tmp_path / "azure.csv"
    raw.write_text(
        "TIMESTAMP,ContextTokens,GeneratedTokens\n2024-01-01 00:00:00.000001,0,0\n2024-01-01 00:00:00.000002,17,3\n"
    )
    destination = tmp_path / "normalized"
    first = ingest("azure", raw, destination, source_revision="fixture")
    second = ingest("azure", raw, destination, source_revision="fixture")
    assert first.revision == second.revision
    data = first.load()
    assert [(r.input_length, r.output_length) for r in data.requests] == [(0, 0), (17, 3)]
    assert all(r.session_id is None and r.model is None for r in data.requests)
    assert data.requests[1].observed_arrival_us - data.requests[0].observed_arrival_us == 1
    assert data.sessions == []
    with pytest.raises(FileExistsError):
        ingest("azure", raw, destination, source_revision="changed")


def test_mooncake_partial_and_unknown_tail(tmp_path):
    _, [data] = parse(
        tmp_path,
        "mooncake",
        [{"timestamp": 1.25, "input_length": 1027, "output_length": 0, "hash_ids": [4, 9]}],
    )
    seq = data.sequences[0]
    assert [b.token_count for b in seq.blocks] == [512, 512]
    assert seq.unknown_tail_length == 3
    assert data.requests[0].observed_arrival_us == 1250
    assert data.requests[0].session_id is None
    with pytest.raises(ValueError, match="synthetic"):
        parse(tmp_path, "mooncake", [], filename="synthetic.jsonl")


def test_bailian_limit_keeps_entire_parent_component(tmp_path):
    rows = [
        {
            "timestamp": 0.1,
            "chat_id": 1,
            "parent_chat_id": -1,
            "turn": 1,
            "input_length": 17,
            "output_length": 2,
            "hash_ids": [3],
        },
        {
            "timestamp": 0.2,
            "chat_id": 2,
            "parent_chat_id": 1,
            "turn": 2,
            "input_length": 19,
            "output_length": 4,
            "hash_ids": [3],
        },
    ]
    _, [data] = parse(tmp_path, "bailian", rows, limit=1)
    assert len(data.requests) == 2 and len(data.sessions) == 1
    assert len({r.session_id for r in data.requests}) == 1
    assert data.sequences[0].blocks[0].hash_kind == "content"
    assert data.turns[0].think_time_us is None
    assert data.sessions[0].truncated is False


def test_agentx_local_namespace_and_unknown_nested_time(tmp_path):
    request = {"type": "n", "in": 64, "out": 2, "t": 0.25, "api_time": 0.01, "hash_ids": [7]}
    rows = [
        {
            "id": sid,
            "hash_id_scope": "local",
            "block_size": 64,
            "requests": [request, {"type": "subagent", "agent_id": "child", "requests": [request]}],
        }
        for sid in ["one", "two"]
    ]
    _, data = parse(tmp_path, "agentx", rows)
    assert data[0].requests[0].input_length == 64
    assert data[0].requests[0].input_length_exact is False
    assert data[0].requests[0].input_length_semantics == "full"
    assert data[0].requests[0].observed_arrival_us == 250000
    assert data[0].requests[1].observed_arrival_us is None
    assert data[0].turns == [] and data[0].events == []
    assert data[0].sequences[0].blocks[0].namespace != data[1].sequences[0].blocks[0].namespace
    report = validate_data(data[0], ExecutionProfile(profiles=["session_dag"]))
    assert any(e["code"] == "missing_causal_structure" for e in report.errors)


def free_record(step, start, end, **extra):
    return {
        "step": step,
        "start_ms": start,
        "end_ms": end,
        "turn_index": 0,
        "provider_tokens": {"prompt": 100, "completion": 4},
        "role_tokens": {"system": 16, "user": 3},
        "block_ids": [9],
        "tool_calls": [],
        **extra,
    }


def test_freeinference_provider_lengths_and_no_double_tool_gap(tmp_path):
    first = free_record(
        0, 1000, 1010, tool_calls=[{"call_index": 0, "name": "test", "latency_ms": 5}]
    )
    second = free_record(1, 1015, 1020, link_reason="tool_call_id")
    raw = {
        "session_id": "s",
        "week": "w",
        "day": "d",
        "start_ms": 1000,
        "end_ms": 1020,
        "requests": [first, second],
    }
    _, [data] = parse(tmp_path, "freeinference", [raw])
    assert data.requests[0].input_length == 19
    assert data.requests[0].source_input_length == 100
    assert data.requests[0].input_length_semantics == "full"
    assert data.requests[0].provenance["input_length"].state == "derived"
    assert data.sequences[0].unknown_tail_length == 3
    tools = [event for event in data.events if event.type == "external_tool"]
    assert [event.external_duration_us for event in tools] == [5000]
    assert all(edge.delay_us == 0 for edge in data.edges)
    assert data.sessions[0].truncated is False


def test_chutes_parquet_timestamp_and_missing_tokens(tmp_path):
    path = tmp_path / "source.parquet"
    pq.write_table(
        pa.table(
            {
                "invocation_id": [1, 2],
                "started_at": pa.array([1234567, None], type=pa.timestamp("us")),
                "completed_at": pa.array([1234570, None], type=pa.timestamp("us")),
                "it": [0.0, None],
                "ot": [3.0, None],
                "chute_id": ["a", "a"],
                "user_id": ["u", "u"],
                "rehash_round": [0, 1],
            }
        ),
        path,
    )
    adapter = get_adapter("chutes")
    [data] = list(adapter.batches(path, adapter.revision(path, "v1")))
    r, s = data.requests
    assert (r.observed_arrival_us, r.observed_duration_us) == (1234567, 3)
    assert r.time_info.relative is True and r.time_info.resolution_us == 1
    assert (r.input_length, s.input_length) == (0, None)
    assert r.client_id != s.client_id
    assert r.session_id is None


def test_wildchat_completion_is_not_arrival(tmp_path):
    path = tmp_path / "messages.parquet"
    ending = datetime(2024, 1, 1, tzinfo=UTC)
    conversation = [
        {"role": "user", "content": "fixture", "timestamp": None, "turn_identifier": "u"},
        {"role": "assistant", "content": "answer", "timestamp": ending, "turn_identifier": "a"},
    ]
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "conversation_hash": "not-unique",
                    "conversation": conversation,
                    "timestamp": ending,
                    "turn": 1,
                },
                {
                    "conversation_hash": "not-unique",
                    "conversation": conversation,
                    "timestamp": ending,
                    "turn": 1,
                },
            ]
        ),
        path,
    )
    adapter = get_adapter("wildchat")
    data = list(adapter.batches(path, adapter.revision(path, "v1")))
    r = data[0].requests[0]
    assert r.observed_arrival_us is None and r.observed_end_us == 1704067200000000
    assert data[0].sessions[0].observed_start_us is None
    assert data[0].sessions[0].observed_end_us == 1704067200000000
    assert data[0].sessions[0].id != data[1].sessions[0].id
    assert r.input_length is None and r.output_length is None
    assert data[0].sequences[0].messages == [{"role": "user", "content": "fixture"}]


def test_timestamp_rounding_is_integer_ties_even():
    assert microseconds("0.0000005", "s") == 0
    assert microseconds("0.0000015", "s") == 2
    assert microseconds(None, "ms") is None
    with pytest.raises(ValueError):
        microseconds("nan", "s")


def test_freeinference_unknown_dependency_rejects_causal(tmp_path):
    raw = {
        "session_id": "s",
        "week": "w",
        "day": "d",
        "start_ms": 0,
        "end_ms": 30,
        "requests": [free_record(0, 0, 10), free_record(1, 20, 30, link_reason=None)],
    }
    revision, [data] = parse(tmp_path, "freeinference", [raw])
    data.datasets = [revision]
    assert data.sessions[0].metadata["execution_dependencies_complete"] is False
    report = validate_data(data, ExecutionProfile(profiles=["session_dag"]))
    assert report.status == "violated"


def test_freeinference_negative_nested_residual_stays_unknown(tmp_path):
    nested = {
        "session_id": "child",
        "start_ms": 11,
        "end_ms": 20,
        "requests": [free_record(0, 11, 20)],
    }
    first = free_record(
        0, 0, 10, tool_calls=[{"call_index": 0, "latency_ms": 5, "subagent": nested}]
    )
    raw = {
        "session_id": "s",
        "week": "w",
        "day": "d",
        "start_ms": 0,
        "end_ms": 30,
        "requests": [first, free_record(1, 25, 30, link_reason="tool_call_id")],
    }
    revision, [data] = parse(tmp_path, "freeinference", [raw])
    data.datasets = [revision]
    tool = next(e for e in data.events if e.type == "external_tool")
    assert tool.external_duration_us is None
    assert data.sessions[0].metadata["incomplete_dependencies"][0]["observed_residual_ms"] == -5
    assert validate_data(data, ExecutionProfile(profiles=["session_dag"])).status == "violated"


def test_freeinference_week_namespace_cross_file_and_isolation(tmp_path):
    raw = {
        "session_id": "s",
        "week": "week-one",
        "day": "day-one",
        "start_ms": 0,
        "end_ms": 10,
        "requests": [free_record(0, 0, 10)],
    }
    revision_a, [first] = parse(tmp_path, "freeinference", [raw], filename="day-one.jsonl")
    raw["day"] = "day-two"
    revision_b, [second] = parse(tmp_path, "freeinference", [raw], filename="day-two.jsonl")
    assert revision_a.id != revision_b.id
    assert first.sequences[0].blocks[0].namespace == second.sequences[0].blocks[0].namespace
    assert (
        first.sequences[0].blocks[0].namespace == "freeinference:release:fixture-v1:week:week-one"
    )
    raw["week"] = "week-two"
    _, [third] = parse(tmp_path, "freeinference", [raw], filename="week-two.jsonl")
    assert first.sequences[0].blocks[0].namespace != third.sequences[0].blocks[0].namespace
    adapter = get_adapter("freeinference")
    path = tmp_path / "day-one.jsonl"
    changed = adapter.revision(path, "another-public-release")
    [fourth] = list(adapter.batches(path, changed))
    assert first.sequences[0].blocks[0].namespace != fourth.sequences[0].blocks[0].namespace


@pytest.mark.parametrize("next_turn", [False, True])
def test_negative_tool_latency_keeps_observation_without_a_wait(tmp_path, next_turn):
    first = free_record(
        0,
        0,
        10,
        tool_calls=[
            {"call_index": 0, "latency_ms": -180},
            {"call_index": 1, "latency_ms": 0},
        ],
    )
    second = free_record(1, 20, 30, turn_index=int(next_turn), link_reason="tool_call_id")
    raw = {
        "session_id": "s",
        "week": "w",
        "day": "d",
        "start_ms": 0,
        "end_ms": 30,
        "requests": [first, second],
    }
    revision, [data] = parse(tmp_path, "freeinference", [raw])
    data.datasets = [revision]
    bad, zero = [e for e in data.events if e.type == "external_tool"]
    assert bad.external_duration_us is None and bad.metadata["source_shared_latency_ms"] == -180
    assert bad.provenance["external_duration_us"].state == "unknown"
    assert (
        zero.external_duration_us == 0
        and zero.provenance["external_duration_us"].state == "observed"
    )
    # A later request in the same turn has its own observed end.
    assert data.turns[0].observed_end_us == (None if next_turn else 30_000)
    assert data.turns[0].think_time_us is None
    assert not any(e.dst == data.requests[1].event_id for e in data.edges)
    assert (
        data.sessions[0].metadata["incomplete_dependencies"][0]["reason"] == "negative_tool_latency"
    )
    assert validate_data(data, ExecutionProfile(profiles=["session_dag"])).status == "violated"


@pytest.mark.parametrize("bad_limit", [0, -1, True, 1.5])
def test_ingest_requires_positive_integer_limit(tmp_path, bad_limit):
    with pytest.raises(ValueError, match="positive integer"):
        ingest("azure", tmp_path / "unused", tmp_path / "bad", source_revision="1", limit=bad_limit)
    assert not (tmp_path / "bad").exists()

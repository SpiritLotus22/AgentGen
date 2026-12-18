"""Check compressed cumulative histories against explicit token-position paths."""

import json
import random

import pytest

from agentgen.adapters.freeinference import FreeInferenceAdapter
from agentgen.corpus import CorpusWriter
from agentgen.errors import AgentGenError
from agentgen.prefix_runs import RunIndex, expand, pack
from agentgen.schema import Sequence


def reference(ids, length, ns="week-a"):
    history = []
    for i, x in enumerate(ids):
        key = ns, str(x), min(16, length - i * 16)
        yield key, tuple(history)
        history.append(key)


def seq(i, ids, length):
    return Sequence(
        id=str(i),
        length=length,
        representation="symbolic",
        unknown_tail_length=max(0, length - 16 * len(ids)),
        payload_ref=str(i),
    )


def test_run_history_independent_oracle():
    rng = random.Random(20261216)
    for _ in range(500):
        index = RunIndex()
        parents = {}
        expected = True
        items = []
        for i in range(3):
            ids = [rng.randrange(7) for _ in range(rng.randrange(6))]
            length = 16 * len(ids) + rng.choice([-6, 0, 3]) if ids else 0
            ns = rng.choice(["a", "a", "b"])
            paths = list(reference(ids, length, ns))
            for key, history in paths:
                if parents.setdefault(key, history) != history:
                    expected = False
            s = seq(i, ids, length).model_dump()
            encoded = json.dumps(pack(ns, ids))
            items.append((s, encoded))
            assert [
                (x["namespace"], x["identity"], x["token_count"]) for x in expand(s, encoded)
            ] == [key for key, _ in paths]
        try:
            for row, payload in items:
                index.add(row, payload)
            index.finish()
            valid = True
        except ValueError:
            valid = False
        assert expected == valid


@pytest.mark.parametrize(
    "runs",
    [
        [[0, 0]],
        [[1, 2], [3, 1]],
        [[0, 1.5]],
        [[0, -1]],
        [[0, 4]],
        [[True, 3]],
        [[0, 2]],
        [[2**63, 3]],
    ],
)
def test_malformed_runs(runs):
    with pytest.raises(ValueError):
        expand(seq(1, [0, 1, 2], 48).model_dump(), json.dumps({"namespace": "n", "runs": runs}))


def test_parent_conflict_inside_run(tmp_path):
    writer = CorpusWriter(tmp_path / "bad", packed_prefix=True, metadata={"prefix_blocks": 5})
    sequences = [seq(0, [2, 3, 4], 48), seq(1, [0, 3], 32)]
    writer.write_prefix_runs(sequences, {"0": pack("week", [2, 3, 4]), "1": pack("week", [0, 3])})
    with pytest.raises(AgentGenError, match="stored prefix identity mismatch"):
        writer.finish()
    assert not (tmp_path / "bad").exists()


def test_selective_and_full_roundtrip(tmp_path):
    raw = tmp_path / "small.jsonl"
    source = {
        "week": "w",
        "day": "d",
        "start_ms": 1,
        "end_ms": 5,
        "session_id": "test",
        "requests": [
            {
                "step": i,
                "turn_index": i,
                "start_ms": i + 1,
                "end_ms": i + 2,
                "role_tokens": {"user": length},
                "provider_tokens": {"completion": 3},
                "block_ids": ids,
            }
            for i, (ids, length) in enumerate([([2, 3, 4], 41), ([2, 3, 8], 51), ([], 12)])
        ],
    }
    raw.write_text(json.dumps(source))
    adapter = FreeInferenceAdapter()
    ds = adapter.revision(raw, "test")
    expanded = adapter._session(source, ds, 0)
    packed = {}
    data = adapter._session(source, ds, 0, packed_payloads=packed)
    writer = CorpusWriter(
        tmp_path / "corpus", datasets=[ds], packed_prefix=True, metadata={"prefix_blocks": 6}
    )
    for table in ("sessions", "turns", "requests", "events", "edges"):
        writer.write(table, getattr(data, table))
    writer.write_prefix_runs(data.sequences, packed)
    c = writer.finish()
    assert c.load().sequences == expanded.sequences
    assert c.load(include_payload=False).sequences == data.sequences
    with pytest.raises(AgentGenError, match="budget"):
        c.load(max_payload_blocks=5)
    selected = list(c.rows("sequences", ids=[expanded.sequences[1].id], include_payload=True))
    assert len(selected) == 1 and Sequence.model_validate(selected[0]) == expanded.sequences[1]


def test_source_runs_preserve_nested_edges_and_turn_boundary(tmp_path):
    raw = tmp_path / "input.jsonl"
    raw.write_text("{}")
    adapter = FreeInferenceAdapter()
    rev = adapter.revision(raw, "test")

    def record(i, turn, start):
        return {
            "step": i,
            "turn_index": turn,
            "start_ms": start,
            "end_ms": start + 1,
            "role_tokens": {"user": 41},
            "provider_tokens": {"completion": 2},
            "block_ids": [7, 8, 12],
            "link_reason": "tool_call_id",
        }

    first = record(0, 0, 0)
    first["tool_calls"] = [
        {
            "call_index": 0,
            "latency_ms": 5,
            "subagent": {
                "session_id": "child",
                "start_ms": 2,
                "end_ms": 3,
                "requests": [record(0, 0, 2)],
            },
        },
        {"call_index": 1, "latency_ms": 5},
    ]
    source = {
        "week": "w",
        "day": "d",
        "session_id": "parent",
        "start_ms": 0,
        "end_ms": 10,
        "requests": [first, record(1, 0, 6), record(2, 1, 9)],
    }
    ordinary = {}
    expected = adapter._session(source, rev, 0, packed_payloads=ordinary)
    for row in [*source["requests"], first["tool_calls"][0]["subagent"]["requests"][0]]:
        row["block_ids"] = {"runs": [[7, 2], [12, 1]]}
    actual = {}
    part = adapter._session(source, rev, 0, packed_payloads=actual, source_runs=True)
    assert ordinary == actual and expected == part
    assert len(part.requests) == 4 and len(part.turns) == 2
    a, b = part.turns
    assert a.root_ids == [part.requests[0].event_id]
    assert a.sink_ids == [part.requests[2].event_id]
    assert b.root_ids == b.sink_ids == [part.requests[-1].event_id]
    assert a.think_time_us == 2000
    assert set(a.event_ids).isdisjoint(b.event_ids)
    assert all(seq.unknown_tail_length == 0 for seq in part.sequences)
    with pytest.raises(ValueError, match="compact source"):
        adapter._session(source, rev, 0, source_runs=True)
    with pytest.raises(ValueError, match="expected an array"):
        adapter._session(source, rev, 0)


@pytest.mark.parametrize(
    "bad", [[[1, 0]], [[1, 1], [2, 1]], [[0, 1200001]], [[False, 1]], [[2**63, 1]], None]
)
def test_compact_source_reject_bad_ranges(bad):
    from agentgen.prefix_runs import run_length

    with pytest.raises(ValueError):
        run_length(bad)


def test_physical_payload_rows_do_not_decode_as_entities(tmp_path):
    writer = CorpusWriter(tmp_path / "data")
    writer.write(
        "sequences",
        [
            Sequence(id=k, representation="text", text="example", length_exact=False)
            for k in ("one", "two")
        ],
    )
    c = writer.finish()
    rows = list(c.rows("payloads", ids=["two"]))
    assert len(rows) == 1 and rows[0]["id"] == "two"
    assert json.loads(rows[0]["content"]) == {"text": "example"}
    assert list(c.rows("payloads", ids=[])) == []

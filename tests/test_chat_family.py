"""Causal scheduling and unscored completion writes on tiny recorded conversations."""

import hashlib
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError
from tokenizers import Tokenizer, models, pre_tokenizers

from agentgen import cache_study
from agentgen.api import (
    Artifact,
    CacheCase,
    ChatFamily,
    ExecutionProfile,
    LocalTokenizer,
    build_chat_family,
    export_token_trace,
    ingest,
    read_chat_order,
    read_token_trace,
)
from agentgen.chat_family import ChatArm, _histories, _schedule
from agentgen.cli import main
from agentgen.errors import AgentGenError
from agentgen.exporters import _digest

SPEC = {"service_us": 7, "arms": [{"name": "fixed", "missing_think_us": 11}]}


@pytest.fixture
def chat(tmp_path):
    words = ["unknown", "user", "assistant", "red", "blue", "green", "yellow"]
    tokenizer = Tokenizer(
        models.WordLevel(dict(zip(words, range(len(words)))), unk_token="unknown")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    template = "{% for m in messages %}{{ m.role }} {{ m.content }} {% endfor %}assistant"
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": template}))
    tok = LocalTokenizer(tmp_path, revision="fixture@1")
    raw = tmp_path / "sample.parquet"
    messages = [
        {"role": role, "content": word}
        for role, word in zip(["user", "assistant"] * 2, words[3:], strict=True)
    ]
    pq.write_table(
        pa.Table.from_pylist([{"conversation_hash": "test", "conversation": messages}]), raw
    )
    data = ingest(
        "wildchat", raw, tmp_path / "corpus", source_revision="fixture", tokenizer=tok
    ).load()
    a = Artifact.write(
        tmp_path / "artifact",
        data,
        kind="portable",
        starts={data.sessions[0].id: 3},
        plan={"arrival": {"driver": "session"}},
        profile=ExecutionProfile(
            profiles=["content_replay"],
            tokenizer=tok.revision,
            template=tok.template_revision,
            output_policy="live_generation",
        ),
    )
    trace = tmp_path / "trace"
    export_token_trace(a, trace, tokenizer=tok, mode="real")
    return a, trace, tmp_path / "family"


def test_chat_cli_join_and_cache_binding(chat, tmp_path, capsys):
    a, trace, out = chat
    cfg = tmp_path / "family.json"
    cfg.write_text(json.dumps(SPEC))
    assert main(["chat-family", str(a.path), str(trace), str(cfg), str(out)]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["verified_transitions"] == 1 and info["arms"]["fixed"]["synthetic_waits"] == 1
    rows = read_chat_order(a, trace, out, "fixed")
    assert [(r["ready_us"], r["start_us"], r["finish_us"]) for r in rows] == [
        (3, 3, 10),
        (21, 21, 28),
    ]
    assert [(r["think_before_us"], r["think_synthetic"]) for r in rows] == [
        (None, False),
        (11, True),
    ]
    assert "input_ids" not in (out / "arm-00.jsonl").read_text()
    case = CacheCase(
        name="pair",
        trace=str(trace),
        order="chat",
        artifact=str(a.path),
        schedule_dir=str(out),
        arm="fixed",
        write_replies=True,
    )
    meta, accesses = cache_study._load_case(case)
    assert meta["history_spans"] == [[0, 0], [3, 1]] and meta["input_tokens"] == 10
    assert [len(ids) for ids in accesses] == [3, 4, 7, 8]
    assert accesses[1] == accesses[2][:4]
    assert accesses[3][-1] != accesses[1][-1]
    without, prompts = cache_study._load_case(case.model_copy(update={"write_replies": False}))
    assert without["order_sha256"] == meta["order_sha256"] and prompts == accesses[::2]
    with pytest.raises(AgentGenError, match="independent"):
        cache_study._load_case(CacheCase(name="plain", trace=str(trace)))
    with pytest.raises(AgentGenError, match="unknown chat arm"):
        read_chat_order(a, trace, out, "other")


def test_unset_think_aborts_all_arms(chat):
    a, trace, out = chat
    with pytest.raises(AgentGenError, match="unknown wait") as err:
        build_chat_family(
            a, trace, {"service_us": 1, "arms": [*SPEC["arms"], {"name": "unset"}]}, out
        )
    assert err.value.status == "unavailable" and not out.exists()


@pytest.mark.parametrize(
    "change", ["messages", "prefix", "truncated", "turn", "reply", "provenance"]
)
def test_refuse_inconsistent_history(chat, change):
    a, trace, _ = chat
    data = a.load()
    source, rows = read_token_trace(trace)
    seq = {s.id: s for s in data.sequences}
    first, second = data.requests
    inp = seq[second.input_sequence_id]
    answer = seq[first.output_sequence_id]
    if change == "messages":
        inp.messages[1]["content"] = "wrong"
    elif change == "prefix":
        answer.tokens[0] += 1
    elif change == "truncated":
        data.sessions[0].truncated = True
    elif change == "turn":
        data.turns[0].index = 2
    elif change == "reply":
        answer.tokens = None
    else:
        answer.provenance.pop("text")
    with pytest.raises(AgentGenError):
        _histories(data, rows, source["tokenizer"])


@pytest.mark.parametrize(
    "change", ["ready_us", "session_id", "think_synthetic", "swap", "count", "binding"]
)
def test_rehash_does_not_authorize_changed_schedule(chat, change):
    a, trace, out = chat
    report = build_chat_family(a, trace, SPEC, out)
    report.pop("manifest_hash")
    spec = report["arms"]["fixed"]["schedule"]
    path = out / spec["path"]
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    if change == "swap":
        rows.reverse()
    elif change == "count":
        rows.pop()
    elif change == "binding":
        report["token_trace_hash"] = "0" * 64
    else:
        rows[-1][change] = {"ready_us": 9, "session_id": "foreign", "think_synthetic": 1}[change]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    spec.update(
        bytes=path.stat().st_size,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        rows=len(rows),
    )
    report["manifest_hash"] = _digest(report)
    (out / "manifest.json").write_text(json.dumps(report))
    with pytest.raises(AgentGenError) as error:
        read_chat_order(a, trace, out, "fixed")
    assert error.value.status == "violated"


def test_fcfs_ties_and_known_zero_wait():
    streams = {
        "b": [{"request_id": "b0", "think_after_us": None}, {"request_id": "b1"}],
        "a": [
            {"request_id": "a0", "think_after_us": 0},
            {"request_id": "a1", "think_after_us": 3},
            {"request_id": "a2"},
        ],
    }
    rows = _schedule(streams, {"a": 0, "b": 0}, 5, ChatArm(name="wait", missing_think_us=8))
    assert [(r["request_id"], r["ready_us"], r["start_us"]) for r in rows] == [
        ("a0", 0, 0),
        ("b0", 0, 5),
        ("a1", 5, 10),
        ("a2", 18, 18),
        ("b1", 18, 23),
    ]
    assert [r["think_synthetic"] for r in rows] == [False, False, False, False, True]


@pytest.mark.parametrize(
    "bad",
    [
        {"service_us": True},
        {"service_us": 0},
        {"arms": []},
        {"arms": SPEC["arms"] * 2},
        {"arms": [{"name": "a", "missing_think_us": -1}]},
        {"arms": [{"name": "a", "missing_think_us": False}]},
    ],
)
def test_invalid_family(bad):
    with pytest.raises(ValidationError):
        ChatFamily.model_validate(SPEC | bad)


@pytest.mark.parametrize(
    "bad",
    [
        {"order": "chat", "schedule_dir": "dir", "arm": "fixed"},
        {"order": "chat", "schedule_dir": "dir", "artifact": "a"},
        {"order": "chat", "arm": "fixed", "artifact": "a"},
        {"write_replies": True},
        {"arm": "fixed"},
        {"artifact": "a"},
        {
            "order": "chat",
            "arm": "fixed",
            "artifact": "a",
            "schedule_dir": "dir",
            "write_replies": 1,
        },
    ],
)
def test_invalid_chat_case(bad):
    with pytest.raises(ValidationError):
        CacheCase(name="x", trace="t", **bad)


def test_write_lookup_never_scores_as_a_request():
    # First prompt fits one page. Its reply fills a second page, reused next turn.
    # The final completion needs a third page and is clipped. Probe lengths stay 3+5.
    inputs = [[1, 2, 3], [1, 2, 3, 4], [1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6]]
    paths = [[1], [1, 2], [1, 2], [1, 2, 3]]
    slots = np.array([0, 1, 0, 1, 2, 3, 0, 1, 2, 3], dtype="<i8")
    receipt = {
        "page_size": 2,
        "capacity_tokens": 4,
        "matched_slots_sha256": hashlib.sha256(slots.tobytes()).hexdigest(),
        "events": [
            {"matched": m, "requested_eviction": 0, "freed": [], "resident": n}
            for m, n in [(0, 2), (2, 4), (4, 4), (4, 4)]
        ],
    }
    case = {
        "name": "test",
        "input_tokens": 8,
        "write_replies": True,
        "history_spans": [[0, 0], [3, 1]],
    }
    point = cache_study._point(case, inputs, paths, [0, 0, 1, 2], 2, 4, receipt)
    assert point["sglang_fraction"] == point["reference_fraction"] == 0.5
    assert point["partial_tail_tokens"] == 2 and point["admitted_tokens"] == 6
    assert point["capacity_clipped_writes"] == 1 and point["capacity_clipped_requests"] == 0
    assert point["history"]["matched_prior_reply_tokens"] == 1
    assert point["history"]["matched_prior_prompt_tokens"] == 3
    receipt["events"][1]["matched"] = 0
    with pytest.raises(AgentGenError):
        cache_study._point(case, inputs, paths, [0, 0, 1, 2], 2, 4, receipt)

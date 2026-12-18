"""Check WildChat sampling, raw text, independent Qwen serialization and FCFS schedules."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer
from wildchat_lengths import expected_prompt

from agentgen.api import Artifact, read_token_trace


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_cohort(root, raw, pin, tok, token_pin):
    meta = json.loads((root / "cohort.json").read_text())
    seed = meta["seed"]
    eligible = [i for i, row in enumerate(raw) if row["turn"] >= meta["min_turns"]]
    ranking = [(hashlib.sha256(f"{seed}/{i}".encode()).hexdigest(), i) for i in eligible]
    expected = sorted(i for _, i in sorted(ranking)[: meta["sessions"]])
    assert expected == meta["selected_rows"]
    assert len(eligible) == meta["eligible"] == len(raw) - meta["excluded_short"]
    assert meta["unselected_eligible"] == len(eligible) - len(expected)
    a = Artifact(root / "artifact")
    data = a.load()
    src, rows = read_token_trace(root / "tokens")
    assert src["manifest_hash"] == meta["trace_hash"]
    assert a.manifest["manifest_hash"] == meta["artifact_hash"] == src["artifact_manifest_hash"]
    assert meta["source_sha256"] == data.datasets[0].checksum == pin["sha256"]
    assert meta["source_revision"] == data.datasets[0].revision == pin["source_revision"]
    assert src["tokenizer"] == meta["tokenizer"]
    assert src["tokenizer"]["tokenizer_sha256"] == token_pin["sha256"]
    assert all(t.think_time_us is None for t in data.turns)
    by_turn = {r.turn_id: r for r in data.requests}
    inputs = {r["request_id"]: r["input_ids"] for r in rows}
    seq = {s.id: s for s in data.sequences}
    indices = []
    requests = tokens = replies = 0
    for session in data.sessions:
        key, pos = session.source_id.rsplit(":", 1)
        indices.append(int(pos))
        row = raw[int(pos)]
        assert key == row["conversation_hash"] and not session.truncated
        messages = [{"role": m["role"], "content": m["content"]} for m in row["conversation"]]
        steps = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
        assert len(steps) == len(session.turn_ids) == row["turn"]
        prefix = []
        for tid, j in zip(session.turn_ids, steps, strict=True):
            req = by_turn[tid]
            assert req.source_id == f"{key}:{pos}:{j}" and req.session_id == session.id
            inp, ans = seq[req.input_sequence_id], seq[req.output_sequence_id]
            assert inp.messages == messages[:j] and ans.text == messages[j]["content"]
            ids = tok.encode(expected_prompt(messages[:j]), add_special_tokens=False).ids
            reply = tok.encode(messages[j]["content"], add_special_tokens=False).ids
            assert ids == inputs[req.id] == inp.tokens and len(ids) == req.planned_input_length
            assert reply == ans.tokens and len(reply) == req.planned_output_length
            assert prefix == ids[: len(prefix)]
            prefix = ids + reply
            tokens += len(ids)
            replies += len(reply)
            requests += 1
    assert sorted(indices) == expected and len(indices) == meta["sessions"]
    assert requests == len(data.requests) == len(inputs) == meta["requests"]
    assert tokens == meta["input_tokens"] == src["total_input_tokens"]
    return {
        "seed": seed,
        "sessions": len(indices),
        "requests": requests,
        "verified_transitions": requests - len(indices),
        "prompt_tokens": tokens,
        "recorded_reply_tokens": replies,
    }, indices


def verify(roots):
    pin = json.loads(Path("configs/datasets/wildchat_source.json").read_text())
    assert sha(pin["path"]) == pin["sha256"]
    raw = pq.read_table(
        pin["path"], columns=["conversation_hash", "conversation", "turn"]
    ).to_pylist()
    token = json.loads(Path("configs/datasets/tokenizer.json").read_text())["tokenizer"]
    file = next(x for x in token["files"] if x["path"].endswith("/tokenizer.json"))
    assert sha(file["path"]) == file["sha256"]
    tok = Tokenizer.from_file(file["path"])
    samples, seen = [], set()
    for root in roots:
        result, indices = verify_cohort(root, raw, pin, tok, file)
        seen.update(indices)
        samples.append(result)
    return {
        "status": "passed",
        "samples": samples,
        "distinct_rows": len(seen),
        "distinct_row_requests": sum(raw[i]["turn"] for i in seen),
    }


def chat_inputs(case, meta, source, rows, family, schedule):
    """Recompute the next eligible head by scanning sessions, independent of the heap."""
    assert source["driver"] == "session" and source["mode"] == "real"
    assert not source["independent_requests"] and source["requires_artifact_for_dependencies"]
    assert family["format"] == "agentgen-chat-family-1" and family["status"] == "satisfied"
    assert family["token_trace_hash"] == source["manifest_hash"]
    a = Artifact(case["artifact"])
    assert (
        a.manifest["manifest_hash"]
        == family["artifact_manifest_hash"]
        == source["artifact_manifest_hash"]
        == meta["artifact_manifest_hash"]
    )
    data = a.load()
    arm = next(x for x in family["config"]["arms"] if x["name"] == case["arm"])
    reqs = {r.turn_id: r for r in data.requests}
    turns = {t.id: t for t in data.turns}
    seq = {s.id: s for s in data.sequences}
    trace = {r["request_id"]: r["input_ids"] for r in rows}
    sessions = {s.id: s.turn_ids for s in data.sessions}
    ready = dict(a.manifest["starts"])
    count = {s: 0 for s in sessions}
    spans = []
    inputs = {}
    free = 0
    assert len(schedule) == len(trace) == family["requests"]
    assert meta["write_replies"] is case["write_replies"]
    for slot in schedule:
        sid = min(ready, key=lambda s: (ready[s], s))
        i = count[sid]
        tids = sessions[sid]
        r = reqs[tids[i]]
        time = ready.pop(sid)
        start = max(time, free)
        free = start + family["config"]["service_us"]
        prior = turns[tids[i - 1]].think_time_us if i else None
        missing = i > 0 and prior is None
        assert slot == {
            "request_id": r.id,
            "session_id": sid,
            "turn_index": i,
            "ready_us": time,
            "start_us": start,
            "finish_us": free,
            "think_synthetic": missing,
            "think_before_us": arm["missing_think_us"] if missing else prior,
        }
        prompt = trace[r.id]
        response = seq[r.output_sequence_id].tokens
        assert prompt == seq[r.input_sequence_id].tokens
        if i:
            prev = reqs[tids[i - 1]]
            prev_prompt = trace[prev.id]
            prev_reply = seq[prev.output_sequence_id].tokens
            p, q = len(prev_prompt), len(prev_reply)
            assert prompt[: p + q] == prev_prompt + prev_reply
            spans.append([p, q])
        else:
            spans.append([0, 0])
        inputs[(r.id, "prompt")] = prompt
        if case["write_replies"]:
            inputs[(r.id, "reply")] = prompt + response
        count[sid] += 1
        if count[sid] < len(tids):
            wait = turns[tids[i]].think_time_us
            ready[sid] = free + (arm["missing_think_us"] if wait is None else wait)
    assert not ready and spans == meta["history_spans"]
    return inputs


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots", type=Path, nargs="+")
    print(json.dumps(verify(p.parse_args().roots), indent=2))

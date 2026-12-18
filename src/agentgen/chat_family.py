"""Paired FCFS schedules for verified, frozen multi-turn chat histories."""

import json
from heapq import heapify, heappop, heappush
from pathlib import Path

from pydantic import Field, StrictInt, model_validator

from ._bundle import _digest, _publish, _staging, _write_rows, read_manifest, verify_file
from .artifact import Artifact
from .errors import AgentGenError
from .exporters import _prepare, _source_licenses
from .schema import Model
from .token_trace import read_token_trace

FORMAT = "agentgen-chat-family-1"
POLICY = "serial FCFS, ties by session ID; next ready = prior finish + think"
SERVICE = "synthetic constant microseconds, single serial server"


class ChatArm(Model):
    name: str = Field(min_length=1)
    missing_think_us: StrictInt | None = Field(default=None, ge=0)


class ChatFamily(Model):
    service_us: StrictInt = Field(gt=0)
    arms: list[ChatArm] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_names(self):
        if len({a.name for a in self.arms}) != len(self.arms):
            raise ValueError("duplicate chat arm name")
        return self


def _check(condition, message, status="violated"):
    if not condition:
        raise AgentGenError(message, status=status)


def _histories(data, rows, tokenizer):
    """Require one assistant event per turn and exact message and token inheritance."""
    turns = {t.id: t for t in data.turns}
    events = {e.id: e for e in data.events}
    requests = {r.id: r for r in data.requests}
    seqs = {s.id: s for s in data.sequences}
    records = {r["request_id"]: r for r in rows}
    _check(
        bool(data.sessions)
        and not data.edges
        and not data.contexts
        and len(events) == len(turns) == len(requests),
        "expected simple sequential chat sessions",
        "unavailable",
    )
    _check(
        len(records) == len(rows) and requests.keys() == records.keys(), "chat request set differs"
    )
    sessions = {}
    seen = set()
    for session in data.sessions:
        _check(
            session.turn_ids and not session.truncated, "need complete chat sessions", "unavailable"
        )
        history = []
        prior = None
        for i, tid in enumerate(session.turn_ids):
            t = turns[tid]
            _check(
                t.index == i
                and t.session_id == session.id
                and len(t.event_ids) == 1
                and t.event_ids == t.root_ids == t.sink_ids
                and t.completion_rule == "all_sinks",
                "expected ordered single-event chat turns",
                "unavailable",
            )
            e = events[t.event_ids[0]]
            _check(
                e.type == "llm_request"
                and e.request_id in requests
                and not e.boundary_predecessors,
                "expected one self-contained request per turn",
                "unavailable",
            )
            req = requests[e.request_id]
            row = records[req.id]
            _check(
                req.id not in seen
                and e.turn_id == req.turn_id == row["turn_id"] == tid
                and e.session_id == req.session_id == row["session_id"] == session.id
                and req.event_id == e.id
                and row["dataset_id"] == req.dataset_id
                and row["group_id"] == req.group_id
                and row["start_us"] is None,
                "chat event, request or trace linkage differs",
            )
            seen.add(req.id)
            inp = seqs.get(req.input_sequence_id)
            reply = seqs.get(req.output_sequence_id)
            _check(
                inp
                and inp.messages
                and reply
                and reply.text is not None
                and reply.messages is None
                and reply.tokens is not None
                and inp.provenance.get("messages")
                and inp.provenance["messages"].state in {"observed", "derived"}
                and reply.provenance.get("text")
                and reply.provenance["text"].state == "observed",
                "need frozen messages and recorded assistant replies",
                "unavailable",
            )
            _check(
                inp.template == tokenizer["template_revision"]
                and inp.template
                and inp.tokenizer == reply.tokenizer == tokenizer["revision"]
                and inp.tokens == row["input_ids"]
                and row["input_length"] == req.planned_input_length
                and len(reply.tokens) == row["output_length"] == req.planned_output_length
                and row["output_length_semantics"] == req.output_length_semantics,
                "chat payload or tokenizer differs from the artifact",
            )
            messages = inp.messages
            if prior is None:
                roles = [m["role"] for m in messages]
                _check(
                    roles in (["user"], ["system", "user"]),
                    "unknown initial chat history",
                    "unavailable",
                )
                prev_in = prev_out = 0
            else:
                last, answer = prior
                _check(
                    messages[-1]["role"] == "user"
                    and messages[:-1]
                    == [*last.messages, {"role": "assistant", "content": answer.text}],
                    "next prompt does not retain the recorded conversation",
                )
                prev_in, prev_out = len(last.tokens), len(answer.tokens)
                _check(
                    inp.tokens[: prev_in + prev_out] == last.tokens + answer.tokens,
                    "recorded message history is not an exact token prefix",
                    "unavailable",
                )
            history.append(
                {
                    **row,
                    "recorded_output_ids": reply.tokens,
                    "turn_index": i,
                    "prior_prompt_tokens": prev_in,
                    "prior_reply_tokens": prev_out,
                    "think_after_us": t.think_time_us,
                }
            )
            prior = inp, reply
        sessions[session.id] = history
    _check(seen == requests.keys(), "chat does not cover every request exactly once")
    _check(len(seen) > len(sessions), "no follow-up turns in this sample", "unavailable")
    return sessions


def _load(artifact, trace):
    a = artifact if isinstance(artifact, Artifact) else Artifact(artifact)
    data, starts, profile, driver, origin = _prepare(a, None, None)
    source, rows = read_token_trace(trace)
    _check(
        source["artifact_manifest_hash"] == origin["artifact_manifest_hash"]
        and source["artifact_semantic_hash"] == origin["artifact_semantic_hash"],
        "chat trace is bound to another artifact",
    )
    _check(
        driver == source["driver"] == "session"
        and source["mode"] == "real"
        and source["input_provenance"] == "retokenized_text"
        and source["requires_artifact_for_dependencies"] is True
        and source["independent_requests"] is False
        and profile.context_policy == "fixed_input"
        and profile.initial_state is None,
        "chat family requires a real cold fixed-input session trace",
        "unavailable",
    )
    _check(
        source["sources"] == _source_licenses(data)
        and all(d.redistribution_allowed for d in data.datasets),
        "chat trace source or permission mismatch",
    )
    _check(
        all(d.metadata.get("target_tokenizer") == source["tokenizer"] for d in data.datasets),
        "chat tokenizer fingerprint mismatch",
    )
    _check(a.validate_targets(data).get("status") == "satisfied", "unsatisfied chat artifact")
    streams = _histories(data, rows, source["tokenizer"])
    return source, starts, streams


def _schedule(streams, starts, service, arm):
    # Only roots are exogenous. Later turns enter the queue at completion + wait.
    queue = [(starts[sid], sid, 0, None, False) for sid in streams]
    heapify(queue)
    rows = []
    free = 0
    while queue:
        ready, sid, i, think, filled = heappop(queue)
        seq = streams[sid]
        r = seq[i]
        start = max(ready, free)
        free = start + service
        rows.append(
            {
                "request_id": r["request_id"],
                "session_id": sid,
                "turn_index": i,
                "ready_us": ready,
                "start_us": start,
                "finish_us": free,
                "think_before_us": think,
                "think_synthetic": filled,
            }
        )
        if i + 1 < len(seq):
            delay = r["think_after_us"]
            missing = delay is None
            if missing:
                delay = arm.missing_think_us
            _check(
                delay is not None, "unknown wait requires explicit missing_think_us", "unavailable"
            )
            heappush(queue, (free + delay, sid, i + 1, delay, missing))
    return rows


def _summary(rows):
    last = {}
    distances = []
    for i, r in enumerate(rows):
        sid = r["session_id"]
        if sid in last:
            distances.append(i - last[sid] - 1)
        last[sid] = i
    return {
        "synthetic_waits": sum(r["think_synthetic"] for r in rows),
        "mean_intervening_requests": sum(distances) / len(distances),
        "queue_wait_us": sum(r["start_us"] - r["ready_us"] for r in rows),
        "last_finish_us": rows[-1]["finish_us"],
    }


def _metadata(source, streams):
    return {
        "artifact_manifest_hash": source["artifact_manifest_hash"],
        "token_trace_hash": source["manifest_hash"],
        "sessions": len(streams),
        "requests": source["requests"]["rows"],
        "verified_transitions": source["requests"]["rows"] - len(streams),
    }


def build_chat_family(artifact, trace, config, destination):
    """Publish schedules only. The source artifact and input trace stay immutable."""
    spec = ChatFamily.model_validate(config)
    source, starts, streams = _load(artifact, trace)
    plans = [_schedule(streams, starts, spec.service_us, a) for a in spec.arms]
    path, staging = _staging(destination)
    arms = {}
    for i, (arm, rows) in enumerate(zip(spec.arms, plans, strict=True)):
        arms[arm.name] = {**_summary(rows), "schedule": _write_rows(staging, f"arm-{i:02d}", rows)}
    return _publish(
        path,
        staging,
        {
            "format": FORMAT,
            "status": "satisfied",
            "policy": POLICY,
            "service_semantics": SERVICE,
            "config": spec.model_dump(mode="json"),
            **_metadata(source, streams),
            "arms": arms,
        },
    )


def _read_chat(artifact, trace, directory, arm):
    """Recheck the entire conversation and recompute the requested schedule before use."""
    root = Path(directory)
    report = read_manifest(root, FORMAT, status="violated")
    digest = report["manifest_hash"]
    _check(
        report["service_semantics"] == SERVICE
        and report["status"] == "satisfied"
        and report["policy"] == POLICY,
        "invalid chat manifest",
    )
    cfg = ChatFamily.model_validate(report["config"])
    names = [a.name for a in cfg.arms]
    _check(set(names) == set(report["arms"]), "chat arm list differs from configuration")
    if arm not in names:
        raise AgentGenError("unknown chat arm")
    index = names.index(arm)
    source, starts, streams = _load(artifact, trace)
    _check(
        all(report[k] == v for k, v in _metadata(source, streams).items()),
        "chat family binding mismatch",
    )
    rows = _schedule(streams, starts, cfg.service_us, cfg.arms[index])
    meta = report["arms"][arm]
    spec = meta["schedule"]
    path = verify_file(
        root, spec, filename=f"arm-{index:02d}.jsonl", rows=len(rows), status="violated"
    )
    _check(
        all(meta[k] == v for k, v in _summary(rows).items())
        and _digest([json.loads(line) for line in path.read_text().splitlines()]) == _digest(rows),
        "chat schedule violates completion or wait semantics",
    )
    return source, digest, [dict(streams[r["session_id"]][r["turn_index"]], **r) for r in rows]


def read_chat_order(artifact, trace, directory, arm):
    """Join a verified schedule to the original prompts and recorded replies in memory."""
    return _read_chat(artifact, trace, directory, arm)[2]

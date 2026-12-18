"""Cross-entity invariants and capability validation, separate from construction."""

from __future__ import annotations

from collections import Counter, deque
from typing import Any

from pydantic import Field

from .prefix import token_identity_compatible, token_identity_conflicts, validate_block_relations
from .schema import CorpusData, ExecutionProfile, Model


class ValidationReport(Model):
    status: str
    errors: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[dict[str, Any]] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)


def validate_data(data: CorpusData, profile: ExecutionProfile | None = None) -> ValidationReport:
    """Validate normalized data or an explicitly requested executable capability set."""
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    def fail(code: str, entity: str, detail: str) -> None:
        errors.append({"code": code, "entity": entity, "detail": detail})

    indexes = {}
    for table in ("datasets", "requests", "sessions", "turns", "events", "sequences"):
        entities = getattr(data, table)
        ids = [e.id for e in entities]
        for ident, n in Counter(ids).items():
            if n > 1:
                fail("duplicate_id", ident, table)
        indexes[table] = {e.id: e for e in entities}
    requests, sequences = indexes["requests"], indexes["sequences"]
    sessions, turns, events = indexes["sessions"], indexes["turns"], indexes["events"]

    def ref(value: str | None, table: str, owner: str) -> None:
        if value is not None and value not in indexes[table]:
            fail("dangling_reference", owner, f"{table}:{value}")

    for table in indexes:
        for entity in getattr(data, table):
            if table != "datasets":
                ref(entity.dataset_id, "datasets", entity.id)
            start, end = (
                getattr(entity, "observed_start_us", None),
                getattr(entity, "observed_end_us", None),
            )
            if table != "requests" and start is not None and end is not None and end < start:
                fail(
                    "negative_observed_interval", entity.id, "recorded end precedes recorded start"
                )

    for r in data.requests:
        for value, table in (
            (r.session_id, "sessions"),
            (r.turn_id, "turns"),
            (r.event_id, "events"),
            (r.input_sequence_id, "sequences"),
            (r.output_sequence_id, "sequences"),
        ):
            ref(value, table, r.id)
        if r.turn_id in turns and r.session_id != turns[r.turn_id].session_id:
            fail("inconsistent_membership", r.id, "turn and request sessions disagree")
        if r.event_id in events and events[r.event_id].request_id != r.id:
            fail("inconsistent_membership", r.id, "request/event reciprocal link disagrees")
        for side in ("input", "output"):
            seq = sequences.get(getattr(r, f"{side}_sequence_id"))
            planned = getattr(r, f"planned_{side}_length")
            expected = planned if planned is not None else getattr(r, f"{side}_length")
            actual = getattr(r, f"actual_{side}_length")
            if seq is not None and seq.length_exact and seq.length is not None:
                exact = planned is not None or getattr(r, f"{side}_length_exact") is not False
                if exact and expected is not None and expected != seq.length:
                    fail("length_mismatch", r.id, f"{side} sequence/planned or source length")
                if actual is not None and actual != seq.length:
                    fail("length_mismatch", r.id, f"{side} actual payload length")
                if r.tokenizer and seq.tokenizer and r.tokenizer != seq.tokenizer:
                    fail("tokenizer_mismatch", r.id, f"{side} sequence tokenizer")
        if r.input_length is not None and r.input_length_semantics != "full":
            fail(
                "length_semantics", r.id, "input_length must be full; use uncached/source metadata"
            )
        if (
            r.observed_start_us is not None
            and r.observed_end_us is not None
            and r.observed_end_us < r.observed_start_us
        ):
            fail(
                "negative_observed_interval",
                r.id,
                "preserve raw anomaly in audit before normalization",
            )

    for session in data.sessions:
        if len(set(session.turn_ids)) != len(session.turn_ids):
            fail("duplicate_membership", session.id, "turn_ids")
        for tid in session.turn_ids:
            ref(tid, "turns", session.id)
            if tid in turns and turns[tid].session_id != session.id:
                fail("inconsistent_membership", session.id, tid)
    for turn in data.turns:
        for field in ("event_ids", "root_ids", "sink_ids"):
            values = getattr(turn, field)
            if len(values) != len(set(values)):
                fail("duplicate_membership", turn.id, field)
        ref(turn.session_id, "sessions", turn.id)
        if turn.session_id in sessions and turn.id not in sessions[turn.session_id].turn_ids:
            fail("inconsistent_membership", turn.id, "missing from session.turn_ids")
        for eid in turn.event_ids + turn.root_ids + turn.sink_ids:
            ref(eid, "events", turn.id)
            if eid in events and events[eid].turn_id != turn.id:
                fail("inconsistent_membership", turn.id, eid)
        if turn.completion_rule == "explicit" and turn.completion_event_id not in turn.event_ids:
            fail("invalid_completion", turn.id, "explicit completion event missing")
    for event in data.events:
        for boundary in event.boundary_predecessors:
            if not boundary or boundary in events:
                fail(
                    "invalid_boundary_predecessor",
                    event.id,
                    "boundary must name a nonempty external event",
                )
        ref(event.session_id, "sessions", event.id)
        ref(event.turn_id, "turns", event.id)
        ref(event.request_id, "requests", event.id)
        if event.turn_id in turns and event.id not in turns[event.turn_id].event_ids:
            fail("inconsistent_membership", event.id, "missing from turn.event_ids")
        if event.turn_id in turns and event.session_id != turns[event.turn_id].session_id:
            fail("inconsistent_membership", event.id, "event and turn sessions disagree")
        if event.request_id in requests:
            linked = requests[event.request_id]
            if (
                linked.event_id != event.id
                or linked.turn_id != event.turn_id
                or linked.session_id != event.session_id
            ):
                fail(
                    "inconsistent_membership",
                    event.id,
                    "event/request reciprocal membership disagrees",
                )
        if event.type == "llm_request" and event.request_id is None:
            fail("missing_request", event.id, "LLM event requires request_id")
        if event.type != "llm_request" and event.request_id is not None:
            fail("unexpected_request", event.id, event.type)

    indegree = dict.fromkeys(events, 0)
    successors = {eid: [] for eid in events}
    predecessors = {eid: [] for eid in events}
    seen_edges = set()
    turn_positions = {
        tid: (session.id, index)
        for session in data.sessions
        for index, tid in enumerate(session.turn_ids)
    }
    for edge in data.edges:
        key = (edge.src, edge.dst, edge.type)
        if key in seen_edges:
            fail("duplicate_edge", edge.dst, edge.src)
        seen_edges.add(key)
        ref(edge.dst, "events", edge.src)
        boundary = edge.dst in events and edge.src in events[edge.dst].boundary_predecessors
        if not boundary:
            ref(edge.src, "events", edge.dst)
        if edge.type == "execution" and edge.src in events and edge.dst in events:
            successors[edge.src].append(edge.dst)
            predecessors[edge.dst].append(edge.src)
            indegree[edge.dst] += 1
            if events[edge.src].session_id != events[edge.dst].session_id:
                fail("cross_session_dependency", edge.dst, "not supported without explicit policy")
            source_turn = turn_positions.get(events[edge.src].turn_id)
            target_turn = turn_positions.get(events[edge.dst].turn_id)
            if (
                source_turn is not None
                and target_turn is not None
                and source_turn[0] == target_turn[0]
                and source_turn[1] > target_turn[1]
            ):
                fail(
                    "backward_turn_dependency",
                    edge.dst,
                    "execution edge points to an earlier user turn",
                )
    queue = deque(k for k, v in indegree.items() if v == 0)
    visited = 0
    while queue:
        node = queue.popleft()
        visited += 1
        for child in successors[node]:
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    if visited != len(events):
        fail("cycle", "events", "execution dependencies contain a cycle")
    for turn in data.turns:
        members = set(turn.event_ids)
        roots = {e for e in members if not (set(predecessors.get(e, [])) & members)}
        sinks = {e for e in members if not (set(successors.get(e, [])) & members)}
        if turn.root_ids and set(turn.root_ids) != roots:
            fail("invalid_roots", turn.id, "declared roots disagree with graph")
        if turn.sink_ids and set(turn.sink_ids) != sinks:
            fail("invalid_sinks", turn.id, "declared sinks omit or add branches")
        if turn.completion_rule == "explicit" and sinks != {turn.completion_event_id}:
            fail(
                "invalid_completion",
                turn.id,
                "explicit completion event must join all required branches",
            )

    sequence_dependencies = {s.id: [] for s in data.sequences}
    for seq in data.sequences:
        if seq.parts is not None:
            total = 0
            complete = True
            for part in seq.parts:
                ref(part.sequence_id, "sequences", seq.id)
                parent = sequences.get(part.sequence_id)
                sequence_dependencies[seq.id].append(part.sequence_id)
                stop = part.stop if part.stop is not None else (parent.length if parent else None)
                if stop is None:
                    complete = False
                elif stop < part.start or (
                    parent and parent.length is not None and stop > parent.length
                ):
                    fail("invalid_span", seq.id, part.sequence_id)
                else:
                    total += stop - part.start
            if complete and seq.length_exact and seq.length is not None and total != seq.length:
                fail("length_mismatch", seq.id, "composite spans")
    sequence_degree = dict.fromkeys(sequences, 0)
    sequence_successors = {sid: [] for sid in sequences}
    for child, parents in sequence_dependencies.items():
        for parent in parents:
            if parent in sequences:
                sequence_degree[child] += 1
                sequence_successors[parent].append(child)
    ready = deque(sid for sid, degree in sequence_degree.items() if degree == 0)
    removed = 0
    while ready:
        parent = ready.popleft()
        removed += 1
        for child in sequence_successors[parent]:
            sequence_degree[child] -= 1
            if sequence_degree[child] == 0:
                ready.append(child)
    if removed != len(sequences):
        fail(
            "sequence_cycle",
            next(sid for sid, degree in sequence_degree.items() if degree),
            "composite reference cycle",
        )
    for ctx in data.contexts:
        ref(ctx.source_sequence_id, "sequences", ctx.target_sequence_id)
        ref(ctx.target_sequence_id, "sequences", ctx.source_sequence_id)
        source, target = (
            sequences.get(ctx.source_sequence_id),
            sequences.get(ctx.target_sequence_id),
        )
        for seq, start, stop in (
            (source, ctx.source_start, ctx.source_stop),
            (target, ctx.target_start, ctx.target_stop),
        ):
            if seq:
                effective_stop = stop if stop is not None else seq.length
                if effective_stop is not None and (
                    effective_stop < start
                    or (seq.length is not None and effective_stop > seq.length)
                ):
                    fail("invalid_context_span", seq.id, "out of range")
        if source and target and ctx.policy in {"retain_all", "retain_span"}:
            source_stop = ctx.source_stop if ctx.source_stop is not None else source.length
            target_stop = ctx.target_stop if ctx.target_stop is not None else target.length
            if (
                source_stop is not None
                and target_stop is not None
                and source_stop - ctx.source_start != target_stop - ctx.target_start
            ):
                fail("context_span_length_mismatch", target.id, source.id)
        if (
            source
            and target
            and source.tokens is not None
            and target.tokens is not None
            and ctx.policy in {"retain_all", "retain_span"}
        ):
            if not token_identity_compatible(source, target):
                if profile is not None or token_identity_conflicts(source, target):
                    fail(
                        "context_tokenizer_mismatch",
                        target.id,
                        "retained token IDs require compatible known tokenizer and template",
                    )
                    continue
                warnings.append(
                    {
                        "code": "context_identity_unverified",
                        "entity": target.id,
                        "detail": "encoding unknown; integer span agreement alone cannot certify token identity",
                    }
                )
            left = source.tokens[ctx.source_start : ctx.source_stop]
            right = target.tokens[ctx.target_start : ctx.target_stop]
            if left != right:
                fail("context_content_mismatch", target.id, source.id)

    try:
        validate_block_relations(data.sequences, resolver=sequences)
    except ValueError as error:
        fail("prefix_identity_conflict", "sequences", str(error))

    if profile:
        accepted = {
            "length_open_loop",
            "prefix_open_loop",
            "session_dag",
            "prefix_session_dag",
            "content_replay",
        }
        for name in profile.profiles:
            if name not in accepted:
                fail("unknown_profile", name, "unsupported execution profile")
        causal = any("session_dag" in name for name in profile.profiles)
        prefix = any(name.startswith("prefix") for name in profile.profiles)
        content = "content_replay" in profile.profiles
        for r in data.requests:
            isl = r.planned_input_length if r.planned_input_length is not None else r.input_length
            osl = (
                r.planned_output_length if r.planned_output_length is not None else r.output_length
            )
            if isl is None or osl is None:
                fail("missing_length", r.id, "executable request needs full ISL/OSL")
            if (
                profile.context_limit is not None
                and isl is not None
                and osl is not None
                and isl + osl > profile.context_limit
            ):
                fail("context_limit", r.id, "planned input+output exceeds configured context")
            if causal and (r.session_id is None or r.turn_id is None or r.event_id is None):
                fail("missing_causal_structure", r.id, "session/turn/event required")
            seq = sequences.get(r.input_sequence_id)
            if prefix and (
                seq is None or all(v is None for v in (seq.blocks, seq.tokens, seq.parts))
            ):
                fail("missing_prefix", r.id, "known or explicit synthetic identity required")
            if content:
                if seq is None or all(v is None for v in (seq.tokens, seq.text, seq.messages)):
                    fail("missing_content", r.id, "content replay requires materialized payload")
                elif profile.tokenizer is None or seq.tokenizer != profile.tokenizer:
                    fail(
                        "target_tokenizer_unverified",
                        r.id,
                        "explicit compatible tokenizer required",
                    )
                if seq and profile.template is not None and seq.template != profile.template:
                    fail(
                        "target_template_unverified", r.id, "sequence template differs from target"
                    )
                if r.template is not None and profile.template != r.template:
                    fail("target_template_unverified", r.id, "request template differs from target")
                if profile.output_policy == "fixed_length_for_reference_simulation":
                    fail(
                        "invalid_output_policy",
                        r.id,
                        "real API cannot promise simulation fixed length",
                    )
        if causal:
            for e in data.events:
                if e.turn_id is None or e.session_id is None:
                    fail(
                        "missing_causal_structure",
                        e.id,
                        "causal event requires session/turn membership",
                    )
                if e.type in {"external_tool", "delay"} and e.external_duration_us is None:
                    fail("missing_external_duration", e.id, e.type)
            for session in data.sessions:
                if session.metadata.get(
                    "execution_dependencies_complete"
                ) is False or session.metadata.get("incomplete_dependencies"):
                    fail(
                        "incomplete_dependencies",
                        session.id,
                        "source evidence leaves causal dependencies unresolved",
                    )
                if session.truncated:
                    warnings.append({"code": "truncated_session", "entity": session.id})
                for tid in session.turn_ids[:-1]:
                    if tid in turns and turns[tid].think_time_us is None:
                        fail("missing_think_time", tid, "causal inter-turn wait unknown")
    return ValidationReport(
        status="satisfied" if not errors else "violated",
        errors=errors,
        warnings=warnings,
        counts={k: len(v) for k, v in indexes.items()},
    )

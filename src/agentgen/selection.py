"""Explicit selection grains and dependency-closed bounded data extraction."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, get_args

import pyarrow.dataset as ds

from .arrival import check_recorded_requests
from .corpus import SCHEMAS, Corpus
from .errors import AgentGenError
from .schema import CorpusData, Request, canonical_json, request_features
from .targets import SamplingUnit


def _request_filters(filters: dict[str, Any]):
    """Normalize equality and membership without implicit SQL or Python casts."""
    for name, value in filters.items():
        field = "dataset_id" if name == "source" else name
        if field not in Request.model_fields:
            raise AgentGenError(f"unknown request filter {name}")
        values = value if isinstance(value, list) else [value]
        annotation = Request.model_fields[field].annotation
        types = (
            (dict,) if field in SCHEMAS["requests"][1] else get_args(annotation) or (annotation,)
        )
        if any(item is not None and type(item) not in types for item in values):
            raise AgentGenError(f"invalid value type for request filter {name}")
        yield field, values


def request_filter_sql(filters: dict[str, Any]) -> tuple[str, list]:
    """Match the feature view before sampling, including planned lengths and NULL."""
    clauses, params = [], []
    for field, values in _request_filters(filters):
        expr = f'"{field}"'
        if field in ("input_length", "output_length"):
            expr = f'COALESCE("planned_{field}", {expr})'
        alternatives = []
        if None in values:
            alternatives.append(f"{expr} IS NULL")
        literals = [v for v in values if v is not None]
        if literals:
            if field == "provenance":
                # request_features derives provenance after decoding the stored row.
                raise AgentGenError(
                    "derived provenance filter requires a full scan", status="unavailable"
                )
            if field in SCHEMAS["requests"][1]:
                literals = [canonical_json(v) for v in literals]
            alternatives.append(f"{expr} IN ({','.join('?' for _ in literals)})")
            params.extend(literals)
        clauses.append("(" + " OR ".join(alternatives) + ")" if alternatives else "FALSE")
    return " AND ".join(clauses) or "TRUE", params


def dependency_request_closure(data: CorpusData, request_ids: set[str]) -> set[str]:
    """Include causal ancestors, earlier sequential turns and retained output producers."""
    requests = {r.id: r for r in data.requests}
    events = {e.id: e for e in data.events}
    parents: dict[str, set[str]] = defaultdict(set)
    for edge in data.edges:
        if edge.type == "execution":
            parents[edge.dst].add(edge.src)
    turn_requests: dict[str, set[str]] = defaultdict(set)
    producers = {r.output_sequence_id: r.id for r in data.requests if r.output_sequence_id}
    context_parents: dict[str, set[str]] = defaultdict(set)
    for ctx in data.contexts:
        if ctx.source_sequence_id in producers:
            context_parents[ctx.target_sequence_id].add(producers[ctx.source_sequence_id])
    for r in data.requests:
        turn_requests[r.turn_id].add(r.id)
    result = set(request_ids)
    if not result <= requests.keys():
        raise AgentGenError("selection refers to unknown requests")
    while True:
        before = len(result)
        event_queue = [requests[rid].event_id for rid in result if requests[rid].event_id]
        visited = set()
        while event_queue:
            eid = event_queue.pop()
            if eid in visited:
                continue
            visited.add(eid)
            if eid in events and events[eid].request_id:
                result.add(events[eid].request_id)
            event_queue.extend(parents[eid])
        for session in data.sessions:
            selected_indices = [
                i for i, tid in enumerate(session.turn_ids) if turn_requests[tid] & result
            ]
            if selected_indices:
                for tid in session.turn_ids[: max(selected_indices)]:
                    result.update(turn_requests[tid])
        for rid in tuple(result):
            result.update(context_parents[requests[rid].input_sequence_id])
        if len(result) == before:
            return result


def units_from_data(
    data: CorpusData | Corpus,
    grain: str = "request",
    *,
    filters: dict | None = None,
    dependency_policy: str = "closure",
    window_us: int | None = None,
    stride_us: int | None = None,
) -> list[SamplingUnit]:
    if dependency_policy not in {"closure", "reject"}:
        raise AgentGenError("selection dependency_policy must be closure or reject")
    if grain not in {"request", "turn", "session", "group", "window"}:
        raise AgentGenError(f"unknown sampling grain {grain}")
    conditions = list(_request_filters(filters or {}))
    if isinstance(data, Corpus):
        # Flat corpora need no sequence metadata or graph for membership.
        if any(
            data.manifest["counts"].get(t)
            for t in ("sessions", "turns", "events", "edges", "contexts")
        ):
            raise AgentGenError("structured candidate selection needs closure metadata")
        rows = {r["id"]: request_features(r) for r in data.rows("requests")}
        data = CorpusData()
    else:
        rows = {r.id: request_features(r) for r in data.requests}
    eligible = {
        rid
        for rid, row in rows.items()
        if all(row[field] in values for field, values in conditions)
    }
    groups: dict[str, set[str]] = defaultdict(set)
    if grain == "window":
        if window_us is None or window_us <= 0 or (stride_us is not None and stride_us <= 0):
            raise AgentGenError("positive window_us and stride_us required")
        stride = stride_us or window_us
        arrivals = [rows[rid]["observed_arrival_us"] for rid in eligible]
        if any(value is None for value in arrivals):
            raise AgentGenError("window selection requires observed arrivals", status="unavailable")
        if arrivals:
            check_recorded_requests(rows[rid] for rid in eligible)
            base = min(arrivals)
            # A start belongs to (arrival - width, arrival]. Visit only windows
            # with a member, even across day-long gaps at microsecond resolution.
            for rid in eligible:
                delta = rows[rid]["observed_arrival_us"] - base
                first = max(0, (delta - window_us) // stride + 1)
                for index in range(first, delta // stride + 1):
                    start = base + index * stride
                    groups[f"window:{start}:{start + window_us}"].add(rid)
    else:
        field = {"request": "id", "turn": "turn_id", "session": "session_id", "group": "group_id"}[
            grain
        ]
        for rid in sorted(eligible):
            key = rows[rid][field]
            if key is None:
                raise AgentGenError(f"{grain} unavailable for {rid}", status="unavailable")
            groups[str(key)].add(rid)
        if grain != "request" and filters:
            # Complete every matching group in one pass so a partial filter
            # still fails the whole-unit check below. Without filters all
            # members were already included, even for interleaved sessions.
            for rid, row in rows.items():
                key = str(row[field])
                if key in groups:
                    groups[key].add(rid)
    # Every group above consists of known request IDs. Without event, turn or
    # context links its closure is itself, even for sessions with no turns.
    # Avoid indexing the entire trace again for every independent request.
    independent = (
        not data.events
        and not data.edges
        and not data.contexts
        and not data.turns
        and not any(s.turn_ids for s in data.sessions)
    )
    units = []
    for key, selected in sorted(groups.items()):
        if not selected:
            continue
        closed = selected if independent else dependency_request_closure(data, selected)
        if closed != selected and dependency_policy == "reject":
            raise AgentGenError(f"{grain} {key} is not dependency-closed")
        if filters and not closed <= eligible:
            raise AgentGenError(
                f"dependency closure for {key} violates request filter; filter whole units explicitly"
            )
        records = [rows[rid] for rid in sorted(closed)]
        for row in records:
            row["source"] = row["dataset_id"]
        units.append(
            SamplingUnit(
                id=key,
                records=records,
                metadata={
                    "sampling_unit": grain,
                    "member_request_ids": sorted(closed),
                    "closure_added_request_ids": sorted(closed - selected),
                    "session_ids": sorted({r["session_id"] for r in records if r["session_id"]}),
                    "turn_ids": sorted({r["turn_id"] for r in records if r["turn_id"]}),
                },
            )
        )
    return units


def subset_data(
    data: CorpusData, request_ids: set[str], *, dependency_policy: str = "closure"
) -> CorpusData:
    closed = dependency_request_closure(data, request_ids)
    if dependency_policy == "reject" and closed != request_ids:
        raise AgentGenError("subset is not dependency-closed")
    if dependency_policy not in {"closure", "reject"}:
        raise AgentGenError("unknown dependency policy")
    request_ids = closed
    requests = [r for r in data.requests if r.id in request_ids]
    event_ids = {r.event_id for r in requests if r.event_id}
    turn_ids = {r.turn_id for r in requests if r.turn_id}
    session_ids = {r.session_id for r in requests if r.session_id}
    for session in data.sessions:
        if session.id not in session_ids:
            continue
        members = {r.id for r in data.requests if r.session_id == session.id}
        if members <= request_ids:
            turn_ids.update(session.turn_ids)
        else:
            selected_positions = [
                index for index, tid in enumerate(session.turn_ids) if tid in turn_ids
            ]
            if selected_positions:
                turn_ids.update(session.turn_ids[: max(selected_positions) + 1])
    # Preserve external branches only for complete selected turns. Partial turns
    # retain causal prerequisites and are explicitly marked as sliced below.
    full_turns = {
        tid
        for tid in turn_ids
        if all(r.id in request_ids for r in data.requests if r.turn_id == tid)
    }
    event_ids.update(e.id for e in data.events if e.turn_id in full_turns)
    while True:
        ancestors = {e.src for e in data.edges if e.type == "execution" and e.dst in event_ids}
        expanded = event_ids | ancestors
        if expanded == event_ids:
            break
        event_ids = expanded
    events = [e for e in data.events if e.id in event_ids]
    edges = [e for e in data.edges if e.src in event_ids and e.dst in event_ids]
    turns = []
    for turn in data.turns:
        if turn.id not in turn_ids:
            continue
        values = turn.model_dump()
        ids = [e for e in turn.event_ids if e in event_ids]
        values["event_ids"] = ids
        values["root_ids"] = sorted(
            set(ids) - {e.dst for e in edges if e.type == "execution" and e.src in ids}
        )
        values["sink_ids"] = sorted(
            set(ids) - {e.src for e in edges if e.type == "execution" and e.dst in ids}
        )
        if turn.completion_event_id and turn.completion_event_id not in ids:
            raise AgentGenError("subset removes explicit completion; choose complete turn")
        if ids != turn.event_ids:
            values["metadata"] = {
                **values["metadata"],
                "slice": {"original_events": turn.event_ids, "policy": dependency_policy},
            }
        turns.append(type(turn).model_validate(values))
    sessions = []
    for session in data.sessions:
        if session.id in session_ids:
            values = session.model_dump()
            values["turn_ids"] = [tid for tid in session.turn_ids if tid in turn_ids]
            if values["turn_ids"] != session.turn_ids:
                values["truncated"] = True
                values["metadata"] = {**values["metadata"], "original_turn_ids": session.turn_ids}
            sessions.append(type(session).model_validate(values))
    sequence_ids = {
        sid for r in requests for sid in (r.input_sequence_id, r.output_sequence_id) if sid
    }
    sequence_lookup = {s.id: s for s in data.sequences}
    while True:
        before = len(sequence_ids)
        for sid in tuple(sequence_ids):
            if sid in sequence_lookup:
                sequence_ids.update(p.sequence_id for p in sequence_lookup[sid].parts or [])
        for ctx in data.contexts:
            if ctx.target_sequence_id in sequence_ids:
                sequence_ids.add(ctx.source_sequence_id)
        if len(sequence_ids) == before:
            break
    result = CorpusData(
        datasets=data.datasets,
        requests=requests,
        sessions=sessions,
        turns=turns,
        events=events,
        edges=edges,
        sequences=[s for s in data.sequences if s.id in sequence_ids],
        contexts=[
            c
            for c in data.contexts
            if c.target_sequence_id in sequence_ids and c.source_sequence_id in sequence_ids
        ],
    )
    return result.model_copy(deep=True)


def _selected_metadata(corpus: Corpus, request_ids: list[str]) -> CorpusData:
    """Read structural closure metadata before fetching any selected payload."""
    requests = list(corpus.rows("requests", ids=request_ids))
    if len(requests) != len(set(request_ids)):
        raise AgentGenError("selected request missing from corpus", status="unavailable")
    session_ids = {r["session_id"] for r in requests if r["session_id"]}
    sessions = list(corpus.rows("sessions", ids=sorted(session_ids)))
    if session_ids:
        from .corpus import _decode

        expr = ds.field("session_id").isin(sorted(session_ids)) | ds.field("id").isin(request_ids)
        requests = [
            _decode("requests", row)
            for batch in corpus.scan("requests", filter=expr)
            for row in batch.to_pylist()
        ]
    turn_ids = {r["turn_id"] for r in requests if r["turn_id"]}
    turn_ids.update(tid for session in sessions for tid in session["turn_ids"])
    turns = list(corpus.rows("turns", ids=sorted(turn_ids)))
    event_ids = {eid for turn in turns for eid in turn["event_ids"]}
    event_ids.update(request["event_id"] for request in requests if request["event_id"])
    events, edges, loaded_events = [], [], set()
    from .corpus import _decode

    while event_ids - loaded_events:
        new_ids = sorted(event_ids - loaded_events)
        new_events = list(corpus.rows("events", ids=new_ids))
        events.extend(new_events)
        loaded_events.update(new_ids)
        boundaries = {event["id"]: set(event["boundary_predecessors"]) for event in new_events}
        edge_filter = ds.field("dst").isin(new_ids)
        for batch in corpus.scan("edges", filter=edge_filter):
            for row in batch.to_pylist():
                edge = _decode("edges", row)
                edges.append(edge)
                if edge["type"] == "execution" and edge["src"] not in boundaries.get(
                    edge["dst"], set()
                ):
                    event_ids.add(edge["src"])
    sequence_ids = {
        sid for r in requests for sid in (r["input_sequence_id"], r["output_sequence_id"]) if sid
    }
    sequences, contexts, loaded = [], [], set()
    while sequence_ids - loaded:
        new_ids = sorted(sequence_ids - loaded)
        new_sequences = list(corpus.rows("sequences", ids=new_ids, include_payload=False))
        if len(new_sequences) != len(new_ids):
            raise AgentGenError("selected sequence missing from corpus", status="unavailable")
        sequences.extend(new_sequences)
        loaded.update(new_ids)
        for seq in new_sequences:
            sequence_ids.update(part["sequence_id"] for part in seq["parts"] or [])
        for batch in corpus.scan("contexts", filter=ds.field("target_sequence_id").isin(new_ids)):
            for row in batch.to_pylist():
                ctx = _decode("contexts", row)
                contexts.append(ctx)
                sequence_ids.add(ctx["source_sequence_id"])
    values = {
        "datasets": list(corpus.rows("datasets")),
        "requests": requests,
        "sessions": sessions,
        "turns": turns,
        "events": events,
        "edges": edges,
        "sequences": sequences,
        "contexts": contexts,
    }
    # Selection may cover a prefix of a session. The slicer records this boundary.
    return CorpusData.model_validate(values)


def load_selected(corpus: Corpus, request_ids: list[str]) -> CorpusData:
    """Load dependency-closed selected metadata, then only its required payload."""
    selected = set(request_ids)
    while True:
        data = _selected_metadata(corpus, sorted(selected))
        known_requests = {request.id for request in data.requests}
        missing_requests = {
            event.request_id for event in data.events if event.request_id
        } - known_requests
        if missing_requests:
            selected.update(missing_requests)
            continue
        data = subset_data(data, selected)
        sources = {context.source_sequence_id for context in data.contexts}
        producers = set()
        if sources:
            expression = ds.field("output_sequence_id").isin(sorted(sources))
            producers = {
                row["id"]
                for batch in corpus.scan("requests", columns=["id"], filter=expression)
                for row in batch.to_pylist()
            }
        if producers <= selected:
            break
        selected.update(producers)
    from .schema import Sequence

    data.sequences = [
        Sequence.model_validate(row)
        for row in corpus.rows(
            "sequences", ids=[sequence.id for sequence in data.sequences], include_payload=True
        )
    ]
    return data

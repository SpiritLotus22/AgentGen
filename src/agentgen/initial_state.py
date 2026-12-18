"""Validate and freeze finite history/primer recipes without predicting cache state."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import pairwise

import numpy as np

from .schema import CorpusData, InitialStateRecipe


def _extent(sequence):
    if sequence is None:
        return None
    if sequence.length is not None:
        return sequence.length
    if sequence.tokens is not None:
        return len(sequence.tokens)
    if sequence.blocks is not None:
        return sum(block.token_count for block in sequence.blocks) + sequence.unknown_tail_length
    return None


def _overlap(start, stop, other_start, other_stop):
    begin = max(start, other_start)
    ends = [end for end in (stop, other_stop) if end is not None]
    end = min(ends) if ends else None
    return None if end is not None and end <= begin else (begin, end)


def _part_spans(sequence, start, stop, sequences):
    offset = 0
    for part in sequence.parts or ():
        parent = sequences.get(part.sequence_id)
        end = part.stop if part.stop is not None else _extent(parent)
        length = None if end is None else end - part.start
        overlap = _overlap(start, stop, offset, None if length is None else offset + length)
        if overlap:
            begin, finish = overlap
            yield (
                part.sequence_id,
                part.start + begin - offset,
                None if finish is None else part.start + finish - offset,
            )
        if length is None:
            # Later concatenated offsets cannot be proved without this extent.
            break
        offset += length


def _input_spans(sequence_id, sequences, retained):
    """Map the actual contributed intervals backwards through parts and retention."""
    if sequence_id is None:
        return {}
    spans = {}
    pending = [(sequence_id, 0, _extent(sequences.get(sequence_id)), frozenset())]
    while pending:
        sid, start, stop, ancestors = pending.pop()
        sequence = sequences.get(sid)
        if sequence is None:
            raise ValueError("initial input context has a dangling sequence reference")
        if (start, stop) in spans.get(sid, ()):
            continue
        spans.setdefault(sid, set()).add((start, stop))
        if sid in ancestors:
            continue
        parents = list(_part_spans(sequence, start, stop, sequences))
        for context in retained.get(sid, ()):
            source_stop = (
                context.source_stop
                if context.source_stop is not None
                else _extent(sequences.get(context.source_sequence_id))
            )
            target_stop = (
                context.target_stop if context.target_stop is not None else _extent(sequence)
            )
            if source_stop is not None:
                mapped_stop = context.target_start + source_stop - context.source_start
                target_stop = mapped_stop if target_stop is None else min(target_stop, mapped_stop)
            overlap = _overlap(start, stop, context.target_start, target_stop)
            if overlap:
                begin, finish = overlap
                parents.append(
                    (
                        context.source_sequence_id,
                        context.source_start + begin - context.target_start,
                        None
                        if finish is None
                        else context.source_start + finish - context.target_start,
                    )
                )
        pending.extend((parent, begin, end, ancestors | {sid}) for parent, begin, end in parents)
    return spans


def _has_context_identity(sid, sequences, start=0, stop=None, stack=frozenset()):
    """Only identity inside the retained interval counts, including nested parts."""
    if sid in stack or sid not in sequences:
        return False
    sequence = sequences[sid]
    if sequence.tokens is not None:
        return bool(_overlap(start, stop, 0, len(sequence.tokens))) or (
            not sequence.tokens
            and start == 0
            and stop in {None, 0}
            and _extent(sequence) in {None, 0}
        )
    if sequence.text is not None or sequence.messages is not None:
        # Token spans cannot be resolved inside untokenized text/messages.
        return start == 0 and (stop is None or stop == _extent(sequence))
    offset = 0
    for block in sequence.blocks or ():
        if (
            block.identity
            and block.namespace
            and _overlap(start, stop, offset, offset + block.token_count)
        ):
            return True
        offset += block.token_count
    for parent, begin, end in _part_spans(sequence, start, stop, sequences):
        if _has_context_identity(parent, sequences, begin, end, stack | {sid}):
            return True
    return False


def _boundary_entry_requests(data):
    """Find each first LLM after external history, including tools and Turn transitions."""
    events = {event.id: event for event in data.events}
    turns = {turn.id: turn for turn in data.turns}
    successors = {eid: set() for eid in events}
    predecessors = {eid: set() for eid in events}
    for edge in data.edges:
        if edge.type == "execution" and edge.src in events and edge.dst in events:
            successors[edge.src].add(edge.dst)
            predecessors[edge.dst].add(edge.src)
    roots, sinks = {}, {}
    for turn in data.turns:
        members = set(turn.event_ids)
        roots[turn.id] = {eid for eid in members if not (predecessors.get(eid, set()) & members)}
        sinks[turn.id] = {eid for eid in members if not (successors.get(eid, set()) & members)}
    frontier = {event.id for event in data.events if event.boundary_predecessors}
    for session in data.sessions:
        ordered = session.turn_ids or [
            turn.id
            for turn in sorted(data.turns, key=lambda item: (item.index or 0, item.id))
            if turn.session_id == session.id
        ]
        if session.truncated and ordered:
            frontier.update(roots.get(ordered[0], ()))
        for previous, following in pairwise(ordered):
            if previous in turns and following in turns:
                for eid in sinks[previous]:
                    successors[eid].update(roots[following])
    pending = list(frontier)
    visited = set()
    request_ids = set()
    while pending:
        eid = pending.pop()
        if eid in visited or eid not in events:
            continue
        visited.add(eid)
        event = events[eid]
        if event.type == "llm_request":
            if event.request_id is not None:
                request_ids.add(event.request_id)
        else:
            pending.extend(successors[eid] - visited)
    return request_ids


def validate_initial_state(
    data: CorpusData,
    recipe: InitialStateRecipe | dict | None,
    *,
    policy: str,
    allow_unresolved: bool = False,
) -> InitialStateRecipe | None:
    """Check a recipe against actual entities; readers never resample offsets."""
    if recipe is None:
        return None
    recipe = InitialStateRecipe.model_validate(
        recipe.model_dump() if isinstance(recipe, InitialStateRecipe) else recipe
    )
    request_ids = {request.id for request in data.requests}
    if not set(recipe.primer_request_ids) <= request_ids:
        raise ValueError("primer references an unknown request")
    boundary = {parent for event in data.events for parent in event.boundary_predecessors}
    if recipe.mode == "explicit_context":
        if policy == "request" and recipe.boundary_times:
            raise ValueError("request replay does not consume causal boundary times")
        if set(recipe.boundary_times) != boundary:
            raise ValueError(
                "initial boundary times must exactly cover declared external predecessors"
            )
        sequences = {sequence.id: sequence for sequence in data.sequences}
        retained = {}
        for context in data.contexts:
            if context.policy in {"retain_all", "retain_span"}:
                retained.setdefault(context.target_sequence_id, []).append(context)
        cache = {}
        contributions = {}
        for request in data.requests:
            sid = request.input_sequence_id
            if sid not in cache:
                cache[sid] = _input_spans(sid, sequences, retained)
            contributions[request.id] = cache[sid]
        needed = set().union(*(set(spans) for spans in contributions.values()))
        declared = set(recipe.context_sequence_ids)
        if not declared <= needed:
            raise ValueError("initial context must identify retained input content")
        for sid in recipe.context_sequence_ids:
            if not _has_context_identity(sid, sequences):
                raise ValueError(
                    "explicit initial context needs content or symbolic identity, not just a length"
                )
        covered = {
            rid: {
                sid
                for sid in declared & spans.keys()
                if any(
                    _has_context_identity(sid, sequences, start, stop) for start, stop in spans[sid]
                )
            }
            for rid, spans in contributions.items()
        }
        if not declared <= set().union(*covered.values()):
            raise ValueError("declared initial context has no identity in its retained input span")
        for rid in _boundary_entry_requests(data):
            if not covered.get(rid):
                raise ValueError(f"initial context must cover boundary-entry request {rid}")
    elif boundary:
        raise ValueError("cold/full-history initialization cannot omit external predecessors")
    if recipe.mode == "session_offset":
        if policy not in {"session", "fixed_active"}:
            raise ValueError("session offsets require session-driven replay")
        if not data.sessions or any(
            session.truncated or not session.turn_ids for session in data.sessions
        ):
            raise ValueError("session offsets require complete nonempty session histories")
        sessions = {session.id: session for session in data.sessions}
        if recipe.random_seed is not None and not recipe.offsets_resolved:
            if recipe.session_turn_offsets:
                raise ValueError("unresolved random offsets cannot contain a partial realization")
            if allow_unresolved:
                return recipe
            raise ValueError("random session offsets must be frozen before consumption")
        if set(recipe.session_turn_offsets) != set(sessions):
            raise ValueError("session offsets must cover each session exactly once")
        if any(
            offset >= len(sessions[sid].turn_ids)
            for sid, offset in recipe.session_turn_offsets.items()
        ):
            raise ValueError("session offset must select an existing turn")
    return recipe


def freeze_initial_state(
    data: CorpusData, recipe: InitialStateRecipe | dict | None, *, policy: str
):
    """Resolve random choices once, retaining algorithm, seed and actual offsets."""
    recipe = validate_initial_state(data, recipe, policy=policy, allow_unresolved=True)
    if recipe is None:
        return None
    recipe = recipe.model_copy(deep=True)
    if (
        recipe.mode == "session_offset"
        and recipe.random_seed is not None
        and not recipe.offsets_resolved
    ):
        rng = np.random.Generator(np.random.PCG64(recipe.random_seed))
        values = recipe.model_dump()
        values["session_turn_offsets"] = {
            session.id: int(rng.integers(len(session.turn_ids)))
            for session in sorted(data.sessions, key=lambda item: item.id)
        }
        values["offsets_resolved"] = True
        recipe = InitialStateRecipe.model_validate(values)
    return validate_initial_state(data, recipe, policy=policy)


def replay_initial_state(
    data: CorpusData,
    recipe: InitialStateRecipe | dict | None,
    *,
    policy: str,
    boundary_times: Mapping[str, int] | None,
    measurement_start_us: int | None,
    measurement_end_us: int | None,
):
    """Combine explicit API arguments with a recipe, rejecting contradictory inputs."""
    recipe = freeze_initial_state(data, recipe, policy=policy)
    if recipe is None:
        return None, boundary_times, measurement_start_us, measurement_end_us
    if boundary_times is not None and dict(boundary_times) != recipe.boundary_times:
        raise ValueError("explicit boundary times conflict with the initialization recipe")
    window = []
    for passed, saved in (
        (measurement_start_us, recipe.measurement_start_us),
        (measurement_end_us, recipe.measurement_end_us),
    ):
        if passed is not None and saved is not None and passed != saved:
            raise ValueError("measurement argument conflicts with the initialization recipe")
        window.append(saved if passed is None else passed)
    return recipe, recipe.boundary_times, *window


def selected_measurement_requests(data: CorpusData, recipe: InitialStateRecipe | None):
    if recipe is None or recipe.mode != "session_offset":
        return None
    measured_turns = {
        tid
        for session in data.sessions
        for tid in session.turn_ids[recipe.session_turn_offsets[session.id] :]
    }
    return {request.id for request in data.requests if request.turn_id in measured_turns}


def annotate_initial_state(data, result, recipe, measurement_start_us, measurement_end_us):
    """Keep all warmup and drained events, and verify any declared primer completed."""
    if recipe is None:
        return result
    by_request = {event.request_id: event for event in result.events if event.request_id}
    for rid in recipe.primer_request_ids:
        event = by_request[rid]
        if (
            event.status != "completed"
            or event.finish_us is None
            or measurement_start_us is None
            or event.finish_us > measurement_start_us
            or event.start_us is None
            or event.start_us >= measurement_start_us
        ):
            raise ValueError("primer must complete successfully before the measurement window")
    offsets = recipe.session_turn_offsets
    warmup_turns = {
        tid for session in data.sessions for tid in session.turn_ids[: offsets.get(session.id, 0)]
    }
    result.metadata["initial_state"] = recipe.model_dump(mode="json")
    result.metadata["warmup_event_ids"] = [
        event.id
        for event in result.events
        if event.turn_id in warmup_turns
        or (
            measurement_start_us is not None
            and event.start_us is not None
            and event.start_us < measurement_start_us
        )
    ]
    result.metadata["initial_context_sequence_ids"] = recipe.context_sequence_ids
    result.metadata["initial_cache_semantics"] = (
        "consumer executes history/primer; no cache hits or residency are assigned"
    )
    if recipe.mode == "session_offset":
        selected = selected_measurement_requests(data, recipe)
        result.metadata["offset_selected_request_ids"] = sorted(selected)
        result.metadata["offset_unexecuted_requests"] = sum(
            by_request[rid].start_us is None for rid in selected
        )
        result.metadata["offset_execution"] = (
            "complete history executes with injected durations; offset changes measurement membership only"
        )
    return result

"""Explicit counterfactual symbolic prefixes for fixed input experiments."""

from __future__ import annotations

from collections import defaultdict
from typing import Literal

from pydantic import Field

from .errors import AgentGenError
from .prefix import block_key, resolve_blocks
from .schema import Block, CorpusData, Model, Provenance, Sequence, stable_id


class PrefixDesign(Model):
    mode: Literal["synthetic_fixed_input"]
    shared_input_fraction: float = Field(ge=0, le=1)
    cross_session_share: float = Field(ge=0, le=1)
    absolute_tolerance: float = Field(ge=0, le=1)
    max_blocks: int = Field(default=250000, gt=0)


def _nearest(target, mass, low, high):
    """Monotone integer inverse, resolving ties toward shorter prefixes."""
    start = low
    while low < high:
        middle = (low + high) // 2
        if mass(middle) < target:
            low = middle + 1
        else:
            high = middle
    return min((max(start, low - 1), low), key=lambda x: abs(mass(x) - target))


def _inputs(data):
    lengths, maxima = {}, defaultdict(int)
    for r in data.requests:
        length = r.planned_input_length if r.planned_input_length is not None else r.input_length
        if (
            r.session_id is None
            or length is None
            or (r.planned_input_length is None and r.input_length_exact is not True)
        ):
            raise AgentGenError(
                "prefix calibration requires Sessions and exact input lengths", status="unavailable"
            )
        lengths[r.id] = length
        maxima[r.session_id] = max(maxima[r.session_id], length)
    if not sum(lengths.values()):
        raise AgentGenError("empty prefix denominator", status="unavailable")
    return lengths, maxima


def synthesize_prefix(data: CorpusData, spec: PrefixDesign):
    if data.contexts:
        raise AgentGenError("prefix replacement would invalidate inherited context")
    lengths, _ = _inputs(data)
    total, longest = sum(lengths.values()), max(lengths.values())
    sessions = defaultdict(list)
    for r in data.requests:
        sessions[r.session_id].append(r.id)
    for ids in sessions.values():
        ids.sort(key=lambda rid: (-lengths[rid], rid))
    # Each family is a distinct root path. Splitting sessions across
    # multiple roots can increase cross-session reuse at fixed total reuse.
    size = max(map(len, sessions.values()))
    options = sorted({1, 2, 3, 4, 6, 8, 12, 16, 32, 64, size})
    best = None
    shared = spec.shared_input_fraction * total
    for count in options:
        if count > size:
            break
        roots, local, assignment = {}, {}, {}
        for sid, ids in sessions.items():
            for i, rid in enumerate(ids):
                family = i % count
                assignment[rid] = family
                roots[family] = max(roots.get(family, 0), lengths[rid])
                local.setdefault((sid, family), lengths[rid])

        def distinct(depth, maxima=local):
            return sum(min(depth, n) for n in maxima.values())

        def cross(depth, roots=roots, distinct=distinct):
            return distinct(depth) - sum(min(depth, n) for n in roots.values())

        def within(depth, distinct=distinct):
            return sum(min(depth, n) for n in lengths.values()) - distinct(depth)

        g = _nearest(spec.cross_session_share * shared, cross, 0, longest)
        d = _nearest(shared - cross(g), within, g, longest)
        reusable = within(d) + cross(g)
        error = max(
            abs(reusable / total - spec.shared_input_fraction),
            abs(cross(g) / reusable - spec.cross_session_share) if reusable else float("inf"),
        )
        if best is None or error < best[0]:
            best = (
                error,
                assignment,
                g,
                d,
                {
                    "global_depth": g,
                    "session_depth": d,
                    "root_families": count,
                    "input_tokens": total,
                    "max_cross_tokens": cross(longest),
                    "max_within_tokens": within(longest),
                    "method": "ranked_symbolic_families_v1",
                },
            )
        if error <= spec.absolute_tolerance:
            break
    _, assignment, global_end, session_end, plan = best
    # Split common paths at all shorter endpoints so a short request is
    # represented exactly without requiring one block per token.
    stops = defaultdict(set)
    for r in data.requests:
        n = lengths[r.id]
        stops[None, assignment[r.id]].add(min(n, global_end))
        if n > global_end:
            stops[r.session_id, assignment[r.id]].add(min(n, session_end))
    paths = {}
    for key, ends in stops.items():
        start = 0 if key[0] is None else global_end
        chain = []
        for end in sorted(ends):
            if end > start:
                chain.append(
                    Block(
                        namespace="agentgen:synthetic:v1",
                        identity=f"{key}:{start}:{end}",
                        scope="global" if key[0] is None else "private",
                        token_count=end - start,
                        hash_kind="synthetic",
                    )
                )
                start = end
        paths[key] = chain

    result = data.model_copy(deep=True)
    count = 0
    for r in result.requests:
        n = lengths[r.id]
        blocks = []
        position = 0
        for key in ((None, assignment[r.id]), (r.session_id, assignment[r.id])):
            for block in paths.get(key, []):
                if position == n:
                    break
                blocks.append(block)
                position += block.token_count
        if position < n:
            blocks.append(
                Block(
                    namespace="agentgen:synthetic:v1",
                    identity=f"suffix:{r.id}",
                    scope="private",
                    token_count=n - position,
                    hash_kind="synthetic",
                )
            )
        count += len(blocks)
        if count > spec.max_blocks:
            raise AgentGenError("synthetic prefix block budget exceeded", status="search_exhausted")
        sid = stable_id("prefix-design", "v1", "sequence", r.id)
        prov = Provenance(
            state="synthetic",
            method=plan["method"],
            version="1",
            parameters=plan,
            inputs=[r.id],
            limitations=["fixed inputs, no historical content fidelity"],
        )
        result.sequences.append(
            Sequence(
                id=sid,
                dataset_id=r.dataset_id,
                length=n,
                blocks=blocks,
                representation="symbolic",
                provenance={"blocks": prov, "length": prov},
            )
        )
        r.metadata["prior_input_sequence_id"] = r.input_sequence_id
        r.input_sequence_id = sid
        r.actual_input_length = None
        r.provenance.pop("actual_input_length", None)
        r.provenance["input_sequence_id"] = prov
    return result, plan


def check_prefix(data, spec, validation):
    """Count distinct paths globally and by Session, independent of the fitted depths."""
    lengths, _ = _inputs(data)
    total = sum(lengths.values())
    resolver = {s.id: s for s in data.sequences}
    trie, local = {}, defaultdict(dict)
    unique = per_session = 0
    for r in data.requests:
        seq = resolver.get(r.input_sequence_id)
        blocks = resolve_blocks(seq, resolver) if seq else None
        if (
            blocks is None
            or sum(b.token_count for b in blocks) != lengths[r.id]
            or any(b.hash_kind != "synthetic" for b in blocks)
        ):
            raise AgentGenError("synthetic prefix coverage lost", status="violated")
        global_node, session_node = trie, local[r.session_id]
        for block in blocks:
            key = block_key(block)
            if key not in global_node:
                unique += block.token_count
            if key not in session_node:
                per_session += block.token_count
            global_node = global_node.setdefault(key, {})
            session_node = session_node.setdefault(key, {})
    reused = total - unique
    cross = per_session - unique
    actual = {
        "shared_input_fraction": reused / total,
        "cross_session_share": cross / reused if reused else None,
    }
    passed = all(
        value is not None and abs(value - getattr(spec, key)) <= spec.absolute_tolerance
        for key, value in actual.items()
    )
    validation["prefix_design"] = {
        **actual,
        "input_tokens": total,
        "shared_tokens": reused,
        "cross_session_tokens": cross,
        "runtime_cache_hit": "unknown",
        "status": "satisfied" if passed else "violated",
    }
    if not passed:
        validation["status"] = "violated"

"""Equal-request profiles and structural measurements for the finite population."""

from collections import Counter
from dataclasses import dataclass
from itertools import pairwise

from ._bundle import _digest
from ._working_set import working_set
from .graph import graph_metrics
from .prefix import reference_cache
from .radix import _page_paths
from .schema import request_features
from .statistics import correlation, describe, provenance_state
from .token_trace import FORMAT as TRACE_FORMAT


def _bursts(times, window):
    """Include empty bins without allocating the entire time span."""
    bins = Counter((t - times[0]) // window for t in times)
    m, n = max(bins) + 1, len(times)
    ss = m * sum(c * c for c in bins.values()) - n * n
    xy = sum(c * bins[i + 1] for i, c in bins.items())
    lag = m * m * xy - m * n * (2 * n - bins[0] - bins[m - 1]) + (m - 1) * n * n
    return {
        "arrival.bins": m,
        "arrival.peak": max(bins.values()),
        "arrival.fano": ss / (m * n),
        "arrival.acf1": lag / (m * ss) if ss else None,
    }


def _trie(inputs):
    """Insert compressed edges, recording longest match with any earlier request."""
    root = {}
    matches = []
    for ids in inputs:
        children, depth = root, 0
        while depth < len(ids) and ids[depth] in children:
            key = ids[depth]
            previous, end, descendants = children[key]
            depth += 1
            while depth < min(len(ids), end) and ids[depth] == previous[depth]:
                depth += 1
            if depth < end:
                # The new request diverges or ends inside this edge.
                split = {previous[depth]: (previous, end, descendants)}
                children[key] = (previous, depth, split)
                children = split
                break
            children = descendants
        matches.append(depth)
        if depth < len(ids):
            children[ids[depth]] = (ids, len(ids), {})
    pending = [root]
    fanout = []
    while pending:
        node = pending.pop()
        if len(node) > 1:
            fanout.append(len(node))
        pending.extend(child for _, _, child in node.values())
    return matches, fanout


def _prefix(pop, spec, times, series, values):
    inputs = [pop.tokens[r.id] for r in pop.data.requests]
    matches, degrees = _trie(inputs)
    total = sum(map(len, inputs))
    values["prefix.reuse_ratio"] = sum(matches) / total if total else None
    values["prefix.branches"] = len(degrees)
    values["prefix.max_fanout"] = max(degrees, default=None)
    series["fanout"] = degrees
    if not times:
        return
    series["lcp"] = matches
    if min(map(len, inputs)) >= spec.prefix_tokens:
        keys = (tuple(ids[: spec.prefix_tokens]) for ids in inputs)
        distances = reference_cache(keys, ())["reuse_distance"]
        series["reuse_distance"] = [d for d in distances if d is not None]
        values["prefix.cold_fraction"] = distances.count(None) / len(inputs)
    paths, _ = _page_paths(inputs, spec.page_size)
    work = working_set(paths, times, range(len(times)), spec.window_us, spec.page_size, 0)
    values.update(
        {"prefix.peak_tokens": work["peak_tokens"], "prefix.p95_tokens": work["p95_tokens"]}
    )


@dataclass
class Profile:
    report: dict
    samples: dict[str, list]
    pairs: Counter
    sources: Counter
    by_id: dict


def _describe(values):
    result = describe(values, quantiles=(0.5, 0.95, 0.99, 0.999))
    if result["max"] is not None and result["max"] >= 2**53:
        # Keep adjacent integer microsecond timestamps distinct above float precision.
        ordered = sorted(v for v in values if v is not None)
        result.update(min=ordered[0], max=ordered[-1])
        for label, rank in (("0.5", 500), ("0.95", 950), ("0.99", 990), ("0.999", 999)):
            result["quantiles"][label] = ordered[(rank * len(ordered) - 1) // 1000]
    return result


def profile(pop, spec):
    data = pop.data
    requests = data.requests
    n = len(requests)
    sources = Counter(r.dataset_id for r in requests)
    rows = [request_features(r) for r in requests]
    series, values, basis, states = {}, {}, {}, {}
    for key in ("input_length", "output_length"):
        series[key] = [r[key] for r in rows]
        basis[key] = sorted({r[key + "_semantics"] for r in rows})
        states[key] = dict(Counter(provenance_state(r, key) for r in rows))
    # Stable reduction order avoids false zero-tolerance violations on permutations.
    paired = sorted(
        (a, b)
        for a, b in zip(series["input_length"], series["output_length"], strict=True)
        if a is not None and b is not None
    )
    pairs = Counter(paired)
    x, y = zip(*paired, strict=True) if paired else ((), ())
    values["joint.spearman"] = correlation(x, y, method="spearman")
    values["joint.pearson"] = correlation(x, y)
    if pop.binding["format"] != TRACE_FORMAT:
        ids = Counter((r.dataset_id, r.metadata.get("canonical_id", r.id)) for r in requests)
        values["source.duplicate_fraction"] = (n - len(ids)) / n
        values["source.ess"] = n * n / sum(c * c for c in ids.values())
    times = [pop.starts[r.id] for r in requests] if pop.starts else []
    if times:
        series["interarrival_us"] = [b - a for a, b in pairwise(times)]
        values.update(_bursts(times, spec.window_us))
    tokenizers = sorted({r.tokenizer or "unknown" for r in requests})
    fingerprints = {_digest(t) for t in pop.fingerprints}
    if len(pop.tokens) == n and len(tokenizers) == 1 and len(fingerprints) <= 1:
        _prefix(pop, spec, times, series, values)

    session_ids = {s.id for s in data.sessions}
    counts = Counter(r.session_id for r in requests)
    assigned = sum(counts[i] for i in session_ids)
    series["session_requests"] = [counts[s.id] for s in data.sessions]
    series["session_turns"] = [len(s.turn_ids) if s.turn_ids else None for s in data.sessions]
    series["session_duration_us"] = [
        s.observed_end_us - s.observed_start_us
        if s.observed_end_us is not None and s.observed_start_us is not None
        else None
        for s in data.sessions
    ]
    if data.events:
        events = {e.id for e in data.events}
        if all(e.src in events for e in data.edges if e.type == "execution"):
            graph = graph_metrics(data.events, data.edges)
            for k in ("depth_nodes", "max_level_width", "branch_count"):
                values["dag." + k] = graph[k]

    report = {
        **pop.binding,
        "requests": n,
        "sessions": len(data.sessions),
        "events": len(data.events),
        "requests_with_session": assigned,
        "truncated_sessions": sum(s.truncated for s in data.sessions),
        "valid_pairs": pairs.total(),
        "timed_requests": len(times),
        "tokenized_requests": len(pop.tokens),
        "sources": [{"dataset_id": k, "requests": v} for k, v in sources.items()],
        "tokenizers": tokenizers,
        "tokenizer_fingerprints": sorted(fingerprints),
        "length_semantics": basis,
        "length_provenance": states,
        "distributions": {k: _describe(v) for k, v in series.items()},
        "values": values,
    }
    return Profile(report, series, pairs, sources, {(r["dataset_id"], r["id"]): r for r in rows})

"""Independent raw-to-Corpus audit of the bounded FreeInference subsets.

Reads the saved selection and compressed raw records. No calls to the adapter,
workload generator, statistics or prefix implementation.
"""

import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from agentgen.corpus import Corpus


def summarize(values):
    ordered = sorted(x for x in values if x is not None)
    return {
        "n": len(ordered),
        "unknown": len(values) - len(ordered),
        **{
            name: ordered[math.ceil(q * len(ordered)) - 1] if ordered else None
            for name, q in (("p50", 0.5), ("p90", 0.9), ("p99", 0.99), ("maximum", 1))
        },
    }


def profile(name, partition, seen):
    path = Path("data/raw/freeinference/cohort") / f"{name}.jsonl.gz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == partition["subset_sha256"]
    corpus = Corpus(Path("data/processed") / name)
    assert corpus.revision == partition["revision"]
    corpus.verify()
    requests = {row["source_id"]: row for row in corpus.rows("requests")}
    sessions = {row["source_id"]: row for row in corpus.rows("sessions")}
    sequences = iter(corpus.rows("sequences", include_payload=True))
    counts, models, harnesses, failures = Counter(), Counter(), Counter(), Counter()
    lengths, growth, waits, gaps, turns, sizes = [], [], [], [], [], []
    boundaries, peaks, nested_peaks = [], [], []
    weeks, clients = set(), set()
    paths = set()
    covered = unique = reused = 0

    def visit(agent, depth, sid, local, week):
        nonlocal covered, unique, reused
        prior = None
        for req in agent["requests"]:
            key = f"{agent['session_id']}:{req['step']}"
            row = requests.pop(key)
            assert row["session_id"] == sid and row["agent_id"] == agent["session_id"]
            assert row["observed_start_us"] == req["start_ms"] * 1000
            assert row["observed_end_us"] == req["end_ms"] * 1000
            # Half-open gateway intervals. End before start at a timestamp tie.
            if req["end_ms"] > req["start_ms"]:
                boundaries.append((req["start_ms"], 1, depth))
                boundaries.append((req["end_ms"], -1, depth))
            assert row["output_length"] == req["provider_tokens"].get("completion")
            length = sum(req["role_tokens"].values())
            assert row["input_length"] == length
            lengths.append(length)
            models[req.get("model")] += 1
            if prior:
                gaps.append(req["start_ms"] - prior["end_ms"])
                if prior.get("model") == req.get("model") and req.get("model"):
                    growth.append(length - sum(prior["role_tokens"].values()))
            prior = req
            seq = next(sequences)
            assert seq["id"] == row["input_sequence_id"] and seq["length"] == length
            assert len(seq["blocks"]) == len(req["block_ids"])
            for i, (b, h) in enumerate(zip(seq["blocks"], req["block_ids"], strict=True)):
                # Producer IDs are cumulative, valid only within release/week.
                assert b["namespace"].endswith(f":week:{week}") and b["identity"] == str(h)
                n = min(16, length - 16 * i)
                assert b["token_count"] == n
                ident = (week, i, str(h), n)
                covered += n
                if ident not in paths:
                    unique += n
                    paths.add(ident)
                if ident in local:
                    reused += n
                local.add(ident)
            counts["requests"] += 1
            counts["nested_requests"] += int(depth > 0)
            tools = req.get("tool_calls") or []
            counts["tool_calls"] += len(tools)
            counts["parallel_tool_batches"] += int(len(tools) > 1)
            if tools:
                batch = {tool.get("latency_ms") for tool in tools}
                waits.append(next(iter(batch)) if len(batch) == 1 else None)
            for tool in tools:
                if tool.get("subagent"):
                    counts["subagents"] += 1
                    visit(tool["subagent"], depth + 1, sid, local, week)

    with gzip.open(path, "rt") as stream:
        for line, selected in zip(stream, partition["selection"], strict=True):
            raw = json.loads(line)
            key = raw["session_id"]
            assert key not in seen
            seen.add(key)
            info = sessions.pop(key)
            n_turns = len({r["turn_index"] for r in raw["requests"]})
            assert n_turns == len(info["turn_ids"])
            turns.append(n_turns)
            if raw.get("user_id") is not None:
                clients.add(raw["user_id"])
            harnesses[raw.get("harness")] += 1
            weeks.add(raw["week"])
            failures.update(selected["profile_errors"])
            before = counts.copy()
            boundaries.clear()
            visit(raw, 0, info["id"], set(), raw["week"])
            active = nested = peak = nested_peak = 0
            for _, delta, depth in sorted(boundaries):
                active += delta
                nested += delta if depth else 0
                peak = max(active, peak)
                nested_peak = max(nested, nested_peak)
            assert active == nested == 0
            peaks.append(peak)
            nested_peaks.append(nested_peak)
            sizes.append(counts["requests"] - before["requests"])
            assert sizes[-1] == selected["requests"]
            assert counts["nested_requests"] - before["nested_requests"] == selected["nested"]
    assert not requests and not sessions and next(sequences, None) is None
    assert sum(turns) == partition["counts"]["turns"]
    assert counts["requests"] + counts["tool_calls"] + len(waits) == partition["counts"]["events"]
    return {
        "counts": dict(counts),
        "sessions": len(sizes),
        "turns": sum(turns),
        "weeks": len(weeks),
        "multi_turn_sessions": sum(n > 1 for n in turns),
        "nested_sessions": sum(s["nested"] > 0 for s in partition["selection"]),
        "overlapping_nested_request_sessions": sum(p >= 2 for p in nested_peaks),
        "peak_observed_requests_per_session": summarize(peaks),
        "peak_nested_requests_per_session": summarize(nested_peaks),
        "known_clients": len(clients),
        "model_request_counts": sorted(models.values(), reverse=True),
        "harness_session_counts": sorted(harnesses.values(), reverse=True),
        "input_length": summarize(lengths),
        "same_agent_model_input_delta": summarize(growth),
        "observed_agent_gap_ms": summarize(gaps),
        "tool_batch_latency_ms": summarize(waits),
        "requests_per_session": summarize(sizes),
        "turns_per_session": summarize(turns),
        "input_tokens": sum(lengths),
        "known_block_tokens": covered,
        "known_reuse_tokens": covered - unique,
        "known_cross_session_tokens": covered - unique - reused,
        "profile_errors_by_session": dict(failures),
    }


if __name__ == "__main__":
    selection = json.loads(Path("data/raw/freeinference/cohort/selection.json").read_text())
    for filename in ("extended.json", "tail.json"):
        extra = Path("data/raw/freeinference/cohort") / filename
        if extra.exists():
            selection["partitions"].update(json.loads(extra.read_text())["partitions"])
    seen = set()
    result = {name: profile(name, part, seen) for name, part in selection["partitions"].items()}
    print(json.dumps(result, indent=2))

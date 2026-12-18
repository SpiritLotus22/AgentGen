"""Descriptive reports with explicit units, coverage and reference policies."""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from urllib.parse import quote

from .corpus import Corpus
from .schema import CorpusData, canonical_json, request_features
from .statistics import correlation, describe, distribution_distance, summarize_records


def corpus_statistics(corpus: Corpus) -> dict:
    """Full metadata scan with column projection; never reads sequence payload."""
    result = {
        "revision": corpus.revision,
        "unit": "request",
        "statistics": {},
        "read_tables": ["requests"],
        "read_columns": [
            "input_length",
            "output_length",
            "planned_input_length",
            "planned_output_length",
            "dataset_id",
            "session_id",
            "turn_id",
        ],
        "length_semantics": "planned length when specified, otherwise canonical input/output length",
        "estimator": "DuckDB var_pop and quantile_disc (nearest rank)",
        "payload_read": False,
    }
    for feature in ("input_length", "output_length"):
        expression = f"COALESCE(planned_{feature}, {feature})"
        row = corpus.query(
            f"SELECT count(*) AS eligible, count({expression}) AS valid, avg({expression}) AS mean, var_pop({expression}) AS variance, min({expression}) AS minimum, max({expression}) AS maximum, quantile_disc({expression}, [0.5,0.9,0.95,0.99]) AS quantiles FROM requests"
        ).to_pylist()[0]
        row["coverage"] = row["valid"] / row["eligible"] if row["eligible"] else None
        row["status"] = "available" if row["valid"] else "unavailable"
        result["statistics"][feature] = row
    result["source_counts"] = corpus.query(
        "SELECT dataset_id, count(*) AS requests FROM requests GROUP BY dataset_id ORDER BY dataset_id"
    ).to_pylist()
    result["structure_coverage"] = corpus.query(
        "SELECT count(*) AS requests, count(session_id) AS requests_with_session, count(DISTINCT session_id) AS known_sessions, count(turn_id) AS requests_with_turn, count(DISTINCT turn_id) AS known_turns FROM requests"
    ).to_pylist()[0]
    return result


def analyze(
    data: CorpusData, *, starts: dict[str, int] | None = None, arrival_driver: str = "request"
) -> dict:
    from .graph import graph_metrics
    from .prefix import prefix_metrics

    rows = [request_features(r) for r in data.requests]
    result = summarize_records(rows)
    result["counts"] = {
        table: len(getattr(data, table))
        for table in ("requests", "sessions", "turns", "events", "sequences")
    }
    result["length_semantics"] = (
        "planned length when specified, otherwise canonical input/output length"
    )
    result["source_counts"] = _source_counts(data)
    result["joint"] = {
        "pearson": correlation(
            [r["input_length"] for r in rows], [r["output_length"] for r in rows]
        ),
        "valid_pairs": sum(
            r["input_length"] is not None and r["output_length"] is not None for r in rows
        ),
    }
    session_counts = Counter(r.session_id for r in data.requests)
    result["sessions"] = {
        "turn_count": describe(
            [
                len(s.turn_ids)
                if s.turn_ids
                or (
                    s.provenance.get("turn_ids") is not None
                    and s.provenance["turn_ids"].state not in {"unknown", "not_applicable"}
                )
                else None
                for s in data.sessions
            ]
        ),
        "turn_count_semantics": "known listed turns; an empty list without explicit turn-membership evidence is unknown",
        "request_count": describe([session_counts[s.id] for s in data.sessions]),
        "request_coverage": sum(r.session_id is not None for r in data.requests)
        / len(data.requests)
        if data.requests
        else None,
        "observed_duration_us": describe(
            [
                s.observed_end_us - s.observed_start_us
                if s.observed_start_us is not None and s.observed_end_us is not None
                else None
                for s in data.sessions
            ]
        ),
        "duration_semantics": "recorded session end minus recorded start; not future runtime latency",
    }
    result["context_growth"] = _context_growth(data, rows)
    result["dag"] = (
        graph_metrics(data.events, data.edges) if data.events else {"status": "unavailable"}
    )
    resolver = {s.id: s for s in data.sequences}
    ordered_requests = (
        sorted(data.requests, key=lambda r: ((starts or {}).get(r.id, 0), r.id))
        if starts and arrival_driver == "request"
        else data.requests
    )
    seqs = [
        resolver[r.input_sequence_id]
        for r in ordered_requests
        if r.input_sequence_id in resolver
        and any(
            getattr(resolver[r.input_sequence_id], field) is not None
            for field in ("blocks", "tokens", "parts")
        )
    ]
    result["prefix"] = (
        prefix_metrics(seqs, resolver=resolver) if seqs else {"status": "unavailable"}
    )
    result["prefix"]["request_coverage"] = len(seqs) / len(data.requests) if data.requests else None
    result["prefix"]["order_policy"] = (
        "scheduled request order"
        if arrival_driver == "request" and starts
        else "canonical reference order; causal runtime order unknown"
    )
    if starts is not None:
        from .arrival import time_features

        result["arrival"] = time_features(list(starts.values()))
        result["arrival"]["unit"] = arrival_driver
    return result


def compare(left: CorpusData, right: CorpusData) -> dict:
    before, after = (
        [request_features(r) for r in left.requests],
        [request_features(r) for r in right.requests],
    )
    return {
        "unit": "request",
        "lengths": {
            feature: distribution_distance(
                [r[feature] for r in before], [r[feature] for r in after]
            )
            for feature in ("input_length", "output_length")
        },
        "source_counts": {"left": _source_counts(left), "right": _source_counts(right)},
        "counts": {"left": len(left.requests), "right": len(right.requests)},
    }


def _source_counts(data: CorpusData) -> list[dict]:
    counts = Counter(r.dataset_id for r in data.requests)
    return [
        {"dataset_id": key, "requests": count}
        for key, count in sorted(
            counts.items(), key=lambda item: (item[0] is not None, item[0] or "")
        )
    ]


def _context_growth(data: CorpusData, rows: list[dict]) -> dict:
    grouped = defaultdict(list)
    for row in rows:
        if row["session_id"] is not None:
            grouped[row["session_id"]].append(row)
    sessions = {session.id: session for session in data.sessions}
    deltas, order_counts = [], Counter()
    unavailable_sessions = 0
    for session_id, calls in grouped.items():
        if len(calls) < 2:
            continue
        order_field = next(
            (
                field
                for field in ("observed_start_us", "observed_arrival_us")
                if all(row[field] is not None for row in calls)
                and len({row[field] for row in calls}) == len(calls)
            ),
            None,
        )
        if order_field:
            ordered = sorted(calls, key=lambda row: row[order_field])
        else:
            turn_ids = sessions[session_id].turn_ids
            turn_order = {identity: index for index, identity in enumerate(turn_ids)}
            if len({row["turn_id"] for row in calls}) != len(calls) or any(
                row["turn_id"] not in turn_order for row in calls
            ):
                unavailable_sessions += 1
                continue
            ordered = sorted(calls, key=lambda row: turn_order[row["turn_id"]])
            order_field = "one_request_per_ordered_turn"
        order_counts[order_field] += 1
        for before, after in pairwise(ordered):
            comparable = all(
                before[field] == after[field]
                for field in ("dataset_id", "model", "tokenizer", "input_length_semantics")
            )
            deltas.append(
                after["input_length"] - before["input_length"]
                if comparable
                and before["input_length"] is not None
                and after["input_length"] is not None
                else None
            )
    return {
        "definition": "successive full input length difference within a session and identical source/model/tokenizer labels",
        "unit": "input tokens per ordered request pair",
        "statistics": describe(deltas),
        "ordered_sessions": dict(order_counts),
        "sessions_with_ambiguous_order": unavailable_sessions,
        "history_semantics": "descriptive input-size change; retained/new token relationships use explicit ContextRelation",
    }


def write_report(report: dict, path: str | Path, *, exclusive: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".md":
        figure = report.get("statistics", report).get("figure")
        image = ""
        if figure:
            target = Path(figure["path"]).absolute()
            try:
                relative = Path(os.path.relpath(target, start=path.parent)).as_posix()
                link = quote(relative)
            except ValueError:  # Different Windows drives have no relative path.
                link = target.as_uri()
            image = f"![Workload statistics]({link})\n\n"
        if report.get("format") == "agentgen-fidelity-1":
            from .fidelity import markdown_overview

            image = markdown_overview(report)
        text = (
            "# AgentGen report\n\n单位、覆盖率、来源和限制以以下实测字段为准。\n\n"
            + image
            + "```json\n"
            + json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
            + "\n```\n"
        )
    else:
        text = canonical_json(report) + "\n"
    with path.open("x" if exclusive else "w", encoding="utf-8") as stream:
        stream.write(text)

"""Manifest discovery and measured input coverage for local Corpus directories."""

import hashlib
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import duckdb
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from .corpus import Corpus, file_hash
from .errors import AgentGenError
from .schema import canonical_json


def _other_agentgen_output(path: Path) -> bool:
    """Example runs can have a Corpus, Artifact and exports side by side."""
    try:
        data = json.loads(path.read_text())
        if (
            not isinstance(data, dict)
            or "tables" in data
            or data.get("format")
            not in (
                "agentgen-artifact-1",
                "agentgen-stream-1",
                "agentgen-aiperf-1",
                "agentgen-results-1",
                "agentgen-serving-1",
                "agentgen-rag-family-1",
                "agentgen-token-trace-1",
                "agentgen-radix-1",
                "agentgen-prefix-control-1",
                "agentgen-cache-study-1",
                "agentgen-chat-family-1",
            )
        ):
            return False
        digest = data.pop("manifest_hash", None)
        return digest == hashlib.sha256(canonical_json(data).encode()).hexdigest()
    except (OSError, ValueError):
        return False


def list_corpora(data_dir: str | Path, *, source: str | None = None) -> list[dict[str, Any]]:
    """Read published manifests. A missing ingestion recipe leaves the source unknown."""
    root = Path(data_dir)
    if root.exists() and not root.is_dir():
        raise AgentGenError(f"expected a corpus directory: {root}")
    entries = []
    for path in sorted(root.glob("*/manifest.json")):
        if path.parent.name.startswith("."):
            continue
        try:
            corpus = Corpus(path.parent, verify=False)
            metadata = corpus.manifest.get("metadata", {})
            adapter = metadata.get("ingestion_recipe", {}).get("source")
            counts = corpus.manifest["counts"]
            if (
                not isinstance(counts, dict)
                or any(type(n) is not int or n < 0 for n in counts.values())
                or (adapter is not None and not isinstance(adapter, str))
            ):
                raise AgentGenError("invalid source or row counts")
        except (ValueError, KeyError, AttributeError, TypeError) as exc:
            if _other_agentgen_output(path):
                continue
            raise AgentGenError(
                f"invalid corpus manifest at {path}: {exc}", status="unavailable"
            ) from exc
        if source is None or adapter == source:
            entries.append(
                {
                    "path": str(path.parent),
                    "source": adapter,
                    "revision": corpus.revision,
                    "counts": counts,
                }
            )
    return entries


def summarize_corpora(entries: list[dict[str, Any]]) -> dict:
    """Sum physical table rows by directory. Overlapping samples can count twice."""
    groups = defaultdict(list)
    for entry in entries:
        groups[entry["source"]].append(entry)

    def totals(items):
        return {
            "corpora": len(items),
            "distinct_revisions": len({item["revision"] for item in items}),
            **{
                table: sum(item["counts"].get(table, 0) for item in items)
                for table in ("requests", "sessions", "turns")
            },
        }

    return {
        "scope": "stored rows per directory, including overlaps; manifest checks only",
        "totals": totals(entries),
        "sources": [
            {"source": name, **totals(groups[name])}
            for name in sorted(groups, key=lambda s: (s is None, s))
        ],
    }


# Predicates operate on the input sequence of the same request. A dataset's
# advertised capabilities alone say nothing about coverage on a given row.
_FEATURES = {
    "text": """s.payload_ref IS NOT NULL AND s.representation IN ('messages','text','tokens')
        AND (json_extract_string(s.provenance, '$.text.state') IN ('observed','derived')
         OR json_extract_string(s.provenance, '$.messages.state') IN ('observed','derived'))""",
    "tokens": "s.representation = 'tokens' AND s.payload_ref IS NOT NULL",
    "blocks": "s.representation = 'symbolic' AND s.payload_ref IS NOT NULL AND s.length > s.unknown_tail_length",
    "session": "r.session_id IS NOT NULL",
    "turn": "r.turn_id IS NOT NULL",
    "group": "r.group_id IS NOT NULL",
    "agent": "r.agent_id IS NOT NULL",
    "arrival": "r.observed_arrival_us IS NOT NULL",
    "input_length": "COALESCE(r.planned_input_length, r.input_length) IS NOT NULL",
    "output_length": "COALESCE(r.planned_output_length, r.output_length) IS NOT NULL",
}
_FEATURES["prefix"] = f"({_FEATURES['blocks']}) OR ({_FEATURES['tokens']} AND s.length > 0)"
CAPABILITIES = tuple(_FEATURES)
_SCENARIOS = {
    "agent": "r.workflow = 'agent' OR r.task IN ('agent','coding_agent')",
    "rag": "r.task = 'rag'",
    "chat": "r.task = 'chat'",
    "qa": "r.task = 'reading_comprehension'",
    "code": "r.task IN ('coding_agent','code_completion')",
}
SCENARIOS = tuple(_SCENARIOS)


def _projection():
    flags = {**_FEATURES, **{"scenario_" + k: v for k, v in _SCENARIOS.items()}}
    columns = ", ".join(f'coalesce(({expr}), false) AS "{key}"' for key, expr in flags.items())
    return f"""
        SELECT COALESCE(r.planned_input_length, r.input_length) AS isl,
               r.planned_input_length IS NOT NULL AS planned, {columns}
        FROM requests r LEFT JOIN sequences s ON s.id = r.input_sequence_id
    """


def _query(required, scenario, min_context):
    # Only fixed expressions and allowlisted identifiers enter the SQL.
    counts = ", ".join(f'count(*) FILTER (WHERE "{key}") AS "{key}"' for key in _FEATURES)
    tests = [f'"{key}"' for key in required]
    if scenario:
        tests.append(f'"scenario_{scenario}"')
    if min_context is not None:
        tests.append("isl >= ?")
    predicate = " AND ".join(tests) or "TRUE"
    return (
        f"""
        SELECT partition_id, count(*) AS total, count(*) FILTER (WHERE matched) AS matches,
               max(isl) FILTER (WHERE matched) AS max_input_length,
               count(*) FILTER (WHERE matched AND planned) AS planned_lengths,
               {counts}
        FROM (SELECT *, ({predicate}) AS matched FROM capabilities)
        GROUP BY partition_id
    """,
        [min_context] if min_context is not None else [],
    )


def _open_corpus(entry):
    corpus = Corpus(entry["path"])
    if corpus.revision != entry["revision"]:
        raise AgentGenError("Corpus changed while scanning the catalog", status="unavailable")
    return corpus


def _index_header(revisions):
    return {
        "format": "agentgen-catalog-1",
        "revisions": revisions,
        "features": _FEATURES,
        "scenarios": _SCENARIOS,
    }


def _build_index(folder, entries, header):
    if not entries:
        raise AgentGenError("no published Corpus to index", status="unavailable")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".index-") as tmp:
        path = Path(tmp) / "coverage.parquet"
        # Persist only sorted lengths and Boolean flags. No request IDs, original
        # row order, input text, source paths or reversible token payloads.
        writer = None
        try:
            for i, entry in enumerate(entries):
                corpus = _open_corpus(entry)
                table = corpus.query(
                    f"SELECT {i} AS partition_id, * FROM ({_projection()}) ORDER BY ALL"
                )
                if len(table) != entry["counts"].get("requests", 0):
                    raise AgentGenError("ambiguous input sequence identity", status="unavailable")
                if writer is None:
                    writer = pq.ParquetWriter(path, table.schema, compression="zstd")
                writer.write_table(table)
        finally:
            if writer is not None:
                writer.close()
        info = {**header, "sha256": file_hash(path)}
        (Path(tmp) / "index.json").write_text(json.dumps(info) + "\n")
        if folder.exists():
            raise AgentGenError("catalog index destination already exists")
        os.rename(tmp, folder)


def _indexed_coverage(folder, entries, query, params):
    by_revision = {e["revision"]: e for e in entries}
    revisions = sorted(by_revision)
    header = _index_header(revisions)
    created = not folder.exists()
    if created:
        _build_index(folder, [by_revision[r] for r in revisions], header)
    path = folder / "coverage.parquet"
    try:
        info = json.loads((folder / "index.json").read_text())
        if info != {**header, "sha256": file_hash(path)}:
            raise ValueError("revision or digest mismatch")
    except (OSError, ValueError) as exc:
        raise AgentGenError(
            "stale or corrupt catalog index; choose a new index directory", status="unavailable"
        ) from exc
    with duckdb.connect(config={"threads": 2, "memory_limit": "512MB"}) as connection:
        connection.register("capabilities", ds.dataset(str(path), format="parquet"))
        connection.execute("SET enable_external_access=false")
        rows = connection.execute(query, params).to_arrow_table().to_pylist()
    return {revisions[row["partition_id"]]: row for row in rows}, {
        "path": str(folder),
        "sha256": info["sha256"],
        "built": created,
        "verification": "index digest and current manifest revisions; source shards checked at build time",
    }


def _coverage(entry, query, params, indexed):
    if indexed is not None:
        if not entry["counts"].get("requests"):
            return None
        row = indexed.get(entry["revision"])
    else:
        corpus = _open_corpus(entry)
        if not entry["counts"].get("requests"):
            return None
        sql = f"WITH capabilities AS (SELECT 0 AS partition_id,* FROM ({_projection()})) {query}"
        row = corpus.query(sql, params).to_pylist()[0]
    if row is None or row["total"] != entry["counts"]["requests"]:
        raise AgentGenError(
            "invalid coverage or ambiguous input sequence identity", status="unavailable"
        )
    return {k: row[k] for k in ("matches", "max_input_length", "planned_lengths")} | {
        "coverage": {k: row[k] for k in CAPABILITIES}
    }


def catalog(
    data_dir: str | Path = "data/processed",
    *,
    source: str | None = None,
    has: tuple[str, ...] | list[str] = (),
    scenario: str | None = None,
    min_context: int | None = None,
    details: bool = False,
    index: str | Path | None = None,
) -> dict:
    """Measure request coverage without decoding text, tokens or symbolic payloads."""
    if not isinstance(has, (list, tuple)) or any(key not in CAPABILITIES for key in has):
        raise AgentGenError(f"has must be a sequence of names from {CAPABILITIES}")
    if scenario is not None and scenario not in SCENARIOS:
        raise AgentGenError(f"unknown scenario: {scenario}")
    if min_context is not None and (type(min_context) is not int or min_context < 0):
        raise AgentGenError("min_context must be a nonnegative integer")
    entries = list_corpora(data_dir, source=source if index is None else None)
    query, params = _query(has, scenario, min_context)
    indexed = info = None
    if index is not None:
        indexed, info = _indexed_coverage(Path(index), entries, query, params)
        if source is not None:
            entries = [e for e in entries if e["source"] == source]
    groups = {}
    matched = []
    for entry in entries:
        result = _coverage(entry, query, params, indexed)
        if not result or not result["matches"]:
            continue
        name = entry["source"]
        group = groups.setdefault(
            name,
            {
                "source": name,
                "corpora": 0,
                "requests": 0,
                "matches": 0,
                "max_input_length": None,
                "planned_lengths": 0,
                "coverage": dict.fromkeys(CAPABILITIES, 0),
            },
        )
        group["corpora"] += 1
        group["requests"] += entry["counts"]["requests"]
        for key in ("matches", "planned_lengths"):
            group[key] += result[key]
        for key, count in result["coverage"].items():
            group["coverage"][key] += count
        maximum = result["max_input_length"]
        if maximum is not None:
            group["max_input_length"] = max(maximum, group["max_input_length"] or 0)
        if details:
            matched.append({**entry, **result})
    return {
        "status": "satisfied",
        "filters": {
            "source": source,
            "has": list(has),
            "scenario": scenario,
            "min_context": min_context,
        },
        "scope": "matches require all filters on one request; coverage counts all stored requests in matching directories, including overlaps",
        "length_basis": "planned_input_length when present, otherwise input_length; unknown excluded from threshold",
        "prefix_basis": "nonempty token or symbolic block identity, not a measured hit or a guarantee of sharing",
        "scanned_corpora": len(entries),
        "index": info,
        "matching_corpora": sum(g["corpora"] for g in groups.values()),
        "matching_requests": sum(g["matches"] for g in groups.values()),
        "sources": sorted(groups.values(), key=lambda g: g["source"] or ""),
        **({"corpora": matched} if details else {}),
    }

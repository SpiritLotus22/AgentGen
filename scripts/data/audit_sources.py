"""Independent raw oracle for selected source rows; no payload text is printed.

Expected values use stdlib CSV/JSON, Arrow Parquet and hand-defined source
contracts, never adapter parsing helpers. Aggregate SQL independently checks the
canonical selected columns. Full source hashes and finite selections are saved.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import sys
from collections import Counter
from datetime import UTC, datetime
from decimal import ROUND_HALF_EVEN, Decimal
from itertools import pairwise
from pathlib import Path

import pyarrow.parquet as pq
import zstandard

from agentgen.corpus import Corpus

ROOT = Path(__file__).resolve().parents[2]
SEED = 20261211


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def epoch(value):
    if value is None:
        return None
    dt = value if isinstance(value, datetime) else datetime.fromisoformat(value)
    dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    delta = dt - datetime(1970, 1, 1, tzinfo=UTC)
    return delta.days * 86400000000 + delta.seconds * 1000000 + delta.microseconds


def scale(value, factor):
    return (
        None
        if value is None
        else int((Decimal(str(value)) * factor).to_integral_value(rounding=ROUND_HALF_EVEN))
    )


def json_rows(path):
    if path.suffix == ".zst":
        with (
            path.open("rb") as f,
            zstandard.ZstdDecompressor().stream_reader(f) as z,
            io.TextIOWrapper(z) as lines,
        ):
            for i, line in enumerate(lines):
                yield i, json.loads(line)
    else:
        with path.open() as lines:
            for i, line in enumerate(lines):
                yield i, json.loads(line)


def raw_records(source, path):
    """Yield source locator, root Session locator, expected fields and payload."""
    if source == "azure":
        with path.open(newline="") as stream:
            for i, row in enumerate(csv.DictReader(stream)):
                yield (
                    f"{path.name}:{i}",
                    None,
                    {
                        "input_length": int(row["ContextTokens"]),
                        "output_length": int(row["GeneratedTokens"]),
                        "observed_arrival_us": epoch(row["TIMESTAMP"]),
                    },
                    None,
                    row,
                )
    elif source in ("mooncake", "bailian"):
        # Independent union-find verifies Bailian component membership, rather
        # than reusing the adapter's parent-walk grouping algorithm.
        parents = {}

        def component(key):
            parents.setdefault(key, key)
            while key != parents[key]:
                parents[key] = parents[parents[key]]
                key = parents[key]
            return key

        if source == "bailian":
            for _, row in json_rows(path):
                if row["parent_chat_id"] != -1:
                    parents[component(row["chat_id"])] = component(row["parent_chat_id"])
        for i, row in json_rows(path):
            locator = f"{path.name}:{i}" if source == "mooncake" else str(row["chat_id"])
            root = component(row["chat_id"]) if source == "bailian" else None
            yield (
                locator,
                root,
                {
                    "input_length": row["input_length"],
                    "output_length": row["output_length"],
                    "observed_arrival_us": scale(
                        row["timestamp"], 1000 if source == "mooncake" else 1000000
                    ),
                },
                row.get("hash_ids"),
                row,
            )
    elif source == "agentx":

        def nested(records, root, agent, path_prefix="", depth=0):
            for i, row in enumerate(records):
                locator = f"{root}:{path_prefix}{i}"
                if row["type"] == "subagent":
                    yield from nested(
                        row["requests"], root, row["agent_id"], f"{path_prefix}{i}/", depth + 1
                    )
                else:
                    yield (
                        locator,
                        root,
                        {
                            "input_length": row["in"],
                            "output_length": row["out"],
                            "source_input_length": row["in"],
                            "input_length_exact": False,
                            "observed_arrival_us": scale(row.get("t"), 1000000)
                            if depth == 0
                            else None,
                            "observed_duration_us": scale(row.get("api_time"), 1000000),
                        },
                        row["hash_ids"],
                        row,
                    )

        for _, row in json_rows(path):
            yield from nested(row["requests"], row["id"], row["id"])
    elif source == "freeinference":

        def nested(session, root):
            for row in session["requests"]:
                provider = row.get("provider_tokens") or {}
                roles = row.get("role_tokens") or {}
                length = (
                    sum(roles.values())
                    if roles and all(v is not None for v in roles.values())
                    else None
                )
                yield (
                    f"{session['session_id']}:{row['step']}",
                    root,
                    {
                        "input_length": length,
                        "output_length": provider.get("completion"),
                        "source_input_length": provider.get("prompt"),
                        "observed_arrival_us": row["start_ms"] * 1000,
                        "observed_end_us": row["end_ms"] * 1000,
                        "observed_duration_us": (row["end_ms"] - row["start_ms"]) * 1000,
                    },
                    row.get("block_ids"),
                    row,
                )
                for call in row.get("tool_calls", []):
                    if call.get("subagent"):
                        yield from nested(call["subagent"], root)

        for _, row in json_rows(path):
            yield from nested(row, row["session_id"])
    else:
        index = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                if source == "chutes":
                    a, b = epoch(row.get("started_at")), epoch(row.get("completed_at"))
                    yield (
                        str(row["invocation_id"]),
                        None,
                        {
                            "input_length": row.get("it"),
                            "output_length": row.get("ot"),
                            "observed_arrival_us": a,
                            "observed_end_us": b,
                            "observed_duration_us": b - a
                            if a is not None and b is not None and b >= a
                            else None,
                        },
                        None,
                        row,
                    )
                else:
                    root = f"{row['conversation_hash']}:{index}"
                    for m, message in enumerate(row["conversation"]):
                        if message["role"] == "assistant":
                            expected = {
                                "input_length": None,
                                "output_length": None,
                                "observed_arrival_us": None,
                                "observed_end_us": epoch(message.get("timestamp")),
                            }
                            payload = {
                                "input": [
                                    {"role": x["role"], "content": x["content"]}
                                    for x in row["conversation"][:m]
                                ],
                                "output": message["content"],
                            }
                            yield f"{root}:{m}", root, expected, payload, row
                index += 1


def main(names):
    (ROOT / "outputs/ingestion").mkdir(parents=True, exist_ok=True)
    config = json.loads((ROOT / "configs/datasets/public_subsets.json").read_text())
    summaries = []
    for item in config["sources"]:
        source = item["source"]
        if names and source not in names:
            continue
        raw = ROOT / item["raw"]
        destination = ROOT / item["corpus"]
        if not destination.exists():
            print(json.dumps({"source": source, "status": "pending_ingestion"}), flush=True)
            continue
        corpus = Corpus(destination)
        records = list(corpus.rows("requests"))
        lookup = {r["source_id"]: r for r in records}
        assert len(lookup) == len(records)
        sample_ids = set(random.Random(SEED).sample(sorted(lookup), min(16, len(lookup))))
        samples = []
        matched = Counter()
        raw_count = 0
        source_fields = None
        raw_times = []
        expected_sums = Counter()
        expected_n = Counter()
        selected_roots = Counter()
        all_roots = Counter()
        session_partitions = {}
        source_hash_tail = Counter()
        raw_models = Counter()
        sampled_expected = {}
        for locator, root, expected, payload, row in raw_records(source, raw):
            raw_count += 1
            if source_fields is None:
                source_fields = {k: type(v).__name__ for k, v in row.items()}
            if root is not None:
                all_roots[root] += 1
            if locator not in lookup:
                continue
            actual = lookup[locator]
            matched[locator] += 1
            if expected.get("observed_arrival_us") is not None:
                raw_times.append(expected["observed_arrival_us"])
            for field, value in expected.items():
                assert actual[field] == value, (source, locator, field, actual[field], value)
            if source in ("azure", "mooncake", "chutes"):
                assert actual["session_id"] is None
            for field in ["input_length", "output_length"]:
                if expected[field] is not None:
                    expected_sums[field] += expected[field]
                    expected_n[field] += 1
            if root is not None:
                selected_roots[root] += 1
                session_partitions.setdefault(root, set()).add(actual["session_id"])
            raw_models[str(row.get("model") if source != "chutes" else row.get("chute_id"))] += 1
            if isinstance(payload, list):
                blocksize = {"mooncake": 512, "bailian": 16, "agentx": 64, "freeinference": 16}[
                    source
                ]
                source_hash_tail["blocks"] += len(payload)
                tail = (expected["input_length"] or 0) - len(payload) * blocksize
                source_hash_tail["requests_with_unknown_tail"] += tail > 0
                source_hash_tail["requests_with_partial_final_block"] += tail < 0
            if locator in sample_ids:
                sampled_expected[locator] = (expected, payload, root)
        assert set(matched) == set(lookup) and all(n == 1 for n in matched.values()), (
            "missing or repeated raw match"
        )
        for root, count in selected_roots.items():
            assert all_roots[root] == count, "selected Session was cut"
        assert all(len(ids) == 1 and None not in ids for ids in session_partitions.values())
        assert len({next(iter(ids)) for ids in session_partitions.values()}) == len(
            session_partitions
        )
        sequence_ids = [
            lookup[loc][field]
            for loc in sample_ids
            for field in ["input_sequence_id", "output_sequence_id"]
            if lookup[loc][field] is not None
        ]
        sampled_sequences = (
            {s["id"]: s for s in corpus.rows("sequences", ids=sequence_ids, include_payload=True)}
            if sequence_ids
            else {}
        )
        for locator in sorted(sample_ids):
            actual = lookup[locator]
            expected, payload, root = sampled_expected[locator]
            payload_checks = []
            if isinstance(payload, list):
                sequence = sampled_sequences[actual["input_sequence_id"]]
                assert [b["identity"] for b in sequence["blocks"]] == [
                    str(value) for value in payload
                ]
                assert (
                    sum(b["token_count"] for b in sequence["blocks"])
                    + sequence["unknown_tail_length"]
                    == expected["input_length"]
                )
                payload_checks = [
                    "all_block_identities_in_order",
                    "block_lengths_plus_unknown_tail",
                ]
            elif isinstance(payload, dict):
                assert (
                    sampled_sequences[actual["input_sequence_id"]]["messages"] == payload["input"]
                )
                assert sampled_sequences[actual["output_sequence_id"]]["text"] == payload["output"]
                payload_checks = ["exact_input_history", "exact_assistant_output"]
            samples.append(
                {
                    "source_id": locator,
                    "request_id": actual["id"],
                    "checked_fields": list(expected),
                    "payload_checks": payload_checks,
                    "status": "pass",
                }
            )
        sql = corpus.query(
            "SELECT count(*) n,count(DISTINCT id) distinct_n,count(input_length) input_n,sum(input_length) input_sum,count(output_length) output_n,sum(output_length) output_sum FROM requests"
        ).to_pylist()[0]
        sql = {
            key: int(value) if isinstance(value, Decimal) else value for key, value in sql.items()
        }
        assert sql["n"] == sql["distinct_n"] == len(records)
        for field, prefix in [("input_length", "input"), ("output_length", "output")]:
            assert sql[f"{prefix}_n"] == expected_n[field]
            assert (sql[f"{prefix}_sum"] or 0) == expected_sums[field]
        timestamps = [
            r["observed_arrival_us"] for r in records if r["observed_arrival_us"] is not None
        ]
        intervals = Counter(b - a for a, b in pairwise(timestamps))
        missing = {
            field: sum(r[field] is None for r in records)
            for field in (
                "input_length",
                "output_length",
                "session_id",
                "turn_id",
                "model",
                "tokenizer",
                "observed_arrival_us",
                "observed_end_us",
            )
        }
        datasets = list(corpus.rows("datasets"))
        assert len(datasets) == 1
        dataset = datasets[0]
        assert (
            sha(raw)
            == dataset["checksum"]
            == corpus.manifest["metadata"]["ingestion_recipe"]["raw_sha256"]
        )
        sessions = list(corpus.rows("sessions"))
        domains = Counter(
            (r.get("time_info") or {}).get("clock_domain", "unknown")
            for r in records
            if r["observed_arrival_us"] is not None
        )
        report = {
            "source": source,
            "status": "pass",
            "oracle": "stdlib raw parsers and source field contracts; separate canonical SQL aggregate; adapter helpers not used",
            "sample_seed": SEED,
            "source_revision": item["revision"],
            "raw_path": item["raw"],
            "raw_sha256": sha(raw),
            "raw_bytes": raw.stat().st_size,
            "raw_request_count_in_downloaded_subset": raw_count,
            "selected_requests": len(records),
            "source_selection": config["selection_policy"],
            "canonical_path": item["corpus"],
            "canonical_revision": corpus.revision,
            "counts": corpus.manifest["counts"],
            "all_selected_request_fields_checked": len(matched),
            "sampled_payload_checks": samples,
            "sql_aggregate": sql,
            "raw_expected_sums": dict(expected_sums),
            "missing": missing,
            "license": dataset["license"],
            "restrictions": dataset["restrictions"],
            "field_dictionary": dataset["field_dictionary"],
            "first_raw_record_field_types": source_fields,
            "source_model_counts": dict(raw_models),
            "hash_block_audit": dict(source_hash_tail),
            "time": {
                "known": len(timestamps),
                "min_us": min(timestamps) if timestamps else None,
                "max_us": max(timestamps) if timestamps else None,
                "duplicate_fraction": 1 - len(set(timestamps)) / len(timestamps)
                if timestamps
                else None,
                "adjacent_interval_us_top10": intervals.most_common(10),
                "source_order_decreases": sum(v for k, v in intervals.items() if k < 0),
            },
            "session_integrity": {
                "complete_raw_membership_verified": len(selected_roots),
                "source_session_request_counts": dict(selected_roots),
                "normalized_sessions": len(sessions),
                "truncated_or_incomplete_dependencies": sum(s["truncated"] for s in sessions),
            },
            "filters": {
                "removed": 0,
                "policy": "selection is explicit; invalid data raises; unknown remains null",
            },
            "command": "PYTHONPATH=src OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 TMPDIR=$PWD/.tmp .venv/bin/python scripts/data/audit_sources.py",
        }
        report["time"]["canonical_order_decreases"] = report["time"].pop("source_order_decreases")
        report["time"]["raw_order_decreases"] = sum(b < a for a, b in pairwise(raw_times))
        report["time"]["clock_domains"] = dict(domains)
        report["time"]["comparison_scope"] = (
            "per-clock semantics; cross-session reset timestamps are not a single arrival process"
            if len(domains) > 1
            else "single source clock; canonical grouping can reorder rows"
        )
        report["adapter_version"] = dataset["adapter_version"]
        report["implementation_hashes"] = {
            str(p.relative_to(ROOT)): sha(p)
            for p in [
                ROOT / f"src/agentgen/adapters/{source}.py",
                ROOT / "src/agentgen/adapters/base.py",
                ROOT / "src/agentgen/adapters/__init__.py",
                ROOT / "src/agentgen/schema.py",
                Path(__file__),
            ]
        }
        (ROOT / f"outputs/ingestion/{source}-audit.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        )
        summaries.append(
            {
                k: report[k]
                for k in (
                    "source",
                    "status",
                    "selected_requests",
                    "raw_request_count_in_downloaded_subset",
                    "raw_sha256",
                    "canonical_revision",
                )
            }
        )
        print(json.dumps(summaries[-1]), flush=True)
    return summaries


if __name__ == "__main__":
    main(sys.argv[1:])

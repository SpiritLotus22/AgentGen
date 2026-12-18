"""Independent checks on released rows, component dictionary coverage, and canonical output."""

import argparse
import json
from collections import Counter
from pathlib import Path

from complete_sources import EXTRA, RAG, RAGDIR
from verify_public_growth import check_source

from agentgen.corpus import Corpus
from agentgen.download import file_sha256


def ragpulse(spec, *, index_path=None):
    c = Corpus(spec["corpus"])
    dataset = next(c.rows("datasets"))
    assert dataset["revision"] == RAG["revision"] == spec["revision"]
    assert file_sha256(spec["raw"]) == dataset["checksum"] == spec["sha256"]
    with Path(spec["raw"]).open("rb") as stream:
        rows = [json.loads(line) for line in stream]
    sessions = {x["id"]: x["source_id"] for x in c.rows("sessions")}
    sizes = Counter(r["session_id"] for r in rows)
    assert (
        len(sessions) == len(sizes) == spec["sessions"] and set(sessions.values()) == sizes.keys()
    )
    assert len(rows) == spec["requests"]
    indexed = None
    if index_path is not None:
        import pyarrow.parquet as pq

        data = pq.read_table(index_path)
        assert data.schema.metadata[b"corpus_revision"].decode() == c.revision
        indexed = data.to_pylist()
        assert len(indexed) == len(rows)
    seen = set()
    for q in c.rows("requests"):
        i = int(q["source_id"].removeprefix("0_trace.jsonl:"))
        assert i not in seen and 0 <= i < len(rows)
        seen.add(i)
        src = rows[i]
        if indexed is not None:
            item = indexed[i]
            assert item["source_order"] == i and item["request_id"] == q["id"]
            assert item["session_id"] == q["session_id"]
            assert all(item[k] == src[k] for k in ("input_length", "output_length"))
        assert sessions[q["session_id"]] == src["session_id"]
        assert q["input_length"] == q["source_input_length"] == src["input_length"]
        assert q["output_length"] == q["source_output_length"] == src["output_length"]
        assert q["observed_arrival_us"] == int(src["timestamp"]) * 1_000_000
        assert q["metadata"]["hash_ids"] == src["hash_ids"] and q["metadata"]["source_order"] == i
        assert all(
            q[k] is None
            for k in ("input_sequence_id", "turn_id", "event_id", "observed_end_us", "model")
        )
    assert len(seen) == len(rows)
    stats = {
        "requests": len(rows),
        "sessions": len(sizes),
        "multi_request": sum(n > 1 for n in sizes.values()),
        "max_session": max(sizes.values()),
        "distinct_seconds": len({x["timestamp"] for x in rows}),
    }
    components = {}
    missing_rows = set()
    lengths = Counter()
    for field, filename, key in (
        ("sys_prompt", "1_sys_prompt.jsonl", "sys_prompt_id"),
        ("passages_ids", "2_passages.jsonl", "passage_id"),
        ("history", "3_history.jsonl", "history_id"),
        ("user_input", "4_user_input.jsonl", "user_input_id"),
        ("web_search", "5_web_search.jsonl", "web_search_id"),
    ):
        path = RAGDIR / filename
        lookup = {}
        for line in path.open("rb"):
            item = json.loads(line)
            assert item[key] not in lookup
            lookup[item[key]] = item["token_length"]
        used = Counter()
        affected = set()
        for i, row in enumerate(rows):
            ids = row["hash_ids"][field]
            if indexed is not None:
                name = "passages" if field == "passages_ids" else field
                assert indexed[i][name + "_refs"] == len(ids)
                expected = sum(lookup[v] for v in ids) if all(v in lookup for v in ids) else None
                assert indexed[i][name + "_ref_tokens"] == expected
            for ref in ids:
                used[ref] += 1
                if ref in lookup:
                    lengths[i] += lookup[ref]
                else:
                    affected.add(i)
        missing_rows.update(affected)
        components[field] = {
            "sha256": file_sha256(path),
            "dictionary": len(lookup),
            "distinct_ids": len(used),
            "occurrences": sum(used.values()),
            "requests": sum(bool(r["hash_ids"][field]) for r in rows),
            "missing_ids": len(used.keys() - lookup.keys()),
            "unresolved_requests": len(affected),
            "unreferenced_ids": len(lookup.keys() - used.keys()),
        }
    delta = Counter(
        row["input_length"] - lengths[i] for i, row in enumerate(rows) if i not in missing_rows
    )
    stats.update(
        components=components,
        missing_rows=len(missing_rows),
        fully_mapped=sum(delta.values()),
        exact_sum=delta[0],
        different_sum=sum(delta.values()) - delta[0],
        min_difference=min(delta),
        max_difference=max(delta),
    )
    print(json.dumps(stats, indent=2))


def readback(out):
    from agentgen.artifact import Artifact
    from agentgen.exporters import read_canonical_table

    a = Artifact(out / "rag-artifact")
    data = a.load()
    for name in ("datasets", "sessions", "requests"):
        rows = list(read_canonical_table(out / "rag-canonical", name))
        assert len(rows) == len(getattr(data, name))
        assert {x["id"]: x for x in rows} == {
            x.id: x.model_dump(mode="json") for x in getattr(data, name)
        }
    arrivals = {
        x["entity_id"]: x["start_us"]
        for x in read_canonical_table(out / "rag-canonical", "arrivals")
    }
    assert arrivals == a.manifest["starts"]
    raw = [json.loads(line) for line in (RAGDIR / "0_trace.jsonl").open("rb")]
    original = Counter(r["session_id"] for r in raw)
    selected = Counter()
    first = min(r.observed_arrival_us for r in data.requests)
    for r in data.requests:
        src = raw[r.metadata["source_order"]]
        selected[src["session_id"]] += 1
        assert src["hash_ids"] == r.metadata["hash_ids"]
        assert src["input_length"] == r.input_length and src["output_length"] == r.output_length
        assert arrivals[r.id] == int(src["timestamp"]) * 1000000 - first
    assert len(selected) == len(data.sessions) == 64
    assert all(n == original[s] for s, n in selected.items())
    assert len({r.metadata["source_order"] for r in data.requests}) == len(data.requests)
    print(
        json.dumps(
            {
                "requests": len(data.requests),
                "sessions": len(selected),
                "multi_request": sum(n > 1 for n in selected.values()),
                "with_passages": sum(
                    bool(r.metadata["hash_ids"]["passages_ids"]) for r in data.requests
                ),
                "duration_us": max(arrivals.values()),
            }
        )
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("checks require assertions")
    specs = json.loads(EXTRA.read_text())
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=[*specs, "readback", "index"])
    parser.add_argument(
        "--output", type=Path, help="directory containing rag-artifact and rag-canonical"
    )
    args = parser.parse_args()
    if args.action == "index":
        from ragpulse_components import OUT

        ragpulse(specs["ragpulse"], index_path=OUT)
    elif args.action == "ragpulse":
        ragpulse(specs[args.action])
    elif args.action == "readback":
        if args.output is None:
            parser.error("readback requires --output")
        readback(args.output)
    else:
        check_source(specs[args.action])

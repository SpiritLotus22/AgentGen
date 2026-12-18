"""Count each nesting depth separately in the pinned, losslessly stored inputs."""

import gzip
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import orjson
import zstandard
from verify_complete import PLAN
from verify_growth import NEW
from verify_scale import BASE, POOL, ROOT, batches
from verify_scale import PLAN as SCALE

from agentgen.corpus import Corpus
from agentgen.download import file_sha256

BLOCKS = re.compile(rb'"block_ids":\[[0-9,]*\]')


def rows(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as f:
            yield from f
    else:
        with (
            path.open("rb") as f,
            io.BufferedReader(zstandard.ZstdDecompressor().stream_reader(f)) as stream,
        ):
            yield from stream


def reconcile():
    groups = defaultdict(Counter)
    neg = Counter()
    parts = {name: ROOT / (name + ".jsonl.gz") for name in BASE}
    for plan in (SCALE, NEW, PLAN):
        for key, spec in json.loads(plan.read_text())["partitions"].items():
            assert key not in parts
            parts[key] = Path(spec["raw"])
    for key, path in parts.items():
        c = Corpus(POOL / key, verify=False)
        assert file_sha256(path) == next(c.rows("datasets"))["checksum"]
        bad = Counter()
        sessions = set()
        for line in rows(path):
            # Ignore large arrays only for this shape census. Block checks are separate.
            top = orjson.loads(
                line if ".compact." in path.name else BLOCKS.sub(b'"block_ids":[]', line)
            )
            stack = [(top, 0)]
            while stack:
                node, depth = stack.pop()
                totals = groups[depth]
                totals["sessions"] += 1
                for req in node["requests"]:
                    totals["requests"] += 1
                    for tool in req.get("tool_calls", []):
                        totals["tools"] += 1
                        if tool.get("latency_ms") is not None and tool["latency_ms"] < 0:
                            bad[tool["latency_ms"]] += 1
                            sessions.add(top["session_id"])
                        if tool.get("subagent"):
                            stack.append((tool["subagent"], depth + 1))
        if bad:
            assert "observed" in key
            mapped = {s["id"]: s["source_id"] for s in c.rows("sessions")}
            affected = set()
            observed = Counter()
            for e in batches(
                c,
                "events",
                ["session_id", "type", "external_duration_us", "metadata", "provenance"],
            ):
                if e["type"] != "external_tool":
                    continue
                val = orjson.loads(e["metadata"]).get("source_shared_latency_ms")
                if val is not None and val < 0:
                    observed[val] += 1
                    affected.add(mapped[e["session_id"]])
                    assert e["external_duration_us"] is None
                    assert (
                        orjson.loads(e["provenance"])["external_duration_us"]["state"] == "unknown"
                    )
            assert observed == bad and affected == sessions
            neg.update({"events": sum(bad.values()), "sessions": len(sessions), "partitions": 1})
    print(
        json.dumps(
            {"by_depth": groups, "negative_tool_latency": neg, "partitions": len(parts)}, indent=2
        )
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("checks require assertions")
    reconcile()

"""Split the verified SyFI public trace into disjoint whole-session shards."""

from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from agentgen.download import file_sha256

REV = "v0.0.2"
ROOT = Path("data/raw/tracelab") / REV
NAME = "syfi_coding_trace.jsonl.gz"
SHA = "11ce51ec0a25e3d1d95b025bca2f7d1647e47571eb7cc968acd5fc64d4b4fb65"
SHARDS = 16


def partition():
    path = ROOT / NAME
    if file_sha256(path) != SHA:
        raise ValueError("TraceLab release hash mismatch")
    with TemporaryDirectory(dir=ROOT) as tmp, ExitStack() as stack:
        targets = [ROOT / f"sessions-{i:02}.jsonl.gz" for i in range(SHARDS)]
        streams = [
            stack.enter_context(
                gzip.GzipFile(filename=str(Path(tmp) / p.name), mode="wb", compresslevel=1, mtime=0)
            )
            for p in targets
        ]
        counts, checks, units = Counter(), Counter(), {}
        with gzip.open(path, "rb") as f:
            for line in f:
                row = json.loads(line)
                sid = row["session_id"]
                idx = hashlib.sha256(sid.encode()).digest()[0] % SHARDS
                units[sid] = idx
                streams[idx].write(line)
                counts[idx] += 1
                checks["tools"] += len(row["tools"])
                checks["events"] += len(row["timing_events"])
                checks["decomposition_error"] += (
                    row["input_tokens_total"] != row["prefix_tokens"] + row["newly_append_tokens"]
                )
                for k in (
                    "input_tokens_total",
                    "prefix_tokens",
                    "newly_append_tokens",
                    "output_tokens",
                ):
                    checks[k] += row[k]
                    checks[k + "_negative"] += row[k] < 0
        stack.close()
        print(sum(counts.values()), len(units), checks, flush=True)
        if (
            sum(counts.values()) != 665453
            or len(units) != 8058
            or checks["tools"] != 743819
            or max(counts.values()) > 100000
        ):
            raise ValueError("source population or shard budget changed")
        sessions = Counter(units.values())
        report = []
        for i, p in enumerate(targets):
            actual = Path(tmp) / p.name
            sha = file_sha256(actual)
            if p.exists():
                if file_sha256(p) != sha:
                    raise FileExistsError(p)
            else:
                p.hardlink_to(actual)
            report.append(
                {"path": str(p), "sha256": sha, "requests": counts[i], "sessions": sessions[i]}
            )
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    partition()

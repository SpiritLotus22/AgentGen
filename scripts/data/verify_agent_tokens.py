"""Check an existing four-session synthetic prefix target in actual Token IDs."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

from verify_radix import lcp, rows


def check(source, tokens):
    orig = json.loads((source / "manifest.json").read_text())
    trace = json.loads((tokens / "manifest.json").read_text())
    assert trace["artifact_manifest_hash"] == orig["manifest_hash"]
    assert trace["requires_artifact_for_dependencies"] and trace["driver"] == "session"
    samples = rows(tokens / "requests.jsonl")
    assert all(r["start_us"] is None and len(r["input_ids"]) == r["input_length"] for r in samples)
    assert all(0 <= t < 151643 for r in samples for t in r["input_ids"])
    sessions = {r["session_id"] for r in samples}
    assert sessions == set(orig["starts"])
    assert {r["request_id"] for r in samples} == {
        rid for item in orig["selection"] for rid in item["request_ids"]
    }

    def shared(items):
        return sum(lcp(a, b) for a, b in pairwise(sorted(r["input_ids"] for r in items)))

    total = sum(len(r["input_ids"]) for r in samples)
    reused = shared(samples)
    cross = reused - sum(shared(r for r in samples if r["session_id"] == s) for s in sessions)
    expected = orig["validation"]["prefix_design"]
    assert (total, reused, cross) == (
        expected["input_tokens"],
        expected["shared_tokens"],
        expected["cross_session_tokens"],
    )
    return {
        "requests": len(samples),
        "sessions": len(sessions),
        "total": total,
        "shared": reused,
        "cross_session": cross,
        "shared_input_fraction": reused / total,
        "cross_session_share": cross / reused,
        "manifest_hash": trace["manifest_hash"],
        "source_hash": trace["artifact_manifest_hash"],
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("tokens", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.artifact, args.tokens), indent=2))

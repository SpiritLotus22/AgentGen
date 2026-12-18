"""Import the checked subsets, preserving every released request in each local file."""

import argparse
import json
from pathlib import Path

from agentgen.adapters import ingest
from agentgen.download import file_sha256


def build(spec):
    if file_sha256(spec["raw"]) != spec["sha256"]:
        raise ValueError(f"source checksum mismatch for {spec['corpus']}")
    corpus = ingest(spec["source"], spec["raw"], spec["corpus"], source_revision=spec["revision"])
    counts = corpus.verify()["counts"]
    for table in ("requests", "sessions"):
        if counts.get(table, 0) != spec[table]:
            raise ValueError(f"unexpected {table} count in {corpus.path.name}")
    print(
        json.dumps({"corpus": spec["corpus"], "revision": corpus.revision, "counts": counts}),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="*")
    args = parser.parse_args()
    specs = json.loads(Path("configs/datasets/expansion.json").read_text())
    if set(args.sources) - {s["source"] for s in specs}:
        parser.error("unknown expansion source")
    for spec in specs:
        if not args.sources or spec["source"] in args.sources:
            build(spec)

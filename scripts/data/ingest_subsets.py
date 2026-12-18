"""Reproducible immutable import of the pinned public subset catalog."""

import argparse
import json
import resource
import time
from pathlib import Path

from agentgen.adapters import ingest

ROOT = Path(__file__).resolve().parents[2]
(ROOT / "outputs/ingestion").mkdir(parents=True, exist_ok=True)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", type=Path, default=ROOT / "configs/datasets/public_subsets.json")
parser.add_argument("--sources", nargs="*")
parser.add_argument("--include-scale", action="store_true")
args = parser.parse_args()
config = json.loads(args.config.read_text())
items = config["sources"] + ([config["scale"]] if args.include_scale else [])
results = []
for item in items:
    if args.sources and item["source"] not in args.sources:
        continue
    started = time.monotonic()
    corpus = ingest(
        item["source"],
        ROOT / item["raw"],
        ROOT / item["corpus"],
        source_revision=item["revision"],
        limit=item["limit"],
    )
    result = {
        "source": item["source"],
        "path": item["corpus"],
        "revision": corpus.revision,
        "counts": corpus.manifest["counts"],
        "wall_seconds": time.monotonic() - started,
        "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    results.append(result)
    print(json.dumps(result), flush=True)
(ROOT / "outputs/ingestion/last-ingestion-run.json").write_text(
    json.dumps({"command": "scripts/data/ingest_subsets.py", "results": results}, indent=2)
)

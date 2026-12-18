"""Complete the pinned raw release, keeping prior immutable corpora untouched."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from agent_cohort import REVISION, ROOT
from grow_sessions import GROW, build, classify, scan_file, write_plan
from grow_sessions import PIN as OLD_PIN
from scale_freeinference import SOURCES, catalog, fetch

from agentgen.download import file_sha256

DEST = ROOT / "complete-20261216"
PIN = Path("configs/datasets/freeinference-complete.json")


def remaining():
    old = {entry["path"]: entry for entry in catalog()}
    all_entries = {}
    for item in json.loads(SOURCES.read_text())["tree"]:
        p = Path(item["path"])
        if p.parent.name != "traces" or not p.name.endswith(".jsonl.zst"):
            continue
        if (
            p.is_absolute()
            or ".." in p.parts
            or str(p) in all_entries
            or item["size"] != item["lfs"]["size"]
        ):
            raise ValueError("invalid release entry")
        all_entries[str(p)] = {"path": str(p), "bytes": item["size"], "sha256": item["lfs"]["oid"]}
    for k, entry in old.items():
        if all_entries.pop(k) != entry or file_sha256(ROOT / k) != entry["sha256"]:
            raise ValueError("previous shard changed")
    extra = [all_entries[k] for k in sorted(all_entries)]
    if len(extra) != 61 or sum(x["bytes"] for x in extra) != 262748122:
        raise ValueError("unexpected remaining traces")
    if (
        PIN.exists()
        and [
            {k: x[k] for k in ("path", "bytes", "sha256")}
            for x in json.loads(PIN.read_text())["sources"]
        ]
        != extra
    ):
        raise ValueError("catalog differs from pin")
    return extra


def acquire():
    entries = remaining()
    with ThreadPoolExecutor(max_workers=3) as pool:
        if not all(list(pool.map(fetch, entries))):
            raise SystemExit(1)


def overview():
    entries = remaining()
    print(
        REVISION,
        len(entries),
        sum(x["bytes"] for x in entries),
        sum(x["bytes"] for x in entries if not (ROOT / x["path"]).exists()),
    )


def prepare_one(pair):
    i, entry = pair
    rows = scan_file((i, entry, None), DEST)
    if not rows:
        raise ValueError("empty shard", i)
    return [classify(r, DEST) for r in rows]


def prepare():
    DEST.mkdir(exist_ok=True)
    entries = remaining()
    if file_sha256(GROW / "plan.json") != json.loads(OLD_PIN.read_text())["plan_sha256"]:
        raise ValueError("unexpected previous plan")
    ready = [(i, e) for i, e in enumerate(entries) if (ROOT / e["path"]).exists()]
    records = []
    sources = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for (i, entry), rows in zip(ready, pool.map(prepare_one, ready), strict=True):
            records.extend(rows)
            sources.append((i, dict(entry, lines=len(rows)), None))
    if len(ready) != len(entries):
        raise ValueError("missing shards", len(entries) - len(ready))
    print(
        "totals",
        len(records),
        {k: sum(r[k] for r in records) for k in ("requests", "turns", "nested", "blocks", "bytes")},
        flush=True,
    )
    print(
        "maximum", max(r["requests"] for r in records), max(r["bytes"] for r in records), flush=True
    )
    write_plan(records, sources, DEST, PIN, "fi-rest", GROW / "plan.json")


if __name__ == "__main__":
    actions = {
        "catalog": overview,
        "fetch": acquire,
        "prepare": prepare,
        "build": lambda: build(DEST, PIN, 3),
    }
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()

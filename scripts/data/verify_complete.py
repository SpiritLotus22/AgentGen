"""Independent release, corpus, causal replay and prefix checks for all remaining shards."""

import argparse
import gzip
import hashlib
import json

from complete_freeinference import DEST, PIN, REVISION, ROOT
from verify_growth import NEW, check_release, check_replay, check_scope, free, sha
from verify_scale import PLAN as SCALE

PLAN = DEST / "plan.json"


def prior_release():
    prior = json.loads(SCALE.read_text())
    growth = json.loads(NEW.read_text())
    assert prior["sources"] == growth["sources"]
    paths = {entry["path"]: i for i, entry in enumerate(prior["sources"])}
    assert paths.keys().isdisjoint(e["path"] for e in json.loads(PLAN.read_text())["sources"])
    extra = {
        (r["shard"], r["line"]): r["sha256"]
        for p in growth["partitions"].values()
        for r in p["selection"]
    }
    assert len(extra) == 806
    for stem in ("selection", "extended", "tail"):
        manifest = json.loads((ROOT / (stem + ".json")).read_text())
        for name, part in manifest["partitions"].items():
            path = ROOT / (name + ".jsonl.gz")
            assert sha(path) == part["subset_sha256"]
            with gzip.open(path, "rb") as rows:
                for item, line in zip(part["selection"], rows, strict=True):
                    src = manifest["sources"][item["shard"]]
                    idx = paths[src["url"].split("/" + REVISION + "/")[1]]
                    key = (idx, item["line"])
                    assert prior["sources"][idx]["sha256"] == src["sha256"] and key not in extra
                    extra[key] = hashlib.sha256(line).hexdigest()
    assert len(extra) == 914
    check_release(SCALE, extra=extra)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    actions = {
        "prior": prior_release,
        "release": lambda: check_release(PLAN),
        "replay": lambda: check_replay(plan_path=PLAN),
        "scope": lambda: check_scope(NEW, PLAN),
        "free": lambda: free(PLAN, previous=(NEW,), expected=(5031, 507621)),
    }
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=actions)
    assert sha(PLAN) == json.loads(PIN.read_text())["plan_sha256"]
    actions[parser.parse_args().action]()

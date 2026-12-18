"""Pair identical chat schedules with and without simulated reply admission."""

import argparse
import json
from pathlib import Path

from agentgen.api import CacheStudy, ChatFamily


def matrix(roots):
    cases = []
    for root in roots:
        cohort = json.loads((root / "cohort.json").read_text())
        family = json.loads((root / "family/manifest.json").read_text())
        if (
            family["status"] != "satisfied"
            or family["artifact_manifest_hash"] != cohort["artifact_hash"]
            or family["token_trace_hash"] != cohort["trace_hash"]
        ):
            raise ValueError("unpaired chat family")
        for arm in ChatFamily.model_validate(family["config"]).arms:
            for mode in ("prompt", "history"):
                cases.append(
                    {
                        "name": f"{cohort['seed']}/{arm.name}/{mode}",
                        "order": "chat",
                        "trace": str(root / "tokens"),
                        "artifact": str(root / "artifact"),
                        "schedule_dir": str(root / "family"),
                        "arm": arm.name,
                        "write_replies": mode == "history",
                    }
                )
    return CacheStudy(
        cases=cases,
        page_sizes=[16, 64],
        capacities_tokens=[0, 8192, 16384, 32768, 131072, None],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    args = p.parse_args()
    config = matrix(args.runs)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(config.model_dump_json(indent=2) + "\n")
    print(json.dumps({"cases": len(config.cases), "output": str(args.output)}))

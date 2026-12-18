"""Build a cache-study config from successful paired document experiments."""

import argparse
import json
from pathlib import Path

from agentgen.api import CacheStudy
from agentgen.errors import AgentGenError


def matrix(roots):
    cases = []
    for root in roots:
        experiment = json.loads((root / "experiment.json").read_text())
        if experiment["status"] != "satisfied" or not experiment["points"]:
            raise AgentGenError("require a satisfied document experiment")
        for point in experiment["points"]:
            folder = root / point["directory"] / "control"
            control = json.loads((folder / "manifest.json").read_text())
            if (
                not point["paired"]
                or point["status"] != "satisfied"
                or control != point["control"]
                or control["token_trace_hash"] != point["trace"]["trace_hash"]
            ):
                raise AgentGenError("unpaired input or changed control manifest")
            case = {
                "name": f"{experiment['seed']}/{point['name']}",
                "trace": str(root / point["data"] / "tokens"),
                "schedule_dir": str(folder),
                "order": "controlled",
            }
            cases.append(case)
            if control["reverse"] is not None:
                cases.append({**case, "name": case["name"] + "/reverse", "order": "reverse"})
    return CacheStudy(
        cases=cases,
        page_sizes=[4, 16, 64],
        capacities_tokens=[0, 4096, 8192, 16384, 32768, 65536, None],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    config = matrix(args.runs)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(config.model_dump_json(indent=2) + "\n")
    print(json.dumps({"cases": len(config.cases), "output": str(args.output)}))

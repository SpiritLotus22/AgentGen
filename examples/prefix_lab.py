"""Paired pressure, distance and tree experiments on the pinned SQuAD prefix-trees recipe."""

import argparse
import json
from pathlib import Path

from agentgen.api import control_prefix, read_prefix_order, study_cache, validate_rag_family
from agentgen.errors import AgentGenError


def run(family, output, engine=None):
    report = validate_rag_family(family)
    arms = ("tree_6", "tree_2x3", "tree_3x2")
    if not all(arm in report["arms"] for arm in arms):
        raise AgentGenError("build the family with configs/radix/prefix-trees.yaml")
    output.mkdir(parents=True)
    common = {
        "anchor_tokens": 0,
        "prefix_tokens": 256,
        "within_us": 1_000_000,
        "page_size": 16,
        "capacity_pages": 256,
        "candidate_budget": 32,
        "seed": 20261218,
    }
    cases = []
    points = {}

    def point(name, arm, *, peak=None, distance=None, counts=None):
        trace = family / arm / "tokens"
        schedule = output / name
        control = control_prefix(
            trace,
            {
                **common,
                "working_set": {"window_us": 1_000_000, "peak_tokens": peak},
                "p95_reuse_distance": [distance, distance] if distance is not None else None,
                "distance_counts": counts,
            },
            schedule,
        )
        if control["status"] != "satisfied":
            raise AgentGenError(f"failed point {name}", status=control["status"], details=control)
        rows = read_prefix_order(trace, schedule)
        actual = control["actual"]
        points[name] = {
            "schedule_hash": control["manifest_hash"],
            "trace_hash": control["token_trace_hash"],
            "input_tokens": sum(r["input_length"] for r in rows),
            "distance_counts": actual["distance_counts"],
            "distance_p95": actual["p95_reuse_distance"],
            **actual["working_set"],
            "reference_fraction": control["reference"]["matched_input_fraction"],
        }
        cases.append(
            {
                "name": name,
                "trace": str(trace),
                "order": "controlled",
                "schedule_dir": str(schedule),
            }
        )
        labels = {}
        signature = []
        for row in rows:
            key = tuple(row["input_ids"][: common["prefix_tokens"]])
            signature.append(
                (
                    row["request_id"],
                    row["start_us"],
                    row["input_length"],
                    row["output_length"],
                    labels.setdefault(key, len(labels)),
                )
            )
        if len(labels) != 6:
            raise AgentGenError("expected six 256-token identities", status="violated")
        return signature

    # The 256-token cut must identify the same groups in each materialized tree.
    baseline = None
    for arm in arms:
        signature = point(arm, arm)
        tree = report["arms"][arm]["tree"]
        paired = signature, tree["leaf_assignment_hash"], points[arm]["distance_counts"]
        if baseline is None:
            baseline = paired
        if paired != baseline:
            raise AgentGenError("tree controls differ", status="violated")

    reuses = report["structure"]["counts"]["requests"] - 6
    for name, peak in [("small", [2800, 3000]), ("medium", [3150, 3350]), ("large", [3600, 3800])]:
        point(name, "tree_6", peak=peak, counts={"0": reuses})
    # Keep the last, uneven round in each target. P95 alone also accepts the original order.
    point("distance_2", "tree_6", distance=2, counts={"1": 2, "2": reuses - 2})
    point("distance_5", "tree_6", distance=5, counts={"3": 1, "4": 1, "5": reuses - 2})

    config = {"cases": cases, "page_sizes": [16], "capacities_tokens": [2048, 4096, 8192, None]}
    (output / "cache.json").write_text(json.dumps(config, indent=2) + "\n")
    if engine:
        study = study_cache(config, output / "cache", python=engine)
        for stats in study["points"]:
            if stats["capacity_tokens"] == 4096:
                points[stats["case"]]["sglang_cpu_fraction"] = stats["sglang_fraction"]
    result = {"status": "satisfied", "runtime_cache_hit": None, "points": points}
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--python", help="optional trusted Python with SGLang 0.5.6")
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.family, args.output, args.python), indent=2))
    except (OSError, ValueError) as error:
        print(
            json.dumps(
                error.as_dict() if isinstance(error, AgentGenError) else {"error": str(error)}
            )
        )
        raise SystemExit(2) from None

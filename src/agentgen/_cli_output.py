"""CLI file safety and small terminal views. Full reports remain machine-readable."""

import json
from collections import Counter
from pathlib import Path

from .errors import AgentGenError


def _conflict(path: Path, reason: str):
    raise AgentGenError(
        f"{path}: {reason}. Choose a new output path outside the input and output bundles."
    )


def _outside_bundle(path):
    for parent in path.parents:
        manifest = parent / "manifest.json"
        if not manifest.is_file():
            continue
        try:
            value = json.loads(manifest.read_bytes())
        except ValueError:
            continue
        if isinstance(value, dict) and str(value.get("format", "")).startswith("agentgen-"):
            _conflict(path, "would write inside a AgentGen bundle")


def preflight(args) -> None:
    """Check all file destinations together, before even failure reports can be written."""
    command = args.command
    dry = getattr(args, "dry_run", False)
    output = getattr(args, "output", None)
    directory = None
    files = []
    if output and not dry:
        root = Path(output)
        if root.is_symlink() and not root.exists():
            _conflict(root, "dangling output link")
        if not root.exists():
            _outside_bundle(root.resolve())
        if command not in ("visualize", "download"):
            directory = root.resolve()
        if command in ("generate", "calibrate"):
            files.append(Path(f"{root}.report.json"))
            # generate accepts Design and WorkloadSpec. Reserve both automatic names.
            files.append(Path(f"{root}.calibration.json"))
        if not root.exists():
            if command in ("import", "ingest"):
                files.append(Path(f"{root}.audit.json"))
            elif command == "download":
                files.append(Path(f"{root}.download.json"))
    figure = output if command == "visualize" else getattr(args, "figure", None)
    if figure and not dry:
        path = Path(figure)
        if path.suffix.lower() not in {".png", ".pdf", ".svg"}:
            raise AgentGenError("figure requires a new .svg, .png or .pdf file")
        files.append(path)
        if command != "sweep":
            files.append(Path(f"{path}.json"))
    if args.report:
        if command == "results-header" and Path(args.report).suffix == ".md":
            raise AgentGenError("results-header requires a JSONL destination")
        files.append(Path(args.report))
    if not files:
        return

    reserved = {
        Path(p).resolve()
        for key in (
            "config",
            "input",
            "path",
            "durations",
            "left",
            "right",
            "left_order",
            "right_order",
            "reference",
            "artifact",
            "trace",
            "index",
        )
        if (p := getattr(args, key, None))
    }
    if command == "download":
        reserved.update(
            Path(f"{output}{suffix}").resolve() for suffix in ("", ".part", ".part.json")
        )
    for path in files:
        if path.exists() or path.is_symlink():
            _conflict(path, "file or link already exists")
        target = path.resolve()
        if directory and (target.is_relative_to(directory) or directory.is_relative_to(target)):
            _conflict(path, "conflicts with output directory")
        if any(target.is_relative_to(other) or other.is_relative_to(target) for other in reserved):
            _conflict(path, "conflicts with another path in this command")
        _outside_bundle(target)
        reserved.add(target)


def _attempt(attempt):
    """Retain useful bounds and cause without dumping source memberships or all samples."""
    result = {
        k: attempt[k]
        for k in (
            "recipe",
            "status",
            "units",
            "message",
            "details",
            "reason",
            "count",
            "count_unit",
            "candidate_obstacles",
            "suggestions",
        )
        if k in attempt
    }
    actual = attempt.get("actual", {})
    if actual:
        result["requests"] = actual["counts"]["requests"]
        for name in ("input", "output"):
            feature = actual["features"][f"{name}_length"]
            result[f"mean_{name}_tokens"] = feature.get("mean")
            result[f"known_{name}_lengths"] = feature["valid_count"]
    if "candidate_scope" in attempt:
        result["complete_search_population"] = attempt["candidate_scope"][
            "complete_search_population"
        ]
        if "refinement" in attempt["candidate_scope"]:
            result["refinement"] = attempt["candidate_scope"]["refinement"]
    refinement = attempt.get("selection_result", {}).get("diagnostics", {}).get("refinement")
    if refinement:
        result["refinement"] = {
            k: refinement[k]
            for k in (
                "status",
                "tried",
                "accepted",
                "baseline_requests",
                "selected_requests",
                "before",
                "after",
                "materialized_check",
            )
            if k in refinement
        }
    if "final_validation" in attempt:
        result["target_status"] = attempt["final_validation"]["status"]
    if attempt["status"] not in {"planned", "satisfied"}:
        diagnostics = attempt.get("selection_result", {}).get("diagnostics", {})
        if diagnostics:
            result["diagnostics"] = {
                k: diagnostics[k]
                for k in (
                    "errors",
                    "reason",
                    "proof",
                    "constraint",
                    "required",
                    "capacity_at_most",
                    "infeasibility_scope",
                )
                if k in diagnostics
            }
    return result


def summarize(command: str, report: dict) -> dict:
    """Select fields from the exact same report written by --report."""
    if "errors" in report or "message" in report:
        return report
    result = {
        k: report[k]
        for k in ("status", "artifact", "semantic_hash", "path", "revision", "counts", "hint")
        if k in report
    }
    if command == "panel":
        if "search" in report:
            result["search"] = report["search"]
        result["cdf_gaps"] = report["cdf_gaps"]
        result["selection"] = report["selection"]
        result["cases"] = {
            name: {
                k: row[k]
                for k in ("requests", "changed_tools", "changed_transitions", "repeated_pages")
            }
            for name, row in report["cases"].items()
        }
    elif command == "retime":
        for key in ("driver", "rate_unit", "reference_rate", "before", "actual", "search"):
            result[key] = report[key]
    elif command == "fidelity":
        result["format"] = report["format"]
        result["requests"] = {k: report[k]["requests"] for k in ("reference", "candidate")}
        result["checks"] = report["checks"]
        result["metrics"] = {
            k: v
            for k, v in report["metrics"].items()
            if v["role"] != "observe"
            or k in {"input_length.ks", "output_length.ks", "joint.tv", "source.tv"}
            or (
                v["status"] == "available"
                and k
                in {
                    "prefix.peak_tokens",
                    "prefix.reuse_ratio",
                    "reuse_distance.p95",
                    "interarrival_us.ks",
                    "session_turns.ks",
                    "paired.input_tokens",
                }
            )
        }
    elif command == "serving":
        result.update(
            {
                k: report[k]
                for k in ("backend", "model", "endpoint", "context_limit", "output_policy")
            }
        )
        result["tokenizer"] = report["trace"]["tokenizer"]["revision"]
        result["stream"] = report.get("stream", False)
    elif command in ("results", "cache-results", "aiperf-results"):
        summary = report["summary"]
        result.update(
            {
                key: summary[key]
                for key in ("counts", "phases", "measured_completed", "throughput", "cache")
            }
        )
        result["kind"] = report["header"]["kind"]
        if command == "aiperf-results":
            result["warmup_records"] = report["source"]["warmup_records"]
            result["token_source"] = report["source"]["token_source"]
            result["coverage"] = {k: v["valid_count"] for k, v in summary["metrics"].items()}
        result["means"] = {key: v["mean"] for key, v in summary["metrics"].items()}
    elif command == "compare-runs":
        result["kind"] = report["left"]["kind"]
        result.update(
            {
                key: report[key]
                for key in (
                    "paired_completed",
                    "left_only_completed",
                    "right_only_completed",
                    "requests",
                    "direction",
                    "left_counts",
                    "right_counts",
                    "paired_cache",
                    "throughput",
                )
            }
        )
        result["delta"] = {
            k: {"mean": v["mean"], "pairs": v["valid_count"]} for k, v in report["delta"].items()
        }
        groups = report["paired_cache"].get("ttft_delta_us_by_cache_change")
        if groups:
            result["paired_cache"] = {
                **report["paired_cache"],
                "ttft_delta_us_by_cache_change": {
                    name: {
                        "mean": stats["mean"],
                        "pairs": stats["valid_count"],
                        "eligible": stats["eligible_count"],
                    }
                    for name, stats in groups.items()
                },
            }
    elif "attempts" in report:
        result["attempts"] = [_attempt(item) for item in report["attempts"]]
    elif command == "generate":
        result.update(_attempt(report))
    elif command == "validate":
        if "summary" in report and "measured_completed" in report["summary"]:
            result["outcomes"] = report["summary"]["counts"]
            summary = report["summary"]
            if "stream" in summary:
                result["kind"] = report["kind"]
                result["failures"] = report["source"]["failures"]
                result["throughput"] = summary["throughput"]
                result["cache"] = summary["cache"]
                result["interrupted_after_tokens"] = summary["stream"]["interrupted_after_tokens"]
                timings = {
                    **summary["metrics"],
                    **summary["stream"],
                    "dispatch_lag_us": summary["dispatch_lag_us"],
                }
                result["timings"] = {
                    key: {
                        "count": value["valid_count"],
                        "coverage": value["coverage"],
                        "p50": value["quantiles"]["0.5"],
                        "p99": value["quantiles"]["0.99"],
                    }
                    for key, value in timings.items()
                    if key.endswith("_us")
                }
        result["integrity"] = report["integrity"]["status"]
        result["structure"] = report["structure"]["status"]
        result["counts"] = report["structure"].get("counts", report["integrity"].get("counts"))
        if report["structure"].get("warnings"):
            result["warnings"] = report["structure"]["warnings"]
        if "target_validation" in report:
            result["target_status"] = report["target_validation"]["status"]
        if "profile_checked" in report:
            result["profile_checked"] = report["profile_checked"]
    elif command == "replay":
        runtime = report["runtime"]
        result["events_total"] = len(runtime["events"])
        result["events_by_status"] = dict(Counter(e["status"] for e in runtime["events"]))
        result["metadata"] = {
            k: v
            for k, v in runtime["metadata"].items()
            if k in ("policy", "service_time", "constant_service_us", "resource_model")
        }
    elif command == "export" and "export" in report:
        result["export"] = {
            k: report["export"][k]
            for k in (
                "format",
                "manifest_hash",
                "results_binding",
                "dropped",
                "converted",
                "validation",
            )
            if k in report["export"]
        }
    if "figure" in report:
        result["figure"] = report["figure"].get("path")
    return result

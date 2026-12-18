"""Bounded, reproducible experiments over finite validated AgentGen Artifacts."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from itertools import combinations, product
from math import prod
from pathlib import Path
from typing import Literal

from pydantic import Field, StrictInt

from .analysis import write_report
from .artifact import Artifact
from .calibration import Design, calibrate
from .errors import AgentGenError
from .schema import Model, request_features
from .statistics import distribution_distance


class Sweep(Model):
    base: dict
    grid: dict[str, list] = Field(default_factory=dict)
    replicates: StrictInt = Field(default=1, ge=1)
    selection_mode: Literal["resample", "fixed", "disjoint"] = "resample"
    maximize: Literal[
        "pearson",
        "prefix_reuse",
        "cross_session_share",
        "mean_requests",
        "mean_turns",
        "dag_width",
        "input_ks",
        "output_ks",
        "source_distance",
        "model_tv",
        "session_size_ks",
    ] = "source_distance"
    max_points: StrictInt = Field(default=32, ge=1)
    shortlist: StrictInt = Field(default=2, ge=2)


def _points(config):
    axes = list(config.grid)
    count = prod(map(len, config.grid.values())) * config.replicates
    if not 1 <= count <= config.max_points:
        raise AgentGenError("empty grid or max_points budget exceeded")
    if config.selection_mode == "fixed" and config.replicates != 1:
        raise AgentGenError("fixed selection uses a single replicate")
    for key in axes:
        if key == "sources" or any(key.startswith(other + ".") for other in axes):
            raise AgentGenError("source changes or overlapping grid paths")
        if config.selection_mode == "fixed" and key in {"selection.seed", "selection"}:
            raise AgentGenError("cannot vary the selection seed in fixed mode")
    for values in product(*config.grid.values()):
        point = dict(zip(axes, values, strict=True))
        for rep in range(config.replicates):
            d = deepcopy(config.base)
            for path, value in point.items():
                cursor = d
                *parents, key = path.split(".")
                for parent in parents:
                    if not isinstance(cursor.get(parent), dict):
                        raise AgentGenError(f"unknown grid path {path}")
                    cursor = cursor[parent]
                if key not in cursor:
                    raise AgentGenError(f"missing base value for {path}")
                cursor[key] = deepcopy(value)
            yield point, rep, d


def _snapshot(attempt):
    artifact = Artifact(attempt["artifact"])
    data = artifact.load()
    rows = [request_features(r) for r in data.requests]
    metrics = attempt["actual"]
    validation = attempt["final_validation"]
    sizes = Counter(r.session_id for r in data.requests if r.session_id is not None)
    known_models = Counter(r.model for r in data.requests if r.model is not None)
    realized = {
        "requests": len(rows),
        "sessions": len(data.sessions),
        "mean_requests": metrics["sessions"]["request_count"].get("mean"),
        "mean_turns": metrics["sessions"]["turn_count"].get("mean"),
        "pearson": metrics["joint"]["pearson"],
        "dag_width": metrics["dag"].get("max_level_width"),
        "dag_depth": metrics["dag"].get("depth_nodes"),
        "prefix_reuse": metrics["prefix"].get("potential_reuse_ratio"),
        "prefix_request_coverage": metrics["prefix"].get("request_coverage"),
        "cross_session_share": validation.get("prefix_design", {}).get("cross_session_share"),
        "model_coverage": sum(known_models.values()) / len(rows),
        "ess": validation["source_diversity"]["diagnostics"]["weight_ess"],
    }
    for field in ("input_length", "output_length"):
        stats = metrics["features"][field]
        realized[field + "_mean"] = stats["mean"]
        for q, label in (("0.9", "p90"), ("0.99", "p99")):
            realized[f"{field}_{label}"] = stats["quantiles"][q]
    sample = {
        "input": [r["input_length"] for r in rows],
        "output": [r["output_length"] for r in rows],
        "session_size": list(sizes.values()),
        "models": known_models,
        "sources": {rid for e in artifact.manifest["selection"] for rid in e["source_request_ids"]},
        "starts": (metrics["arrival"]["unit"], sorted(artifact.manifest["starts"].values())),
    }
    return realized, sample


def _distance(left, right, a, b):
    x, y = left["sources"], right["sources"]
    result = {
        "source_distance": 1 - len(x & y) / len(x | y),
        "common_source_requests": len(x & y),
        "same_driver_and_start_multiset": left["starts"] == right["starts"],
    }
    for field in ("input", "output", "session_size"):
        diff = distribution_distance(left[field], right[field])
        for key in ("ks", "w1"):
            result[f"{field}_{key}"] = diff[key]
    m, n = left["models"], right["models"]
    result["model_tv"] = (
        sum(abs(m[k] / m.total() - n[k] / n.total()) for k in m.keys() | n.keys()) / 2
        if m and n
        else None
    )
    result["delta"] = {
        k: b[k] - v if v is not None and b[k] is not None else None for k, v in a.items()
    }
    return result


def _compare(points, snapshots, key, shortlist):
    pairs = []
    scores = {}
    for i, j in combinations(snapshots, 2):
        diff = _distance(snapshots[i], snapshots[j], points[i]["realized"], points[j]["realized"])
        score = diff.get(key, diff["delta"].get(key))
        if score is not None:
            score = scores[i, j] = abs(score)
        changed = [k for k, v in points[i]["axes"].items() if points[j]["axes"][k] != v]
        pairs.append(
            {
                "left": i,
                "right": j,
                "score": score,
                "changed_axes": changed,
                "same_selection_seed": points[i]["selection_seed"] == points[j]["selection_seed"],
                **diff,
            }
        )
    selected = list(max(scores, key=scores.get)) if scores else []
    while selected and len(selected) < shortlist:
        remaining = {}
        for k in snapshots.keys() - set(selected):
            distances = [scores.get(tuple(sorted((k, j)))) for j in selected]
            if None not in distances:
                remaining[k] = min(distances)
        if not remaining:
            break
        selected.append(max(sorted(remaining), key=remaining.get))
    return pairs, selected


def sweep(config: Sweep | dict, output: str | Path, *, figure: str | Path | None = None):
    """Compare validated points only. Keep failure reports and frozen source lineage."""
    spec = Sweep.model_validate(config)
    scenarios = list(_points(spec))
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    points, snapshots, used = [], {}, set()
    frozen = None
    for index, (axes, rep, values) in enumerate(scenarios):
        path = root / f"point-{index:04d}"
        point = {
            "index": index,
            "axes": axes,
            "replicate": rep,
            "selection_seed": None,
        }
        points.append(point)
        if index and spec.selection_mode == "fixed" and frozen is None:
            point.update(status="unavailable", reason="fixed baseline selection failed")
            continue
        try:
            design = Design.model_validate(values)
            seed = design.selection.get("seed", 0)
            if type(seed) is not int or seed < 0:
                raise AgentGenError("selection seed must be a nonnegative integer")
            design.selection["seed"] = point["selection_seed"] = seed + rep
            outcome = calibrate(
                design,
                path,
                frozen=frozen,
                exclude_requests=used if spec.selection_mode == "disjoint" else None,
            )
            attempt = outcome["attempts"][-1]
            point.update(
                status=outcome["status"],
                report=path.name + ".calibration.json",
                recipe=attempt["recipe"],
            )
            if outcome["status"] != "satisfied":
                diagnostics = attempt.get("selection_result", {}).get("diagnostics", {})
                point["reason"] = (
                    attempt.get("message")
                    or attempt.get("reason")
                    or diagnostics.get("proof")
                    or diagnostics.get("reason")
                    or "see point report"
                )
                continue
            realized, sample = _snapshot(attempt)
            point.update(
                realized=realized,
                semantic_hash=outcome["semantic_hash"],
                artifact=path.name,
                constraints=attempt["final_validation"]["constraints"],
            )
            snapshots[index] = sample
            used.update(sample["sources"])
            if spec.selection_mode == "fixed":
                frozen = attempt["selection_result"]["counts"]
        except (ValueError, OSError) as exc:
            point.update(
                status=getattr(
                    exc, "status", "unavailable" if isinstance(exc, OSError) else "invalid_spec"
                ),
                reason=str(exc),
            )
    pairs, chosen = _compare(points, snapshots, spec.maximize, spec.shortlist)
    controls = {}
    for axis in spec.grid:
        contrasts = [p for p in pairs if p["changed_axes"] == [axis] and p["same_selection_seed"]]
        controls[axis] = {
            "contrasts": len(contrasts),
            "same_source_set": sum(p["source_distance"] == 0 for p in contrasts),
            "same_external_times": sum(p["same_driver_and_start_multiset"] for p in contrasts),
            "max_abs_metric_change": {
                key: max(abs(p["delta"][key]) for p in contrasts if p["delta"][key] is not None)
                for key in (contrasts[0]["delta"] if contrasts else [])
                if any(p["delta"][key] is not None for p in contrasts)
            },
        }
    ranges = {}
    if snapshots:
        for key in points[next(iter(snapshots))]["realized"]:
            values = [
                points[i]["realized"][key]
                for i in snapshots
                if points[i]["realized"][key] is not None
            ]
            if values:
                ranges[key] = {"min": min(values), "max": max(values), "n": len(values)}
    report = {
        "status": "satisfied" if len(points) == len(snapshots) else "partial",
        "config": spec.model_dump(mode="json"),
        "points": points,
        "pairs": pairs,
        "observed_ranges": ranges,
        "shortlist": chosen,
        "one_axis_comparisons": controls,
        "objective_status": "available" if chosen else "unavailable",
        "interpretation": "Maximum observed pair distance, then greedy maximin on successful points only. "
        "Source distance is Jaccard distance of distinct canonical request IDs. "
        "Model TV uses known labels. No guarantee beyond the tested grid.",
    }
    write_report(report, root / "sweep.json")
    if figure is not None:
        plot_sweep(report, figure)
    return report


def plot_sweep(report, path):
    """Show target attainment alongside non-target drift and pairwise distance."""
    if Path(path).suffix.lower() not in {".pdf", ".png", ".svg"}:
        raise AgentGenError("figure requires .svg, .pdf or .png")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise AgentGenError("sweep figures require agentgen[report]", status="unavailable") from exc
    import numpy as np

    points = report["points"]
    labels = [p["index"] for p in points]
    ticks = labels[:: max(1, len(labels) // 10)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    try:
        key = report["config"]["maximize"]
        metric = key if key in report["observed_ranges"] else "pearson"
        has_goal = False
        matrix = np.full((len(points), len(points)), np.nan)
        for point in points:
            i = point["index"]
            value = point.get("realized", {}).get(metric)
            if value is not None:
                goal = {
                    "pearson": "joint.isl_osl_correlation.target",
                    "cross_session_share": "prefix.cross_session_share",
                    "prefix_reuse": "prefix.shared_input_fraction",
                }.get(metric)
                if goal in point["axes"]:
                    has_goal = True
                    axes[0].scatter(i, point["axes"][goal], marker="_", s=330, color="#222941")
                axes[0].scatter(i, value, color="#00796b", s=45)
                matrix[i, i] = 0
            if point["status"] != "satisfied":
                axes[0].text(
                    i,
                    0.5,
                    point["status"],
                    transform=axes[0].get_xaxis_transform(),
                    rotation=90,
                    va="center",
                    ha="center",
                    color="#aa392d",
                    fontsize=8,
                )
        for pair in report["pairs"]:
            i, j = pair["left"], pair["right"]
            matrix[i, j] = matrix[j, i] = pair["score"]
        baseline = next((p["index"] for p in points if p["status"] == "satisfied"), None)
        for field, color, size in [("input_ks", "#2563a9", 9), ("output_ks", "#bf6823", 5)]:
            series = [(p["right"], p[field]) for p in report["pairs"] if p["left"] == baseline]
            if series:
                axes[1].plot(
                    *zip(*series, strict=True),
                    marker="o",
                    markersize=size,
                    color=color,
                    label="ISL" if field == "input_ks" else "OSL",
                )
        if axes[1].lines:
            axes[1].legend(frameon=False)
        axes[1].set_ylim(
            bottom=-0.01,
            top=max(
                0.1,
                1.25
                * max(
                    (
                        max(p["input_ks"], p["output_ks"])
                        for p in report["pairs"]
                        if p["left"] == baseline
                    ),
                    default=0.1,
                ),
            ),
        )
        title_left = metric.replace("_", " ").capitalize()
        if has_goal:
            title_left += "  ·  ● actual   ━ target"
        title_mid = (
            f"KS drift from point {baseline}" if baseline is not None else "No validated baseline"
        )
        for ax, title in zip(axes[:2], [title_left, title_mid], strict=True):
            ax.set(
                xlabel="Point",
                xticks=ticks,
                xlim=(-0.5, len(labels) - 0.5),
            )
            ax.set_title(title, fontsize=10, pad=10)
            ax.grid(axis="y", alpha=0.2)
        heat = axes[2].imshow(matrix, cmap="viridis", vmin=0)
        axes[2].set(xticks=ticks, yticks=ticks, xlabel="Point", ylabel="Point")
        axes[2].set_title("Pair distance  ·  " + key.replace("_", " "), fontsize=10, pad=10)
        fig.colorbar(heat, ax=axes[2], shrink=0.8)
        fig.suptitle(
            "AgentGen   /   Finite experiment comparison", x=0.02, ha="left", weight="bold"
        )
        fig.savefig(path, dpi=155)
    finally:
        plt.close(fig)

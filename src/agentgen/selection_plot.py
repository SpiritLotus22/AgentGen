"""Selection comparison figures from explicit, payload-free finite populations."""

from __future__ import annotations

import math
import os
import textwrap
from collections import Counter
from numbers import Real
from pathlib import Path

from .errors import AgentGenError
from .schema import canonical_json

COLORS = {"candidate": "#9ca3af", "selected": "#2563eb", "final": "#e87922"}
SCATTER_LIMIT = 10000


def ecdf_points(values) -> dict:
    """Exact right-continuous ECDF of known values, retaining occurrence counts."""
    counts = Counter()
    eligible = missing = 0
    for value in values:
        eligible += 1
        if value is None:
            missing += 1
            continue
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise AgentGenError("ECDF values must be finite real numbers or explicit null")
        counts[value] += 1
    valid = eligible - missing
    x = sorted(counts)
    cumulative = 0
    cdf = []
    for value in x:
        cumulative += counts[value]
        cdf.append(cumulative / valid)
    return {
        "x": x,
        "cdf": cdf,
        "counts": [counts[value] for value in x],
        "eligible": eligible,
        "valid": valid,
        "missing": missing,
        "denominator": "known values; repeated occurrences counted separately",
    }


def _validate_report(report):
    if report.get("schema_version") != "agentgen-selection-view-1":
        raise AgentGenError("unsupported selection visualization schema")
    for field in ("layers", "cache_layers"):
        keys = [layer.get("key") for layer in report.get(field, [])]
        if len(set(keys)) != len(keys) or any(key not in COLORS for key in keys):
            raise AgentGenError(f"{field} needs unique candidate/selected/final keys")

    # The JSON sidecar is intended to identify source rows, not export content.
    def check(value):
        if isinstance(value, dict):
            if set(value) & {"tokens", "text", "messages", "prompt", "completion", "content"}:
                raise AgentGenError(
                    "selection figures accept metadata only; token/text payload found"
                )
            for child in value.values():
                check(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                check(child)

    check(report)
    # Reject non-JSON/nonfinite metadata before writing any output.
    canonical_json(report)


def _draw_ecdf(axis, points, *, key, label):
    if not points["valid"]:
        return False
    # Duplicate the first abscissa to retain the jump from zero, including x=0.
    axis.step(
        [points["x"][0], *points["x"]],
        [0.0, *points["cdf"]],
        where="post",
        color=COLORS[key],
        linewidth=2.5 if key == "selected" else 1.8,
        linestyle=":" if key == "final" else "-",
        label=label,
    )
    return True


def _empty(axis, text):
    axis.text(
        0.5,
        0.5,
        "\n".join(textwrap.wrap(text, width=48)),
        va="center",
        ha="center",
        color="#667085",
        fontsize=9,
        transform=axis.transAxes,
    )


def _legend(axis):
    if axis.get_legend_handles_labels()[0]:
        axis.legend(loc="best", fontsize=8, framealpha=0.9)


def _target_bounds(value, absolute, relative):
    interval = isinstance(value, (list, tuple))
    values = value if interval else [value]
    if (interval and len(values) != 2) or any(
        isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x) for x in values
    ):
        raise AgentGenError("target display needs a finite scalar or two-sided interval")
    if interval:
        low, high = values
        if low > high:
            raise AgentGenError("target interval must be ordered")
        return (low + high) / 2, low, high, True
    tolerance = absolute + abs(value) * relative
    return value, value - tolerance, value + tolerance, False


def _overlay_targets(axis, targets, field):
    displayed = []
    for target in targets:
        if target.get("feature") != field:
            continue
        estimator = target.get("estimator")
        record = {"feature": field, "estimator": estimator, "displayed": False}
        if target.get("condition") or target.get("unit", "request") != "request":
            record["reason"] = "conditional/non-request target is not an unconditional request CDF"
            displayed.append(record)
            continue
        value = target.get("target")
        options = target.get("options") or {}
        absolute = target.get("absolute_tolerance") or 0.0
        relative = target.get("relative_tolerance") or 0.0
        color = "#7c3aed"
        if estimator in {"mean", "quantile"} and value is not None:
            center, low, high, interval = _target_bounds(value, absolute, relative)
            record["bounds"] = [low, high]
            record["interval_only"] = interval
            if estimator == "mean":
                if not interval or low == high:
                    axis.axvline(
                        center, color=color, linestyle="--", linewidth=1.2, label="Target mean"
                    )
                if low != high:
                    axis.axvspan(
                        low,
                        high,
                        color=color,
                        alpha=0.09,
                        label="Target mean interval" if interval else None,
                    )
            else:
                p = target.get("p")
                if p is None:
                    raise AgentGenError("quantile target display requires p")
                axis.errorbar(
                    [center],
                    [p],
                    xerr=[[center - low], [high - center]],
                    fmt="none" if interval else "D",
                    color=color,
                    capsize=3,
                    markersize=4,
                    label=f"Target Q({p:g})",
                )
            record["displayed"] = True
        elif estimator in {"ecdf", "cdf"}:
            knots = options.get("knots") if estimator == "ecdf" else [options.get("threshold")]
            values = value if estimator == "ecdf" else [value]
            if (
                not isinstance(knots, (list, tuple))
                or not isinstance(values, (list, tuple))
                or len(knots) != len(values)
            ):
                raise AgentGenError(
                    "CDF display needs matching finite knots and target probabilities"
                )
            if any(
                isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x)
                for x in knots
            ):
                raise AgentGenError("CDF display needs finite knots and probabilities")
            bounds = [_target_bounds(p, absolute, relative) for p in values]
            if any(
                center < 0 or center > 1 or (interval and (low < 0 or high > 1))
                for center, low, high, interval in bounds
            ):
                raise AgentGenError("CDF probabilities must lie in [0,1]")
            record["probability_bounds"] = [
                [max(0, low), min(1, high)] for _, low, high, _ in bounds
            ]
            axis.errorbar(
                knots,
                [center for center, _, _, _ in bounds],
                yerr=[
                    [center - max(0, low) for center, low, _, _ in bounds],
                    [min(1, high) - center for center, _, high, _ in bounds],
                ],
                fmt="none" if all(interval for _, _, _, interval in bounds) else "D",
                color=color,
                capsize=3,
                markersize=4,
                label="Target CDF knots (no interpolation)",
            )
            record["displayed"] = True
        else:
            record["reason"] = "target estimator is not a length-CDF/mean/quantile overlay"
        displayed.append(record)
    return displayed


def plot_selection_report(report: dict, output: str | Path) -> dict:
    """Draw six comparison panels and preserve complete metadata in a JSON sidecar."""
    path = Path(output)
    if path.suffix.lower() not in {".svg", ".png", ".pdf"}:
        raise AgentGenError("selection figure output must use .svg, .png or .pdf")
    _validate_report(report)
    os.environ.setdefault(
        "MPLCONFIGDIR",
        str(Path(os.environ.get("AGENTGEN_CACHE_DIR", ".cache/agentgen")) / "matplotlib"),
    )
    try:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError as exc:
        raise AgentGenError(
            "selection figures require optional agentgen[report] dependencies", status="unavailable"
        ) from exc

    layers = report.get("layers", [])
    cache_layers = report.get("cache_layers", [])
    summaries = {}
    for layer in layers:
        rows = layer.get("rows", [])
        summaries[layer["key"]] = {
            field: ecdf_points(row.get(field) for row in rows)
            for field in ("input_length", "output_length")
        }
    cache_summaries = {}
    for layer in cache_layers:
        if layer.get("status") == "available":
            distances = ecdf_points(layer.get("reuse_distance", []))
            cache_summaries[layer["key"]] = {
                "prefix_lcp": ecdf_points(layer.get("prefix_lcp", [])),
                "reuse_distance": distances,
                "cold_fraction": distances["missing"] / distances["eligible"]
                if distances["eligible"]
                else None,
            }

    footer = [
        "CDFs use known values; repeated selected occurrences count separately. Missing values are not zero.",
        "Cache panels use known Prefix accesses only; unknown accesses are not simulated. LRU starts empty; these are not measured serving cache hits.",
    ]
    footer.extend(
        f"{layer.get('label', layer['key'])} order: {layer.get('order_policy', 'unspecified')}."
        for layer in cache_layers
        if layer.get("status") == "available"
    )
    footer.extend(str(note) for note in report.get("notes", []))
    footer_lines = [line for note in footer for line in textwrap.wrap(note, width=175)]
    footer_height = 0.14 * len(footer_lines) + 0.15
    height = 8.5 + footer_height
    rendering = {
        "path": str(path.resolve()),
        "schema_version": "agentgen-selection-figure-1",
        "length_ecdf": summaries,
        "cache_ecdf": cache_summaries,
        "scatter": {},
        "targets": [],
        "colors": COLORS,
        "matplotlib_version": matplotlib.__version__,
        "cache_interpretation": "initially empty reference LRU; capacity in blocks; no measured serving cache hit",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(
        {
            "svg.hashsalt": "agentgen-selection-figure-v1",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        figure, axes = plt.subplots(2, 3, figsize=(17, height))
        figure.subplots_adjust(
            left=0.055,
            right=0.985,
            top=1 - 1.2 / height,
            bottom=footer_height / height + 0.04,
            hspace=0.42,
            wspace=0.3,
        )
        try:
            figure.suptitle(
                report.get("title", "AgentGen | source, selection and final workload"),
                y=1 - 0.12 / height,
                fontsize=17,
                weight="bold",
            )
            handles = [
                Line2D(
                    [0],
                    [0],
                    color=COLORS[layer["key"]],
                    linewidth=3,
                    label=layer.get("label", layer["key"]),
                )
                for layer in layers
            ]
            if handles:
                figure.legend(
                    handles=handles,
                    loc="upper center",
                    bbox_to_anchor=(0.5, 1 - 0.48 / height),
                    ncols=min(3, len(handles)),
                    frameon=False,
                )
            for index, (field, label) in enumerate(
                (("input_length", "ISL"), ("output_length", "OSL"))
            ):
                axis = axes[0, index]
                for layer in layers:
                    points = summaries[layer["key"]][field]
                    _draw_ecdf(
                        axis,
                        points,
                        key=layer["key"],
                        label=f"{layer.get('label', layer['key'])}: {points['valid']:,}/{points['eligible']:,} known",
                    )
                rendering["targets"].extend(
                    _overlay_targets(axis, report.get("targets", []), field)
                )
                axis.set(
                    title=f"{label} empirical CDF",
                    xlabel=f"{label} tokens (symmetric log)",
                    ylabel="P(length <= x | known)",
                    xscale="symlog",
                    ylim=(0, 1.02),
                )
                if not any(summaries[layer["key"]][field]["valid"] for layer in layers):
                    _empty(axis, "No known length values")
                _legend(axis)

            pairs_by_key = {}
            for layer in layers:
                pairs_by_key[layer["key"]] = [
                    (i, row["input_length"], row["output_length"])
                    for i, row in enumerate(layer.get("rows", []))
                    if row.get("input_length") is not None and row.get("output_length") is not None
                ]
            overlap = (
                "selected" in pairs_by_key
                and "final" in pairs_by_key
                and Counter((x, y) for _, x, y in pairs_by_key["selected"])
                == Counter((x, y) for _, x, y in pairs_by_key["final"])
            )
            for key in ("candidate", "selected", "final"):
                if key not in pairs_by_key:
                    continue
                pairs = pairs_by_key[key]
                stride = max(1, math.ceil(len(pairs) / SCATTER_LIMIT))
                plotted = pairs[::stride] if not (key == "final" and overlap) else []
                rendering["scatter"][key] = {
                    "valid_pairs": len(pairs),
                    "rendered_pairs": len(plotted),
                    "limit": SCATTER_LIMIT,
                    "stride": stride,
                    "row_indices": [i for i, _, _ in plotted],
                    "same_pairs_as_selected": bool(key == "final" and overlap),
                }
                if plotted:
                    kwargs = (
                        {"facecolors": "none", "edgecolors": COLORS[key], "linewidths": 0.8}
                        if key == "final"
                        else {"color": COLORS[key]}
                    )
                    axes[0, 2].scatter(
                        [x for _, x, _ in plotted],
                        [y for _, _, y in plotted],
                        s=30 if key == "final" else 14 if key == "selected" else 8,
                        alpha=0.85 if key != "candidate" else 0.3,
                        zorder=4 if key == "final" else 3 if key == "selected" else 1,
                        rasterized=True,
                        **kwargs,
                    )
            axes[0, 2].set(
                title="Paired ISL / OSL; selected rows highlighted",
                xlabel="ISL (symmetric log)",
                ylabel="OSL (symmetric log)",
                xscale="symlog",
                yscale="symlog",
            )
            scatter_note = "At most 10,000 points per layer; CDFs use all supplied rows."
            if overlap:
                scatter_note += " Final pairs = selected pairs."
            axes[0, 2].text(
                0.02,
                0.98,
                "\n".join(textwrap.wrap(scatter_note, 58)),
                va="top",
                transform=axes[0, 2].transAxes,
                fontsize=7,
                color="#667085",
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
            )
            if not any(pairs_by_key.values()):
                _empty(axes[0, 2], "No known ISL/OSL pairs")

            for layer in cache_layers:
                if layer["key"] not in cache_summaries:
                    continue
                summary = cache_summaries[layer["key"]]
                prefix = summary["prefix_lcp"]
                label = layer.get("label", layer["key"])
                _draw_ecdf(
                    axes[1, 0],
                    prefix,
                    key=layer["key"],
                    label=f"{label}: {prefix['valid']:,}/{prefix['eligible']:,} known",
                )
                distance = summary["reuse_distance"]
                cold = summary["cold_fraction"]
                cold_label = f"cold {cold:.1%}" if cold is not None else "no accesses"
                distance_label = f"{label}: {distance['valid']:,} reused; {cold_label}"
                if not _draw_ecdf(axes[1, 1], distance, key=layer["key"], label=distance_label):
                    axes[1, 1].plot([], [], color=COLORS[layer["key"]], label=distance_label)
                capacities = sorted(
                    (int(capacity), value["miss_ratio"])
                    for capacity, value in layer.get("capacities", {}).items()
                    if value.get("miss_ratio") is not None
                )
                if capacities:
                    coverage = layer.get("coverage", {})
                    cache_label = f"{label}: {coverage.get('valid_requests', '?')}/{coverage.get('eligible_requests', '?')} requests known"
                    axes[1, 2].plot(
                        [x for x, _ in capacities],
                        [y for _, y in capacities],
                        color=COLORS[layer["key"]],
                        marker="o",
                        markersize=4,
                        linestyle=":" if layer["key"] == "final" else "-",
                        label=cache_label,
                    )
            reasons = [
                f"{layer.get('label', layer['key'])}: {layer.get('reason', 'unavailable')}"
                for layer in cache_layers
                if layer.get("status") != "available"
            ]
            unavailable = "; ".join(reasons) or "Prefix identities / reference accesses unavailable"
            for axis in axes[1]:
                if not axis.lines or (
                    axis is axes[1, 1]
                    and cache_summaries
                    and not any(s["reuse_distance"]["valid"] for s in cache_summaries.values())
                ):
                    if axis is axes[1, 1] and cache_summaries:
                        _empty(
                            axis,
                            "No finite reuse distances. Cold accesses are excluded from the finite CDF; each layer's cold fraction is shown in the legend.",
                        )
                    else:
                        _empty(axis, unavailable)
                _legend(axis)
            axes[1, 0].set(
                title="Best previous prefix LCP CDF",
                xlabel="Known reusable tokens (symmetric log)",
                ylabel="P(LCP <= x | known)",
                xscale="symlog",
                ylim=(0, 1.02),
            )
            axes[1, 1].set(
                title="Finite block reuse-distance CDF",
                xlabel="Distinct intervening prefix blocks",
                ylabel="P(distance <= x | reused)",
                xscale="symlog",
                ylim=(0, 1.02),
            )
            axes[1, 2].set(
                title="Reference LRU miss-ratio curve",
                xlabel="Capacity (blocks, symmetric log)",
                ylabel="Miss ratio (known-access stream)",
                xscale="symlog",
                ylim=(0, 1.02),
            )
            for axis in axes.flat:
                axis.grid(axis="y", alpha=0.18)
            figure.text(
                0.055,
                0.015,
                "\n".join(footer_lines),
                va="bottom",
                fontsize=8,
                color="#475467",
                linespacing=1.25,
            )
            metadata = (
                {"Creator": "AgentGen", "Date": None}
                if path.suffix.lower() == ".svg"
                else {"Creator": "AgentGen"}
            )
            figure.savefig(path, dpi=150, metadata=metadata)
        finally:
            plt.close(figure)
    sidecar = path.with_suffix(path.suffix + ".json")
    rendering["report_path"] = str(sidecar.resolve())
    sidecar.write_text(canonical_json({"report": report, "rendering": rendering}) + "\n")
    return rendering

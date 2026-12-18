"""Static statistical figures; every plot states its finite data population."""

import os
from collections import Counter
from pathlib import Path

import numpy as np

from .errors import AgentGenError
from .schema import canonical_json


def plot_statistics(
    rows: list[dict],
    output: str | Path,
    *,
    prefix: dict | None = None,
    population: dict | None = None,
) -> dict:
    os.environ.setdefault(
        "MPLCONFIGDIR",
        str(Path(os.environ.get("AGENTGEN_CACHE_DIR", ".cache/agentgen")) / "matplotlib"),
    )
    try:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
    except ImportError as exc:
        raise AgentGenError(
            "statistical figures require the optional agentgen[report] dependencies",
            status="unavailable",
        ) from exc
    path = Path(output)
    if path.suffix.lower() not in {".svg", ".png", ".pdf"}:
        raise AgentGenError("figure output must use .svg, .png or .pdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    lengths = {
        field: np.asarray([row[field] for row in rows if row.get(field) is not None], dtype=float)
        for field in ("input_length", "output_length")
    }
    pairs = [
        (row["input_length"], row["output_length"])
        for row in rows
        if row.get("input_length") is not None and row.get("output_length") is not None
    ]
    with plt.rc_context({"svg.hashsalt": "agentgen-statistical-report-v1", "font.size": 10}):
        figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
        for field, color, label in (
            ("input_length", "#2463a6", "ISL"),
            ("output_length", "#207f6a", "OSL"),
        ):
            values = np.sort(lengths[field])
            if len(values):
                axes[0, 0].step(
                    values,
                    np.arange(1, len(values) + 1) / len(values),
                    where="post",
                    color=color,
                    label=f"{label} (known {len(values)}/{len(rows)})",
                )
        axes[0, 0].set(
            xscale="symlog",
            xlabel="Token count (symmetric log)",
            ylabel="Empirical CDF",
            title="Finite request length distributions",
            ylim=(0, 1.02),
        )
        if any(len(values) for values in lengths.values()):
            axes[0, 0].legend()
        if pairs:
            # Rendering is capped; distribution/coverage above still uses all supplied rows.
            stride = max(1, (len(pairs) + 9999) // 10000)
            plotted = np.asarray(pairs[::stride])
            axes[0, 1].scatter(
                plotted[:, 0], plotted[:, 1], s=9, alpha=0.4, color="#2463a6", rasterized=True
            )
        else:
            stride = 1
            axes[0, 1].text(
                0.5, 0.5, "No known ISL/OSL pairs", ha="center", transform=axes[0, 1].transAxes
            )
        axes[0, 1].set(
            xscale="symlog",
            yscale="symlog",
            xlabel="ISL",
            ylabel="OSL",
            title=f"Paired requests (rendering stride {stride})",
        )
        capacities = (prefix or {}).get("reference_cache", {}).get("capacities", {})
        if capacities:
            points = sorted(
                (int(capacity), metric["miss_ratio"])
                for capacity, metric in capacities.items()
                if metric["miss_ratio"] is not None
            )
            axes[1, 0].plot(
                [p[0] for p in points], [p[1] for p in points], marker="o", color="#207f6a"
            )
        else:
            axes[1, 0].text(
                0.5,
                0.5,
                "Prefix reference unavailable",
                ha="center",
                transform=axes[1, 0].transAxes,
            )
        axes[1, 0].set(
            xlabel="Reference cache capacity (blocks)",
            ylabel="Miss ratio",
            ylim=(0, 1.02),
            title="Initially empty LRU; not runtime cache hits",
        )
        counts = Counter(row.get("dataset_id") for row in rows)
        common = counts.most_common(12)
        labels = [
            (label.split(":")[0] if label else "unknown") + f" [{index + 1}]"
            for index, (label, _) in enumerate(common)
        ]
        values = [count for _, count in common]
        if len(common) < len(counts):
            labels.append("remaining sources")
            values.append(sum(counts.values()) - sum(values))
        axes[1, 1].barh(labels, values, color="#2463a6")
        axes[1, 1].set(xlabel="Requests", title="Source composition (request denominator)")
        info = population or {"kind": "complete finite workload", "requests": len(rows)}
        figure.suptitle(
            f"AgentGen | {info.get('kind', 'declared population')} | plotted rows: {len(rows):,}"
        )
        metadata = (
            {"Creator": "AgentGen", "Date": None}
            if path.suffix == ".svg"
            else {"Creator": "AgentGen"}
        )
        figure.savefig(path, dpi=150, metadata=metadata)
        plt.close(figure)
    manifest = {
        "path": str(path.resolve()),
        "population": info,
        "rows": len(rows),
        "valid_lengths": {field: len(values) for field, values in lengths.items()},
        "valid_pairs": len(pairs),
        "scatter_rendering_stride": stride,
        "source_label_map": [
            {"label": label, "dataset_id": source, "requests": count}
            for label, (source, count) in zip(labels, common, strict=False)
        ],
        "cache_interpretation": "reference policy only; no measured serving cache hit",
        "matplotlib_version": matplotlib.__version__,
    }
    path.with_suffix(path.suffix + ".json").write_text(canonical_json(manifest) + "\n")
    return manifest

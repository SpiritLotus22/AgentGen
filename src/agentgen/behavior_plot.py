"""Compare realized behavior distributions in paired, finite Session samples."""

from collections import Counter
from collections.abc import Mapping
from pathlib import Path

from .behavior import Behavior, SessionPlan, _fork
from .errors import AgentGenError
from .selection_plot import ecdf_points


def _samples(plan):
    tools, thinks, widths, shared = [], [], [], []
    for graph in plan.sessions:
        waits = {}
        forks = Counter()
        pages = []
        for event in graph.events:
            if event.turn_root:
                waits[event.turn] = event.parents[0][1]
            if event.kind == "external_tool":
                tools.append(event.wait_us / 1e6)
                forks[_fork(event)] += 1
            pages.extend(event.pages)
        thinks.extend(t / 1e6 for t in waits.values())
        if forks:
            widths.append(max(forks.values()))
        if pages:
            shared.append(100 * (1 - len(set(pages)) / len(pages)))
    return tools, thinks, widths, shared


def plot_behavior(plan: SessionPlan, variants: Mapping[str, Behavior], output: str | Path) -> dict:
    """Plot ECDFs against source. Equal distributions share one line and label."""
    from matplotlib.figure import Figure

    path = Path(output)
    if not variants or "source" in variants or path.suffix.lower() != ".png":
        raise AgentGenError("provide named variants other than source and a .png destination")
    samples = {}
    summary = {}
    for name, spec in {"source": Behavior(), **variants}.items():
        view = plan.vary(spec)
        samples[name] = _samples(view)
        summary[name] = view.summary()

    fig = Figure(figsize=(11, 7.2), layout="constrained")
    axes = fig.subplots(2, 2)
    labels = (
        "Tool duration (s) per tool",
        "Think time (s) per turn transition",
        "Largest sibling tool group per session with tools",
        "Repeated known pages (%) within each session with pages",
    )
    for index, (ax, label) in enumerate(zip(axes.flat, labels, strict=True)):
        curves = {}
        for name, series in samples.items():
            points = ecdf_points(series[index])
            if points["valid"]:
                key = tuple(points["x"]), tuple(points["cdf"])
                curves.setdefault(key, []).append(name)
        ax.set_title(label, loc="left", fontsize=10)
        if not curves:
            ax.text(0.5, 0.5, "Unavailable", va="center", ha="center", transform=ax.transAxes)
            ax.set_axis_off()
            continue
        if index < 2:
            ax.set_xscale("symlog", linthresh=0.1)
        high = max(x[-1] for x, _ in curves)
        right = 100 if index == 3 else max(1, high * 1.1)
        for (x, y), names in curves.items():
            ax.step([0, *x, right], [0, *y, 1], where="post", label=", ".join(names))
        ax.set(xlim=(0, right), ylim=(-0.02, 1.04), ylabel="Cumulative fraction")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, loc="upper left" if index == 3 else "lower right", framealpha=0.9)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        fig.savefig(f, format="png", dpi=145)
    return summary

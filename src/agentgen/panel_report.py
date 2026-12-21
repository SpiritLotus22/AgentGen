"""Paired session sampling diagnostics and an optional unlimited-service reference clock."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from heapq import heappop, heappush
from itertools import pairwise
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .arrival import MAX_TIME_US, generate_arrivals
from .behavior import Behavior, SessionPlan, _distribution, compile_sessions
from .behavior_plot import _samples
from .corpus import Corpus
from .errors import AgentGenError
from .schema import canonical_json
from .selection_plot import ecdf_points
from .session_driver import SessionDriver
from .session_panel import _digest, select_sessions


class PanelOptions(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class PanelCase(PanelOptions):
    behavior: Behavior = Field(default_factory=Behavior)
    tool_scale: float | str | int = 1
    think_scale: float | str | int = 1


class ReferenceClock(PanelOptions):
    sessions_per_second: float = Field(gt=0)
    seed: int = Field(ge=0)
    service_us: int = Field(ge=0, le=MAX_TIME_US)


Feature = Literal["isl", "osl", "requests_per_session"]


class SampleMatch(PanelOptions):
    """Conditional whole-session sampling, never using outcome metrics."""

    budget: int = Field(gt=0)
    max_cdf_gap: dict[Feature, float] = Field(default_factory=dict)
    max_p99_relative_error: dict[Feature, float] = Field(default_factory=dict)


class PanelSpec(PanelOptions):
    page_tokens: int | None = Field(default=None, gt=0)
    context_limit: int | None = Field(default=None, gt=0)
    on_overflow: Literal["reject", "exclude_session"] = "reject"
    count: int | None = Field(default=None, gt=0)
    offset: int = Field(default=0, ge=0)
    seed: int | None = Field(default=None, ge=0)
    reference: ReferenceClock | None = None
    cases: dict[str, PanelCase] = Field(default_factory=dict)
    match: SampleMatch | None = None


def reference_clock(plan: SessionPlan, starts: list[int], service_us: int) -> dict:
    """Release all independent branches; count ready requests, including zero output."""
    if type(service_us) is not int or not 0 <= service_us <= MAX_TIME_US:
        raise AgentGenError("invalid injected service duration")
    driver = SessionDriver(plan, starts)
    queue = []
    ready = []

    def enqueue(pairs):
        for i, begin in pairs:
            event = driver.events[i]
            llm = event.kind == "llm_request"
            if llm:
                ready.append(begin)
            end = begin + (service_us if llm else event.wait_us)
            if end > MAX_TIME_US:
                raise AgentGenError("reference timeline exceeds microsecond range")
            heappush(queue, (end, i))

    enqueue(driver.initial)
    finish = None
    while queue:
        finish, i = heappop(queue)
        enqueue(driver.complete(i, finish))
    if driver.remaining:
        raise AgentGenError("incomplete dependency graph", status="violated")
    ready.sort()
    peak = left = 0
    for right, timestamp in enumerate(ready):
        while ready[left] <= timestamp - 10_000_000:
            left += 1
        peak = max(peak, right - left + 1)
    return {
        "requests": len(ready),
        "events": len(driver.events),
        "peak_requests_10s": peak if ready else None,
        "ready_gap_us": _distribution([b - a for a, b in pairwise(ready)]),
        "last_finish_us": finish,
        "session_starts_sha256": _digest(starts),
    }


def _lengths(plan):
    calls = [e for g in plan.sessions for e in g.events if e.kind == "llm_request"]
    return [e.input_length for e in calls], [e.output_length for e in calls]


def _profile(plan):
    lengths, outputs = _lengths(plan)
    return {
        "isl": _distribution(lengths),
        "osl": _distribution(outputs),
        "requests_per_session": _distribution(
            [sum(e.kind == "llm_request" for e in g.events) for g in plan.sessions]
        ),
        "think_sources": dict(
            Counter(
                state
                for g in plan.sessions
                for state in {e.turn: e.think_source for e in g.events if e.turn_root}.values()
            )
        ),
    }


def _cdf_exact(before, after):
    """Exact sup distance of finite ECDFs, evaluated after all ties at each value."""
    if not before or not after:
        return None
    a, b = Counter(before), Counter(after)
    n, m = len(before), len(after)
    left = right = 0
    best, where, direction = -1, None, 0
    for value in sorted(a.keys() | b.keys()):
        left += a[value]
        right += b[value]
        diff = right * n - left * m
        if abs(diff) > best:
            best, where, direction = abs(diff), value, diff
    return Fraction(direction, n * m), where


def _cdf_gap(before, after):
    gap = _cdf_exact(before, after)
    if gap is None:
        return None
    signed, where = gap
    return {"distance": float(abs(signed)), "at": where, "selected_minus_source": float(signed)}


def _features(plan):
    inputs, outputs = _lengths(plan)
    return {
        "isl": inputs,
        "osl": outputs,
        "requests_per_session": [
            sum(e.kind == "llm_request" for e in g.events) for g in plan.sessions
        ],
    }


def _sampling(source, selected):
    a, b = _features(source), _features(selected)
    return {k: _cdf_gap(a[k], b[k]) for k in a}


def choose_panel(base: SessionPlan, spec: PanelSpec | dict):
    """Return the first eligible draw plus its search record, or raise search_exhausted."""
    cfg = PanelSpec.model_validate(spec)
    opts = cfg.match
    checks = []
    if opts:
        if cfg.seed is None or cfg.count is None or cfg.offset != 0:
            raise AgentGenError("match requires seed, count and zero offset")
        if not (opts.max_cdf_gap or opts.max_p99_relative_error):
            raise AgentGenError("match requires at least one sample constraint")
        source = _features(base)
        for metric, bounds in (
            ("cdf_gap", opts.max_cdf_gap),
            ("p99_relative_error", opts.max_p99_relative_error),
        ):
            for key, limit in sorted(bounds.items()):
                if limit < 0 or (metric == "cdf_gap" and limit > 1):
                    raise AgentGenError("invalid sample tolerance")
                target = _distribution(source[key])["p99"]
                if target is None or (metric == "p99_relative_error" and not target):
                    raise AgentGenError(
                        "undefined source statistic for sample constraint",
                        status="unavailable",
                        details={"feature": key, "metric": metric},
                    )
                checks.append((metric, key, target, Fraction(str(limit))))
    failures = Counter()
    budget = opts.budget if opts else 1
    for i in range(budget):
        selection = select_sessions(
            base,
            seed=None if cfg.seed is None else cfg.seed + i,
            offset=cfg.offset,
            count=cfg.count,
            context_limit=cfg.context_limit,
            on_overflow=cfg.on_overflow,
        )
        if not opts:
            return selection, None
        sample = _features(selection.plan)
        results = []
        for metric, key, target, limit in checks:
            actual = None
            if sample[key]:
                if metric == "cdf_gap":
                    actual = abs(_cdf_exact(source[key], sample[key])[0])
                else:
                    actual = Fraction(abs(_distribution(sample[key])["p99"] - target), target)
            passed = actual is not None and actual <= limit
            results.append(
                {
                    "metric": metric,
                    "feature": key,
                    "observed": float(actual) if actual is not None else None,
                    "limit": float(limit),
                    "passed": passed,
                }
            )
            if not passed:
                failures[f"{metric}.{key}"] += 1
        record = {
            "method": "first_passing_seed_v1",
            "first_seed": cfg.seed,
            "last_seed": cfg.seed + i,
            "attempts": i + 1,
            "budget": budget,
            "failed_by_check": dict(failures),
            "last_checks": results,
        }
        if all(r["passed"] for r in results):
            return selection, record
    raise AgentGenError(
        "no draw met all sample constraints within budget",
        status="search_exhausted",
        details=record,
    )


def panel_report(
    corpus: Corpus, spec: PanelSpec | dict, *, figure: str | Path | None = None
) -> dict:
    """Report only aggregate values, realized samples and reproducibility metadata."""
    cfg = PanelSpec.model_validate(spec)
    if any(not k.strip() or k in ("source", "selected") for k in cfg.cases):
        raise AgentGenError("case names must be nonempty and distinct from source and selected")
    if figure is not None and len(cfg.cases) > 6:
        raise AgentGenError("choose up to six named cases per panel figure")
    base = compile_sessions(corpus, page_tokens=cfg.page_tokens)
    selection, search = choose_panel(base, cfg)
    starts = None
    if clock := cfg.reference:
        starts = generate_arrivals(
            {
                "driver": "session",
                "process": "poisson",
                "rate": clock.sessions_per_second,
                "seed": clock.seed,
                "count": len(selection.plan.sessions),
                "first_at_zero": True,
            }
        ).times_us
    reports = {}
    charts = {}
    for name, options in {"selected": PanelCase(), **cfg.cases}.items():
        case = selection.case(
            options.behavior, tool_scale=options.tool_scale, think_scale=options.think_scale
        )
        stats = case.report()
        if name == "selected":
            stats.update(_profile(case.plan))
        if starts is not None:
            stats["reference"] = reference_clock(case.plan, starts, cfg.reference.service_us)
        if figure:
            charts[name] = _samples(case.plan)
        reports[name] = stats
    result = {
        "format": "agentgen-session-panel-1",
        "status": "satisfied",
        "revision": base.revision,
        "config": cfg.model_dump(mode="json"),
        "selection": selection.selection(),
        "cdf_gaps": _sampling(base, selection.plan),
        "source": {**base.summary(), **_profile(base)},
        "cases": reports,
        "semantics": {
            "lengths": "fixed input and output, token units",
            "cdf_gaps": "max absolute ECDF difference, first tied location; finite samples only",
            "quantiles": "empirical inverse CDF, no interpolation",
            "prefix": "known page reuse potential; independent of cache state",
            "reference": "unlimited parallel service, Poisson session starts, first at zero, peak in (t-10s,t]"
            if clock
            else None,
        },
    }
    if search is None:
        result["config"].pop("match", None)
    else:
        result["search"] = search
    result["semantic_hash"] = _digest(result)
    if figure is not None:
        _plot(base, selection.plan, charts, Path(figure), result)
    return result


def _plot(source, selected, charts, path, report):
    try:
        from matplotlib.figure import Figure
    except ImportError as exc:
        raise AgentGenError("panel plots require the report extra", status="unavailable") from exc
    if path.suffix.lower() not in (".png", ".svg", ".pdf"):
        raise AgentGenError("unsupported figure extension")
    sidecar = Path(str(path) + ".json")
    if any(p.exists() or p.is_symlink() for p in (path, sidecar)):
        raise AgentGenError("panel output already exists")
    fig = Figure(figsize=(12, 10), layout="constrained")
    fig.suptitle(
        f"Session panel    |    {len(selected.sessions):,} of {len(source.sessions):,} sessions"
        f"    |    {report['cases']['selected']['requests']:,} selected requests",
        fontsize=14,
        color="#19354d",
    )
    axes = fig.subplots(3, 2)
    before, after = _lengths(source), _lengths(selected)
    labels = (
        "Input tokens per request",
        "Output tokens per request",
        "Tool time (s)",
        "Time between turns (s)",
        "Largest sibling tool group per session with tools",
        "Repeated pages (%) per session with known pages",
    )
    for i, (ax, title) in enumerate(zip(axes.flat, labels, strict=True)):
        series = (
            {"source": before[i], "selected": after[i]}
            if i < 2
            else {name: samples[i - 2] for name, samples in charts.items()}
        )
        merged = {}
        for name, values in series.items():
            pts = ecdf_points(values)
            if pts["valid"]:
                merged.setdefault((tuple(pts["x"]), tuple(pts["cdf"])), []).append(name)
        if i < 2:
            gap = report["cdf_gaps"][("isl", "osl")[i]]
            if gap is not None:
                title += f"     |     max CDF gap {gap['distance']:.1%}"
        ax.set_title(title, loc="left", fontsize=11, color="#19354d")
        if not merged:
            ax.text(0.5, 0.5, "Unavailable", transform=ax.transAxes, ha="center")
            ax.set_axis_off()
            continue
        high = max(x[-1] for x, _ in merged)
        right = 100 if i == 5 else max(1, 1.1 * high)
        left = 0
        low = min(x[0] for x, _ in merged)
        if i < 2 and low > 0 and high / low > 10:
            left = low / 1.15
            ax.set_xscale("log")
        elif i in (2, 3) or (i < 2 and high > 100 and low == 0):
            ax.set_xscale("symlog", linthresh=1 if i < 2 else 0.1)
        for (x, y), names in merged.items():
            ax.step(
                [left, *x, right], [0, *y, 1], where="post", label=", ".join(names), linewidth=1.7
            )
        ax.set(xlim=(left, right), ylim=(-0.02, 1.05), ylabel="Cumulative fraction")
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(alpha=0.2)
        ax.legend(loc="best", fontsize=8)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as f:
        fig.savefig(f, format=path.suffix.lower()[1:], dpi=145)
    with sidecar.open("x", encoding="utf-8") as f:
        f.write(canonical_json(report) + "\n")

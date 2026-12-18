"""Derive a new Artifact by resampling only its exogenous clock."""

from itertools import accumulate
from pathlib import Path

from ._bundle import _digest
from ._retime_search import ALGORITHM, Retime, Schedules, gaps
from .arrival import MAX_TIME_US, RequestClock
from .artifact import Artifact, resolve_arrival_driver
from .corpus import Corpus
from .errors import AgentGenError
from .schema import ExecutionProfile, canonical_json


def _clock(directory):
    """Read only metadata. A portable clock carries the ordered relative intervals."""
    corpus = Corpus(directory)
    if corpus.manifest["counts"].get("requests", 0) > 100_000:
        raise AgentGenError(
            "use a bounded clock reference of at most 100000 requests", status="unavailable"
        )
    origins = list(corpus.rows("datasets"))
    sources = {d["id"] for d in origins if d["redistribution_allowed"]}
    times = []
    fields = set()
    for row in corpus.rows("requests"):
        info = row.get("time_info") or {}
        if row.get("dataset_id") not in sources:
            raise AgentGenError(
                "embedding reference gaps requires a redistributable source", status="unavailable"
            )
        clock = RequestClock.from_info(info)
        if row["observed_arrival_us"] is None or not clock.known:
            raise AgentGenError(
                "reference requires observed request arrivals on a known clock",
                status="unavailable",
            )
        fields.add((clock, info.get("resolution_us")))
        times.append(row["observed_arrival_us"])
    if len(fields) != 1:
        raise AgentGenError("reference must have one timing basis", status="unavailable")
    clock, resolution = fields.pop()
    return {
        "kind": "observed_corpus",
        "revision": corpus.revision,
        "clock_domain": clock.domain,
        "resolution_us": resolution,
        "event_semantics": clock.event,
        "sources": [
            {
                k: d[k]
                for k in (
                    "id",
                    "revision",
                    "source_url",
                    "license",
                    "checksum",
                    "redistribution_allowed",
                )
            }
            for d in origins
            if d["id"] in sources
        ],
        "gaps_us": gaps(sorted(times)),
    }


def _check_policy(plan, driver, spec, external):
    if plan.get("spec", {}).get("composition_field") is not None:
        raise AgentGenError("retiming cannot preserve time-dependent composition")
    if driver != "request" and (spec.prefix or external):
        raise AgentGenError("prefix windows and external request clocks require request arrivals")


def _arrival(driver, order, times, method):
    return {
        "driver": driver,
        "process": "retimed",
        "entity_order": order,
        "realized": {
            "times_us": times,
            "labels": [None] * len(times),
            "metadata": {
                "algorithm": ALGORITHM,
                "provenance": "derived" if method == "scale" else "sampled",
                "time_unit": "us",
                "tie_policy": "preserve simultaneous groups, order by ID within each group",
            },
        },
    }


def verify_retiming(data, plan, starts):
    """Reconstruct exact offsets from saved blocks, even after portable export."""
    try:
        saved = plan["retiming"]
        spec = Retime.model_validate(saved["config"])
        driver = resolve_arrival_driver(plan)
        order = sorted(starts, key=lambda k: (starts[k], k))
        original = saved["parent_times_us"]
        ref = saved["reference"]
        external = ref["kind"] == "observed_corpus"
        _check_policy(plan, driver, spec, external)
        trial = saved["search"]["selected_trial"]
        budget = spec.budget if spec.method == "bootstrap" else 1
        if (
            saved["algorithm"] != ALGORITHM
            or saved["driver"] != driver
            or type(trial) is not int
            or not 0 <= trial < budget
            or saved["search"]["evaluated"] != budget
            or not isinstance(saved["blocks"], list)
            or len(saved["parent_manifest_hash"]) != 64
            or len(original) != len(order)
            or any(type(t) is not int or not 0 <= t <= MAX_TIME_US for t in original)
            or original != sorted(original)
            or _digest(dict(zip(order, original, strict=True))) != saved["parent_starts_hash"]
            or ref["kind"] not in ("observed_corpus", "parent")
            or (
                external
                and (
                    not ref["sources"]
                    or not ref["clock_domain"]
                    or len(ref["gaps_us"]) >= 100_000
                    or any(d.get("redistribution_allowed") is not True for d in ref["sources"])
                )
            )
        ):
            raise AgentGenError("invalid retiming origin")
        intervals = ref["gaps_us"] if external else gaps(original)
        if any(type(v) is not int or not 0 <= v <= MAX_TIME_US for v in intervals):
            raise AgentGenError("invalid reference intervals")
        search = Schedules(spec, original, intervals, data, order)
        times = search.realize(saved["blocks"])
        if (
            times is None
            or times != [starts[k] for k in order]
            or canonical_json(_arrival(driver, order, times, spec.method))
            != canonical_json(plan["arrival"])
        ):
            raise AgentGenError("retimed starts disagree with the saved interval selection")
        actual = search.measure(times)
        if (
            search.misses(actual)
            or _digest(actual) != _digest(saved["actual"])
            or _digest(search.measure(original)) != _digest(saved["before"])
        ):
            raise AgentGenError("retiming bounds or measurements disagree", status="violated")
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise AgentGenError("malformed retiming plan") from exc


def retime(
    artifact: str | Path | Artifact,
    config: Retime | dict,
    output: str | Path,
    *,
    reference: str | Path | None = None,
) -> dict:
    """Reschedule one verified workload. Leave its observed times and DAG untouched."""
    spec = Retime.model_validate(config.model_dump() if isinstance(config, Retime) else config)
    parent = Artifact(artifact.path if isinstance(artifact, Artifact) else artifact)
    destination = Path(output)
    if (
        destination.exists()
        or destination.is_symlink()
        or destination.resolve().is_relative_to(parent.path)
        or (
            reference is not None
            and destination.resolve().is_relative_to(Path(reference).resolve())
        )
    ):
        raise AgentGenError("retime needs a new output outside the input bundles")
    m = parent.manifest
    plan = m["plan"]
    profile = ExecutionProfile.model_validate(m["profile"])
    if profile.initial_state is not None:
        raise AgentGenError("retiming requires the default initial state", status="unavailable")
    driver = resolve_arrival_driver(plan)
    _check_policy(plan, driver, spec, reference is not None)
    data = parent.load()
    if parent.validate_targets(data).get("status") != "satisfied":
        raise AgentGenError("retiming requires satisfied parent targets", status="unavailable")
    prior = m["starts"]
    order = sorted(prior, key=lambda k: (prior[k], k))
    original = [prior[k] for k in order]
    ref = _clock(reference) if reference is not None else {"kind": "parent"}
    intervals = ref["gaps_us"] if reference is not None else gaps(original)
    schedules = Schedules(spec, original, intervals, data, order)
    times, blocks, actual, search = schedules.search()
    before = schedules.measure(original)
    saved = {
        "algorithm": ALGORITHM,
        "config": spec.model_dump(mode="json"),
        "driver": driver,
        "parent_manifest_hash": m["manifest_hash"],
        "scope": "original construction and selection diagnostics refer to the parent, arrival is replaced",
        "parent_starts_hash": _digest(prior),
        "parent_times_us": original,
        "reference": ref,
        "blocks": blocks,
        "search": search,
        "before": before,
        "actual": actual,
    }
    result = Artifact.write(
        destination,
        data,
        kind=m["kind"],
        sources=[Corpus(s["path"]) for s in m["sources"]],
        starts=dict(zip(order, times, strict=True)),
        profile=profile,
        selection=m["selection"],
        plan={**plan, "arrival": _arrival(driver, order, times, spec.method), "retiming": saved},
        validation=m["validation"],
    )
    return {
        "status": "satisfied",
        "artifact": str(result.path),
        "semantic_hash": result.manifest["semantic_hash"],
        "format": "agentgen-retime-1",
        "rate_unit": driver + "s/s",
        "rate_definition": "(events - 1) / (last - first) in seconds",
        "reference_rate": len(intervals) * 1_000_000 / sum(intervals),
        "reference_metrics": schedules.measure(
            list(accumulate(intervals, initial=0)), reference=True
        ),
        **{k: v for k, v in saved.items() if k not in ("parent_times_us", "blocks", "reference")},
        "reference": {k: v for k, v in ref.items() if k != "gaps_us"},
    }

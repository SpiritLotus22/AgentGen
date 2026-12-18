"""Compile experiment intent and project explicit fixed-input interventions."""

from __future__ import annotations

import re
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from typing import Literal

from pydantic import Field, StrictInt, model_validator

from .analysis import write_report
from .errors import AgentGenError
from .prefix_design import PrefixDesign
from .refinement import Refinable
from .schema import Model, Provenance, Sequence
from .targets import Constraint, SamplingUnit, TargetSpec


class Goal(Model):
    target: float
    absolute_tolerance: float = Field(ge=0)


class Preserve(Model):
    mode: Literal["joint", "marginals"]
    input_edges: list[float] = Field(min_length=2)
    output_edges: list[float] = Field(min_length=2)
    absolute_tolerance: float = Field(ge=0, le=1)


def preserve_distribution(target, units, policy, scope):
    """Freeze empirical source masses before any exclusion, clone or intervention."""
    import numpy as np

    if not scope["complete_search_population"]:
        raise AgentGenError(
            "preservation requires complete candidate coverage", status="unavailable"
        )
    features = ["input_length", "output_length"]
    edges = [policy.input_edges, policy.output_edges]
    rows = {r["id"]: tuple(r.get(k) for k in features) for u in units for r in u.records}
    if not rows or any(None in row for row in rows.values()):
        raise AgentGenError("source preservation requires complete pairs", status="unavailable")
    x, y = zip(*rows.values(), strict=True)
    hist = np.histogram2d(x, y, bins=edges)[0]
    if hist.sum() != len(rows):
        raise AgentGenError("preservation axes must contain all source values")
    constraints = list(target.constraints)
    if policy.mode == "joint":
        constraints.append(
            Constraint(
                feature=features[0],
                estimator="joint_histogram",
                options={"features": features, "edges": edges},
                name="source_joint",
                target=(hist.ravel() / len(rows)).tolist(),
                absolute_tolerance=policy.absolute_tolerance,
            )
        )
    else:
        for i, field in enumerate(features):
            constraints.append(
                Constraint(
                    feature=field,
                    estimator="histogram",
                    name="source_" + field,
                    options={"edges": edges[i]},
                    target=(hist.sum(axis=1 - i) / len(rows)).tolist(),
                    absolute_tolerance=policy.absolute_tolerance,
                )
            )
    scope["preservation_reference"] = {
        "distinct_source_requests": len(rows),
        "scope": "complete filtered source before exclusions and transforms",
    }
    return replace(target, constraints=constraints)


class Design(Refinable):
    sources: list[str] = Field(min_length=1)
    name: str = "calibrated"
    requests: StrictInt | None = Field(default=None, gt=0)
    sessions: StrictInt | None = Field(default=None, gt=0)
    input_length: dict[str, float | Goal] = Field(default_factory=dict)
    output_length: dict[str, float | Goal] = Field(default_factory=dict)
    joint: dict[Literal["isl_osl_correlation"], float | Goal] = Field(default_factory=dict)
    session: dict[Literal["mean_requests", "mean_turns", "mean_agents"], float | Goal] = Field(
        default_factory=dict
    )
    prefix: PrefixDesign | None = None
    preserve: Preserve | None = None
    constraints: list[dict] = Field(default_factory=list)
    selection: dict = Field(default_factory=dict)
    arrival: dict | None = None
    execution: dict | None = None
    filters: dict = Field(default_factory=dict)
    recipes: list[list[dict]] = Field(default_factory=lambda: [[]], min_length=1, max_length=16)


def compile_design(design: Design | dict, *, recipe: int = 0):
    from .construction import WorkloadSpec

    d = Design.model_validate(design)
    if (d.requests is None) == (d.sessions is None):
        raise AgentGenError("specify exactly one finite count: requests or sessions")
    structured = bool(d.sessions or d.session or d.prefix)
    grain = "session" if structured else "request"
    constraints = [Constraint.from_dict(c) for c in d.constraints]

    def add(value, **kwargs):
        goal = value.model_dump() if isinstance(value, Goal) else {"target": value}
        constraints.append(Constraint(**kwargs, **goal))

    for field in ("input_length", "output_length"):
        for metric, goal in getattr(d, field).items():
            if metric == "mean":
                add(goal, feature=field, estimator="mean")
            elif re.fullmatch(r"p(?:[0-9]{1,2}|100)(?:\.[0-9]+)?", metric):
                add(
                    goal,
                    feature=field,
                    estimator="quantile",
                    p=float(metric[1:]) / 100,
                    name=f"request:{field}:{metric}",
                )
            else:
                raise AgentGenError(f"unsupported length metric {metric}")
    for metric, goal in d.joint.items():
        add(
            goal,
            feature="input_length",
            estimator="pearson",
            name=metric,
            options={"features": ["input_length", "output_length"]},
        )
    for metric, goal in d.session.items():
        add(
            goal,
            feature={
                "mean_requests": "request_count",
                "mean_turns": "turn_count",
                "mean_agents": "agent_count",
            }[metric],
            estimator="mean",
            unit="session",
        )
    if {"count", "sampling_unit", "count_unit", "constraints"} & d.selection.keys():
        raise AgentGenError("design owns count, units and constraints")
    target = TargetSpec.from_dict(
        {
            "count": d.requests or d.sessions,
            "sampling_unit": grain,
            "count_unit": "request" if d.requests else "session",
            "constraints": constraints,
            **d.selection,
        }
    )
    profile = ("prefix_" if d.prefix else "") + "session_dag" if structured else "length_open_loop"
    return WorkloadSpec(
        name=d.name,
        sources=d.sources,
        target=target.to_dict(),
        filters=d.filters,
        arrival=d.arrival
        if d.arrival is not None
        else {"process": "poisson", "driver": grain, "seed": 0},
        execution=d.execution if d.execution is not None else {"profiles": [profile]},
        transforms=d.recipes[recipe],
        selection_space="planned",
        prefix_design=d.prefix,
        preserve=d.preserve,
        refine=d.refine,
    )


class Shift(Model):
    method: Literal["length_shift"]
    input_delta: StrictInt = 0
    output_delta: StrictInt = 0


class LengthMap(Model):
    method: Literal["length_map"]
    side: Literal["input", "output"]
    knots: list[tuple[StrictInt, StrictInt]] = Field(min_length=2)
    quantum: StrictInt = Field(default=1, gt=0)

    @model_validator(mode="after")
    def check_knots(self):
        if any(a >= c or b > d for (a, b), (c, d) in pairwise(self.knots)):
            raise ValueError("length_map requires increasing source and nondecreasing target")
        if any(x < 0 or y < 0 or y % self.quantum for x, y in self.knots):
            raise ValueError("nonnegative knots and quantum-aligned targets required")
        return self

    def interpolate(self, value):
        for (x0, y0), (x1, y1) in pairwise(self.knots):
            if x0 <= value <= x1:
                # Round half up to a multiple of quantum using integer arithmetic.
                num = (value - x0) * (y1 - y0)
                den = (x1 - x0) * self.quantum
                return y0 + self.quantum * ((2 * num + den) // (2 * den))
        raise AgentGenError("length_map does not cover the candidate support")


def _policy(entry):
    return (LengthMap if entry["method"] == "length_map" else Shift).model_validate(entry)


def _length_changes(row, policy):
    result = {}
    for side in ("input", "output"):
        if isinstance(policy, LengthMap):
            if policy.side != side:
                continue
        elif not getattr(policy, f"{side}_delta"):
            continue
        key = f"{side}_length"
        if row.get(f"{side}_sequence_id") is not None:
            raise AgentGenError(
                "length intervention requires length-only data on each changed side"
            )
        if row.get(key) is None:
            raise AgentGenError("length intervention needs known lengths", status="unavailable")
        result[key] = (
            policy.interpolate(row[key])
            if isinstance(policy, LengthMap)
            else row[key] + getattr(policy, f"{side}_delta")
        )
        if result[key] < 0:
            raise AgentGenError("length_shift would produce negative length")
    return result


def plan_lengths(data, entry):
    from .schema import request_features

    policy = _policy(entry)
    result = data.model_copy(deep=True)
    for request in result.requests:
        for field, length in _length_changes(request_features(request), policy).items():
            setattr(request, "planned_" + field, length)
            setattr(request, "actual_" + field, None)
            request.provenance.pop("actual_" + field, None)
            request.provenance["planned_" + field] = Provenance(
                state="synthetic",
                method=policy.method,
                parameters=policy.model_dump(),
                version="1",
                inputs=[request.id],
            )
    return result


def _project(row, entry):
    method = entry["method"]
    if "request_ids" in entry:
        raise AgentGenError("planned selection supports only uniform interventions")
    if method in {"length_shift", "length_map"}:
        changes = _length_changes(row, _policy(entry))
    elif method == "inject_prefix":
        prefix = Sequence.model_validate(entry["prefix"])
        n = row.get("input_length")
        if n is None or prefix.length is None or not row.get("input_sequence_id"):
            raise AgentGenError(
                "prefix projection needs identified input and known length", status="unavailable"
            )
        changes = {"input_length": n if entry.get("preserve_length") else n + prefix.length}
    elif method == "suffix_resize":
        changes = {"input_length": entry["new_length"]}
    elif method == "output_resize" and entry.get("policy") == "fixed_input_counterfactual":
        changes = {
            "output_length": len(entry["tokens"])
            if entry.get("tokens") is not None
            else entry["length"]
        }
    else:
        raise AgentGenError(f"no independent length projection for {method}")
    row = {**row, "provenance": dict(row.get("provenance") or {})}
    for field, length in changes.items():
        row[field] = row["planned_" + field] = length
        row["provenance"][field] = row["provenance"]["planned_" + field] = {"state": "synthetic"}
    return row


def project_candidates(units, transforms):
    for entry in transforms:
        units = [
            SamplingUnit(u.id, [_project(r, entry) for r in u.records], u.metadata) for u in units
        ]
    return units


def support(units):
    rows = [row for unit in units for row in unit.records]
    report = {"candidate_row_memberships": len(rows)}
    for key in ("input_length", "output_length"):
        known = [r[key] for r in rows if r.get(key) is not None]
        report[key] = {
            "valid": len(known),
            "min": min(known, default=None),
            "max": max(known, default=None),
        }
    sizes = [len(u.records) for u in units]
    report["requests_per_unit"] = {"min": min(sizes, default=None), "max": max(sizes, default=None)}
    return report


def calibrate(
    design: Design | dict, output: str | Path, *, dry_run=False, frozen=None, exclude_requests=None
):
    """Try only explicitly authorized recipes in priority order, retaining each diagnosis."""
    from .construction import construct

    d = Design.model_validate(design)
    root = Path(output)
    outputs = [Path(str(root) + suffix) for suffix in ("", ".report.json", ".calibration.json")]
    if not dry_run and any(path.exists() or path.is_symlink() for path in outputs):
        raise AgentGenError("calibration output already exists")
    attempts = []
    for index in range(len(d.recipes)):
        spec = compile_design(d, recipe=index)
        try:
            result = construct(
                spec, root, dry_run=dry_run, frozen=frozen, exclude_requests=exclude_requests
            )
        except AgentGenError as exc:
            result = exc.as_dict()
        attempts.append({"recipe": index, **result})
        if not dry_run and result["status"] == "satisfied":
            break
    states = {a["status"] for a in attempts}
    status = attempts[-1]["status"] if len(states) == 1 or "satisfied" in states else "partial"
    report = {"status": status, "attempts": attempts, "design": d.model_dump(mode="json")}
    if status == "satisfied":
        report.update(
            artifact=attempts[-1]["artifact"], semantic_hash=attempts[-1]["semantic_hash"]
        )
    if not dry_run:
        write_report(report, Path(str(root) + ".calibration.json"))
    return report

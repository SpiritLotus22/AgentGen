"""End-to-end finite construction: selection, occurrences, transforms and recheck."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import duckdb
from pydantic import Field, field_validator

from .analysis import analyze, compare, write_report
from .arrival import ArrivalSpec, check_recorded_requests, driver_entities, generate_arrivals
from .artifact import Artifact
from .calibration import Preserve, preserve_distribution, project_candidates, support
from .corpus import Corpus
from .errors import AgentGenError
from .prefix_design import PrefixDesign, check_prefix, synthesize_prefix
from .refinement import Refinable, prepare_reference, refine_selection, verify_refinement
from .sampling import random_sample, solve, stratified_sample, unit_rows, validate_selection
from .schema import CorpusData, ExecutionProfile, Sequence, canonical_json, request_features
from .selection import load_selected, request_filter_sql, subset_data, units_from_data
from .targets import Constraint, SamplingUnit, TargetSpec
from .transforms import clone, inject_prefix, output_resize, suffix_resize, time_transform
from .validation import validate_data
from .workload_validation import validate_workload


class WorkloadSpec(Refinable):
    schema_version: str = "1.0"
    name: str = "workload"
    sources: list[str]
    target: dict[str, Any]
    execution: ExecutionProfile = Field(default_factory=ExecutionProfile)
    arrival: ArrivalSpec = Field(default_factory=lambda: ArrivalSpec(process="poisson"))
    kind: str = "reference"
    filters: dict[str, Any] = Field(default_factory=dict)
    dependency_policy: Literal["closure", "reject"] = "closure"
    window_us: int | None = None
    stride_us: int | None = None
    candidate_limit: int = Field(default=10000, gt=0)
    max_metadata_requests: int = Field(default=100000, gt=0)
    sampling_method: Literal["constrained", "random", "stratified"] = "constrained"
    stratification: dict[str, Any] | None = None
    clone_policies: dict[
        Literal["private_policy", "group_policy", "unknown_policy"], Literal["isolate", "preserve"]
    ] = Field(default_factory=dict)
    transforms: list[dict[str, Any]] = Field(default_factory=list)
    allow_approximate: bool = False
    length_policy: str = "retain_source_semantics"
    composition_field: str | None = None
    selection_space: Literal["source", "planned"] = "source"
    prefix_design: PrefixDesign | None = None
    preserve: Preserve | None = None

    @field_validator("transforms")
    @classmethod
    def check_transform_inputs(cls, entries: list[dict]) -> list[dict]:
        """Validate fields consumed by both candidate projection and execution."""
        for entry in entries:
            method = entry.get("method")
            if not isinstance(method, str) or not method:
                raise ValueError("each transform requires a method")
            if method == "inject_prefix" and "prefix" not in entry:
                raise ValueError("inject_prefix requires prefix")
            if method == "suffix_resize" and type(entry.get("new_length")) is not int:
                raise ValueError("suffix_resize requires integer new_length")
            if (
                method == "output_resize"
                and entry.get("tokens") is None
                and entry.get("length") is None
            ):
                raise ValueError("output_resize requires tokens or length")
        return entries


def _composition_target(spec: WorkloadSpec, target: TargetSpec, units: list[SamplingUnit]):
    """Translate generated external labels into exact finite population quotas."""
    if not any(segment.mixture for segment in spec.arrival.segments):
        if spec.composition_field is not None:
            raise AgentGenError("composition_field requires segment mixture labels")
        return target, None
    if spec.arrival.process != "piecewise" or spec.composition_field is None:
        raise AgentGenError(
            "time-dependent mixture requires piecewise arrivals and composition_field"
        )
    if spec.composition_field not in {
        "source",
        "task",
        "model",
        "domain",
        "workflow",
        "harness",
        "thinking_mode",
    }:
        raise AgentGenError("unsupported composition field")
    driver = spec.arrival.driver
    equivalent_count = target.count_unit == driver or (
        target.count_unit == "sampling_unit"
        and target.sampling_unit == driver
        and all(len(unit_rows(unit, driver)) == 1 for unit in units)
    )
    if not equivalent_count:
        raise AgentGenError("time mixture needs a fixed count in its external driver unit")
    plan = generate_arrivals(spec.arrival)
    if len(plan.times_us) != target.count:
        raise AgentGenError(
            "piecewise realization count conflicts with finite workload target",
            status="violated",
            details={"arrival_count": len(plan.times_us), "target_count": target.count},
        )
    quotas = Counter(plan.labels)
    unconstrained = quotas.pop(None, 0)
    constraints = list(target.constraints)
    for label, count in sorted(quotas.items()):
        constraints.append(
            Constraint(
                feature=spec.composition_field,
                estimator="proportion",
                unit=driver,
                target=[count / target.count, (count + unconstrained) / target.count],
                options={"value": label},
                name=f"scheduled_{driver}_share:{spec.composition_field}:{label}",
            )
        )
    return replace(target, constraints=constraints), plan


def _composition_order(data: CorpusData, driver: str, field: str, entities, labels):
    requests = defaultdict(list)
    for request in data.requests:
        key = request.id if driver == "request" else getattr(request, f"{driver}_id")
        requests[key].append(request)
    pools = defaultdict(deque)
    for index, entity in enumerate(entities):
        values = {
            request.dataset_id if field == "source" else getattr(request, field)
            for request in requests[entity.id]
        }
        if len(values) != 1 or None in values:
            raise AgentGenError(
                "external entity has unknown or mixed composition labels", status="unavailable"
            )
        pools[next(iter(values))].append(index)
    order = []
    for label in labels:
        if label is None:
            order.append(None)
        elif not pools[label]:
            raise AgentGenError(
                "selected population cannot fill generated composition schedule", status="violated"
            )
        else:
            order.append(pools[label].popleft())
    remaining = iter(sorted(index for pool in pools.values() for index in pool))
    return [next(remaining) if index is None else index for index in order]


def merge_data(parts: list[CorpusData]) -> CorpusData:
    tables = (
        "datasets",
        "requests",
        "sessions",
        "turns",
        "events",
        "sequences",
        "edges",
        "contexts",
    )
    combined = {}
    for table in tables:
        entries = {}
        for part in parts:
            for row in getattr(part, table):
                key = row.id if hasattr(row, "id") else canonical_json(row)
                if key in entries and canonical_json(entries[key]) != canonical_json(row):
                    raise AgentGenError(f"conflicting canonical identity in {table}: {key}")
                entries[key] = row
        combined[table] = list(entries.values())
    return CorpusData(**combined)


def _candidates(
    corpora: list[Corpus], spec: WorkloadSpec, target: TargetSpec
) -> tuple[list[SamplingUnit], dict[str, Corpus], dict]:
    units, locations, reports = [], {}, []
    for corpus in corpora:
        total = corpus.manifest["counts"].get("requests", 0)
        if total <= spec.max_metadata_requests:
            counts = corpus.manifest["counts"]
            flat = not any(
                counts.get(t) for t in ("sessions", "turns", "events", "edges", "contexts")
            )
            metadata = (
                corpus
                if flat and corpus.manifest["metadata"].get("ingestion_recipe", {}).get("tokenizer")
                else corpus.load(max_requests=spec.max_metadata_requests, include_payload=False)
            )
            candidates = units_from_data(
                metadata,
                target.sampling_unit,
                filters=spec.filters,
                dependency_policy=spec.dependency_policy,
                window_us=spec.window_us,
                stride_us=spec.stride_us,
            )
            reports.append(
                {
                    "revision": corpus.revision,
                    "scope": "full_population",
                    "requests": total,
                    "eligible_units": len(candidates),
                }
            )
        else:
            if target.sampling_unit != "request":
                raise AgentGenError(
                    "large structured candidate scan needs an explicit bounded Corpus partition",
                    status="unavailable",
                )
            where, params = request_filter_sql(spec.filters)
            seed = int(target.seed) % 2147483647
            sql = f"SELECT id FROM (SELECT id FROM requests WHERE {where}) USING SAMPLE reservoir({spec.candidate_limit} ROWS) REPEATABLE({seed})"
            candidate_ids = [row["id"] for row in corpus.query(sql, params).to_pylist()]
            rows = list(corpus.rows("requests", ids=candidate_ids))
            if any(row["session_id"] or row["turn_id"] or row["event_id"] for row in rows):
                raise AgentGenError(
                    "request reservoir includes structured records; use a dependency-closed partition",
                    status="unavailable",
                )
            candidates = [
                SamplingUnit(row["id"], [request_features(row)], {"sampling_unit": "request"})
                for row in rows
            ]
            reports.append(
                {
                    "revision": corpus.revision,
                    "scope": "deterministic_reservoir",
                    "population_requests": total,
                    "candidate_units": len(candidates),
                    "seed": seed,
                    "read_plan": "reservoir over ID and filter columns; bounded metadata fetch for selected IDs",
                    "algorithm": "DuckDB reservoir; exact selected identities saved",
                    "duckdb_version": duckdb.__version__,
                }
            )
        for unit in candidates:
            if target.sampling_unit in {"window", "group"}:
                unit.metadata["source_unit_local_id"] = unit.id
                unit.id = f"{corpus.revision}:{unit.id}"
            if unit.id in locations:
                raise AgentGenError(
                    "candidate ID collides across input revisions; select one revision explicitly"
                )
            locations[unit.id] = corpus
        units.extend(candidates)
    return (
        units,
        locations,
        {
            "sources": reports,
            "complete_search_population": all(r["scope"] == "full_population" for r in reports),
        },
    )


def apply_transforms(data: CorpusData, transforms: list[dict]) -> CorpusData:
    for entry in transforms:
        options = dict(entry)
        method = options.pop("method")
        if method in {"length_shift", "length_map"}:
            from .calibration import plan_lengths

            data = plan_lengths(data, entry)
        elif method == "time":
            data = time_transform(data, **options)
        elif method == "inject_prefix":
            prefix = Sequence.model_validate(options.pop("prefix"))
            ids = options.pop("request_ids", [r.id for r in data.requests])
            data = inject_prefix(data, ids, prefix, **options)
        elif method == "suffix_resize":
            ids = options.pop("request_ids", [r.id for r in data.requests])
            for rid in ids:
                data = suffix_resize(data, rid, **options)
        elif method == "output_resize":
            ids = options.pop("request_ids", [r.id for r in data.requests])
            for rid in ids:
                data = output_resize(data, rid, **options)
        else:
            raise AgentGenError(f"unknown transform {method}")
        check = validate_data(data)
        if check.errors:
            raise AgentGenError(
                f"transform {method} violated structure", details=check.model_dump()
            )
    return data


def _prepare_candidates(spec: WorkloadSpec, exclude_requests: set[str] | None = None):
    """Build exactly the same metadata population for planning and finite selection."""
    if spec.schema_version != "1.0":
        raise AgentGenError("unsupported workload spec version")
    target = TargetSpec.from_dict(spec.target)
    if spec.sampling_method == "stratified" and set(spec.stratification or {}) != {
        "field",
        "quotas",
    }:
        raise AgentGenError("stratified sampling requires field and quotas")
    if spec.length_policy != "retain_source_semantics":
        raise AgentGenError(
            "explicit retokenization must precede generation; unknown length policy"
        )
    corpora = [Corpus(path) for path in spec.sources]
    units, locations, scope = _candidates(corpora, spec, target)
    if spec.preserve:
        target = preserve_distribution(target, units, spec.preserve, scope)
    if exclude_requests:
        before = len(units)
        units = [u for u in units if all(r["id"] not in exclude_requests for r in u.records)]
        scope.update(
            removed_overlapping_units=before - len(units),
            complete_search_population=False,
            exclusion="source requests already used in this sweep",
        )
    synthetic = spec.prefix_design or any(
        t["method"] in {"length_shift", "length_map"} for t in spec.transforms
    )
    if synthetic and (
        spec.execution.context_policy != "fixed_input"
        or spec.execution.output_policy != "fixed_length_for_reference_simulation"
        or "content_replay" in spec.execution.profiles
    ):
        raise AgentGenError("synthetic design requires fixed-input reference simulation")
    if spec.selection_space == "planned":
        scope["source_support"] = support(units)
        units = project_candidates(units, spec.transforms)
        scope["planned_support"] = support(units)
    target, composition_plan = _composition_target(spec, target, units)
    if spec.refine:
        scope["refinement"] = prepare_reference(spec, units, scope, corpora)
    return corpora, units, locations, scope, target, composition_plan


def construct(
    spec: WorkloadSpec | dict,
    output: str | Path,
    *,
    dry_run: bool = False,
    frozen: dict[str, int] | None = None,
    exclude_requests: set[str] | None = None,
) -> dict:
    spec = WorkloadSpec.model_validate(spec) if isinstance(spec, dict) else spec
    if spec.refine and frozen is not None:
        raise AgentGenError("cannot refine a frozen selection")
    corpora, units, locations, scope, target, composition_plan = _prepare_candidates(
        spec, exclude_requests
    )
    if dry_run:
        return {
            "status": "planned",
            "spec": spec.model_dump(mode="json"),
            "candidate_scope": scope,
            "units": len(units),
            "effective_target": target.to_dict(),
            "payload_loaded": False,
        }
    if frozen is not None:
        chosen = validate_selection(units, frozen, target)
        chosen.diagnostics["method"] = "fixed_source_counts"
    elif spec.sampling_method == "constrained":
        chosen = solve(units, target)
    elif spec.sampling_method == "random":
        chosen = random_sample(units, target)
    else:
        chosen = stratified_sample(units, target, **(spec.stratification or {}))
    objectives = None
    if spec.refine and chosen.status == "satisfied":
        chosen, objectives = refine_selection(units, target, chosen, spec.refine)
    if (
        spec.transforms
        and spec.selection_space == "source"
        and chosen.status == "proven_infeasible"
    ):
        chosen.status = "search_exhausted"
        chosen.diagnostics["infeasibility_scope"] = "source only; transformed feasibility unknown"
    elif not scope["complete_search_population"] and chosen.status == "proven_infeasible":
        chosen.status = "search_exhausted"
        chosen.diagnostics["infeasibility_scope"] = (
            "bounded candidate pool only; whole-corpus feasibility unknown"
        )
    report = {
        "status": chosen.status,
        "selection_result": chosen.to_dict(),
        "candidate_scope": scope,
    }
    diagnostic_path = Path(f"{Path(output)}.report.json")
    if not chosen.counts or (chosen.status != "satisfied" and not spec.allow_approximate):
        write_report(report, diagnostic_path)
        return report
    lookup = {unit.id: unit for unit in units}
    parts, occurrences = [], []
    selected_by_corpus = {}
    for uid, copies in chosen.counts.items():
        if copies > 0:
            selected_by_corpus.setdefault(locations[uid].path, set()).update(
                row["id"] for row in lookup[uid].records
            )
    loaded = {
        corpus.path: load_selected(corpus, sorted(selected_by_corpus[corpus.path]))
        for corpus in corpora
        if corpus.path in selected_by_corpus
    }
    for uid, copies in sorted(chosen.counts.items()):
        if copies <= 0:
            continue
        unit = lookup[uid]
        ids = [row["id"] for row in unit.records]
        source_data = subset_data(loaded[locations[uid].path], set(ids))
        for index in range(copies):
            occurrence = f"{target.seed}:{uid}:{index}"
            part = clone(source_data, occurrence, **spec.clone_policies)
            parts.append(part)
            occurrences.append(
                {
                    "id": occurrence,
                    "source_unit_id": unit.metadata.get("source_unit_local_id", uid),
                    "source_candidate_id": uid,
                    "source_request_ids": [r.metadata["canonical_id"] for r in part.requests],
                    "copy_index": index,
                    "source_revision": locations[uid].revision,
                    "request_ids": [r.id for r in part.requests],
                    "clone_policies": spec.clone_policies,
                }
            )
    base = merge_data(parts)
    data = apply_transforms(base, spec.transforms)
    if spec.prefix_design:
        data, report["prefix_plan"] = synthesize_prefix(data, spec.prefix_design)
    final_validation = validate_workload(data, target, occurrences)
    if spec.prefix_design:
        check_prefix(data, spec.prefix_design, final_validation)
        if final_validation["prefix_design"]["status"] != "satisfied":
            report.update(
                status="search_exhausted",
                final_validation=final_validation,
                reason="symbolic prefix targets missed on this finite selection",
            )
            write_report(report, diagnostic_path)
            return report
    final_status = final_validation["status"]
    check = validate_data(data, spec.execution)
    if check.errors:
        report.update(status="violated", structure=check.model_dump())
        write_report(report, diagnostic_path)
        return report
    driver = spec.arrival.driver
    entities = driver_entities(data, driver)
    arrival_values = spec.arrival.model_dump()
    if arrival_values["count"] is not None and arrival_values["count"] != len(entities):
        raise AgentGenError("arrival count conflicts with selected driver population")
    if arrival_values["process"] != "piecewise":
        arrival_values["count"] = len(entities)
    if arrival_values["process"] == "recorded" and not arrival_values["recorded_us"]:
        field = "observed_arrival_us" if driver == "request" else "observed_start_us"
        recorded = [getattr(entity, field) for entity in entities]
        if any(t is None for t in recorded):
            raise AgentGenError(
                "recorded arrival missing for selected driver", status="unavailable"
            )
        if driver == "request":
            check_recorded_requests(entities)
        arrival_values["recorded_us"] = recorded
        if len(corpora) > 1 and arrival_values["alignment"] == "preserve":
            raise AgentGenError("multi-source recorded clocks require explicit alignment")
    plan = composition_plan or generate_arrivals(arrival_values)
    if len(plan.times_us) != len(entities):
        raise AgentGenError(
            "arrival process did not produce one start per selected entity; change horizon/count explicitly",
            status="violated",
        )
    order = (
        plan.source_indices if spec.arrival.process == "recorded" else list(range(len(entities)))
    )
    if composition_plan is not None:
        order = _composition_order(data, driver, spec.composition_field, entities, plan.labels)
    starts = {entities[index].id: time for index, time in zip(order, plan.times_us, strict=True)}
    if objectives is not None:
        verify_refinement(data, starts, objectives, chosen.diagnostics["refinement"])
        report["selection_result"] = chosen.to_dict()
    final_validation["structure"] = check.model_dump()
    report.update(
        status=final_status,
        final_validation=final_validation,
        arrival=plan.model_dump(),
        drift=compare(base, data),
        actual=analyze(data, starts=starts, arrival_driver=driver),
    )
    if final_status == "satisfied" or spec.allow_approximate:
        candidate_requests = defaultdict(set)
        for unit in units:
            candidate_requests[locations[unit.id].revision].update(
                row["id"] for row in unit.records
            )
        artifact = Artifact.write(
            output,
            data,
            sources=corpora,
            kind=spec.kind,
            profile=spec.execution,
            starts=starts,
            selection=occurrences,
            plan={
                "spec": spec.model_dump(mode="json"),
                "effective_target": target.to_dict(),
                "candidate_pool": {
                    "version": "1",
                    "scope": scope,
                    "unit_count": len(units),
                    "sources": [
                        {
                            "revision": corpus.revision,
                            "path": str(corpus.path),
                            "request_ids": sorted(candidate_requests[corpus.revision]),
                        }
                        for corpus in corpora
                    ],
                },
                "selection_solver": chosen.diagnostics,
                "arrival": {
                    **arrival_values,
                    "realized": plan.model_dump(),
                    "entity_order": [entities[index].id for index in order],
                },
            },
            validation=final_validation,
            allow_approximate=spec.allow_approximate,
        )
        report.update(artifact=str(artifact.path), semantic_hash=artifact.manifest["semantic_hash"])
    write_report(report, diagnostic_path)
    return report


def _family_spec(base: dict, point: dict) -> dict:
    """Apply optional, non-overlapping paths without mutating other scenarios."""
    if not isinstance(point, dict):
        raise AgentGenError("family point must be a mapping")
    current = deepcopy(base)
    for path, value in point.items():
        if not isinstance(path, str) or not all(path.split(".")):
            raise AgentGenError("family point requires nonempty dotted paths")
        cursor = current
        *parents, key = path.split(".")
        for depth, parent in enumerate(parents, start=1):
            if ".".join(parents[:depth]) in point:
                raise AgentGenError(f"overlapping family paths at {path}")
            cursor = cursor.setdefault(parent, {})
            if not isinstance(cursor, dict):
                raise AgentGenError(f"invalid family path {path}")
        cursor[key] = deepcopy(value)
    return current


def family(base: WorkloadSpec | dict, points: list[dict], output: str | Path) -> dict:
    """Explicit finite scenario points, never an assumed production distribution."""
    if not isinstance(points, list) or not points:
        raise AgentGenError("family requires a nonempty list of points")
    values = base.model_dump(mode="json") if isinstance(base, WorkloadSpec) else base
    if not isinstance(values, dict):
        raise AgentGenError("family base must be a workload mapping")
    root = Path(output)
    if root.exists():
        raise AgentGenError("family output already exists")
    root.mkdir(parents=True)
    results = []
    for index, point in enumerate(points):
        try:
            current = _family_spec(values, point)
            result = construct(current, root / f"point-{index:04d}")
        except AgentGenError as exc:
            result = exc.as_dict()
        except (ValueError, OSError) as exc:
            status = "unavailable" if isinstance(exc, OSError) else "invalid_spec"
            result = {"status": status, "message": str(exc)}
        results.append({"index": index, "intended_point": point, "result": result})
    summary = {
        "status": "satisfied"
        if all(r["result"]["status"] == "satisfied" for r in results)
        else "partial",
        "interpretation": "explicit experimental scenarios; no production probability assigned",
        "points": results,
    }
    write_report(summary, root / "family.json")
    return summary

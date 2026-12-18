"""Recompute finite targets from final request instances and saved source lineage."""

from collections import Counter, defaultdict
from dataclasses import replace

from .sampling import validate_selection
from .schema import CorpusData, request_features
from .targets import SamplingUnit, TargetSpec


def validate_workload(data: CorpusData, target: TargetSpec | dict, selection: list[dict]) -> dict:
    target = TargetSpec.from_dict(target) if isinstance(target, dict) else target
    grouped = defaultdict(list)
    for request in data.requests:
        grouped[request.metadata.get("occurrence_id")].append(request_features(request))
    declared_ids = [entry["id"] for entry in selection]
    errors = []
    if len(set(declared_ids)) != len(declared_ids):
        errors.append("duplicate_occurrence_id")
    if set(grouped) != set(declared_ids):
        errors.append("request_occurrence_coverage")
    actual_units, source_units, source_counts = [], {}, Counter()
    canonical_sessions = {
        entity.id: entity.metadata.get("canonical_id") for entity in data.sessions
    }
    canonical_turns = {entity.id: entity.metadata.get("canonical_id") for entity in data.turns}
    for entry in selection:
        rows = grouped.get(entry["id"], [])
        if not rows or {r["id"] for r in rows} != set(entry["request_ids"]):
            errors.append("occurrence_request_membership")
        actual_units.append(
            SamplingUnit(entry["id"], rows, {"sampling_unit": target.sampling_unit})
        )
        source_id = entry["source_unit_id"]
        canonical_requests = {row.get("metadata", {}).get("canonical_id") for row in rows}
        if None in canonical_requests or canonical_requests != set(entry["source_request_ids"]):
            errors.append("source_request_lineage")
        source_grain_members = {
            "request": canonical_requests,
            "session": {canonical_sessions.get(row.get("session_id")) for row in rows},
            "turn": {canonical_turns.get(row.get("turn_id")) for row in rows},
            "group": {row.get("group_id") for row in rows},
        }.get(target.sampling_unit)
        if source_grain_members is not None and source_id not in source_grain_members:
            errors.append("source_unit_lineage")
        diversity_id = (
            f"{entry.get('source_revision')}:{source_id}"
            if target.sampling_unit in {"window", "group"}
            else source_id
        )
        source_rows = [{"id": identity} for identity in entry["source_request_ids"]]
        if diversity_id in source_units and source_units[diversity_id].records != source_rows:
            errors.append("inconsistent_source_unit_membership")
        source_units[diversity_id] = SamplingUnit(diversity_id, source_rows)
        source_counts[diversity_id] += 1
    # Instances carry transformed values. Diversity still counts original units,
    # so cloning never makes a source sample appear more diverse.
    actual_spec = replace(
        target,
        with_replacement=False,
        max_copies=None,
        min_unique=None,
        max_duplicate_fraction=None,
        max_weight=None,
        ess_floor=None,
    )
    finite = validate_selection(actual_units, {u.id: 1 for u in actual_units}, actual_spec)
    if selection:
        diversity_spec = replace(
            target, count=len(selection), count_unit="sampling_unit", constraints=[]
        )
        diversity = validate_selection(list(source_units.values()), source_counts, diversity_spec)
        diversity_result = diversity.to_dict()
        errors.extend(diversity.diagnostics.get("errors", []))
    else:
        diversity_result = {"status": "violated", "diagnostics": {"errors": ["empty_selection"]}}
        errors.append("empty_selection")
    errors.extend(finite.diagnostics.get("errors", []))
    return {
        "status": "satisfied" if finite.status == "satisfied" and not errors else "violated",
        "constraints": [r.to_dict() for r in finite.constraint_results],
        "finite_selection": finite.diagnostics,
        "source_diversity": diversity_result,
        "errors": sorted(set(errors)),
        "scope": "recomputed from final request instances",
    }

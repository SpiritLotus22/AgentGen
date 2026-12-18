"""Versioned streaming interchange and an explicit AIPerf open-loop projection.

Export does not run a model or promise measured token lengths/cache hits. The
AIPerf validation script is separate so the canonical reader has no AIPerf
dependency.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from ._bundle import _digest, _publish, _staging, _write_rows, read_manifest, verify_file
from .arrival import MAX_TIME_US, driver_entities
from .artifact import Artifact, _validate_arrival, _validate_targets, resolve_arrival_driver
from .errors import AgentGenError
from .initial_state import freeze_initial_state, validate_initial_state
from .prefix import block_key, validate_block_relations
from .schema import ENTITY_TYPES, SCHEMA_VERSION, CorpusData, ExecutionProfile, canonical_json
from .validation import validate_data

AIPERF_COMMIT = "87293a5596e5d6c8528c989afbe667687d3ec78f"
AIPERF_VERSION = "0.14.0"
CANONICAL_FORMAT = "agentgen-stream-1"


def _wait_policy(driver: str) -> str:
    return "no_additive_wait" if driver == "request" else "consumer_applies_graph_once"


def _prepare(
    value,
    starts,
    profile,
    arrival_driver=None,
    *,
    validate_initialization=True,
):
    if isinstance(value, (str, Path)):
        value = Artifact(value)
    if isinstance(value, Artifact):
        data = value.load()
        starts = value.manifest["starts"] if starts is None else starts
        profile = value.manifest["profile"] if profile is None else profile
        arrival_driver = arrival_driver or resolve_arrival_driver(value.manifest.get("plan"))
        origin = {
            "artifact_manifest_hash": value.manifest["manifest_hash"],
            "artifact_semantic_hash": value.manifest["semantic_hash"],
            "construction": {
                key: value.manifest.get(key)
                for key in ("plan", "selection", "validation", "structure_validation")
            },
        }
    elif isinstance(value, CorpusData):
        data, origin = value, {"data_semantic_hash": _digest(value)}
    else:
        raise AgentGenError("export requires an Artifact or CorpusData")
    supplied_profile = profile is not None
    profile = ExecutionProfile.model_validate(profile or {})
    driver = arrival_driver or "request"
    _check_export_data(data, starts, profile if supplied_profile else None, driver)
    if validate_initialization:
        validate_initial_state(data, profile.initial_state, policy=driver, allow_unresolved=True)
    return data, starts, profile, driver, origin


def _check_export_data(data, starts, profile, driver):
    entities = driver_entities(data, driver)
    if starts is None or set(starts) != {r.id for r in entities}:
        raise AgentGenError(
            "explicit starts must exactly cover arrival driver entities", status="unavailable"
        )
    if any(type(t) is not int or not 0 <= t <= MAX_TIME_US for t in starts.values()):
        raise AgentGenError("starts must be nonnegative integer microseconds")
    check = validate_data(data, profile)
    if check.errors:
        reasons = "; ".join(error["detail"] for error in check.errors)
        raise AgentGenError(
            f"export input violates canonical invariants: {reasons}", details=check.model_dump()
        )
    if any(
        s.payload_ref is not None
        and all(getattr(s, f) is None for f in ("tokens", "text", "messages", "blocks"))
        for s in data.sequences
    ):
        raise AgentGenError("export requires resolved sequence payloads", status="unavailable")
    return check


def _source_licenses(data):
    return [
        {
            "id": d.id,
            "revision": d.revision,
            "checksum": d.checksum,
            "source_url": d.source_url,
            "license": d.license,
            "redistribution_allowed": d.redistribution_allowed,
            "restrictions": d.restrictions,
        }
        for d in data.datasets
    ]


def export_canonical(
    artifact_or_data, destination, *, starts=None, profile=None, arrival_driver=None
):
    """Write a self-contained, portable JSONL bundle, preserving every IR table.

    Consumers can stream individual tables without Python/Parquet. This portable
    form requires the same redistribution permission as a portable Artifact.
    """
    profile_checked = profile is not None or not isinstance(artifact_or_data, CorpusData)
    data, starts, profile, driver, origin = _prepare(
        artifact_or_data, starts, profile, arrival_driver
    )
    if "construction" in origin:
        _check_saved_timing(data, starts, driver, origin["construction"]["plan"])
    profile = profile.model_copy(deep=True)
    profile.initial_state = freeze_initial_state(data, profile.initial_state, policy=driver)
    denied = [d.id for d in data.datasets if not d.redistribution_allowed]
    if denied:
        raise AgentGenError(
            "canonical portable redistribution not authorized",
            status="unavailable",
            details={"datasets": denied},
        )
    path, staging = _staging(destination)
    files = {
        table: _write_rows(
            staging,
            table,
            (
                e.model_dump(mode="json")
                for e in sorted(
                    getattr(data, table),
                    key=lambda e: e.id if hasattr(e, "id") else canonical_json(e),
                )
            ),
        )
        for table in ENTITY_TYPES
    }
    files["arrivals"] = _write_rows(
        staging,
        "arrivals",
        (
            {"entity_kind": driver, "entity_id": ident, "start_us": starts[ident]}
            for ident in sorted(starts)
        ),
    )
    manifest = {
        "format": CANONICAL_FORMAT,
        "schema_version": SCHEMA_VERSION,
        "target": {
            "name": "canonical",
            "version": "1",
            "capabilities": [
                "request",
                "sequence",
                "session",
                "turn",
                "event_dag",
                "context",
                "scoped_prefix",
                "integer_microseconds",
            ],
        },
        "origin": origin,
        "source_licenses": _source_licenses(data),
        "timing": {
            "driver": driver,
            "session_order": [session.id for session in data.sessions],
            "mode": "external_starts",
            "unit": "microseconds",
            "internal_wait_policy": _wait_policy(driver),
        },
        "profile": profile.model_dump(mode="json"),
        "output_policy": profile.output_policy,
        "tokenizer": profile.tokenizer,
        "template": profile.template,
        "preserved": [*ENTITY_TYPES, "arrivals", "field_provenance"],
        "dropped": [],
        "converted": ["canonical entities to UTF-8 JSONL"],
        "inferred": [],
        "validation": {
            "status": "satisfied",
            "scope": "canonical structure and declared execution profile; no external engine execution"
            if profile_checked
            else "canonical structure only; no executable profile verified",
            "profile_checked": profile_checked,
        },
        "files": files,
    }
    return _publish(path, staging, manifest)


def _read_manifest(path, expected=CANONICAL_FORMAT):
    """Verify one export for either the canonical reader or the AIPerf parser."""
    folder = Path(path)
    manifest = read_manifest(folder, expected)
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise AgentGenError("export schema version mismatch")
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise AgentGenError("missing export file metadata")
    if expected == CANONICAL_FORMAT:
        _validate_canonical_metadata(manifest.get("timing"), files)
    elif not {"requests", "mapping"} <= files.keys():
        raise AgentGenError("incomplete AIPerf export")
    seen = set()
    for record in files.values():
        item = verify_file(folder, record)
        if item in seen:
            raise AgentGenError("duplicate export file path")
        seen.add(item)
    return manifest


def _validate_canonical_metadata(timing, files):
    if (
        not isinstance(timing, dict)
        or timing.get("driver") not in ("request", "session", "turn")
        or timing.get("unit") != "microseconds"
        or timing.get("mode") != "external_starts"
        or timing.get("internal_wait_policy") != _wait_policy(timing["driver"])
    ):
        raise AgentGenError("invalid canonical timing")
    if set(files) != set(ENTITY_TYPES) | {"arrivals"}:
        raise AgentGenError("invalid canonical table set")
    if not all(isinstance(value, dict) for value in files.values()):
        raise AgentGenError("invalid canonical file metadata")
    if files["arrivals"].get("rows") != files[timing["driver"] + "s"].get("rows"):
        raise AgentGenError("canonical arrival count disagrees with driver population")


def read_canonical_table(path, table) -> Iterator[dict]:
    """Verify the entire bundle, then stream one table in canonical ID order."""
    if table not in ENTITY_TYPES and table != "arrivals":
        raise AgentGenError("unknown canonical table")
    yield from _iter_canonical_table(path, table, _read_manifest(path))


def _iter_canonical_table(path, table, manifest) -> Iterator[dict]:
    """Read one table within the lifetime of a single verified bundle read."""
    record = manifest["files"][table]
    count = 0
    previous = None
    with (Path(path) / record["path"]).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if table in ENTITY_TYPES:
                row = ENTITY_TYPES[table].model_validate(row).model_dump(mode="json")
                ident = row["id"] if "id" in row else canonical_json(row)
            else:
                if (
                    not isinstance(row, dict)
                    or not isinstance(row.get("entity_id"), str)
                    or row.get("entity_kind") != manifest["timing"]["driver"]
                    or type(row.get("start_us")) is not int
                    or not 0 <= row["start_us"] <= MAX_TIME_US
                ):
                    raise AgentGenError("invalid canonical arrival")
                ident = row["entity_id"]
            if previous is not None and (
                ident < previous or (ident == previous and ("id" in row or table == "arrivals"))
            ):
                raise AgentGenError("canonical rows must have unique sorted IDs")
            previous = ident
            count += 1
            yield row
    if count != record["rows"]:
        raise AgentGenError("canonical row count mismatch")


def read_canonical_requests(path) -> Iterator[dict]:
    """Stream {request, external_start_us}; session/turn arrivals stay separate.

    No observed duration, completion time or tool wait is added to arrivals here.
    """
    manifest = _read_manifest(path)
    arrivals = (
        _iter_canonical_table(path, "arrivals", manifest)
        if manifest["timing"]["driver"] == "request"
        else None
    )
    for row in _iter_canonical_table(path, "requests", manifest):
        start = None
        if arrivals is not None:
            arrival = next(arrivals, None)
            if arrival is None or arrival["entity_id"] != row["id"]:
                raise AgentGenError("request/arrival IDs do not match")
            start = arrival["start_us"]
        yield {"request": row, "external_start_us": start}
    if arrivals is not None and next(arrivals, None) is not None:
        raise AgentGenError("unexpected extra arrival")


@dataclass
class CanonicalBundle:
    """One materialized read, including its independently recomputed checks."""

    manifest: dict
    data: CorpusData
    starts: dict[str, int]
    profile: ExecutionProfile
    validation: dict

    @property
    def driver(self) -> str:
        return self.manifest["timing"]["driver"]


def _check_saved_timing(data, starts, driver, plan):
    if driver != resolve_arrival_driver(plan):
        raise AgentGenError("canonical timing driver differs from the construction plan")
    _validate_arrival(data, plan, starts)


def _check_construction(origin, data, starts, driver, checked):
    no_target = {"status": "not_applicable", "scope": "no statistical target specified"}
    if not isinstance(origin, dict):
        raise AgentGenError("missing canonical origin")
    if set(origin) == {"data_semantic_hash"}:
        return no_target
    saved = origin.get("construction")
    if (
        not checked
        or not isinstance(saved, dict)
        or not isinstance(saved.get("plan"), dict)
        or not isinstance(saved.get("selection"), list)
        or not isinstance(saved.get("validation"), dict)
    ):
        raise AgentGenError("missing or invalid canonical construction metadata")
    plan, selection = saved["plan"], saved["selection"]
    try:
        _check_saved_timing(data, starts, driver, plan)
        targets = _validate_targets(data, plan, selection, no_target)
    except (TypeError, KeyError, AttributeError, IndexError) as exc:
        raise AgentGenError("invalid canonical construction plan or selection") from exc
    if targets["status"] == "not_applicable":
        if saved["validation"].get("constraints") or "finite_selection" in saved["validation"]:
            raise AgentGenError("missing canonical target for saved finite validation")
    elif saved["validation"].get("status") == "satisfied" and targets["status"] != "satisfied":
        raise AgentGenError(
            "canonical requests no longer satisfy the original/effective targets",
            status=targets["status"],
            details=targets,
        )
    return targets


def open_canonical(path) -> CanonicalBundle:
    """Read a bounded bundle without consulting any source or original Artifact."""
    manifest = _read_manifest(path)
    data = CorpusData(
        **{table: list(_iter_canonical_table(path, table, manifest)) for table in ENTITY_TYPES}
    )
    session_order = manifest["timing"].get("session_order")
    if "session_order" in manifest["timing"]:
        sessions = {session.id: session for session in data.sessions}
        if (
            not isinstance(session_order, list)
            or any(not isinstance(identity, str) for identity in session_order)
            or len(session_order) != len(sessions)
            or set(session_order) != set(sessions)
        ):
            raise AgentGenError("canonical session_order must list each session exactly once")
        data.sessions = [sessions[identity] for identity in session_order]
    starts = {
        r["entity_id"]: r["start_us"] for r in _iter_canonical_table(path, "arrivals", manifest)
    }
    driver = manifest["timing"]["driver"]
    profile = ExecutionProfile.model_validate(manifest.get("profile"))
    validate_initial_state(data, profile.initial_state, policy=driver)
    if not isinstance(manifest.get("validation"), dict):
        raise AgentGenError("missing canonical validation metadata")
    checked = manifest["validation"].get("profile_checked", True)
    if not isinstance(checked, bool):
        raise AgentGenError("canonical profile_checked must be boolean")
    if not checked and profile.model_dump(mode="json") != ExecutionProfile().model_dump(
        mode="json"
    ):
        raise AgentGenError("normalized canonical cannot declare an unchecked execution profile")
    structure = _check_export_data(data, starts, profile if checked else None, driver)
    for key in ("output_policy", "tokenizer", "template"):
        if key in manifest and manifest[key] != getattr(profile, key):
            raise AgentGenError(f"canonical {key} differs from execution profile")
    targets = _check_construction(manifest.get("origin"), data, starts, driver, checked)
    validation = {
        "status": "satisfied" if targets["status"] == "not_applicable" else targets["status"],
        "profile_checked": checked,
        "integrity": {
            "status": "satisfied",
            "format": CANONICAL_FORMAT,
            "manifest_hash": manifest["manifest_hash"],
            "counts": {name: info["rows"] for name, info in manifest["files"].items()},
        },
        "structure": structure.model_dump(mode="json"),
        "target_validation": targets,
        "scope": "self-contained consistency only; no source authentication or engine execution",
    }
    return CanonicalBundle(manifest, data, starts, profile, validation)


def load_canonical(path) -> tuple[CorpusData, dict[str, int], ExecutionProfile]:
    """Load a bounded bundle for the reference DAG consumer, validating links."""
    bundle = open_canonical(path)
    return bundle.data, bundle.starts, bundle.profile


def validate_canonical(path) -> dict:
    """Verify all tables and re-evaluate the declared finite workload, if any."""
    return open_canonical(path).validation


def _aiperf_binding(origin, mode, block_size, output_policy, rows, mapping):
    """Scope transport IDs to the complete projection without hashing the IDs themselves."""
    return _digest(
        {
            "format": "agentgen-aiperf-binding-1",
            "commit": AIPERF_COMMIT,
            "origin": origin,
            "mode": mode,
            "block_size": block_size,
            "output_policy": output_policy,
            "records": [
                _digest(
                    [
                        {k: v for k, v in row.items() if k != "session_id"},
                        {k: v for k, v in link.items() if k != "transport_session_id"},
                    ]
                )
                for row, link in zip(rows, mapping, strict=True)
            ],
        }
    )


def export_aiperf(
    artifact_or_data,
    destination,
    *,
    starts=None,
    profile=None,
    mode="length",
    allow_lossy=False,
    output_policy="live_generation",
    block_size=None,
    bind_results=False,
):
    """Export the pinned AIPerf MooncakeTrace request/open-loop projection.

    For graph/session workloads, supply a complete explicit request schedule and
    allow_lossy=True. Historical duration is never used to invent this schedule.
    Only live_generation/approximate are accepted: output_length becomes a token
    budget, not a backend guarantee of fixed generated length.
    """
    if mode not in {"length", "prefix"}:
        raise AgentGenError("AIPerf mode must be length or prefix")
    if output_policy not in {"live_generation", "approximate"}:
        raise AgentGenError(
            "AIPerf fixed output length requires separately verified backend support",
            status="unavailable",
        )
    # An explicit request schedule is necessary even for a deliberately lossy
    # projection of an Artifact whose original driver was session or turn.
    data, starts, profile, _driver, origin = _prepare(
        artifact_or_data, starts, profile, "request", validate_initialization=False
    )
    if not data.requests:
        raise AgentGenError("AIPerf export requires requests")
    losses = []
    if profile.initial_state is not None:
        losses.append(
            "initialization recipe and measurement phases require a separate consumer; AIPerf projection does not apply them"
        )
    if data.sessions or data.turns or data.events or data.edges or data.contexts:
        losses.append(
            "session/turn/event dependency, waits, barriers and context inheritance are projected to explicitly scheduled independent requests"
        )
    if profile.context_policy == "live_output":
        losses.append(
            "live-output context inheritance is replaced by fixed independent input lengths"
        )
    if any(
        s.tokens is not None or s.text is not None or s.messages is not None or s.parts is not None
        for s in data.sequences
    ):
        losses.append(
            "source content/composite lineage is replaced by AIPerf synthetic prompt content"
        )
    if mode == "length" and any(s.blocks for s in data.sequences):
        losses.append("source scoped prefix identities are omitted in length mode")
    if any(t % 1000 for t in starts.values()):
        losses.append(
            "sub-millisecond scheduled times are represented numerically but AIPerf documents millisecond scheduling accuracy"
        )
    if losses and not allow_lossy:
        raise AgentGenError(
            "AIPerf projection loses semantics; explicit allow_lossy required",
            status="unavailable",
            details={"dropped": losses},
        )
    sequences = {s.id: s for s in data.sequences}
    selected = []
    hash_ids = {}
    if mode == "prefix":
        for r in data.requests:
            seq = sequences.get(r.input_sequence_id)
            if seq is None or seq.blocks is None or seq.unknown_tail_length:
                raise AgentGenError(
                    "prefix export needs complete scoped blocks; unknown tails require a prior explicit reconstruction",
                    status="unavailable",
                    details={"request_id": r.id},
                )
            selected.append(seq)
        try:
            validate_block_relations(selected, resolver=sequences)
        except ValueError as exc:
            raise AgentGenError(str(exc)) from exc
        if block_size is None:
            block_size = max((b.token_count for s in selected for b in s.blocks), default=0)
        if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
            raise AgentGenError("prefix block_size must be positive")
        for s in selected:
            if any(b.token_count != block_size for b in s.blocks[:-1]) or (
                s.blocks and s.blocks[-1].token_count > block_size
            ):
                raise AgentGenError(
                    "AIPerf supports one block_size with only the final block partial",
                    status="unavailable",
                )
        keys = sorted({block_key(b) for s in selected for b in s.blocks})
        hash_ids = {key: i + 1 for i, key in enumerate(keys)}
    rows, mapping = [], []
    for index, r in enumerate(sorted(data.requests, key=lambda r: (starts[r.id], r.id))):
        lengths, fields = {}, {}
        for side in ("input", "output"):
            planned = getattr(r, f"planned_{side}_length")
            lengths[side] = planned if planned is not None else getattr(r, f"{side}_length")
            fields[side] = f"planned_{side}_length" if planned is not None else f"{side}_length"
        if lengths["input"] is None or lengths["output"] is None:
            raise AgentGenError(
                "AIPerf length export requires explicit input and output lengths",
                status="unavailable",
                details={"request_id": r.id},
            )
        if lengths["input"] <= 0 or lengths["output"] <= 0:
            raise AgentGenError(
                "AIPerf synthetic prompt/generation requires positive lengths; zero is not silently changed",
                status="unavailable",
                details={"request_id": r.id},
            )
        # Floats that fail an exact microsecond round trip are rejected.
        timestamp = starts[r.id] // 1000 if starts[r.id] % 1000 == 0 else starts[r.id] / 1000
        if isinstance(timestamp, float) and round(timestamp * 1000) != starts[r.id]:
            raise AgentGenError("AIPerf timestamp cannot preserve these microseconds")
        transport_id = f"agentgen-request-{index}"
        row = {
            "input_length": lengths["input"],
            "output_length": lengths["output"],
            "timestamp": timestamp,
            "session_id": transport_id,
        }
        if mode == "prefix":
            seq = sequences[r.input_sequence_id]
            if sum(b.token_count for b in seq.blocks) != lengths["input"]:
                raise AgentGenError("prefix block lengths do not match exported input length")
            row["hash_ids"] = [hash_ids[block_key(b)] for b in seq.blocks]
        rows.append(row)
        mapping.append(
            {
                "row": index,
                "request_id": r.id,
                "transport_session_id": transport_id,
                "external_start_us": starts[r.id],
                "length_fields": fields,
                "source_input_length": r.source_input_length,
                "source_output_length": r.source_output_length,
                "input_length_exact": r.input_length_exact,
                "output_length_exact": r.output_length_exact,
                "tokenizer": r.tokenizer,
                "template": r.template,
                "source_session_id": r.session_id,
                "source_event_id": r.event_id,
            }
        )
    if bind_results:
        binding = _aiperf_binding(origin, mode, block_size, output_policy, rows, mapping)
        for i, (row, link) in enumerate(zip(rows, mapping, strict=True)):
            row["session_id"] = link["transport_session_id"] = f"wg-{binding}-{i}"
    path, staging = _staging(destination)
    files = {
        "requests": _write_rows(staging, "requests", rows),
        "mapping": _write_rows(staging, "mapping", mapping),
    }
    if hash_ids:
        files["prefix_mapping"] = _write_rows(
            staging,
            "prefix_mapping",
            (
                {
                    "namespace": k[0],
                    "hash_kind": k[1],
                    "token_count": k[2],
                    "identity": k[3],
                    "aiperf_hash_id": v,
                }
                for k, v in hash_ids.items()
            ),
        )
    manifest = {
        "format": "agentgen-aiperf-1",
        **({"results_binding": binding} if bind_results else {}),
        "schema_version": SCHEMA_VERSION,
        "target": {
            "name": "aiperf",
            "version": AIPERF_VERSION,
            "commit": AIPERF_COMMIT,
            "dataset_type": "mooncake_trace",
            "capabilities": ["request_open_loop", "synthetic_lengths", "scoped_block_projection"],
            "unsupported": ["agentgen_causal_dag", "live_output_context", "fixed_generated_length"],
        },
        "origin": origin,
        "source_licenses": _source_licenses(data),
        "mode": mode,
        "timing": {
            "driver": "request",
            "mode": "fixed_schedule",
            "unit": "milliseconds",
            "declared_scheduling_resolution_us": 1000,
            "delay_emitted": False,
        },
        "source_profile": profile.model_dump(mode="json"),
        "profile": profile.model_copy(
            update={
                "profiles": ["length_open_loop"],
                "output_policy": output_policy,
                "context_policy": "fixed_input",
            }
        ).model_dump(mode="json"),
        "output_policy": output_policy,
        "tokenizer": profile.tokenizer,
        "template": profile.template,
        "block_size": block_size,
        "preserved": [
            "request count",
            "explicit request order and starts",
            "input length target",
            "output token budget",
            "request identity via mapping sidecar",
        ]
        + (["scoped prefix block equivalence within this file"] if mode == "prefix" else []),
        "dropped": losses,
        "converted": [
            "microseconds to milliseconds",
            "each request to one independent AIPerf session",
            "output length to max_tokens budget",
            "lengths to target tokenizer synthetic prompt",
        ]
        + (
            ["namespace/hash kind/granularity/identity to file-scoped integer hash IDs"]
            if mode == "prefix"
            else []
        ),
        "inferred": [],
        "allow_lossy": allow_lossy,
        "field_policy": {
            "target_rows": ["input_length", "output_length", "timestamp", "session_id"]
            + (["hash_ids"] if mode == "prefix" else []),
            "mapping_sidecar": sorted(mapping[0]),
            "not_transferred": [
                "other request annotations/provenance and observed timing",
                "source dataset audit and field dictionary",
                "source sequence content and per-occurrence provenance",
                "execution/context relationships",
            ],
        },
        "limitations": [
            "No runtime cache-hit guarantee",
            "Target tokenizer/template round-trip lengths and exact token prefix require target tokenizer validation",
            "AIPerf scopes generated hash content by input-file hash; identities do not promise cross-file sharing",
            "No inference service was called",
        ],
        "validation": {
            "status": "not_verified",
            "scope": "external parser",
            "command": "python scripts/verify_aiperf.py EXPORT --source aiperf --report REPORT.json",
        },
        "files": files,
    }
    return _publish(path, staging, manifest)

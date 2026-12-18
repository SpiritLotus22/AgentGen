"""Verified reference/portable artifacts with immutable input and actual plans."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

from .arrival import ArrivalSpec, check_recorded_requests, driver_entities
from .corpus import PAYLOAD_FIELDS, Corpus, file_hash
from .errors import AgentGenError
from .initial_state import freeze_initial_state, validate_initial_state
from .schema import SCHEMA_VERSION, CorpusData, ExecutionProfile, canonical_json
from .validation import validate_data


def _hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def resolve_arrival_driver(plan: dict | None) -> str:
    """Use saved arrival, then declared spec, then request; reject contradictory drivers."""
    plan = plan or {}
    arrival = plan.get("arrival", {})
    requested = plan.get("spec", {}).get("arrival", {})
    driver = arrival.get("driver", requested.get("driver", "request"))
    if driver not in {"request", "session", "turn"}:
        raise AgentGenError("unknown arrival driver")
    if requested.get("driver", driver) != driver:
        raise AgentGenError("saved arrival driver differs from requested driver")
    return driver


def _validate_arrival(data: CorpusData, plan: dict, starts: dict[str, int]) -> None:
    """Validate saved realizations without rerunning a version-dependent RNG."""
    arrival = plan.get("arrival", {})
    requested = plan.get("spec", {}).get("arrival", {})
    driver = resolve_arrival_driver(plan)
    entities = driver_entities(data, driver)
    if set(starts) != {entity.id for entity in entities}:
        raise AgentGenError("external starts must exactly cover declared driver entities")
    if any(
        isinstance(t, bool) or not isinstance(t, int) or not 0 <= t < 2**63 for t in starts.values()
    ):
        raise AgentGenError(
            "external starts must be signed-64-bit nonnegative integer microseconds"
        )
    if "retiming" in plan or arrival.get("process") == "retimed":
        from .retiming import verify_retiming

        verify_retiming(data, plan, starts)
        return
    if requested.get("process") == "recorded" and not requested.get("recorded_us"):
        if driver == "request":
            check_recorded_requests(entities)
        field = "observed_arrival_us" if driver == "request" else "observed_start_us"
        observed = {entity.id: getattr(entity, field) for entity in entities}
        if None in observed.values():
            raise AgentGenError(
                "missing recorded arrival for a scheduled entity", status="unavailable"
            )
        base = min(observed.values(), default=0) if requested.get("alignment") == "zero" else 0
        offset = requested.get("start_us", 0) - base
        if any(starts[k] != t + offset for k, t in observed.items()):
            raise AgentGenError("recorded starts disagree with the selected observations")
    realized = arrival.get("realized")
    field = plan.get("spec", {}).get("composition_field")
    if realized is None:
        if field is not None or "entity_order" in arrival:
            raise AgentGenError("composition/order requires an explicit arrival realization")
        return
    times = realized.get("times_us", [])
    labels = realized.get("labels", [])
    order = arrival.get("entity_order", [])
    # Early 1.0 development artifacts saved exact starts/times but no order.
    # With no composition labels the sorted timestamp multiset is sufficient;
    # no source-to-label association is inferred from this compatibility path.
    if "entity_order" not in arrival and field is None and all(label is None for label in labels):
        order = sorted(starts, key=lambda identity: (starts[identity], identity))
    if len(order) != len(starts) or len(set(order)) != len(order) or set(order) != set(starts):
        raise AgentGenError("arrival entity_order must cover each external entity exactly once")
    if len(times) != len(order) or len(labels) != len(order):
        raise AgentGenError("arrival realization times/labels must match entity_order")
    if any(isinstance(t, bool) or not isinstance(t, int) or not 0 <= t < 2**63 for t in times):
        raise AgentGenError("invalid realized arrival timestamp")
    if times != sorted(times) or any(
        starts[identity] != t for identity, t in zip(order, times, strict=True)
    ):
        raise AgentGenError("external starts disagree with the saved arrival realization")
    if field is None:
        if any(label is not None for label in labels):
            raise AgentGenError("arrival composition labels require a declared composition_field")
        return
    if field not in {"source", "task", "model", "domain", "workflow", "harness", "thinking_mode"}:
        raise AgentGenError("unsupported arrival composition field")
    specification = ArrivalSpec.model_validate(requested)
    if specification.process != "piecewise":
        raise AgentGenError("time-dependent composition requires piecewise arrivals")
    records = defaultdict(list)
    for request in data.requests:
        identity = request.id if driver == "request" else getattr(request, f"{driver}_id")
        records[identity].append(request)
    for identity, t, label in zip(order, times, labels, strict=True):
        offset = t - specification.start_us
        segments = [
            segment
            for segment in specification.segments
            if segment.start_us <= offset < segment.end_us
        ]
        if (
            len(segments) != 1
            or segments[0].rate == 0
            or (specification.horizon_us is not None and offset >= specification.horizon_us)
        ):
            raise AgentGenError("realized arrival lies outside positive-intensity segment support")
        mixture = segments[0].mixture
        if not mixture:
            if label is not None:
                raise AgentGenError("unlabelled arrival segment acquired a composition label")
            continue
        if label is None or mixture.get(label, 0) <= 0:
            raise AgentGenError("realized label lies outside the declared segment mixture")
        values = {
            request.dataset_id if field == "source" else getattr(request, field)
            for request in records[identity]
        }
        if values != {label}:
            raise AgentGenError("external entity does not match its realized composition label")


def _validate_targets(data: CorpusData, plan: dict, selection: list[dict], fallback: dict) -> dict:
    from .workload_validation import validate_workload

    original = plan.get("spec", {}).get("target")
    effective = plan.get("effective_target")
    if original is None and effective is None:
        return dict(fallback)
    result = validate_workload(data, original if original is not None else effective, selection)
    if original is not None and effective is not None and original != effective:
        added = validate_workload(data, effective, selection)
        result["effective_target_validation"] = added
        if added["status"] != "satisfied":
            result["status"] = added["status"]
    if prefix := plan.get("spec", {}).get("prefix_design"):
        from .prefix_design import PrefixDesign, check_prefix

        check_prefix(data, PrefixDesign.model_validate(prefix), result)
    return result


class Artifact:
    """A finite workload. Runtime telemetry is deliberately outside this object."""

    def __init__(self, path: str | Path, *, verify: bool = True):
        self.path = Path(path).resolve()
        try:
            self.manifest = json.loads((self.path / "manifest.json").read_text())
        except (ValueError, OSError) as exc:
            raise AgentGenError(f"cannot load artifact: {exc}", status="unavailable") from exc
        if (
            self.manifest.get("schema_version") != SCHEMA_VERSION
            or self.manifest.get("format") != "agentgen-artifact-1"
        ):
            raise AgentGenError("unsupported artifact version")
        check = dict(self.manifest)
        expected = check.pop("manifest_hash", None)
        if _hash(check) != expected:
            raise AgentGenError("artifact manifest checksum mismatch")
        if verify:
            self.verify()

    @classmethod
    def write(
        cls,
        path: str | Path,
        data: CorpusData,
        *,
        kind: str = "reference",
        sources: list[Corpus] | None = None,
        plan: dict | None = None,
        starts: dict[str, int] | None = None,
        profile: ExecutionProfile | None = None,
        selection: list[dict] | None = None,
        validation: dict | None = None,
        allow_approximate: bool = False,
    ) -> Artifact:
        if kind not in {"reference", "portable"}:
            raise AgentGenError("artifact kind must be reference or portable")
        profile = profile or ExecutionProfile()
        if any(
            s.payload_ref is not None and all(getattr(s, field) is None for field in PAYLOAD_FIELDS)
            for s in data.sequences
        ):
            raise AgentGenError(
                "unresolved sequence payload reference; load payload before artifact construction",
                status="unavailable",
            )
        starts = starts or {}
        _validate_arrival(data, plan or {}, starts)
        driver = resolve_arrival_driver(plan)
        profile = profile.model_copy(deep=True)
        profile.initial_state = freeze_initial_state(data, profile.initial_state, policy=driver)
        structural = validate_data(data, profile)
        if structural.errors:
            raise AgentGenError(
                "artifact structure/profile validation failed", details=structural.model_dump()
            )
        validation = validation or {
            "status": "satisfied",
            "constraints": [],
            "scope": "no statistical target specified",
        }
        validation = _validate_targets(data, plan or {}, selection or [], validation)
        if validation.get("status") != "satisfied" and not allow_approximate:
            raise AgentGenError(
                "hard constraints not satisfied; approximate export requires explicit permission",
                status=validation.get("status", "violated"),
                details=validation,
            )
        data = data.model_copy(deep=True)
        if kind == "portable":
            unauthorized = {d.id for d in data.datasets if not d.redistribution_allowed}
            if unauthorized:
                raise AgentGenError(
                    "portable redistribution not authorized for dataset(s)",
                    status="unavailable",
                    details={"datasets": sorted(unauthorized)},
                )
        path = Path(path).resolve()
        if path.exists():
            raise AgentGenError("artifact path already exists; immutable output")
        path.parent.mkdir(parents=True, exist_ok=True)
        staging = path.parent / f".{path.name}.partial-{uuid.uuid4().hex}"
        staging.mkdir()
        sources = sources or []
        source_manifest = []
        candidates: dict[str, list[tuple[int, dict]]] = {}
        if kind == "reference":
            originals = {s.metadata.get("canonical_id", s.id) for s in data.sequences}
            for index, corpus in enumerate(sources):
                corpus.verify()
                source_manifest.append(
                    {
                        "path": str(corpus.path),
                        "revision": corpus.revision,
                        "manifest_sha256": file_hash(corpus.path / "manifest.json"),
                    }
                )
                for seq in corpus.rows("sequences", ids=sorted(originals), include_payload=True):
                    candidates.setdefault(seq["id"], []).append((index, seq))
        values = data.model_dump(mode="json")
        links: dict[str, dict] = {}
        blobs: dict[str, dict] = {}
        for seq in values["sequences"]:
            fields = {}
            original = seq["metadata"].get("canonical_id", seq["id"])
            for field in PAYLOAD_FIELDS:
                content = seq[field]
                if content is None:
                    continue
                digest = _hash(content)
                matched = False
                for index, source in candidates.get(original, []):
                    if source.get(field) == content:
                        fields[field] = {
                            "kind": "corpus",
                            "source_index": index,
                            "sequence_id": original,
                            "sha256": digest,
                        }
                        matched = True
                        break
                if not matched:
                    blob_name = f"payloads/{digest}.json"
                    blob_path = staging / blob_name
                    blob_path.parent.mkdir(exist_ok=True)
                    if not blob_path.exists():
                        blob_path.write_text(canonical_json(content) + "\n")
                    blobs[blob_name] = {
                        "sha256": file_hash(blob_path),
                        "bytes": blob_path.stat().st_size,
                    }
                    fields[field] = {"kind": "inline", "path": blob_name, "sha256": digest}
                seq[field] = None
            if fields:
                links[seq["id"]] = fields
                seq["payload_ref"] = seq["id"]
        data_path = staging / "data.json"
        data_path.write_text(canonical_json(values) + "\n")
        semantic = {
            "data": data.model_dump(mode="json"),
            "starts": starts or {},
            "profile": profile.model_dump(mode="json"),
            "plan": plan or {},
            "selection": selection or [],
            "validation": validation,
        }
        manifest = {
            "format": "agentgen-artifact-1",
            "schema_version": SCHEMA_VERSION,
            "kind": kind,
            "sources": source_manifest,
            "payload_links": links,
            "files": {
                "data.json": {"sha256": file_hash(data_path), "bytes": data_path.stat().st_size},
                **blobs,
            },
            "semantic_hash": _hash(semantic),
            "starts": starts or {},
            "profile": profile.model_dump(mode="json"),
            "plan": plan or {},
            "selection": selection or [],
            "validation": validation,
            "structure_validation": structural.model_dump(mode="json"),
            "counts": {
                name: len(getattr(data, name))
                for name in ("requests", "sessions", "turns", "events", "sequences")
            },
        }
        manifest["manifest_hash"] = _hash(manifest)
        (staging / "manifest.json").write_text(canonical_json(manifest) + "\n")
        os.rename(staging, path)
        return cls(path)

    def _local(self, relative: str) -> Path:
        path = (self.path / relative).resolve()
        if not path.is_relative_to(self.path):
            raise AgentGenError("artifact file escapes root")
        return path

    def verify(self) -> dict:
        for relative, info in self.manifest["files"].items():
            path = self._local(relative)
            if not path.is_file() or file_hash(path) != info["sha256"]:
                raise AgentGenError(
                    f"missing/corrupt artifact file: {relative}", status="unavailable"
                )
        for source in self.manifest["sources"]:
            corpus = Corpus(source["path"])
            if (
                corpus.revision != source["revision"]
                or file_hash(corpus.path / "manifest.json") != source["manifest_sha256"]
            ):
                raise AgentGenError("reference corpus revision changed", status="unavailable")
        if self.manifest["kind"] == "portable" and self.manifest["sources"]:
            raise AgentGenError("portable artifact has external corpus dependencies")
        return {"status": "satisfied", "semantic_hash": self.manifest["semantic_hash"]}

    def load(self, *, validate: bool = True) -> CorpusData:
        self.verify()
        values = json.loads(self._local("data.json").read_text())
        cached: dict[tuple[int, str], dict] = {}
        needed: dict[int, set[str]] = {}
        for fields in self.manifest["payload_links"].values():
            for link in fields.values():
                if link["kind"] == "corpus":
                    needed.setdefault(link["source_index"], set()).add(link["sequence_id"])
        for index, ids in needed.items():
            corpus = Corpus(self.manifest["sources"][index]["path"])
            cached.update(
                {
                    (index, row["id"]): row
                    for row in corpus.rows("sequences", ids=sorted(ids), include_payload=True)
                }
            )
        for seq in values["sequences"]:
            for field, link in self.manifest["payload_links"].get(seq["id"], {}).items():
                if link["kind"] == "inline":
                    content = json.loads(self._local(link["path"]).read_text())
                elif link["kind"] == "corpus":
                    key = (link["source_index"], link["sequence_id"])
                    if key not in cached:
                        raise AgentGenError("reference sequence missing", status="unavailable")
                    content = cached[key][field]
                else:
                    raise AgentGenError("unknown payload link")
                if _hash(content) != link["sha256"]:
                    raise AgentGenError("payload semantic checksum mismatch")
                seq[field] = content
            if seq["id"] in self.manifest["payload_links"]:
                seq["payload_ref"] = None
        data = CorpusData.model_validate(values)
        semantic = {
            "data": data.model_dump(mode="json"),
            "starts": self.manifest["starts"],
            "profile": self.manifest["profile"],
            "plan": self.manifest["plan"],
            "selection": self.manifest["selection"],
            "validation": self.manifest["validation"],
        }
        if _hash(semantic) != self.manifest["semantic_hash"]:
            raise AgentGenError("artifact logical content changed")
        if validate:
            _validate_arrival(data, self.manifest["plan"], self.manifest["starts"])
            profile = ExecutionProfile.model_validate(self.manifest["profile"])
            driver = resolve_arrival_driver(self.manifest["plan"])
            validate_initial_state(data, profile.initial_state, policy=driver)
            report = validate_data(data, profile)
            if report.errors:
                raise AgentGenError(
                    "artifact capability validation failed", details=report.model_dump()
                )
            targets = self.validate_targets(data)
            if (
                self.manifest["validation"].get("status") == "satisfied"
                and targets["status"] != "satisfied"
            ):
                raise AgentGenError(
                    "artifact no longer satisfies its declared original/effective targets",
                    status=targets["status"],
                    details=targets,
                )
        return data

    def portable(self, destination: str | Path) -> Artifact:
        return self.write(
            destination,
            self.load(),
            kind="portable",
            plan=self.manifest["plan"],
            starts=self.manifest["starts"],
            profile=ExecutionProfile.model_validate(self.manifest["profile"]),
            selection=self.manifest["selection"],
            validation=self.manifest["validation"],
            allow_approximate=self.manifest["validation"].get("status") != "satisfied",
        )

    def validate_targets(self, data: CorpusData | None = None) -> dict:
        data = self.load() if data is None else data
        _validate_arrival(data, self.manifest["plan"], self.manifest["starts"])
        return _validate_targets(
            data, self.manifest["plan"], self.manifest["selection"], self.manifest["validation"]
        )

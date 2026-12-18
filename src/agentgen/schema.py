"""Canonical IR 1.0. Time values are integer microseconds; null means unknown.

Lists here are a bounded in-memory interchange. Corpus tables stream these entities
individually; a large Corpus must never be loaded through CorpusData by default.
"""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

SCHEMA_VERSION = "1.0"
ProvenanceState = Literal[
    "observed", "derived", "inferred", "sampled", "synthetic", "unknown", "not_applicable"
]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True, allow_inf_nan=False)


class Provenance(Model):
    state: ProvenanceState = "unknown"
    source: str | None = None
    method: str | None = None
    version: str | None = None
    inputs: list[str] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)
    seed: int | None = None
    limitations: list[str] = Field(default_factory=list)


class Entity(Model):
    id: str = Field(min_length=1)
    source_id: str | None = None
    dataset_id: str | None = None
    provenance: dict[str, Provenance] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DatasetRevision(Entity):
    dataset_id: str | None = Field(
        default=None,
        description="Logical source dataset name; Entity.dataset_id on other tables references this revision's id",
    )
    revision: str
    schema_version: str = SCHEMA_VERSION
    adapter: str
    adapter_version: str
    source_url: str
    checksum: str | None = None
    license: str = "unknown"
    redistribution_allowed: bool = False
    restrictions: list[str] = Field(default_factory=list)
    field_dictionary: dict[str, Any] = Field(default_factory=dict)
    capabilities: list[str] = Field(default_factory=list)
    audit: dict[str, Any] = Field(default_factory=dict)


class TimeInfo(Model):
    source_unit: str = "unknown"
    resolution_us: int | None = Field(default=None, ge=0)
    clock_domain: str = "unknown"
    event_semantics: str = "unknown"
    base: str | None = None
    relative: bool | None = None
    quantized: bool | None = None


class Block(Model):
    identity: str
    namespace: str
    token_count: int = Field(gt=0)
    hash_kind: Literal["content", "cumulative_prefix", "synthetic"] = "content"
    scope: Literal["global", "group", "private", "unknown"] = "unknown"
    exact: bool = False


class SequenceSpan(Model):
    sequence_id: str
    start: int = Field(default=0, ge=0)
    stop: int | None = Field(default=None, ge=0)


class Sequence(Entity):
    length: int | None = Field(default=None, ge=0)
    length_exact: bool = True
    tokenizer: str | None = None
    template: str | None = None
    vocab_size: int | None = Field(default=None, gt=0)
    tokens: list[int] | None = None
    text: str | None = None
    messages: list[dict[str, Any]] | None = None
    blocks: list[Block] | None = None
    parts: list[SequenceSpan] | None = None
    payload_ref: str | None = None
    unknown_tail_length: int = Field(default=0, ge=0)
    representation: Literal[
        "length_only", "symbolic", "tokens", "text", "messages", "composite"
    ] = "length_only"

    @model_validator(mode="after")
    def content_lengths(self) -> Sequence:
        if self.tokens is not None:
            if any(
                t < 0 or (self.vocab_size is not None and t >= self.vocab_size) for t in self.tokens
            ):
                raise ValueError("token ID outside vocabulary")
            if self.length_exact and self.length is not None and len(self.tokens) != self.length:
                raise ValueError("exact token length mismatch")
        if (
            self.blocks is not None
            and self.length is not None
            and self.length_exact
            and sum(b.token_count for b in self.blocks) + self.unknown_tail_length != self.length
        ):
            raise ValueError("block lengths plus unknown tail do not equal sequence length")
        return self


class Request(Entity):
    event_id: str | None = None
    session_id: str | None = None
    turn_id: str | None = None
    group_id: str | None = None
    input_sequence_id: str | None = None
    output_sequence_id: str | None = None
    input_length: int | None = Field(default=None, ge=0)
    output_length: int | None = Field(default=None, ge=0)
    input_length_exact: bool | None = None
    output_length_exact: bool | None = None
    source_input_length: int | None = Field(default=None, ge=0)
    source_output_length: int | None = Field(default=None, ge=0)
    uncached_input_length: int | None = Field(default=None, ge=0)
    planned_input_length: int | None = Field(default=None, ge=0)
    planned_output_length: int | None = Field(default=None, ge=0)
    actual_input_length: int | None = Field(default=None, ge=0)
    actual_output_length: int | None = Field(default=None, ge=0)
    input_length_semantics: str = "full"
    output_length_semantics: str = "unknown"
    model: str | None = None
    target_model: str | None = None
    tokenizer: str | None = None
    template: str | None = None
    task: str | None = None
    domain: str | None = None
    workflow: str | None = None
    harness: str | None = None
    thinking_mode: str | None = None
    client_id: str | None = None
    agent_id: str | None = None
    status: str | None = None
    observed_arrival_us: int | None = None
    observed_start_us: int | None = None
    observed_end_us: int | None = None
    observed_duration_us: int | None = Field(default=None, ge=0)
    time_info: TimeInfo | None = None


class Session(Entity):
    turn_ids: list[str] = Field(default_factory=list)
    group_id: str | None = None
    client_id: str | None = None
    model: str | None = None
    task: str | None = None
    harness: str | None = None
    observed_start_us: int | None = None
    observed_end_us: int | None = None
    truncated: bool = False


class Turn(Entity):
    session_id: str
    index: int | None = Field(default=None, ge=0)
    event_ids: list[str] = Field(default_factory=list)
    root_ids: list[str] = Field(default_factory=list)
    sink_ids: list[str] = Field(default_factory=list)
    completion_rule: Literal["all_sinks", "explicit"] = "all_sinks"
    completion_event_id: str | None = None
    think_time_us: int | None = Field(default=None, ge=0)
    observed_start_us: int | None = None
    observed_end_us: int | None = None


class Event(Entity):
    type: Literal["llm_request", "external_tool", "delay", "barrier", "response_complete"]
    session_id: str | None = None
    turn_id: str | None = None
    request_id: str | None = None
    agent_id: str | None = None
    external_duration_us: int | None = Field(default=None, ge=0)
    observed_start_us: int | None = None
    observed_end_us: int | None = None
    observed_duration_us: int | None = Field(default=None, ge=0)
    boundary_predecessors: list[str] = Field(default_factory=list)


class Edge(Model):
    src: str
    dst: str
    type: Literal["execution", "context", "time"] = "execution"
    delay_us: int = Field(default=0, ge=0)
    provenance: Provenance = Field(default_factory=Provenance)


class ContextRelation(Model):
    source_sequence_id: str
    target_sequence_id: str
    source_start: int = Field(default=0, ge=0)
    source_stop: int | None = Field(default=None, ge=0)
    target_start: int = Field(default=0, ge=0)
    target_stop: int | None = Field(default=None, ge=0)
    policy: Literal["retain_all", "retain_span", "replaced", "unknown"] = "unknown"
    provenance: Provenance = Field(default_factory=Provenance)


class Occurrence(Model):
    id: str
    source_unit_id: str
    source_request_ids: list[str] = Field(default_factory=list)
    copy_index: int = Field(default=0, ge=0)
    instance_ids: dict[str, str] = Field(default_factory=dict)
    policies: dict[str, Any] = Field(default_factory=dict)


class InitialStateRecipe(Model):
    """Versioned, finite initialization recipe; no runtime cache-hit assertions."""

    version: Literal["1"] = "1"
    mode: Literal["cold", "warmup", "session_offset", "explicit_context"] = "cold"
    measurement_start_us: int | None = Field(default=None, ge=0, strict=True)
    measurement_end_us: int | None = Field(default=None, ge=0, strict=True)
    primer_request_ids: list[str] = Field(default_factory=list)
    session_turn_offsets: dict[str, Annotated[int, Field(ge=0, strict=True)]] = Field(
        default_factory=dict
    )
    random_seed: int | None = Field(default=None, ge=0, strict=True)
    random_algorithm: Literal["numpy.PCG64-session-offset-v1"] = "numpy.PCG64-session-offset-v1"
    offsets_resolved: bool = False
    boundary_times: dict[str, Annotated[int, Field(ge=0, strict=True)]] = Field(
        default_factory=dict
    )
    context_sequence_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_recipe(self) -> InitialStateRecipe:
        if self.measurement_end_us is not None and self.measurement_end_us <= (
            self.measurement_start_us or 0
        ):
            raise ValueError("measurement end must follow its start")
        for values in (self.primer_request_ids, self.context_sequence_ids):
            if len(values) != len(set(values)) or any(not value for value in values):
                raise ValueError("initial-state identifiers must be nonempty and unique")
        if any(not key for key in (*self.session_turn_offsets, *self.boundary_times)):
            raise ValueError("initial-state identifiers must be nonempty")
        if self.mode != "session_offset" and (
            self.session_turn_offsets or self.random_seed is not None or self.offsets_resolved
        ):
            raise ValueError("session offsets require session_offset mode")
        if (
            self.mode == "session_offset"
            and not self.session_turn_offsets
            and self.random_seed is None
        ):
            raise ValueError("session_offset needs explicit offsets or a random seed")
        if self.mode != "explicit_context" and (self.boundary_times or self.context_sequence_ids):
            raise ValueError("external history requires explicit_context mode")
        if self.mode == "explicit_context" and not self.context_sequence_ids:
            raise ValueError("explicit_context requires identified input context")
        if self.mode == "warmup" and not self.measurement_start_us:
            raise ValueError("warmup requires a positive measurement start")
        if self.primer_request_ids and self.mode != "warmup":
            raise ValueError("primer requests require warmup mode")
        return self


class ExecutionProfile(Model):
    profiles: list[str] = Field(default_factory=lambda: ["length_open_loop"])
    target_model: str | None = None
    tokenizer: str | None = None
    template: str | None = None
    context_limit: int | None = Field(default=None, gt=0)
    output_policy: Literal[
        "fixed_length_for_reference_simulation",
        "live_generation",
        "backend_fixed_length",
        "approximate",
    ] = "fixed_length_for_reference_simulation"
    context_policy: Literal["fixed_input", "live_output"] = "fixed_input"
    mtp: dict[str, Any] | None = None
    initial_state: InitialStateRecipe | None = None

    @model_serializer(mode="wrap")
    def omit_absent_initial_state(self, handler):
        values = handler(self)
        if self.initial_state is None:
            values.pop("initial_state", None)
        return values


class CorpusData(Model):
    schema_version: str = SCHEMA_VERSION
    datasets: list[DatasetRevision] = Field(default_factory=list)
    requests: list[Request] = Field(default_factory=list)
    sessions: list[Session] = Field(default_factory=list)
    turns: list[Turn] = Field(default_factory=list)
    events: list[Event] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)
    sequences: list[Sequence] = Field(default_factory=list)
    contexts: list[ContextRelation] = Field(default_factory=list)

    @model_validator(mode="after")
    def supported_version(self) -> CorpusData:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema version {self.schema_version}")
        return self


ENTITY_TYPES = {
    "datasets": DatasetRevision,
    "requests": Request,
    "sessions": Session,
    "turns": Turn,
    "events": Event,
    "edges": Edge,
    "sequences": Sequence,
    "contexts": ContextRelation,
}


def canonical_json(value: Any) -> str:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def stable_id(dataset: str, revision: str, kind: str, source_id: str) -> str:
    digest = hashlib.sha256(
        canonical_json([dataset, revision, kind, source_id]).encode()
    ).hexdigest()
    return f"{kind}:{digest}"


def request_features(request: Request | dict) -> dict:
    """Feature view of the planned workload, retaining original fields separately."""
    row = request.model_dump(mode="json") if isinstance(request, Request) else dict(request)
    row["provenance"] = dict(row.get("provenance") or {})
    for feature in ("input_length", "output_length"):
        planned = f"planned_{feature}"
        if row.get(planned) is not None:
            row[feature] = row[planned]
            row["provenance"][feature] = row["provenance"].get(
                planned,
                row["provenance"].get("*", row["provenance"].get("default", {"state": "unknown"})),
            )
    row["source"] = row.get("dataset_id")
    if row["source"] is not None:
        row["provenance"]["source"] = row["provenance"].get(
            "dataset_id",
            {
                "state": "derived",
                "method": "canonical_dataset_reference",
                "inputs": [row["source"]],
            },
        )
    return row

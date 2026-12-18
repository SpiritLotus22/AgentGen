"""FreeInference nested traces with auditable temporal-gap reconstruction.

Source provider lengths and o200k block representations are distinct. Execution
edges follow explicit step/link and nested-tool evidence; gap replay is inferred.
"""

from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar

from agentgen.adapters.base import SourceAdapter, derived, iter_jsonl, microseconds, observed
from agentgen.schema import (
    Block,
    CorpusData,
    DatasetRevision,
    Edge,
    Event,
    Provenance,
    Request,
    Sequence,
    Session,
    TimeInfo,
    Turn,
)


class FreeInferenceAdapter(SourceAdapter):
    name = "freeinference"
    version = "1.1"
    license = "CC-BY-4.0"
    source_url = "https://github.com/HarvardMadSys/freeinference_agentic_trace"
    redistribution_allowed = True
    capabilities = ("length_open_loop", "prefix_open_loop", "session_dag_inferred")
    limitations = (
        "input_length uses o200k role-token sum; source_input_length preserves provider prompt count",
        "output lengths use the provider tokenizer, which can differ from o200k",
        "external gaps and nested spawn/join edges are inferred from explicit links and observed boundaries; queueing within gaps cannot be separated",
        "tool latency is a shared batch interval, not additive per-call latency",
    )
    field_dictionary: ClassVar[dict[str, str]] = {
        "session_id": "source session identity; nested sessions are subagents",
        "step,turn_index,link_reason": "recorded step ordering, user-turn membership and continuation evidence",
        "provider_tokens": "provider tokenizer prompt/completion/cached counts",
        "role_tokens": "o200k_base role and tool-definition counts",
        "block_ids": "week-local chained 16-token prefix identities",
        "tool_calls.latency_ms": "shared interval from request completion until successor request",
    }

    def batches(
        self, path: str | Path, dataset: DatasetRevision, *, limit: int | None = None
    ) -> Iterator[CorpusData]:
        emitted = 0
        for line, raw in iter_jsonl(path):
            if limit is not None and emitted >= limit:
                break
            data = self._session(raw, dataset, line)
            emitted += len(data.requests)
            yield data

    def _session(
        self,
        raw: dict,
        dataset: DatasetRevision,
        line: int,
        *,
        packed_payloads: dict | None = None,
        source_runs: bool = False,
    ) -> CorpusData:
        if source_runs and packed_payloads is None:
            raise ValueError("compact source requires a packed destination")
        data = CorpusData()
        source_session = raw["session_id"]
        session_id = self.identity(dataset, "session", source_session)
        # Producer schema defines week-local IDs across all day shards, so a raw
        # file checksum must not split known sharing within the pinned release.
        namespace = f"freeinference:release:{dataset.revision}:week:{raw['week']}"
        block_cache: dict[tuple[str, int], Block] = {}
        by_turn = defaultdict(list)
        for record in raw["requests"]:
            by_turn[record["turn_index"]].append(record)
        edge_evidence = Provenance(
            state="inferred",
            source=f"line:{line}",
            method="explicit_step_link_and_nested_tool_boundary",
            version="1.0",
            limitations=[
                "observed inter-request gaps treated as exogenous replay input; original queueing within gaps is not identifiable"
            ],
        )
        incomplete = []

        def edge(src: str, dst: str, delay_ms: int = 0) -> None:
            if delay_ms < 0:
                incomplete.append(
                    {
                        "src": src,
                        "dst": dst,
                        "reason": "negative_reconstructed_gap",
                        "observed_gap_ms": delay_ms,
                    }
                )
                return
            data.edges.append(
                Edge(
                    src=src,
                    dst=dst,
                    delay_us=microseconds(delay_ms, "ms") or 0,
                    provenance=edge_evidence,
                )
            )

        def chain(
            records: list[dict],
            agent: dict,
            turn_id: str,
            *,
            predecessor: str | None = None,
            predecessor_end: int | None = None,
        ) -> tuple[str | None, int | None]:
            previous, previous_end = predecessor, predecessor_end
            for position, record in enumerate(records):
                source = f"{agent['session_id']}:{record['step']}"
                request_id = self.identity(dataset, "request", source)
                event_id = self.identity(dataset, "event", source)
                sequence_id = self.identity(dataset, "sequence", source)
                start, end = record["start_ms"], record["end_ms"]
                if end < start:
                    raise ValueError("negative observed FreeInference request duration")
                if previous is not None:
                    if previous_end is None or (
                        position > 0
                        and record.get("link_reason") not in {"tool_call_id", "assistant_message"}
                    ):
                        incomplete.append(source)
                    else:
                        edge(previous, event_id, start - previous_end)
                provider = record.get("provider_tokens") or {}
                roles = record.get("role_tokens") or {}
                length = (
                    sum(roles.values())
                    if roles and all(v is not None for v in roles.values())
                    else None
                )
                hashes = record.get("block_ids")
                if hashes is not None and length is not None:
                    if source_runs:
                        from agentgen.prefix_runs import run_length

                        if not isinstance(hashes, dict) or hashes.keys() != {"runs"}:
                            raise ValueError("invalid compact source blocks")
                        count = run_length(hashes["runs"])
                    else:
                        if not isinstance(hashes, list):
                            raise ValueError("expected an array of source block IDs")
                        count = len(hashes)
                    # A trailing partial block may be included by the producer.
                    if count * 16 > length and count != (length + 15) // 16:
                        raise ValueError(
                            f"FreeInference {source}: incompatible block and role lengths"
                        )
                    if packed_payloads is not None:
                        from agentgen.prefix_runs import pack

                        packed_payloads[sequence_id] = (
                            {"namespace": namespace, "runs": hashes["runs"]}
                            if source_runs
                            else pack(namespace, hashes)
                        )
                        blocks = None
                    else:
                        blocks = []
                        for i, value in enumerate(hashes):
                            key = (str(value), min(16, length - 16 * i))
                            if key not in block_cache:
                                block_cache[key] = Block(
                                    identity=key[0],
                                    namespace=namespace,
                                    token_count=key[1],
                                    hash_kind="cumulative_prefix",
                                    scope="global",
                                    exact=False,
                                )
                            blocks.append(block_cache[key])
                    data.sequences.append(
                        Sequence(
                            id=sequence_id,
                            dataset_id=dataset.id,
                            source_id=source,
                            length=length,
                            tokenizer="o200k_base",
                            representation="symbolic",
                            blocks=blocks,
                            payload_ref=sequence_id if packed_payloads is not None else None,
                            unknown_tail_length=max(0, length - 16 * count),
                            provenance={
                                "length": derived(
                                    source, "sum_role_tokens", tokenizer="o200k_base"
                                ),
                                "blocks": observed(source),
                            },
                            metadata={
                                "source_block_size": 16,
                                "hash_namespace_scope": "pinned_public_release_and_week",
                                "source_provider_input_length": provider.get("prompt"),
                            },
                        )
                    )
                else:
                    sequence_id = None
                data.requests.append(
                    Request(
                        id=request_id,
                        dataset_id=dataset.id,
                        source_id=source,
                        session_id=session_id,
                        turn_id=turn_id,
                        event_id=event_id,
                        agent_id=agent["session_id"],
                        input_sequence_id=sequence_id,
                        input_length=length,
                        source_input_length=provider.get("prompt"),
                        input_length_exact=length is not None,
                        input_length_semantics="full",
                        output_length=provider.get("completion"),
                        source_output_length=provider.get("completion"),
                        output_length_exact=True
                        if provider.get("completion") is not None
                        else None,
                        output_length_semantics="provider_reported_completion_tokens",
                        tokenizer="o200k_base",
                        model=record.get("model"),
                        harness=raw.get("harness"),
                        task="agent",
                        workflow="agent",
                        client_id=raw.get("user_id"),
                        observed_arrival_us=microseconds(start, "ms"),
                        observed_start_us=microseconds(start, "ms"),
                        observed_end_us=microseconds(end, "ms"),
                        observed_duration_us=microseconds(end - start, "ms"),
                        time_info=TimeInfo(
                            source_unit="ms",
                            resolution_us=1000,
                            clock_domain="UTC",
                            relative=False,
                            event_semantics="gateway_request_start_end",
                        ),
                        provenance={
                            "input_length": derived(
                                source, "sum_role_tokens", tokenizer="o200k_base"
                            ),
                            "source_input_length": observed(source),
                            "output_length": observed(source),
                            "session_id": observed(source),
                            "turn_id": observed(source),
                            "observed_arrival_us": observed(source),
                        },
                        metadata={
                            "input_length_measurement": "retokenized_o200k_role_sum",
                            "source_step": record["step"],
                            "source_turn_index": record["turn_index"],
                            "step_trigger": record.get("step_trigger"),
                            "link_reason": record.get("link_reason"),
                            "source_cached_tokens": provider.get("cached"),
                            "output_tokenizer": "unknown_source_provider",
                            "role_tokens": roles,
                            "mutation": record.get("mutation"),
                            "finish_reason": record.get("finish_reason"),
                            "original_source_session_id": agent["session_id"],
                        },
                    )
                )
                data.events.append(
                    Event(
                        id=event_id,
                        dataset_id=dataset.id,
                        type="llm_request",
                        request_id=request_id,
                        session_id=session_id,
                        turn_id=turn_id,
                        agent_id=agent["session_id"],
                        observed_start_us=microseconds(start, "ms"),
                        observed_end_us=microseconds(end, "ms"),
                        observed_duration_us=microseconds(end - start, "ms"),
                    )
                )
                previous, previous_end = event_id, end
                calls = record.get("tool_calls", [])
                if calls:
                    branch_ends = []
                    for call in calls:
                        key = f"{source}:tool:{call['call_index']}"
                        tool_id = self.identity(dataset, "event", key)
                        latency = call.get("latency_ms")
                        nested = call.get("subagent")
                        if nested:
                            last, last_end = chain(
                                nested["requests"],
                                nested,
                                turn_id,
                                predecessor=event_id,
                                predecessor_end=end,
                            )
                            if last is None:
                                incomplete.append(key)
                                continue
                            # Only the observed residual outside nested requests becomes wait.
                            target_end = end + latency if latency is not None else nested["end_ms"]
                            residual = target_end - last_end if last_end is not None else None
                            if residual is not None and residual < 0:
                                incomplete.append(
                                    {
                                        "source": key,
                                        "reason": "nested_tool_interval_shorter_than_nested_execution",
                                        "observed_residual_ms": residual,
                                    }
                                )
                                residual = None
                            data.events.append(
                                Event(
                                    id=tool_id,
                                    dataset_id=dataset.id,
                                    type="external_tool",
                                    session_id=session_id,
                                    turn_id=turn_id,
                                    external_duration_us=microseconds(residual, "ms"),
                                    provenance={"external_duration_us": edge_evidence},
                                    metadata={
                                        "tool_name": call.get("name"),
                                        "source_shared_latency_ms": latency,
                                        "nested_source_session": nested["session_id"],
                                        "residual_after_nested": True,
                                    },
                                )
                            )
                            edge(last, tool_id)
                            branch_ends.append(
                                (tool_id, last_end + residual if residual is not None else last_end)
                            )
                        else:
                            metadata = {
                                "tool_name": call.get("name"),
                                "tool_category": call.get("category"),
                                "outcome": call.get("outcome"),
                                "shared_batch_interval": True,
                            }
                            evidence = observed(key)
                            invalid = latency is not None and latency < 0
                            if invalid:
                                metadata["source_shared_latency_ms"] = latency
                                evidence = Provenance(
                                    state="unknown",
                                    source=key,
                                    limitations=["negative source tool interval"],
                                )
                                incomplete.append(
                                    {
                                        "source": key,
                                        "reason": "negative_tool_latency",
                                        "observed_latency_ms": latency,
                                    }
                                )
                            elif latency is None:
                                incomplete.append(key)
                            data.events.append(
                                Event(
                                    id=tool_id,
                                    dataset_id=dataset.id,
                                    type="external_tool",
                                    session_id=session_id,
                                    turn_id=turn_id,
                                    external_duration_us=None
                                    if invalid
                                    else microseconds(latency, "ms"),
                                    provenance={"external_duration_us": evidence},
                                    metadata=metadata,
                                )
                            )
                            edge(event_id, tool_id)
                            # An invalid interval gives no basis for inferring a residual gap.
                            branch_ends.append((tool_id, None if invalid else end + (latency or 0)))
                    if branch_ends:
                        join_id = self.identity(dataset, "event", source + ":join")
                        data.events.append(
                            Event(
                                id=join_id,
                                dataset_id=dataset.id,
                                type="barrier",
                                session_id=session_id,
                                turn_id=turn_id,
                                external_duration_us=0,
                                provenance={"dependencies": edge_evidence},
                            )
                        )
                        for terminal, _ in branch_ends:
                            edge(terminal, join_id)
                        ends = [t for _, t in branch_ends]
                        previous, previous_end = join_id, None if None in ends else max(ends)
            return previous, previous_end

        previous_turn = None
        previous_end = None
        for index, records in sorted(by_turn.items()):
            turn_id = self.identity(dataset, "turn", f"{source_session}:{index}")
            if previous_turn is not None and previous_end is not None:
                gap = records[0]["start_ms"] - previous_end
                if gap < 0:
                    incomplete.append(f"turn:{index}:overlap")
                else:
                    previous_turn.think_time_us = microseconds(gap, "ms")
                    previous_turn.provenance["think_time_us"] = edge_evidence
            # chain only appends events and edges belonging to this turn,
            # including all nested subagents. Cross-turn waits are separate.
            first_event, first_edge = len(data.events), len(data.edges)
            _, finish = chain(records, raw, turn_id)
            nodes = [e.id for e in data.events[first_event:]]
            targets = {e.dst for e in data.edges[first_edge:]}
            sources = {e.src for e in data.edges[first_edge:]}
            turn = Turn(
                id=turn_id,
                dataset_id=dataset.id,
                session_id=session_id,
                index=index,
                event_ids=nodes,
                root_ids=[e for e in nodes if e not in targets],
                sink_ids=[e for e in nodes if e not in sources],
                observed_start_us=microseconds(records[0]["start_ms"], "ms"),
                observed_end_us=microseconds(finish, "ms"),
                provenance={"membership": observed(f"line:{line}:turn_index:{index}")},
            )
            data.turns.append(turn)
            previous_turn, previous_end = turn, finish
        data.sessions.append(
            Session(
                id=session_id,
                dataset_id=dataset.id,
                source_id=source_session,
                turn_ids=[t.id for t in data.turns],
                client_id=raw.get("user_id"),
                harness=raw.get("harness"),
                task="agent",
                observed_start_us=microseconds(raw["start_ms"], "ms"),
                observed_end_us=microseconds(raw["end_ms"], "ms"),
                truncated=bool(incomplete),
                provenance={"membership": observed(f"line:{line}")},
                metadata={
                    "reconstruction": "explicit_step_link_and_nested_tool_boundary",
                    "execution_dependencies_complete": not incomplete,
                    "incomplete_dependencies": incomplete,
                    "source_week": raw["week"],
                    "source_day": raw["day"],
                },
            )
        )
        return data

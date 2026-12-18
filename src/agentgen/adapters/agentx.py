"""AgentX/WEKA sessions. User-turn boundaries absent in v7 stay unknown."""

from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar

from agentgen.adapters.base import SourceAdapter, derived, iter_jsonl, microseconds, observed
from agentgen.schema import Block, CorpusData, DatasetRevision, Request, Sequence, Session, TimeInfo


class AgentXAdapter(SourceAdapter):
    name = "agentx"
    license = "Apache-2.0"
    source_url = "https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126"
    redistribution_allowed = True
    capabilities = (
        "length_open_loop_estimated",
        "prefix_open_loop",
        "session_membership",
        "nested_subagent_membership",
    )
    limitations = (
        "in is 64-token block-count-derived approximate ISL, not true provider token count",
        "source filters removed >990016 block-estimated input and some dynamic-workflow sessions",
        "v7 records can omit stop and think_time: user-turn boundaries and external waits remain unknown",
        "nested t timestamp basis must be explicitly determined before causal replay",
    )
    field_dictionary: ClassVar[dict[str, str]] = {
        "id": "source trace/session identity",
        "in": "hash block count ×64 estimate; may overcount source actual prompt",
        "out": "source output token count",
        "hash_ids": "64-token identities scoped to source trace",
        "t": "relative seconds; nested timestamp basis requires corpus-level audit",
        "api_time": "historical API service duration seconds",
    }

    def batches(
        self, path: str | Path, dataset: DatasetRevision, *, limit: int | None = None
    ) -> Iterator[CorpusData]:
        emitted = 0
        for index, raw in iter_jsonl(path):
            if limit is not None and emitted >= limit:
                break
            data = self._session(raw, dataset, index)
            emitted += len(data.requests)
            yield data

    def _session(self, raw: dict, dataset: DatasetRevision, index: int) -> CorpusData:
        """Keep the block cache and nested agent markers local to one source session."""
        if raw.get("hash_id_scope") != "local":
            raise ValueError("AgentX requires explicitly local hash scope")
        data = CorpusData()
        session_id = self.identity(dataset, "session", raw["id"])
        block_size = int(raw["block_size"])
        markers = []
        block_cache: dict[str, Block] = {}

        def add(
            records: list[dict], agent: str, prefix: str, parent_marker: str | None = None
        ) -> None:
            for i, record in enumerate(records):
                source = f"{raw['id']}:{prefix}{i}"
                if record["type"] == "subagent":
                    markers.append(
                        {
                            "source_marker": source,
                            "agent_id": record.get("agent_id"),
                            "timestamp_s": record.get("t"),
                            "status": record.get("status"),
                            "duration_ms": record.get("duration_ms"),
                            "parent_marker": parent_marker,
                        }
                    )
                    add(record.get("requests", []), record["agent_id"], prefix + f"{i}/", source)
                    continue
                if record["type"] not in {"n", "s"}:
                    raise ValueError("unknown AgentX request type")
                isl, osl = int(record["in"]), int(record["out"])
                hashes = record.get("hash_ids", [])
                if len(hashes) * block_size != isl:
                    raise ValueError("AgentX block-derived in differs from block count")
                sequence_id = self.identity(dataset, "sequence", source)
                blocks = []
                for value in hashes:
                    key = str(value)
                    if key not in block_cache:
                        block_cache[key] = Block(
                            identity=key,
                            namespace=f"{dataset.id}:session:{raw['id']}",
                            token_count=block_size,
                            hash_kind="cumulative_prefix",
                            scope="private",
                            exact=False,
                        )
                    blocks.append(block_cache[key])
                data.sequences.append(
                    Sequence(
                        id=sequence_id,
                        dataset_id=dataset.id,
                        source_id=source,
                        length=isl,
                        length_exact=True,
                        representation="symbolic",
                        blocks=blocks,
                        provenance={
                            "blocks": observed(source),
                            "length": derived(source, "hash_block_count", block_size=block_size),
                        },
                        metadata={
                            "source_block_size": block_size,
                            "length_represents_symbolic_blocks": True,
                            "source_true_token_count_unknown": True,
                        },
                    )
                )
                duration = microseconds(record.get("api_time"), "s")
                # Top-level t is trace-relative; nested basis is retained, not guessed.
                arrival = microseconds(record.get("t"), "s") if parent_marker is None else None
                data.requests.append(
                    Request(
                        id=self.identity(dataset, "request", source),
                        dataset_id=dataset.id,
                        source_id=source,
                        session_id=session_id,
                        agent_id=agent,
                        input_sequence_id=sequence_id,
                        input_length=isl,
                        output_length=osl,
                        source_input_length=isl,
                        source_output_length=osl,
                        input_length_exact=False,
                        output_length_exact=True,
                        input_length_semantics="full",
                        output_length_semantics="source_output_tokens",
                        model=record.get("model"),
                        harness="claude-code",
                        task="coding_agent",
                        workflow="agent",
                        observed_arrival_us=arrival,
                        observed_duration_us=duration,
                        time_info=TimeInfo(
                            source_unit="s",
                            clock_domain=f"{dataset.id}:{raw['id']}",
                            relative=True,
                            event_semantics="API_request_start"
                            if parent_marker is None
                            else "nested_timestamp_basis_unknown",
                        ),
                        provenance={
                            "input_length": derived(
                                source, "hash_block_count_estimate", block_size=block_size
                            ),
                            "output_length": observed(source),
                            "session_id": observed(source),
                        },
                        metadata={
                            "input_length_measurement": "block_count_estimate",
                            "source_t": record.get("t"),
                            "source_ttft": record.get("ttft"),
                            "source_type": record["type"],
                            "source_think_time": record.get("think_time"),
                            "source_stop": record.get("stop"),
                            "parent_subagent_marker": parent_marker,
                            "source_order": i,
                            "output_tokenizer": "unknown_source_provider",
                        },
                    )
                )

        add(raw["requests"], raw["id"], "")
        data.sessions.append(
            Session(
                id=session_id,
                dataset_id=dataset.id,
                source_id=raw["id"],
                harness="claude-code",
                task="coding_agent",
                provenance={"membership": observed(f"line:{index}")},
                metadata={
                    "subagent_markers": markers,
                    "source_models": raw.get("models"),
                    "user_turn_boundaries": "unknown",
                    "execution_dependencies": "unknown_without_explicit_reconstruction",
                },
            )
        )
        return data

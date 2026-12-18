"""Bailian full-file session membership from explicit parent_chat_id links."""

from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar

from agentgen.adapters.base import SourceAdapter, derived, iter_jsonl, microseconds, observed
from agentgen.schema import (
    Block,
    CorpusData,
    DatasetRevision,
    Event,
    Request,
    Sequence,
    Session,
    TimeInfo,
    Turn,
)


class BailianAdapter(SourceAdapter):
    name = "bailian"
    license = "Apache-2.0"
    source_url = "https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon"
    redistribution_allowed = True
    capabilities = ("length_open_loop", "prefix_open_loop", "session_membership")
    limitations = (
        "tool durations, prior completion and Think Time are unobserved",
        "parent links express conversation lineage; branching user-turn execution is not reconstructed",
    )
    field_dictionary: ClassVar[dict[str, str]] = {
        "timestamp": "trace-relative seconds",
        "chat_id": "request ID scoped to trace",
        "parent_chat_id": "prior chat lineage, -1 root",
        "turn": "source conversation turn number",
        "hash_ids": "independent salted SipHash content blocks, 16 tokens, template already applied",
    }

    def batches(
        self, path: str | Path, dataset: DatasetRevision, *, limit: int | None = None
    ) -> Iterator[CorpusData]:
        rows = list(iter_jsonl(path))
        lookup = {}
        for _, row in rows:
            if row["chat_id"] in lookup:
                raise ValueError("duplicate Bailian chat_id")
            lookup[row["chat_id"]] = row
        roots = {}

        def root(chat: int) -> tuple[int, bool]:
            trail, seen = [], set()
            current = chat
            while current in lookup and lookup[current]["parent_chat_id"] != -1:
                if current in seen:
                    raise ValueError("cyclic Bailian parent_chat_id")
                if current in roots:
                    result = roots[current]
                    break
                seen.add(current)
                trail.append(current)
                current = lookup[current]["parent_chat_id"]
            else:
                result = (current, current not in lookup)
            for key in [*trail, chat]:
                roots[key] = result
            return result

        groups = defaultdict(list)
        for index, row in rows:
            groups[root(row["chat_id"])].append((index, row))
        emitted = 0
        for (origin, truncated), members in groups.items():
            if limit is not None and emitted >= limit:
                break
            session_id = self.identity(dataset, "session", origin)
            data = CorpusData()
            members.sort(key=lambda x: (x[1]["turn"], x[1]["timestamp"], x[0]))
            children = defaultdict(int)
            for _, row in members:
                children[row["parent_chat_id"]] += 1
            branched = any(n > 1 for key, n in children.items() if key != -1)
            for order, (index, row) in enumerate(members):
                source = str(row["chat_id"])
                request_id = self.identity(dataset, "request", source)
                turn_id = self.identity(dataset, "turn", source)
                event_id = self.identity(dataset, "event", source)
                sequence_id = self.identity(dataset, "sequence", source)
                isl, osl = int(row["input_length"]), int(row["output_length"])
                hashes = row.get("hash_ids", [])
                if len(hashes) > (isl + 15) // 16:
                    raise ValueError(f"Bailian chat {source}: excess hash blocks")
                blocks = [
                    Block(
                        identity=str(value),
                        namespace=dataset.id,
                        token_count=min(16, isl - 16 * i),
                        hash_kind="content",
                        scope="global",
                        exact=False,
                    )
                    for i, value in enumerate(hashes)
                ]
                data.sequences.append(
                    Sequence(
                        id=sequence_id,
                        dataset_id=dataset.id,
                        source_id=source,
                        length=isl,
                        blocks=blocks,
                        unknown_tail_length=isl - sum(b.token_count for b in blocks),
                        representation="symbolic",
                        template="source_applied_unknown_template",
                        provenance={"blocks": observed(f"row:{index}")},
                        metadata={"source_block_size": 16},
                    )
                )
                arrival = microseconds(row["timestamp"], "s")
                data.requests.append(
                    Request(
                        id=request_id,
                        dataset_id=dataset.id,
                        source_id=source,
                        session_id=session_id,
                        turn_id=turn_id,
                        event_id=event_id,
                        input_sequence_id=sequence_id,
                        input_length=isl,
                        output_length=osl,
                        source_input_length=isl,
                        source_output_length=osl,
                        input_length_exact=True,
                        output_length_exact=True,
                        output_length_semantics="source_generated_tokens",
                        observed_arrival_us=arrival,
                        time_info=TimeInfo(
                            source_unit="s",
                            resolution_us=None,
                            clock_domain=dataset.id,
                            relative=True,
                            event_semantics="request_arrival",
                        ),
                        provenance={
                            "input_length": observed(f"row:{index}"),
                            "output_length": observed(f"row:{index}"),
                            "session_id": derived(source, "parent_chat_id_connected_component"),
                            "observed_arrival_us": observed(f"row:{index}"),
                        },
                        metadata={
                            "source_turn": row["turn"],
                            "source_type": row.get("type"),
                            "parent_chat_id": row["parent_chat_id"],
                            "parent_missing": truncated,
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
                        observed_start_us=arrival,
                    )
                )
                data.turns.append(
                    Turn(
                        id=turn_id,
                        dataset_id=dataset.id,
                        session_id=session_id,
                        index=order,
                        event_ids=[event_id],
                        root_ids=[event_id],
                        sink_ids=[event_id],
                        observed_start_us=arrival,
                        metadata={"source_turn": row["turn"], "execution_policy": "unknown"},
                    )
                )
            data.sessions.append(
                Session(
                    id=session_id,
                    dataset_id=dataset.id,
                    source_id=str(origin),
                    turn_ids=[t.id for t in data.turns],
                    truncated=truncated,
                    provenance={
                        "membership": derived(str(origin), "parent_chat_id_connected_component")
                    },
                    metadata={
                        "branched_parent_lineage": branched,
                        "causal_execution_known": False,
                        "think_time_known": False,
                    },
                )
            )
            emitted += len(data.requests)
            yield data

"""WildChat complete conversations, retaining text without inventing token counts."""

from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar

from agentgen.adapters.base import SourceAdapter, derived, iso_microseconds, observed
from agentgen.schema import (
    CorpusData,
    DatasetRevision,
    Event,
    Request,
    Sequence,
    Session,
    TimeInfo,
    Turn,
)


class WildChatAdapter(SourceAdapter):
    name = "wildchat"
    license = "ODC-BY-1.0"
    source_url = "https://huggingface.co/datasets/allenai/WildChat-1M"
    redistribution_allowed = True
    capabilities = ("messages", "session_membership")
    limitations = (
        "original token IDs, template, token counts and true request latency are unobserved",
        "dataset license attribution and underlying content rights must be retained; identifiers/location/moderation are not copied into export payloads",
    )
    field_dictionary: ClassVar[dict[str, str]] = {
        "conversation_hash": "non-unique content hash; row position also required",
        "conversation": "ordered recorded messages with role/content/timestamp/turn_identifier",
        "model": "source model label",
        "turn": "source reported turn count",
        "timestamp": "last turn timestamp UTC",
        "conversation.assistant.timestamp": "backend receipt of full assistant response",
    }

    def batches(
        self, path: str | Path, dataset: DatasetRevision, *, limit: int | None = None
    ) -> Iterator[CorpusData]:
        import pyarrow.parquet as pq

        emitted = index = 0
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(
            batch_size=32,
            columns=[
                x
                for x in (
                    "conversation_hash",
                    "conversation",
                    "model",
                    "timestamp",
                    "turn",
                    "language",
                    "redacted",
                )
                if x in parquet.schema_arrow.names
            ],
        ):
            for row in batch.to_pylist():
                if limit is not None and emitted >= limit:
                    return
                source = f"{row['conversation_hash']}:{index}"
                session_id = self.identity(dataset, "session", source)
                data = CorpusData()
                messages = row["conversation"]
                for message_index, message in enumerate(messages):
                    if message.get("role") != "assistant":
                        continue
                    if message_index == 0:
                        raise ValueError(
                            "WildChat assistant response has no recorded input history"
                        )
                    request_source = f"{source}:{message_index}"
                    request_id = self.identity(dataset, "request", request_source)
                    event_id = self.identity(dataset, "event", request_source)
                    turn_id = self.identity(dataset, "turn", request_source)
                    input_id = self.identity(dataset, "sequence", request_source + ":input")
                    output_id = self.identity(dataset, "sequence", request_source + ":output")
                    history = [
                        {"role": x["role"], "content": x["content"]}
                        for x in messages[:message_index]
                    ]
                    data.sequences.extend(
                        [
                            Sequence(
                                id=input_id,
                                dataset_id=dataset.id,
                                source_id=request_source,
                                representation="messages",
                                messages=history,
                                provenance={"messages": observed(request_source)},
                                metadata={"history_message_indices": [0, message_index]},
                            ),
                            Sequence(
                                id=output_id,
                                dataset_id=dataset.id,
                                source_id=request_source,
                                representation="text",
                                text=message["content"],
                                provenance={"text": observed(request_source)},
                            ),
                        ]
                    )
                    data.requests.append(
                        Request(
                            id=request_id,
                            dataset_id=dataset.id,
                            source_id=request_source,
                            session_id=session_id,
                            turn_id=turn_id,
                            event_id=event_id,
                            input_sequence_id=input_id,
                            output_sequence_id=output_id,
                            model=row.get("model"),
                            task="chat",
                            domain="conversation",
                            workflow="chat",
                            observed_end_us=iso_microseconds(message.get("timestamp")),
                            time_info=TimeInfo(
                                source_unit="timestamp[us]",
                                resolution_us=1,
                                clock_domain="UTC",
                                event_semantics="backend_receipt_of_full_response; request arrival unknown",
                                relative=False,
                            ),
                            provenance={
                                "request_partition": derived(
                                    request_source, "each_recorded_assistant_response"
                                ),
                                "model": observed(source),
                                "task": derived(source, "chat_corpus_classification"),
                            },
                            metadata={
                                "language": row.get("language"),
                                "redacted": row.get("redacted"),
                                "source_conversation_hash": row["conversation_hash"],
                                "source_turn_identifier": message.get("turn_identifier"),
                                "assistant_message_timestamp_us": iso_microseconds(
                                    message.get("timestamp")
                                ),
                            },
                        )
                    )
                    data.events.append(
                        Event(
                            id=event_id,
                            dataset_id=dataset.id,
                            session_id=session_id,
                            turn_id=turn_id,
                            type="llm_request",
                            request_id=request_id,
                            observed_end_us=iso_microseconds(message.get("timestamp")),
                        )
                    )
                    data.turns.append(
                        Turn(
                            id=turn_id,
                            dataset_id=dataset.id,
                            session_id=session_id,
                            index=len(data.turns),
                            event_ids=[event_id],
                            root_ids=[event_id],
                            sink_ids=[event_id],
                            observed_end_us=iso_microseconds(message.get("timestamp")),
                            provenance={
                                "partition": derived(request_source, "recorded_assistant_response")
                            },
                        )
                    )
                data.sessions.append(
                    Session(
                        id=session_id,
                        dataset_id=dataset.id,
                        source_id=source,
                        turn_ids=[t.id for t in data.turns],
                        model=row.get("model"),
                        task="chat",
                        observed_end_us=iso_microseconds(row.get("timestamp")),
                        metadata={
                            "source_turn_count": row.get("turn"),
                            "source_conversation_hash": row["conversation_hash"],
                        },
                        provenance={"membership": observed(source)},
                    )
                )
                emitted += len(data.requests)
                index += 1
                yield data

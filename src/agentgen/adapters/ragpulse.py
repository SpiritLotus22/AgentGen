"""RAGPulse trace rows and conversation membership, without inferred dependencies."""

from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar

from agentgen.adapters.base import SourceAdapter, iter_jsonl, observed
from agentgen.schema import CorpusData, DatasetRevision, Request, Session, TimeInfo

_COMPONENTS = {"sys_prompt", "passages_ids", "history", "user_input", "web_search"}


class RAGPulseAdapter(SourceAdapter):
    name = "ragpulse"
    license = "MIT"
    source_url = "https://github.com/flashserve/RAGPulse"
    redistribution_allowed = True
    capabilities = ("length_open_loop", "session_membership")
    limitations = (
        "Use 0_trace.jsonl. Component IDs are scoped by dataset and field, with no token-prefix guarantee.",
        "Conversation membership only. No turn boundaries, causal edges, completion times or model labels.",
        "Source input length is authoritative. Component lengths may be missing or non-additive.",
    )
    field_dictionary: ClassVar[dict[str, str]] = {
        "timestamp": "whole seconds from the beginning of the trace",
        "input_length": "reported total input tokens",
        "output_length": "reported output tokens",
        "session_id": "source conversation identifier",
        "hash_ids": "ordered component references within each field, stored as metadata.hash_ids",
    }

    def batches(
        self, path: str | Path, dataset: DatasetRevision, *, limit: int | None = None
    ) -> Iterator[CorpusData]:
        # Requests from one conversation can be interleaved throughout the trace.
        groups = defaultdict(list)
        for index, row in iter_jsonl(path):
            if (
                not isinstance(row, dict)
                or row.keys() != self.field_dictionary.keys()
                or not isinstance(row["session_id"], str)
                or not row["session_id"].strip()
                or not isinstance(row["timestamp"], str)
                or not row["timestamp"].isascii()
                or not row["timestamp"].isdigit()
                or any(
                    type(row[k]) is not int or row[k] < 0 for k in ("input_length", "output_length")
                )
                or not isinstance(row["hash_ids"], dict)
                or row["hash_ids"].keys() != _COMPONENTS
                or any(
                    not isinstance(ids, list) or any(type(v) is not int for v in ids)
                    for ids in row["hash_ids"].values()
                )
            ):
                raise ValueError(f"invalid RAGPulse trace at row {index}")
            groups[row["session_id"]].append((index, row))

        emitted = 0
        for key, members in groups.items():
            if limit is not None and emitted >= limit:
                break
            sid = self.identity(dataset, "session", key)
            session = Session(
                id=sid,
                source_id=key,
                dataset_id=dataset.id,
                provenance={"membership": observed("session_id")},
            )
            requests = []
            for index, row in members:
                source = f"{Path(path).name}:{index}"
                requests.append(
                    Request(
                        id=self.identity(dataset, "request", source),
                        source_id=source,
                        dataset_id=dataset.id,
                        session_id=sid,
                        task="rag",
                        input_length=row["input_length"],
                        output_length=row["output_length"],
                        source_input_length=row["input_length"],
                        source_output_length=row["output_length"],
                        input_length_exact=True,
                        output_length_exact=True,
                        input_length_semantics="full",
                        output_length_semantics="source_reported_output_tokens",
                        observed_arrival_us=int(row["timestamp"]) * 1_000_000,
                        time_info=TimeInfo(
                            source_unit="s",
                            resolution_us=1_000_000,
                            clock_domain=dataset.id,
                            relative=True,
                            quantized=True,
                            event_semantics="request_submission",
                        ),
                        metadata={"hash_ids": row["hash_ids"], "source_order": index},
                        provenance={
                            k: observed(source)
                            for k in (
                                "session_id",
                                "input_length",
                                "output_length",
                                "observed_arrival_us",
                                "metadata",
                            )
                        },
                    )
                )
            emitted += len(requests)
            yield CorpusData(sessions=[session], requests=requests)

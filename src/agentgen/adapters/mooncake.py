"""Mooncake FAST25 real traces with 512-token remapped prefix blocks."""

from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar

from agentgen.adapters.base import SourceAdapter, iter_jsonl, microseconds, observed
from agentgen.schema import Block, CorpusData, DatasetRevision, Request, Sequence, TimeInfo


class MooncakeAdapter(SourceAdapter):
    name = "mooncake"
    license = "Apache-2.0"
    source_url = "https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release"
    redistribution_allowed = True
    capabilities = ("length_open_loop", "prefix_open_loop")
    limitations = (
        "512-token hash resolution; fine token identity and Session membership are unknown",
        "real versus synthetic release file must be selected explicitly",
    )
    field_dictionary: ClassVar[dict[str, str]] = {
        "timestamp": "relative request arrival, milliseconds",
        "input_length": "full source input tokens",
        "output_length": "source output tokens",
        "hash_ids": "remapped 512-token prefix blocks; namespace is source file",
    }

    def batches(
        self, path: str | Path, dataset: DatasetRevision, *, limit: int | None = None
    ) -> Iterator[CorpusData]:
        if "synthetic" in Path(path).name.lower():
            raise ValueError(
                "real Mooncake adapter rejects synthetic release; use an explicitly synthetic provider"
            )
        for index, row in iter_jsonl(path):
            if limit is not None and index >= limit:
                break
            source = f"{Path(path).name}:{index}"
            isl, osl = int(row["input_length"]), int(row["output_length"])
            hashes = row.get("hash_ids")
            sequences = []
            sequence_id = None
            if hashes is not None:
                if len(hashes) > (isl + 511) // 512:
                    raise ValueError(f"Mooncake {source}: excess hash blocks")
                sequence_id = self.identity(dataset, "sequence", source)
                covered = min(isl, 512 * len(hashes))
                sequences.append(
                    Sequence(
                        id=sequence_id,
                        dataset_id=dataset.id,
                        source_id=source,
                        length=isl,
                        representation="symbolic",
                        blocks=[
                            Block(
                                identity=str(value),
                                namespace=dataset.id,
                                token_count=min(512, isl - 512 * i),
                                hash_kind="cumulative_prefix",
                                scope="global",
                                exact=False,
                            )
                            for i, value in enumerate(hashes)
                        ],
                        unknown_tail_length=isl - covered,
                        provenance={"blocks": observed(source)},
                        metadata={
                            "source_block_size": 512,
                            "hash_semantics": "released reusable prefix block identity",
                            "fine_token_identity": "unknown",
                        },
                    )
                )
            request = Request(
                id=self.identity(dataset, "request", source),
                source_id=source,
                dataset_id=dataset.id,
                input_length=isl,
                output_length=osl,
                source_input_length=isl,
                source_output_length=osl,
                input_length_exact=True,
                output_length_exact=True,
                input_sequence_id=sequence_id,
                output_length_semantics="source_output_tokens",
                observed_arrival_us=microseconds(row.get("timestamp"), "ms"),
                time_info=TimeInfo(
                    source_unit="ms",
                    resolution_us=1000,
                    clock_domain=dataset.id,
                    event_semantics="request_arrival",
                    relative=True,
                ),
                provenance={
                    field: observed(source)
                    for field in ("input_length", "output_length", "observed_arrival_us")
                },
            )
            yield CorpusData(requests=[request], sequences=sequences)

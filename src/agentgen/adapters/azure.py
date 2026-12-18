"""Azure 2023/2024 length-only CSV. No Session or Prefix is inferred."""

from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar

from agentgen.adapters.base import SourceAdapter, iso_microseconds, iter_csv, observed
from agentgen.schema import CorpusData, DatasetRevision, Request, TimeInfo


class AzureAdapter(SourceAdapter):
    name = "azure"
    license = "CC-BY-4.0"
    source_url = "https://github.com/Azure/AzurePublicDataset"
    redistribution_allowed = True
    capabilities = ("length_open_loop",)
    limitations = (
        "model, tokenizer, Session, Prefix and original timestamp timezone are not supplied",
    )
    field_dictionary: ClassVar[dict[str, str]] = {
        "TIMESTAMP": "invocation time; parsed to us, source timezone unknown",
        "ContextTokens": "full context tokens; source tokenizer unknown",
        "GeneratedTokens": "generated output tokens",
    }

    def batches(
        self, path: str | Path, dataset: DatasetRevision, *, limit: int | None = None
    ) -> Iterator[CorpusData]:
        batch = []
        for index, row in iter_csv(path):
            if limit is not None and index >= limit:
                break
            source = f"{Path(path).name}:{index}"
            isl, osl = int(row["ContextTokens"]), int(row["GeneratedTokens"])
            batch.append(
                Request(
                    id=self.identity(dataset, "request", source),
                    source_id=source,
                    dataset_id=dataset.id,
                    input_length=isl,
                    output_length=osl,
                    source_input_length=isl,
                    source_output_length=osl,
                    input_length_exact=True,
                    output_length_exact=True,
                    output_length_semantics="generated_source_tokens",
                    observed_arrival_us=iso_microseconds(row["TIMESTAMP"]),
                    time_info=TimeInfo(
                        source_unit="ISO8601",
                        resolution_us=None,
                        clock_domain=f"{dataset.id}:source_time",
                        event_semantics="invocation",
                        relative=False,
                    ),
                    provenance={
                        field: observed(source)
                        for field in ("input_length", "output_length", "observed_arrival_us")
                    },
                )
            )
            if len(batch) == 4096:
                yield CorpusData(requests=batch)
                batch = []
        if batch:
            yield CorpusData(requests=batch)

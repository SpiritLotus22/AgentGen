"""BurstGPT first-period six-column trace, including zero-output requests."""

from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar

from agentgen.adapters.base import SourceAdapter, iter_csv, microseconds, observed
from agentgen.schema import CorpusData, DatasetRevision, Request, TimeInfo

_COLUMNS = {"Timestamp", "Model", "Request tokens", "Response tokens", "Total tokens", "Log Type"}


class BurstGPTAdapter(SourceAdapter):
    name = "burstgpt"
    license = "CC-BY-4.0"
    source_url = "https://github.com/HPMLL/BurstGPT"
    redistribution_allowed = True
    capabilities = ("length_open_loop",)
    limitations = (
        "Only the six-column BurstGPT_1 schema is supported. No session, latency, TTFT or prefix ID.",
        "Zero output is retained as reported. Per-request error codes and causes are unknown.",
    )
    field_dictionary: ClassVar[dict[str, str]] = {
        "Timestamp": "submission seconds from midnight on first day",
        "Model": "source model label",
        "Request tokens": "reported input count",
        "Response tokens": "reported output count including zeros",
        "Total tokens": "sum of reported input and output",
        "Log Type": "conversation or API log, not a session identifier",
    }

    def batches(
        self, path: str | Path, dataset: DatasetRevision, *, limit: int | None = None
    ) -> Iterator[CorpusData]:
        batch = []
        for index, row in iter_csv(path):
            if limit is not None and index >= limit:
                break
            if row.keys() != _COLUMNS or not all(row.values()):
                raise ValueError(f"expected BurstGPT_1 six-column schema at row {index}")
            isl, osl, total = (
                int(row[k]) for k in ("Request tokens", "Response tokens", "Total tokens")
            )
            if isl + osl != total:
                raise ValueError(f"inconsistent BurstGPT token counts at row {index}")
            source = f"{Path(path).name}:{index}"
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
                    output_length_semantics="source_reported_output_tokens",
                    observed_arrival_us=microseconds(int(row["Timestamp"]), "s"),
                    time_info=TimeInfo(
                        source_unit="s",
                        resolution_us=1_000_000,
                        clock_domain=dataset.id,
                        event_semantics="request_submission",
                        relative=True,
                        quantized=True,
                    ),
                    model=row["Model"],
                    metadata={"log_type": row["Log Type"], "total_tokens": total},
                    provenance={
                        field: observed(source)
                        for field in (
                            "input_length",
                            "output_length",
                            "observed_arrival_us",
                            "model",
                            "metadata",
                        )
                    },
                )
            )
            if len(batch) == 4096:
                yield CorpusData(requests=batch)
                batch = []
        if batch:
            yield CorpusData(requests=batch)

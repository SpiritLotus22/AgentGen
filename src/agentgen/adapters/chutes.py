"""Chutes request metadata; cached tokens are historical telemetry only."""

from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar

from agentgen.adapters.base import SourceAdapter, iso_microseconds, observed
from agentgen.schema import CorpusData, DatasetRevision, Provenance, Request, TimeInfo


class ChutesAdapter(SourceAdapter):
    name = "chutes"
    version = "1.1"
    license = "CC-BY-4.0"
    source_url = "https://github.com/HarvardMadSys/chutes_workload"
    redistribution_allowed = True
    capabilities = ("length_open_loop",)
    limitations = (
        "cached-token counts describe source runtime, not Prefix identity or future cache hit",
        "Session membership is unobserved",
        "user key requires rehash_round to distinguish rotations",
    )
    field_dictionary: ClassVar[dict[str, str]] = {
        "invocation_id": "source request identity",
        "it": "source input tokens",
        "ot": "source output tokens",
        "ct": "historically cached tokens",
        "started_at": "normalized trace-relative timestamp[us]",
        "completed_at": "normalized timestamp[us], same origin",
        "user_id,rehash_round": "rotating anonymized client identity",
    }

    def batches(
        self, path: str | Path, dataset: DatasetRevision, *, limit: int | None = None
    ) -> Iterator[CorpusData]:
        import pyarrow.parquet as pq

        count = 0
        parquet = pq.ParquetFile(path)
        wanted = [
            name
            for name in (
                "invocation_id",
                "function_name",
                "chute_id",
                "user_id",
                "rehash_round",
                "instance_id",
                "started_at",
                "completed_at",
                "it",
                "ot",
                "ct",
                "ttft",
            )
            if name in parquet.schema_arrow.names
        ]
        for batch in parquet.iter_batches(batch_size=4096, columns=wanted):
            output = []
            for row in batch.to_pylist():
                if limit is not None and count >= limit:
                    break
                source = str(row["invocation_id"])
                arrival = iso_microseconds(row.get("started_at"))
                finish = iso_microseconds(row.get("completed_at"))
                duration = (
                    finish - arrival
                    if arrival is not None and finish is not None and finish >= arrival
                    else None
                )
                output.append(
                    Request(
                        id=self.identity(dataset, "request", source),
                        dataset_id=dataset.id,
                        source_id=source,
                        input_length=row.get("it"),
                        output_length=row.get("ot"),
                        source_input_length=row.get("it"),
                        source_output_length=row.get("ot"),
                        input_length_exact=True if row.get("it") is not None else None,
                        output_length_exact=True if row.get("ot") is not None else None,
                        output_length_semantics="source_generated_tokens",
                        model=str(row["chute_id"]) if row.get("chute_id") is not None else None,
                        client_id=f"{row['user_id']}:{row['rehash_round']}"
                        if row.get("user_id") is not None and row.get("rehash_round") is not None
                        else None,
                        observed_arrival_us=arrival,
                        observed_end_us=finish,
                        observed_duration_us=duration,
                        time_info=TimeInfo(
                            source_unit="timestamp[us]",
                            resolution_us=1,
                            clock_domain=dataset.id,
                            relative=True,
                            event_semantics="API_invocation_start",
                            base="normalized trace origin encoded as timestamp",
                        ),
                        provenance={
                            field: observed(source)
                            if value is not None
                            else Provenance(state="unknown", source=source)
                            for field, value in {
                                "input_length": row.get("it"),
                                "output_length": row.get("ot"),
                                "observed_arrival_us": arrival,
                                "observed_end_us": finish,
                            }.items()
                        },
                        metadata={
                            "source_cached_tokens": row.get("ct"),
                            "source_ttft": row.get("ttft"),
                            "source_model_id": row.get("chute_id"),
                            "source_function": row.get("function_name"),
                            "negative_observed_duration": arrival is not None
                            and finish is not None
                            and finish < arrival,
                        },
                    )
                )
                count += 1
            if output:
                yield CorpusData(requests=output)
            if limit is not None and count >= limit:
                break

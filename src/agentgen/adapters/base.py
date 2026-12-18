"""Source-specific parsing and common immutable ingestion/audit contracts."""

from __future__ import annotations

import csv
import gzip
import io
import json
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path
from typing import Any, ClassVar

from agentgen.download import file_sha256
from agentgen.schema import CorpusData, DatasetRevision, Provenance, stable_id

ADAPTER_VERSION = "1.0"


def microseconds(value: Any, unit: str) -> int | None:
    if value is None:
        return None
    factors = {"s": Decimal(1_000_000), "ms": Decimal(1000), "us": Decimal(1)}
    result = Decimal(str(value)) * factors[unit]
    if not result.is_finite():
        raise ValueError("non-finite timestamp")
    return int(result.to_integral_value(rounding=ROUND_HALF_EVEN))


def iso_microseconds(value: Any) -> int | None:
    if value is None:
        return None
    dt = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    # Azure publishes naive timestamps; its unknown timezone is recorded in TimeInfo.
    dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    delta = dt - datetime(1970, 1, 1, tzinfo=UTC)
    return delta.days * 86_400_000_000 + delta.seconds * 1_000_000 + delta.microseconds


def observed(locator: str) -> Provenance:
    return Provenance(state="observed", source=locator, version=ADAPTER_VERSION)


def derived(locator: str, method: str, **parameters: Any) -> Provenance:
    return Provenance(
        state="derived",
        source=locator,
        method=method,
        version=ADAPTER_VERSION,
        parameters=parameters,
    )


def iter_jsonl(path: str | Path) -> Iterator[tuple[int, dict]]:
    path = Path(path)
    if path.suffix == ".zst":
        import zstandard

        with (
            path.open("rb") as raw,
            zstandard.ZstdDecompressor().stream_reader(raw) as binary,
            io.TextIOWrapper(binary, encoding="utf-8") as stream,
        ):
            for index, line in enumerate(stream):
                if line.strip():
                    yield index, json.loads(line)
    else:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            for index, line in enumerate(stream):
                if line.strip():
                    yield index, json.loads(line)


def iter_csv(path: str | Path) -> Iterator[tuple[int, dict]]:
    opener = gzip.open if Path(path).suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        yield from enumerate(csv.DictReader(stream))


class SourceAdapter(ABC):
    name: str
    version: str = ADAPTER_VERSION
    license: str = "unknown"
    source_url: str
    redistribution_allowed: bool = False
    capabilities: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    field_dictionary: ClassVar[dict[str, Any]] = {}

    def revision(
        self, path: str | Path, source_revision: str, *, source_url: str | None = None
    ) -> DatasetRevision:
        checksum = file_sha256(path)
        identity = f"{self.name}:{source_revision}:{checksum[:16]}"
        return DatasetRevision(
            id=identity,
            dataset_id=self.name,
            revision=source_revision,
            adapter=self.name,
            adapter_version=self.version,
            source_url=source_url or self.source_url,
            checksum=checksum,
            license=self.license,
            redistribution_allowed=self.redistribution_allowed,
            restrictions=list(self.limitations),
            capabilities=list(self.capabilities),
            field_dictionary=self.field_dictionary,
            metadata={"raw_filename": Path(path).name, "raw_bytes": Path(path).stat().st_size},
        )

    def identity(self, dataset: DatasetRevision, kind: str, source: str | int) -> str:
        return stable_id(dataset.id, dataset.checksum or dataset.revision, kind, str(source))

    @abstractmethod
    def batches(
        self, path: str | Path, dataset: DatasetRevision, *, limit: int | None = None
    ) -> Iterator[CorpusData]:
        """Yield bounded independent records or complete observed sessions."""


class AuditAccumulator:
    """Incremental metadata audit; no text or token payloads are logged."""

    def __init__(self) -> None:
        self.rows = 0
        self.entities: Counter = Counter()
        self.missing: Counter = Counter()
        self.provenance: Counter = Counter()
        self.statuses: Counter = Counter()
        self.lengths = {
            name: {"n": 0, "sum": 0, "min": None, "max": None}
            for name in ("input_length", "output_length")
        }
        self.time_min: int | None = None
        self.time_max: int | None = None
        self.previous_time: int | None = None
        self.adjacent_ties = 0
        self.out_of_order = 0

    def add(self, data: CorpusData) -> None:
        for table in ("requests", "sessions", "turns", "events", "edges", "sequences", "contexts"):
            self.entities[table] += len(getattr(data, table))
        for request in data.requests:
            self.rows += 1
            self.statuses[str(request.status)] += 1
            for field in (
                "input_length",
                "output_length",
                "session_id",
                "turn_id",
                "observed_arrival_us",
                "model",
                "tokenizer",
            ):
                if getattr(request, field) is None:
                    self.missing[field] += 1
            for field, state in request.provenance.items():
                self.provenance[f"{field}:{state.state}"] += 1
            for name, summary in self.lengths.items():
                value = getattr(request, name)
                if value is not None:
                    summary["n"] += 1
                    summary["sum"] += value
                    summary["min"] = value if summary["min"] is None else min(value, summary["min"])
                    summary["max"] = value if summary["max"] is None else max(value, summary["max"])
            time = request.observed_arrival_us
            if time is not None:
                self.time_min = time if self.time_min is None else min(time, self.time_min)
                self.time_max = time if self.time_max is None else max(time, self.time_max)
                if self.previous_time is not None:
                    self.adjacent_ties += time == self.previous_time
                    self.out_of_order += time < self.previous_time
                self.previous_time = time

    def report(self) -> dict:
        return {
            "requests": self.rows,
            "entities": dict(self.entities),
            "missing": dict(self.missing),
            "provenance_field_counts": dict(self.provenance),
            "request_statuses": dict(self.statuses),
            "lengths": {
                name: {**s, "mean": s["sum"] / s["n"] if s["n"] else None}
                for name, s in self.lengths.items()
            },
            "time": {
                "min_us": self.time_min,
                "max_us": self.time_max,
                "adjacent_ties_in_source_order": self.adjacent_ties,
                "source_order_decreases": self.out_of_order,
            },
            "filtered_requests": 0,
            "failure_policy": "invalid raw records raise; no silent filtering",
        }

"""Strict, length-only import of a user's own independent requests."""

import csv
import json
from itertools import islice
from pathlib import Path
from typing import ClassVar

from agentgen.adapters.base import SourceAdapter, observed
from agentgen.errors import AgentGenError
from agentgen.schema import CorpusData, Provenance, Request, TimeInfo

_REQUIRED = {"id", "input_length", "output_length"}
_ALLOWED = _REQUIRED | {"observed_arrival_us", "provenance"}


def _object(pairs):
    row = dict(pairs)
    if len(pairs) != len(row):
        raise AgentGenError("duplicate JSON field")
    return row


def _fields(names):
    if not _REQUIRED <= set(names) <= _ALLOWED or len(names) != len(set(names)):
        raise AgentGenError(
            "expected unique fields id, input_length, output_length "
            "and optionally observed_arrival_us, provenance"
        )


def _rows(stream, csv_format):
    if csv_format:
        reader = csv.reader(stream, strict=True)
        try:
            header = next(reader, [])
            _fields(header)
            for values in reader:
                if len(values) != len(header):
                    raise AgentGenError("field count differs from header")
                yield reader.line_num, dict(zip(header, values, strict=True))
        except (csv.Error, AgentGenError) as exc:
            raise AgentGenError(f"CSV line {max(1, reader.line_num)}: {exc}") from exc
    else:
        for line, text in enumerate(stream, 1):
            try:
                row = json.loads(text, object_pairs_hook=_object)
                if not isinstance(row, dict):
                    raise AgentGenError("expected a JSON object")
                _fields(row)
            except (ValueError, RecursionError) as exc:
                reason = str(exc) if isinstance(exc, AgentGenError) else "invalid JSON"
                raise AgentGenError(f"JSONL line {line}: {reason}") from exc
            yield line, row


def _integer(row, field, line, csv_format):
    value = row.get(field)
    if value is None or (csv_format and value == ""):
        return None
    if csv_format and value.isascii() and value.isdecimal() and len(value) <= 19:
        value = int(value)
    if type(value) is not int or not 0 <= value < 2**63:
        raise AgentGenError(f"line {line}: {field} must be a nonnegative int64 or missing")
    return value


class LocalAdapter(SourceAdapter):
    name = "local"
    source_url = "urn:agentgen:local"
    capabilities = ("length_open_loop",)
    limitations = ("user-provided independent requests, no redistribution permission assumed",)
    field_dictionary: ClassVar[dict[str, str]] = {
        "id": "unique opaque source ID",
        "input_length": "full input tokens",
        "output_length": "output tokens, not a generation guarantee",
        "observed_arrival_us": "optional measured request arrival in a single clock domain",
        "provenance": "user declaration for the two lengths only, default unknown",
    }

    def batches(self, path, dataset, *, limit=None):
        path = Path(path)
        csv_format = path.suffix.lower() == ".csv"
        if not csv_format and path.suffix.lower() != ".jsonl":
            raise AgentGenError("local input requires a .csv or .jsonl file")
        batch = []
        line = None
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for line, row in islice(_rows(stream, csv_format), limit):
                source_id = row["id"]
                if not isinstance(source_id, str) or not source_id.strip():
                    raise AgentGenError(f"line {line}: id must be a nonempty string")
                state = row.get("provenance")
                if state is None or (csv_format and state == ""):
                    state = "unknown"
                if state not in ("observed", "synthetic", "unknown"):
                    raise AgentGenError(
                        f"line {line}: provenance must be observed, synthetic or unknown"
                    )
                lengths = {
                    k: _integer(row, k, line, csv_format) for k in ("input_length", "output_length")
                }
                arrival = _integer(row, "observed_arrival_us", line, csv_format)
                locator = f"line:{line}"
                provenance = {
                    field: Provenance(state=state if n is not None else "unknown", source=locator)
                    for field, n in lengths.items()
                }
                timing = None
                if arrival is not None:
                    timing = TimeInfo(
                        source_unit="us", clock_domain=dataset.id, event_semantics="invocation"
                    )
                    provenance["observed_arrival_us"] = observed(locator)
                batch.append(
                    Request(
                        id=self.identity(dataset, "request", source_id),
                        source_id=source_id,
                        dataset_id=dataset.id,
                        **lengths,
                        source_input_length=lengths["input_length"],
                        source_output_length=lengths["output_length"],
                        observed_arrival_us=arrival,
                        time_info=timing,
                        provenance=provenance,
                    )
                )
                if len(batch) == 4096:
                    yield CorpusData(requests=batch)
                    batch = []
        if line is None:
            raise AgentGenError("empty local input: at least one request is required")
        if batch:
            yield CorpusData(requests=batch)

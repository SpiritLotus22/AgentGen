"""SyFI TraceLab sanitized round traces. Never infer service times or identities."""

from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar

from agentgen.adapters.base import SourceAdapter, iter_jsonl, observed
from agentgen.schema import CorpusData, DatasetRevision, Request, Session

# No command skeletons, command arguments, local paths or tool text in canonical metadata.
_TOOL_FIELDS = (
    "tool_index",
    "tool_name",
    "tool_call_id",
    "emitted_at",
    "result_at",
    "input_chars",
    "result_chars",
    "tool_wall_latency_ms",
    "tool_internal_latency_ms",
    "is_error",
    "continuation_of_tool_call_id",
)
_EVENT_FIELDS = (
    "event_type",
    "timestamp",
    "source",
    "tool_call_id",
    "tool_index",
    "content_chars",
    "result_chars",
)
_ROUND_FIELDS = (
    "round_index",
    "round_id",
    "prefix_tokens",
    "newly_append_tokens",
    "reasoning_output_tokens",
    "claude_uncached_input_tokens",
    "claude_cache_read_input_tokens",
    "claude_cache_creation_input_tokens",
    "current_input_event_count",
    "current_user_message_count",
    "current_tool_result_count",
    "current_user_message_chars",
    "current_tool_result_chars",
    "current_input_chars",
    "first_input_event_type",
)


def _pick(row, fields):
    return {k: row[k] for k in fields if k in row}


class TraceLabAdapter(SourceAdapter):
    name = "tracelab"
    license = "CC-BY-4.0"
    source_url = "https://github.com/uw-syfi/TraceLab"
    redistribution_allowed = True
    capabilities = ("length_open_loop", "session_membership", "tool_timing_metadata")
    limitations = (
        "Recorded input/output event times are not gateway arrivals, TTFT or service durations.",
        "Prefix token counts have no block or content identity.",
        "Turn labels are partial. Tool dependencies and cross-session agent links are unknown.",
        "Keep SyFI attribution. No re-identification. Commands and tool inputs are excluded.",
    )
    field_dictionary: ClassVar[dict[str, str]] = {
        "session_id": "source coding session, which may span non-contiguous lines",
        "trace_key": "source round identity",
        "input_tokens_total": "source total input, including prefix_tokens",
        "output_tokens": "reported output, reasoning counts retained separately without addition",
        "timing_events": "ordered event timestamps in original ISO format",
        "tools": "source tool timing and size metadata, without command content",
    }

    def batches(
        self, path: str | Path, dataset: DatasetRevision, *, limit: int | None = None
    ) -> Iterator[CorpusData]:
        # A source Session may resume after another project. Select whole
        # sessions in first-occurrence order before streaming their records.
        sizes = Counter(row["session_id"] for _, row in iter_jsonl(path))
        remaining = {}
        total = 0
        for sid, n in sizes.items():
            if limit is not None and total >= limit:
                break
            remaining[sid] = n
            total += n
        pending = defaultdict(list)
        for i, row in iter_jsonl(path):
            sid = row["session_id"]
            if sid not in remaining:
                continue
            a, b, c = (
                row[k] for k in ("input_tokens_total", "prefix_tokens", "newly_append_tokens")
            )
            if a != b + c or min(a, b, c) < 0:
                raise ValueError(f"invalid TraceLab input split at source row {i}")
            source = row["trace_key"]
            session_id = self.identity(dataset, "session", sid)
            provenance = observed(f"row:{i}")
            meta = _pick(row, _ROUND_FIELDS)
            meta.update(
                source_row=i,
                source_turn_id=row.get("turn_id"),
                timing_events=[_pick(e, _EVENT_FIELDS) for e in row["timing_events"]],
                tools=[_pick(t, _TOOL_FIELDS) for t in row["tools"]],
            )
            pending[sid].append(
                Request(
                    id=self.identity(dataset, "request", source),
                    dataset_id=dataset.id,
                    source_id=source,
                    session_id=session_id,
                    model=row["model"],
                    client_id=row["user"],
                    harness=row["provider"],
                    task="coding_agent",
                    workflow="agent",
                    input_length=a,
                    source_input_length=a,
                    output_length=row["output_tokens"],
                    source_output_length=row["output_tokens"],
                    input_length_exact=True,
                    output_length_exact=True,
                    output_length_semantics="source_reported_output_tokens",
                    metadata=meta,
                    provenance=dict.fromkeys(
                        (
                            "input_length",
                            "output_length",
                            "model",
                            "session_id",
                            "client_id",
                            "harness",
                            "metadata",
                        ),
                        provenance,
                    ),
                )
            )
            remaining[sid] -= 1
            if not remaining[sid]:
                requests = pending.pop(sid)
                if any(
                    r.harness != row["provider"] or r.client_id != row["user"] for r in requests
                ):
                    raise ValueError("conflicting provider or user within TraceLab session")
                session = Session(
                    id=session_id,
                    dataset_id=dataset.id,
                    source_id=sid,
                    client_id=row["user"],
                    harness=row["provider"],
                    task="coding_agent",
                    provenance={"membership": observed("source session_id")},
                    metadata={
                        "execution_dependencies_complete": False,
                        "source_rows": len(requests),
                    },
                )
                yield CorpusData(requests=requests, sessions=[session])
                del remaining[sid]
                if not remaining:
                    break
        if remaining:
            raise ValueError("incomplete TraceLab session scan")

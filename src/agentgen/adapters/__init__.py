"""Public source registry and auditable immutable ingestion."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agentgen.content import LocalTokenizer
    from agentgen.corpus import Corpus

from agentgen.adapters.agentx import AgentXAdapter
from agentgen.adapters.azure import AzureAdapter
from agentgen.adapters.bailian import BailianAdapter
from agentgen.adapters.base import AuditAccumulator, SourceAdapter
from agentgen.adapters.burstgpt import BurstGPTAdapter
from agentgen.adapters.chutes import ChutesAdapter
from agentgen.adapters.freeinference import FreeInferenceAdapter
from agentgen.adapters.local import LocalAdapter
from agentgen.adapters.mooncake import MooncakeAdapter
from agentgen.adapters.ragpulse import RAGPulseAdapter
from agentgen.adapters.text_tasks import HumanEvalAdapter, SquadAdapter
from agentgen.adapters.tracelab import TraceLabAdapter
from agentgen.adapters.wildchat import WildChatAdapter

REGISTRY: dict[str, type[SourceAdapter]] = {
    adapter.name: adapter
    for adapter in (
        AzureAdapter,
        MooncakeAdapter,
        BailianAdapter,
        WildChatAdapter,
        AgentXAdapter,
        FreeInferenceAdapter,
        LocalAdapter,
        ChutesAdapter,
        TraceLabAdapter,
        BurstGPTAdapter,
        RAGPulseAdapter,
        SquadAdapter,
        HumanEvalAdapter,
    )
}


def register(name: str, adapter: type[SourceAdapter]) -> None:
    if name in REGISTRY:
        raise ValueError(f"adapter already registered: {name}")
    if not issubclass(adapter, SourceAdapter):
        raise TypeError("adapter must inherit SourceAdapter")
    REGISTRY[name] = adapter


def get_adapter(name: str) -> SourceAdapter:
    try:
        return REGISTRY[name]()
    except KeyError:
        raise ValueError(f"unknown adapter: {name}") from None


def list_sources() -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "adapter_version": cls.version,
            "license": cls.license,
            "url": cls.source_url,
            "capabilities": list(cls.capabilities),
            "limitations": list(cls.limitations),
        }
        for name, cls in sorted(REGISTRY.items())
    ]


def ingest(
    source: str,
    raw_path: str | Path,
    destination: str | Path,
    *,
    source_revision: str,
    limit: int | None = None,
    source_url: str | None = None,
    tokenizer: LocalTokenizer | None = None,
) -> Corpus:
    """Stream complete adapter units into a new immutable Corpus revision.

    ``limit`` is a lower stopping threshold for structured sources: the final
    included Session remains complete. The actual count is always reported.
    """
    from agentgen.corpus import Corpus, CorpusWriter

    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError(
            "limit must be a positive integer; structured unit boundaries are preserved"
        )
    adapter = get_adapter(source)
    dataset = adapter.revision(raw_path, source_revision, source_url=source_url)
    destination = Path(destination)
    recipe = {
        "source": source,
        "source_revision": source_revision,
        "raw_sha256": dataset.checksum,
        "limit": limit,
        "adapter_version": adapter.version,
    }
    if tokenizer is not None:
        from agentgen.content import tokenize_data

        tokenizer.require_unmodified_lengths()
        if "text" not in adapter.capabilities and "messages" not in adapter.capabilities:
            raise ValueError("tokenized import needs text or messages")
        recipe["tokenizer"] = tokenizer.manifest
        dataset.metadata["target_tokenizer"] = tokenizer.manifest
    if destination.exists():
        existing = Corpus(destination)
        if existing.manifest.get("metadata", {}).get("ingestion_recipe") != recipe:
            raise FileExistsError("existing Corpus uses a different ingestion recipe")
        # Corpus() has already verified all shard hashes and row counts.
        return existing
    audit = AuditAccumulator()
    writer = CorpusWriter(destination, metadata={"ingestion_recipe": recipe})
    # Keep whole-session semantics, but bound writes of large symbolic payloads.
    thresholds = dict.fromkeys(
        ("requests", "sequences", "sessions", "turns", "events", "edges", "contexts"), 4096
    )
    thresholds["sequences"] = 512 if tokenizer is not None else 32
    buffers = {table: [] for table in thresholds}
    for data in adapter.batches(raw_path, dataset, limit=limit):
        if tokenizer is not None:
            data.datasets = [dataset]
            data, _ = tokenize_data(data, tokenizer)
        audit.add(data)
        for table, size in thresholds.items():
            rows = getattr(data, table)
            if not rows:
                continue
            buffer = buffers[table]
            buffer.extend(rows)
            # Slice in one pass, without shifting the whole list on every write.
            end = len(buffer) // size * size
            for start in range(0, end, size):
                writer.write(table, buffer[start : start + size])
            if end:
                del buffer[:end]
    for table, rows in buffers.items():
        if rows:
            writer.write(table, rows)
    dataset.audit = audit.report()
    writer.write("datasets", [dataset])
    writer.metadata["audit"] = dataset.audit
    corpus = writer.finish()
    report = {
        "dataset": dataset.model_dump(mode="json"),
        "audit": dataset.audit,
        "selection": {
            "limit_requested": limit,
            "unit_boundary": "whole_session_for_structured_sources",
        },
        "raw_path": str(Path(raw_path).resolve()),
    }
    # Audit sidecar is separate from immutable table data and included by callers.
    destination.with_name(destination.name + ".audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return corpus


__all__ = ["get_adapter", "ingest", "list_sources", "register"]

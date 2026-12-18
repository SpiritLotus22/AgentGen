"""Selection-aware figures grounded in frozen source identities and actual output."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.dataset as ds

from .artifact import Artifact, resolve_arrival_driver
from .corpus import Corpus
from .errors import AgentGenError
from .prefix import prefix_metrics, resolve_blocks
from .schema import Sequence, request_features

_COLUMNS = [
    "id",
    "dataset_id",
    "input_length",
    "output_length",
    "planned_input_length",
    "planned_output_length",
    "input_sequence_id",
    "observed_arrival_us",
    "tokenizer",
    "model",
]
_CAPACITIES = (0, 1, 4, 16, 64, 256, 1024, 4096, 16384, 65536)


def _row(value, revision=None):
    value = request_features(value)
    return {
        "request_id": value["id"],
        "source_revision": revision,
        "source_request_id": value["id"] if revision else None,
        **{
            key: value.get(key)
            for key in (
                "dataset_id",
                "input_length",
                "output_length",
                "input_sequence_id",
                "observed_arrival_us",
                "tokenizer",
                "model",
            )
        },
    }


def _read_rows(corpus, identities):
    if not identities:
        return {}
    rows = {
        row["id"]: _row(row, corpus.revision)
        for batch in corpus.scan(columns=_COLUMNS, filter=ds.field("id").isin(sorted(identities)))
        for row in batch.to_pylist()
    }
    if set(rows) != set(identities):
        raise AgentGenError(
            "source request identities are missing",
            status="unavailable",
            details={"revision": corpus.revision, "missing": len(set(identities) - set(rows))},
        )
    return rows


def _source_order(rows):
    # With ties/unknown clocks this is a reproducible reference, not observed fine order.
    return sorted(
        rows,
        key=lambda row: (
            row.get("observed_arrival_us") is None,
            row.get("observed_arrival_us") or 0,
            row.get("source_revision") or "",
            row.get("source_request_id") or row["request_id"],
        ),
    )


def _cache_layer(key, label, rows, getters, *, capacities, max_blocks, order_policy):
    result = {
        "key": key,
        "label": label,
        "status": "unavailable",
        "order_policy": order_policy,
        "coverage": {"eligible_requests": len(rows), "valid_requests": 0},
        "prefix_lcp": [],
        "reuse_distance": [],
        "capacities": {},
    }
    if not rows:
        return dict(result, reason="No requests available")
    if len(rows) > 5000:
        return dict(
            result,
            reason="Prefix analysis limited to 5,000 requests; no sampled cache curve inferred",
        )
    resolver, input_ids, loaded_cost = {}, [], 0
    pending = defaultdict(set)
    for row in rows:
        revision = row.get("source_revision")
        identity = row.get("input_sequence_id")
        input_ids.append((revision, identity))
        if identity:
            pending[revision].add(identity)
    while pending:
        current, pending = pending, defaultdict(set)
        for revision, identities in current.items():
            identities = {sid for sid in identities if (revision, sid) not in resolver}
            if not identities:
                continue
            getter = getters.get(revision)
            for sequence in getter(identities) if getter else ():
                scoped = (revision, sequence.id)
                # Scope sequence IDs, not Prefix block identities, by frozen Corpus revision.
                values = sequence.model_dump()
                values["id"] = repr(scoped)
                for part in values["parts"] or ():
                    pending[revision].add(part["sequence_id"])
                    part["sequence_id"] = repr((revision, part["sequence_id"]))
                resolver[scoped] = Sequence.model_validate(values)
                loaded_cost += len(sequence.tokens or ()) + len(sequence.blocks or ())
                if loaded_cost > max_blocks:
                    return dict(
                        result,
                        reason=f"Prefix payload exceeds the {max_blocks:,} block/token budget",
                    )
    lookup = {sequence.id: sequence for sequence in resolver.values()}
    sequences, accesses = [], 0
    for index, scoped in enumerate(input_ids):
        sequence = resolver.get(scoped)
        if sequence is None:
            sequence = Sequence(id=f"missing-input:{index}", length=rows[index].get("input_length"))
        blocks = resolve_blocks(sequence, lookup)
        accesses += len(blocks or ())
        if accesses > max_blocks:
            return dict(
                result, reason=f"Prefix access stream exceeds the {max_blocks:,} block budget"
            )
        sequences.append(sequence)
    metrics = prefix_metrics(sequences, capacities=capacities, resolver=lookup or None)
    valid = metrics["n_valid"]
    result.update(
        status="available" if valid else "unavailable",
        reason=None if valid else "No known scoped Prefix identities or token encoding",
        prefix_lcp=metrics["best_previous_lcp_tokens"],
        reuse_distance=metrics["reference_cache"]["reuse_distance"],
        capacities=metrics["reference_cache"]["capacities"],
        coverage={
            "eligible_requests": len(rows),
            "valid_requests": valid,
            "known_block_accesses": metrics["reference_cache"]["n"],
        },
        potential_reuse_ratio=metrics["potential_reuse_ratio"],
        precision=metrics["precision"],
        cache_model=metrics["reference_cache"]["access_model"],
    )
    return result


def selection_report(
    artifact: Artifact | str | Path,
    *,
    sources=(),
    max_rows=100000,
    prefix=True,
    max_prefix_blocks=500000,
    capacities=_CAPACITIES,
) -> dict:
    """Compare actual candidate/source, selected source occurrences and final requests.

    Old artifacts without a saved candidate pool show the source population, never
    a regenerated optimizer reservoir. Source joins require the frozen revision.
    Metadata backgrounds may be bounded; selected/final length rows stay complete.
    """
    if (
        isinstance(max_rows, bool)
        or not isinstance(max_rows, int)
        or max_rows < 1
        or isinstance(max_prefix_blocks, bool)
        or not isinstance(max_prefix_blocks, int)
        or max_prefix_blocks < 1
    ):
        raise AgentGenError("visualization budgets must be positive integers")
    capacities = list(capacities)
    if not capacities or any(
        isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in capacities
    ):
        raise AgentGenError("cache capacities must be nonnegative integer block counts")
    artifact = artifact if isinstance(artifact, Artifact) else Artifact(artifact)
    if artifact.manifest["counts"]["requests"] > max_rows:
        raise AgentGenError(
            "final workload exceeds visualization row budget; increase max_rows explicitly",
            status="unavailable",
        )
    data = artifact.load()
    manifest = artifact.manifest
    pool = manifest.get("plan", {}).get("candidate_pool")
    if pool is not None and pool.get("version") != "1":
        raise AgentGenError("unsupported saved candidate pool version")
    selections = manifest.get("selection", [])
    counts, output_sources = Counter(), {}
    requests_by_id = {request.id: request for request in data.requests}
    for occurrence in selections:
        revision = occurrence["source_revision"]
        source_ids = occurrence["source_request_ids"]
        request_ids = occurrence["request_ids"]
        if len(source_ids) != len(request_ids):
            raise AgentGenError("selection mapping does not pair source and output requests")
        actual_source_ids = []
        for rid in request_ids:
            request = requests_by_id.get(rid)
            if request is None:
                raise AgentGenError("selection mapping refers to a nonexistent output request")
            sid = request.metadata.get("canonical_id")
            if sid not in source_ids:
                raise AgentGenError(
                    "selected output lacks verifiable source request lineage", status="unavailable"
                )
            if rid in output_sources:
                raise AgentGenError("duplicate output request in selection mapping")
            output_sources[rid] = (revision, sid)
            actual_source_ids.append(sid)
        if Counter(actual_source_ids) != Counter(source_ids):
            raise AgentGenError("selection source multiplicities disagree with output lineage")
        counts.update((revision, sid) for sid in source_ids)
    if selections and set(output_sources) != set(requests_by_id):
        raise AgentGenError("selection mapping does not cover every output request")
    if sum(counts.values()) > max_rows:
        raise AgentGenError(
            "selected source occurrences exceed visualization row budget", status="unavailable"
        )
    pool_sources = pool.get("sources", []) if pool else []
    expected_revisions = {revision for revision, _ in counts}
    expected_revisions.update(item["revision"] for item in pool_sources)
    expected_revisions.update(item["revision"] for item in manifest.get("sources", []))
    paths = [
        *sources,
        *(item["path"] for item in manifest.get("sources", [])),
        *(item["path"] for item in pool_sources),
        *manifest.get("plan", {}).get("spec", {}).get("sources", []),
    ]
    corpora = {}
    for path in dict.fromkeys(map(str, paths)):
        if not (Path(path) / "manifest.json").is_file():
            continue
        corpus = Corpus(path)
        if corpus.revision in expected_revisions and corpus.revision not in corpora:
            corpus.verify()
            corpora[corpus.revision] = corpus
    notes = [
        "Lengths use planned values when present, otherwise canonical/source token counts; tokenizers may differ."
    ]
    if manifest.get("profile", {}).get("initial_state"):
        notes.append(
            "Complete planned workload including warmup; these panels do not select the runtime measurement subset."
        )
    if not pool:
        notes.append(
            "Legacy artifact: exact optimizer candidate pool was not saved; grey is source background, before filters."
        )
    background, selected, source_rows, populations = [], [], {}, []
    for revision in sorted(expected_revisions):
        corpus = corpora.get(revision)
        if corpus is None:
            notes.append(
                f"Source revision {revision[:12]} unavailable; original rows cannot be reconstructed."
            )
            continue
        saved = [item for item in pool_sources if item["revision"] == revision]
        if pool and len(saved) != 1:
            raise AgentGenError("candidate pool must list each source revision exactly once")
        if saved:
            identities = saved[0]["request_ids"]
            if len(set(identities)) != len(identities):
                raise AgentGenError("duplicate saved candidate request identities")
            total = len(identities)
            display = sorted(identities, key=lambda ident: hashlib.sha256(ident.encode()).digest())[
                :max_rows
            ]
            current = _read_rows(corpus, display)
            selected_ids = {sid for rev, sid in counts if rev == revision}
            if not selected_ids <= set(identities):
                raise AgentGenError(
                    "selected source request is absent from the saved candidate pool"
                )
        else:
            total = corpus.manifest["counts"].get("requests", 0)
            sql = "SELECT " + ",".join(_COLUMNS) + " FROM requests"
            if total > max_rows:
                sql += f" USING SAMPLE reservoir({max_rows} ROWS) REPEATABLE(0)"
            current = {row["id"]: _row(row, revision) for row in corpus.query(sql).to_pylist()}
        for sid, row in current.items():
            background.append({**row, "selected_count": counts[(revision, sid)]})
        chosen_ids = {sid for rev, sid in counts if rev == revision}
        originals = _read_rows(corpus, chosen_ids)
        source_rows.update({(revision, sid): row for sid, row in originals.items()})
        populations.append(
            {
                "revision": revision,
                "path": str(corpus.path),
                "eligible_requests": total,
                "displayed_requests": len(current),
                "sampled": len(current) < total,
                "display_selection": "SHA256 identity order" if pool else "DuckDB reservoir seed 0",
            }
        )
    for identity, copies in sorted(counts.items()):
        original = source_rows.get(
            identity,
            {
                "request_id": identity[1],
                "source_request_id": identity[1],
                "source_revision": identity[0],
                "input_length": None,
                "output_length": None,
            },
        )
        selected.extend([{**original, "selected_count": copies} for _ in range(copies)])
    driver = resolve_arrival_driver(manifest.get("plan"))
    ordered = (
        sorted(data.requests, key=lambda r: (manifest["starts"][r.id], r.id))
        if driver == "request"
        else data.requests
    )
    final = [_row(request) for request in ordered]
    selected_order = []
    membership = []
    for request in ordered:
        identity = output_sources.get(request.id)
        if identity:
            if request.metadata.get("canonical_id", identity[1]) != identity[1]:
                raise AgentGenError("selection mapping disagrees with request lineage")
            original = source_rows.get(
                identity, {"request_id": identity[1], "source_revision": identity[0]}
            )
            selected_order.append(original)
            membership.append(
                {
                    "output_request_id": request.id,
                    "source_revision": identity[0],
                    "source_request_id": identity[1],
                    "source_occurrences": counts[identity],
                }
            )
    report = {
        "schema_version": "agentgen-selection-view-1",
        "title": "AgentGen | candidate, selected source, final workload",
        "artifact": {"path": str(artifact.path), "semantic_hash": manifest["semantic_hash"]},
        "counts": {
            "background_rows": len(background),
            "selected_source_occurrences": sum(counts.values()),
            "selected_unique_source_requests": len(counts),
            "final_requests": len(final),
            "source_occurrences_available": sum(
                n for identity, n in counts.items() if identity in source_rows
            ),
        },
        "candidate_scope": {
            "kind": "saved_actual_candidate_requests"
            if pool
            else "source_background_not_saved_candidates",
            "populations": populations,
            "sampling_unit": manifest.get("plan", {})
            .get("spec", {})
            .get("target", {})
            .get("sampling_unit", "request"),
            "unit_count": pool.get("unit_count") if pool else None,
            "row_unit": "unique source requests, not sampling-unit weights",
        },
        "layers": [
            {
                "key": "candidate",
                "label": "Candidates" if pool else "Source background",
                "rows": background,
            },
            {"key": "selected", "label": "Selected source occurrences", "rows": selected},
            {"key": "final", "label": "Final workload", "rows": final},
        ],
        "membership": membership,
        "transforms": manifest.get("plan", {}).get("spec", {}).get("transforms", []),
        "targets": [],
        "notes": notes,
        "cache_layers": [],
    }
    for constraint in manifest.get("plan", {}).get("effective_target", {}).get("constraints", []):
        if (
            constraint.get("feature") in {"input_length", "output_length"}
            and constraint.get("unit", "request") == "request"
            and not constraint.get("condition")
            and constraint.get("allowed_provenance") is None
            and constraint.get("estimator") in {"ecdf", "cdf", "quantile", "mean"}
        ):
            report["targets"].append(constraint)
        elif constraint.get("feature") in {"input_length", "output_length"}:
            note = "Only unconditional request-level length mean/quantile/CDF targets are overlaid; filtered or other statistical targets remain in Artifact validation."
            if note not in notes:
                notes.append(note)
    if any(item["sampled"] for item in populations):
        notes.append(
            "Grey curves use a bounded display sample; selected source and final length curves remain complete."
        )
    if prefix:

        def getter(corpus):
            def fetch(identities):
                for row in corpus.rows("sequences", ids=sorted(identities), include_payload=True):
                    yield Sequence.model_validate(row)

            return fetch

        getters = {revision: getter(corpus) for revision, corpus in corpora.items()}
        source_order = "Source arrival time, ties by revision/ID; synthetic reference across sources, unknown clocks last"
        final_order = (
            "Scheduled request start, ties by ID"
            if driver == "request"
            else "Artifact request order; causal runtime order unknown"
        )
        for key, label, rows, order in [
            ("candidate", "Candidate/source reference", _source_order(background), source_order),
            ("selected", "Selected source identities", selected_order, final_order),
        ]:
            if key == "candidate" and any(item["sampled"] for item in populations):
                report["cache_layers"].append(
                    {
                        "key": key,
                        "label": label,
                        "status": "unavailable",
                        "reason": "Background is sampled; no full-source cache curve inferred",
                        "order_policy": order,
                    }
                )
            else:
                report["cache_layers"].append(
                    _cache_layer(
                        key,
                        label,
                        rows,
                        getters,
                        capacities=capacities,
                        max_blocks=max_prefix_blocks,
                        order_policy=order,
                    )
                )
        sequences = {sequence.id: sequence for sequence in data.sequences}
        report["cache_layers"].append(
            _cache_layer(
                "final",
                "Final workload reference",
                final,
                {None: lambda ids: (sequences[sid] for sid in ids if sid in sequences)},
                capacities=capacities,
                max_blocks=max_prefix_blocks,
                order_policy=final_order,
            )
        )
    else:
        notes.append(
            "Prefix/cache analysis disabled explicitly; lengths and selected identities are still shown."
        )
    return report


def visualize_selection(artifact, output, **options) -> dict:
    """Build and export a selection comparison figure plus its auditable data."""
    from .selection_plot import plot_selection_report

    return plot_selection_report(selection_report(artifact, **options), output)

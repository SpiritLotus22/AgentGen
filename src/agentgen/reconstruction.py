"""Evidence-labelled derivation, empirical imputation, and agent reconstruction."""

from __future__ import annotations

from collections import defaultdict
from itertools import pairwise
from typing import Literal

import numpy as np

from agentgen.graph import validate_graph
from agentgen.schema import CorpusData, Edge, Event, Provenance, Session, Turn, stable_id


def derive_lengths(data: CorpusData) -> tuple[CorpusData, dict]:
    """Derive exact lengths; actual payload measurements require present token IDs."""
    value = data.model_dump()
    sequence_map = {s["id"]: s for s in value["sequences"]}
    derived = []
    pending = set(sequence_map)
    for _ in range(len(pending) + 1):
        progress = False
        for sid in list(pending):
            row = sequence_map[sid]
            length = None
            method = None
            if row["tokens"] is not None:
                length = len(row["tokens"])
                method = "count_token_ids"
            elif row["blocks"] is not None and row["length_exact"]:
                length = sum(b["token_count"] for b in row["blocks"]) + row["unknown_tail_length"]
                method = "sum_block_lengths_and_declared_tail"
            elif row["parts"] is not None:
                lengths = []
                for part in row["parts"]:
                    parent = sequence_map.get(part["sequence_id"])
                    if parent is None:
                        raise ValueError("dangling composite sequence")
                    stop = part["stop"] if part["stop"] is not None else parent["length"]
                    if stop is None or parent["length"] is None or not parent["length_exact"]:
                        break
                    if stop < part["start"] or (
                        parent["length"] is not None and stop > parent["length"]
                    ):
                        raise ValueError("composite span outside parent length")
                    lengths.append(stop - part["start"])
                else:
                    length = sum(lengths)
                    method = "sum_exact_sequence_spans"
            if length is None:
                continue
            if row["length"] is not None and row["length_exact"] and row["length"] != length:
                raise ValueError("existing exact length contradicts representation")
            if row["length"] is None or not row["length_exact"]:
                row["metadata"]["original_length"] = row["length"]
                row["length"] = length
                row["length_exact"] = True
                row["provenance"]["length"] = Provenance(
                    state="derived", method=method, version="1", inputs=[sid]
                ).model_dump()
                derived.append(sid)
            pending.remove(sid)
            progress = True
        if not progress:
            break
    requests_updated = []
    for request in value["requests"]:
        for side in ("input", "output"):
            sequence = sequence_map.get(request[f"{side}_sequence_id"])
            if sequence is None or sequence["length"] is None or not sequence["length_exact"]:
                continue
            if request[f"{side}_length"] is None:
                if side == "input" and request["input_length_semantics"] != "full":
                    continue
                request[f"{side}_length"] = sequence["length"]
                request["provenance"][f"{side}_length"] = Provenance(
                    state="derived",
                    method="exact_sequence_length",
                    version="1",
                    inputs=[sequence["id"]],
                ).model_dump()
                requests_updated.append([request["id"], side])
            actual_field = f"actual_{side}_length"
            if request[actual_field] is None:
                measured = sequence["tokens"] is not None
                if measured:
                    request[actual_field] = len(sequence["tokens"])
                request["provenance"][actual_field] = Provenance(
                    state="derived" if measured else "unknown",
                    method="count_token_ids" if measured else "token_payload_not_materialized",
                    version="1",
                    inputs=[sequence["id"]],
                ).model_dump()
    return CorpusData.model_validate(value), {
        "method": "deterministic exact representation count",
        "derived_sequences": derived,
        "request_fields": requests_updated,
        "unresolved_sequences": sorted(pending),
    }


def empirical_impute(
    data: CorpusData,
    *,
    table: Literal["requests", "turns", "events"],
    field: str,
    condition_fields: tuple[str, ...] = (),
    seed: int = 0,
    donors: CorpusData | None = None,
    minimum_donors: int = 1,
    allow_unconditional: bool = False,
) -> tuple[CorpusData, dict]:
    """Sample missing values from declared empirical conditional populations.

    Unknown conditions never enter a known category. Unsupported populations stay
    unknown with an unavailable record; there is no implicit global fallback.
    """
    supported = {
        "requests": {"output_length"},
        "turns": {"think_time_us"},
        "events": {"external_duration_us"},
    }
    if field not in supported[table] or minimum_donors < 1:
        raise ValueError("unsupported imputation field or minimum_donors")
    if not condition_fields and not allow_unconditional:
        raise ValueError("unconditional imputation requires explicit consent")
    rng = np.random.Generator(np.random.PCG64(seed))
    donor_rows = [r.model_dump() for r in getattr(donors or data, table)]
    value = data.model_dump()
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in donor_rows:
        key = tuple(row.get(name, row["metadata"].get(name)) for name in condition_fields)
        if any(item is None for item in key):
            continue
        provenance = (
            row["provenance"]
            .get(field, row["provenance"].get("*", row["provenance"].get("default", {})))
            .get("state", "unknown")
        )
        if row[field] is not None and provenance in {"observed", "derived"}:
            groups[key].append(row)
    imputed, unavailable = [], []
    for row in value[table]:
        if row[field] is not None:
            continue
        key = tuple(row.get(name, row["metadata"].get(name)) for name in condition_fields)
        pool = groups.get(key, []) if not any(item is None for item in key) else []
        if len(pool) < minimum_donors:
            unavailable.append({"id": row["id"], "condition": list(key), "donors": len(pool)})
            continue
        donor = pool[int(rng.integers(len(pool)))]
        row[field] = donor[field]
        if table == "requests":
            row["planned_output_length"] = donor[field]
        row["provenance"][field] = Provenance(
            state="sampled",
            method="conditional_empirical",
            version="PCG64-v1",
            seed=seed,
            inputs=[donor["id"]],
            parameters={
                "condition_fields": list(condition_fields),
                "condition": list(key),
                "donor_count": len(pool),
            },
            limitations=["empirical conditional sample; not recovered original value"],
        ).model_dump()
        if table == "requests":
            row["provenance"]["planned_output_length"] = dict(row["provenance"][field])
        imputed.append(
            {
                "id": row["id"],
                "donor_id": donor["id"],
                "value": donor[field],
                "condition": list(key),
            }
        )
    report = {
        "status": "partial" if unavailable else "satisfied",
        "method": "conditional_empirical",
        "seed": seed,
        "rng": "PCG64",
        "numpy_version": np.__version__,
        "table": table,
        "field": field,
        "eligible_missing": len(imputed) + len(unavailable),
        "imputed": imputed,
        "unavailable": unavailable,
        "condition_fields": list(condition_fields),
        "minimum_donors": minimum_donors,
    }
    return CorpusData.model_validate(value), report


def reconstruct_agent_structure(
    data: CorpusData,
    *,
    session_key: str = "session_id",
    turn_key: str = "turn_id",
    predecessors_key: str = "dependency_request_ids",
    order_key: str | None = None,
    serial_order_assumption: bool = False,
) -> tuple[CorpusData, dict]:
    """Construct a fixed graph from explicit metadata, with provenance and limits.

    A source ordering column can justify an explicitly *inferred serial scenario*
    only with caller consent. Timestamps/parent span IDs alone are not evidence.
    """
    if data.sessions or data.turns or data.events or data.edges:
        raise ValueError(
            "reconstruction requires request-only input; preserve existing graph separately"
        )
    if serial_order_assumption and order_key is None:
        raise ValueError("serial reconstruction requires explicit ordering evidence")
    rows = data.model_dump()
    grouped: dict[tuple[str | None, str, str], list[dict]] = defaultdict(list)
    unavailable = []
    for row in rows["requests"]:
        session = row["metadata"].get(session_key)
        turn = row["metadata"].get(turn_key)
        if session is None or turn is None:
            unavailable.append(row["id"])
            continue
        grouped[(row["dataset_id"], str(session), str(turn))].append(row)
    session_map: dict[tuple[str | None, str], Session] = {}
    request_ids = {r["id"] for r in rows["requests"]}
    id_by_source = {
        (r["dataset_id"], r["source_id"]): r["id"]
        for r in rows["requests"]
        if r["source_id"] is not None
    }
    event_by_request: dict[str, str] = {}
    record_groups = []
    for (dataset, source_session, source_turn), records in grouped.items():
        session_tuple = (dataset, source_session)
        sid = stable_id(dataset or "unknown", "reconstruction-v1", "session", source_session)
        tid = stable_id(
            dataset or "unknown", "reconstruction-v1", "turn", f"{source_session}/{source_turn}"
        )
        p = Provenance(
            state="inferred",
            method="explicit_metadata_grouping",
            version="1",
            inputs=[r["id"] for r in records],
            parameters={"session_key": session_key, "turn_key": turn_key},
            limitations=["grouping does not alone establish execution dependencies"],
        )
        session = session_map.setdefault(
            session_tuple,
            Session(id=sid, dataset_id=dataset, source_id=source_session, provenance={"*": p}),
        )
        if order_key is not None:
            if any(r["metadata"].get(order_key) is None for r in records):
                raise ValueError("missing explicit sequence ordering value")
            if len({r["metadata"][order_key] for r in records}) != len(records):
                raise ValueError("ambiguous duplicate source ordering")
            records.sort(key=lambda r: r["metadata"][order_key])
        session.turn_ids.append(tid)
        turn = Turn(
            id=tid,
            session_id=sid,
            dataset_id=dataset,
            source_id=source_turn,
            index=len(session.turn_ids) - 1,
            provenance={"*": p},
        )
        for record in records:
            eid = stable_id(dataset or "unknown", "reconstruction-v1", "event", record["id"])
            event_by_request[record["id"]] = eid
            event = Event(
                id=eid,
                type="llm_request",
                request_id=record["id"],
                session_id=sid,
                turn_id=tid,
                dataset_id=dataset,
                provenance={"*": p},
            )
            record.update(session_id=sid, turn_id=tid, event_id=eid)
            for field in ("session_id", "turn_id", "event_id"):
                record["provenance"][field] = p.model_dump()
            turn.event_ids.append(eid)
            rows["events"].append(event.model_dump())
        rows["turns"].append(turn.model_dump())
        record_groups.append(records)
    for records in record_groups:
        for index, record in enumerate(records):
            explicit = record["metadata"].get(predecessors_key)
            if explicit is None:
                if not serial_order_assumption:
                    raise ValueError(
                        "unknown dependencies; explicit empty roots or an authorized serial scenario required"
                    )
                predecessors = [records[index - 1]["id"]] if index else []
                method = "explicit_order_serial_assumption"
            else:
                if not isinstance(explicit, list):
                    raise ValueError("dependency metadata must be a list")
                predecessors = [
                    p if p in request_ids else id_by_source.get((record["dataset_id"], str(p)))
                    for p in explicit
                ]
                method = "explicit_dependency_metadata"
            for predecessor in predecessors:
                if predecessor not in event_by_request:
                    raise ValueError(
                        "unresolved dependency request; full closure or explicit boundary required"
                    )
                rows["edges"].append(
                    Edge(
                        src=event_by_request[predecessor],
                        dst=event_by_request[record["id"]],
                        provenance=Provenance(
                            state="inferred",
                            method=method,
                            version="1",
                            inputs=[predecessor, record["id"]],
                            limitations=["serial execution assumed"] if explicit is None else [],
                        ),
                    ).model_dump()
                )
    rows["sessions"] = [session.model_dump() for session in session_map.values()]
    for turn in rows["turns"]:
        nodes = set(turn["event_ids"])
        incoming = {e["dst"] for e in rows["edges"] if e["src"] in nodes and e["dst"] in nodes}
        outgoing = {e["src"] for e in rows["edges"] if e["src"] in nodes and e["dst"] in nodes}
        turn["root_ids"] = sorted(nodes - incoming)
        turn["sink_ids"] = sorted(nodes - outgoing)
    result = CorpusData.model_validate(rows)
    validate_graph(result.events, result.edges)
    return result, {
        "status": "partial" if unavailable else "satisfied",
        "method": "explicit metadata reconstruction",
        "input_requests": len(data.requests),
        "reconstructed_requests": len(event_by_request),
        "unavailable_request_ids": unavailable,
        "sessions": len(result.sessions),
        "turns": len(result.turns),
        "serial_order_assumption": serial_order_assumption,
        "limitations": [
            "unknown think/tool times remain unknown",
            "fixed graph only",
            "grouping and edges are inferred with declared evidence",
        ],
    }


def derive_think_times(data: CorpusData) -> tuple[CorpusData, dict]:
    """Use prior *completion* and next observed start, never arrival differences."""
    value = data.model_dump()
    turns = {t["id"]: t for t in value["turns"]}
    changed, unavailable, invalid = [], [], []
    for session in data.sessions:
        for first, second in pairwise(session.turn_ids):
            before, after = turns[first], turns[second]
            if before["think_time_us"] is not None:
                continue
            if before["observed_end_us"] is None or after["observed_start_us"] is None:
                unavailable.append(first)
                continue
            delay = after["observed_start_us"] - before["observed_end_us"]
            if delay < 0:
                invalid.append({"turn_id": first, "raw_difference_us": delay})
                continue
            before["think_time_us"] = delay
            before["provenance"]["think_time_us"] = Provenance(
                state="derived",
                method="next_turn_start_minus_prior_turn_completion",
                version="1",
                inputs=[first, second],
                limitations=[
                    "interpreted as inter-turn external wait; not decomposed into user/tool time"
                ],
            ).model_dump()
            changed.append(first)
    return CorpusData.model_validate(value), {
        "derived": changed,
        "unavailable": unavailable,
        "invalid_negative": invalid,
    }

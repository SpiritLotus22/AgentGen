"""Global metadata invariants without loading Request objects or token payloads.

One DuckDB connection keeps joins/projections columnar and spills under the
Corpus memory policy. Graphs use a budgeted integer index; oversized residuals
use external Kahn frontiers. Payload content validation remains with Corpus.
"""

from __future__ import annotations

import os
import re
import resource
import time
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb
import numpy as np
from pydantic import TypeAdapter

from .errors import AgentGenError
from .schema import ENTITY_TYPES, SCHEMA_VERSION

if TYPE_CHECKING:
    from .corpus import Corpus


ENTITY_TABLES = ("datasets", "requests", "sessions", "turns", "events", "sequences")


def _bytes(value: str) -> int:
    match = re.fullmatch(r"\s*([\d.]+)\s*([KMGT]?)(?:I?B)?\s*", value.upper())
    return int(float(match[1]) * 1024 ** " KMGT".index(match[2] or " ")) if match else 256 * 1024**2


def validate_large_metadata(corpus: Corpus) -> dict:
    """Validate all structural metadata; invalid inputs raise AgentGenError.

    DatasetRevision.dataset_id is a logical source name. On the other entity
    tables dataset_id is a foreign key to DatasetRevision.id.
    """
    started = time.monotonic()
    spill = Path(
        os.environ.get(
            "AGENTGEN_TEMP_DIR", os.environ.get("TMPDIR", str(corpus.path.parent / ".tmp"))
        )
    )
    spill.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(
        config={
            "memory_limit": corpus.memory_limit,
            "threads": corpus.threads,
            "temp_directory": str(spill.resolve()),
        }
    )
    checks = []
    counts = {}
    graph_reports = []

    def reject(code: str, sql: str) -> None:
        found = connection.execute(f"SELECT count(*) FROM ({sql}) invalid_rows").fetchone()[0]
        checks.append(code)
        if found:
            raise AgentGenError(
                "stored metadata invariant failed: " + code,
                details={"code": code, "invalid_rows": found, "payload_loaded": False},
            )

    def acyclic(name: str, node_query: str, edge_query: str) -> None:
        connection.execute("CREATE OR REPLACE TEMP TABLE graph_nodes AS " + node_query)
        connection.execute(
            "CREATE OR REPLACE TEMP TABLE graph_edges AS SELECT DISTINCT src,dst FROM ("
            + edge_query
            + ") e"
        )
        original_n = connection.execute("SELECT count(*) FROM graph_nodes").fetchone()[0]
        original_e = connection.execute("SELECT count(*) FROM graph_edges").fetchone()[0]
        remaining_n, remaining_e, rounds = original_n, original_e, 0
        budget = min(512 * 1024**2, max(1024**2, _bytes(corpus.memory_limit) // 4))
        while remaining_e:
            # Includes queue, degree/index arrays, adjacency and temporary views.
            estimate = 56 * remaining_n + 32 * remaining_e + 8 * 1024**2
            if estimate <= budget:
                connection.execute(
                    "CREATE OR REPLACE TEMP TABLE graph_index AS SELECT id,row_number() OVER ()-1 AS i FROM graph_nodes"
                )
                connection.execute(
                    "CREATE OR REPLACE TEMP TABLE indexed_edges AS SELECT s.i AS src,d.i AS dst FROM graph_edges e JOIN graph_index s ON s.id=e.src JOIN graph_index d ON d.id=e.dst"
                )
                indegree = np.zeros(remaining_n, dtype=np.int64)
                offsets = np.zeros(remaining_n + 1, dtype=np.int64)
                adjacency = np.empty(remaining_e, dtype=np.int64)
                cursor = 0
                for batch in connection.execute(
                    "SELECT src,dst FROM indexed_edges ORDER BY src,dst"
                ).to_arrow_reader(65536):
                    src = batch.column(0).to_numpy()
                    dst = batch.column(1).to_numpy()
                    adjacency[cursor : cursor + len(dst)] = dst
                    np.add.at(indegree, dst, 1)
                    np.add.at(offsets, src + 1, 1)
                    cursor += len(dst)
                np.cumsum(offsets, out=offsets)
                queue = np.empty(remaining_n, dtype=np.int64)
                roots = np.flatnonzero(indegree == 0)
                head, tail = 0, len(roots)
                queue[:tail] = roots
                del roots
                while head < tail:
                    node = queue[head]
                    head += 1
                    targets = adjacency[offsets[node] : offsets[node + 1]]
                    indegree[targets] -= 1
                    ready = targets[indegree[targets] == 0]
                    queue[tail : tail + len(ready)] = ready
                    tail += len(ready)
                if tail != remaining_n:
                    raise AgentGenError(
                        "stored metadata invariant failed: " + name + "_cycle",
                        details={
                            "code": name + "_cycle",
                            "cyclic_residual_nodes": remaining_n - tail,
                        },
                    )
                graph_reports.append(
                    {
                        "graph": name,
                        "nodes": original_n,
                        "edges": original_e,
                        "strategy": "budgeted_integer_Kahn",
                        "external_frontiers": rounds,
                        "estimated_integer_workspace_bytes": estimate,
                        "workspace_budget_bytes": budget,
                    }
                )
                return
            # These temporary tables can spill; no giant Python ID map is built.
            connection.execute(
                "CREATE OR REPLACE TEMP TABLE graph_frontier AS SELECT n.id FROM graph_nodes n ANTI JOIN graph_edges e ON n.id=e.dst"
            )
            removed = connection.execute("SELECT count(*) FROM graph_frontier").fetchone()[0]
            if not removed:
                raise AgentGenError(
                    "stored metadata invariant failed: " + name + "_cycle",
                    details={"code": name + "_cycle", "cyclic_residual_nodes": remaining_n},
                )
            connection.execute(
                "DELETE FROM graph_edges WHERE src IN (SELECT id FROM graph_frontier)"
            )
            connection.execute(
                "DELETE FROM graph_nodes WHERE id IN (SELECT id FROM graph_frontier)"
            )
            remaining_n -= removed
            remaining_e = connection.execute("SELECT count(*) FROM graph_edges").fetchone()[0]
            rounds += 1
        graph_reports.append(
            {
                "graph": name,
                "nodes": original_n,
                "edges": original_e,
                "strategy": "external_Kahn" if rounds else "no_edges",
                "external_frontiers": rounds,
            }
        )

    try:
        for table in (*ENTITY_TABLES, "edges", "contexts"):
            connection.register(table, corpus.dataset(table))
            counts[table] = connection.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0]
        # Foreign keys do not reject null required fields or invalid enums and
        # provenance. Check the stored schema too, independently of the writer.
        # Complex values are streamed by distinct value, never as Request objects.
        from .corpus import SCHEMAS

        for table, model in ENTITY_TYPES.items():
            expected, json_fields = SCHEMAS[table]
            actual = corpus.dataset(table).schema
            if set(actual.names) != set(expected.names) or any(
                actual.field(field.name).type != field.type for field in expected
            ):
                raise AgentGenError("stored physical schema mismatch: " + table)
            if not counts[table]:
                continue
            conditions = []
            for field, prop in model.model_json_schema()["properties"].items():
                variants = prop.get("anyOf", [prop])
                if not any(item.get("type") == "null" for item in variants):
                    conditions.append(f'"{field}" IS NULL')
                for shape in variants:
                    if "minimum" in shape:
                        conditions.append(f'"{field}" < {shape["minimum"]}')
                    if "exclusiveMinimum" in shape:
                        conditions.append(f'"{field}" <= {shape["exclusiveMinimum"]}')
                    if "minLength" in shape:
                        conditions.append(f'length("{field}") < {shape["minLength"]}')
                    if "enum" in shape:
                        allowed = ",".join(
                            "'" + str(item).replace("'", "''") + "'" for item in shape["enum"]
                        )
                        conditions.append(f'"{field}" NOT IN ({allowed})')
            if conditions:
                reject(
                    table + "_field_constraints",
                    f'SELECT 1 FROM "{table}" WHERE ' + " OR ".join(conditions),
                )
            for field in sorted(json_fields):
                adapter = TypeAdapter(model.model_fields[field].annotation)
                for batch in connection.execute(
                    f'SELECT DISTINCT "{field}" FROM "{table}" WHERE "{field}" IS NOT NULL'
                ).to_arrow_reader(4096):
                    for encoded in batch.column(0).to_pylist():
                        try:
                            adapter.validate_json(encoded)
                        except (TypeError, ValueError) as error:
                            raise AgentGenError(
                                "stored field schema mismatch: " + table + "." + field,
                                details={"code": "invalid_field", "table": table, "field": field},
                            ) from error
            checks.append(table + "_stored_field_schema")
        for table in ENTITY_TABLES:
            reject(
                table + "_ids",
                f'SELECT id FROM "{table}" GROUP BY id HAVING id IS NULL OR length(id)=0 OR count(*)<>1',
            )
        reject(
            "dataset_schema_version",
            f"SELECT id FROM datasets WHERE schema_version IS DISTINCT FROM '{SCHEMA_VERSION}'",
        )
        refs = [
            ("requests", "session_id", "sessions"),
            ("requests", "turn_id", "turns"),
            ("requests", "event_id", "events"),
            ("requests", "input_sequence_id", "sequences"),
            ("requests", "output_sequence_id", "sequences"),
            ("turns", "session_id", "sessions"),
            ("turns", "completion_event_id", "events"),
            ("events", "session_id", "sessions"),
            ("events", "turn_id", "turns"),
            ("events", "request_id", "requests"),
            ("contexts", "source_sequence_id", "sequences"),
            ("contexts", "target_sequence_id", "sequences"),
        ]
        refs += [
            (table, "dataset_id", "datasets") for table in ENTITY_TABLES if table != "datasets"
        ]
        for table, field, target in refs:
            if counts[table]:
                reject(
                    f"{table}_{field}_reference",
                    f'SELECT a."{field}" FROM "{table}" a LEFT JOIN "{target}" b ON a."{field}"=b.id WHERE a."{field}" IS NOT NULL AND b.id IS NULL',
                )
        reject(
            "request_lengths",
            "SELECT id FROM requests WHERE input_length<0 OR output_length<0 OR source_input_length<0 OR source_output_length<0 OR uncached_input_length<0 OR planned_input_length<0 OR planned_output_length<0 OR actual_input_length<0 OR actual_output_length<0 OR (input_length IS NOT NULL AND input_length_semantics IS DISTINCT FROM 'full')",
        )
        for table in ("requests", "events", "turns", "sessions"):
            reject(
                table + "_observed_interval",
                f"SELECT id FROM {table} WHERE observed_start_us IS NOT NULL AND observed_end_us<observed_start_us",
            )
        reject("request_observed_duration", "SELECT id FROM requests WHERE observed_duration_us<0")
        reject(
            "event_durations",
            "SELECT id FROM events WHERE observed_duration_us<0 OR external_duration_us<0",
        )
        reject("turn_think_time", "SELECT id FROM turns WHERE think_time_us<0")
        reject(
            "request_turn_session",
            "SELECT r.id FROM requests r JOIN turns t ON r.turn_id=t.id WHERE r.session_id IS DISTINCT FROM t.session_id",
        )
        reject(
            "request_event_membership",
            "SELECT r.id FROM requests r JOIN events e ON r.event_id=e.id WHERE e.request_id IS DISTINCT FROM r.id OR e.session_id IS DISTINCT FROM r.session_id OR e.turn_id IS DISTINCT FROM r.turn_id",
        )
        reject(
            "event_request_membership",
            "SELECT e.id FROM events e JOIN requests r ON e.request_id=r.id WHERE r.event_id IS DISTINCT FROM e.id OR e.session_id IS DISTINCT FROM r.session_id OR e.turn_id IS DISTINCT FROM r.turn_id",
        )
        reject(
            "event_request_role",
            "SELECT id FROM events WHERE (type='llm_request' AND request_id IS NULL) OR (type<>'llm_request' AND request_id IS NOT NULL)",
        )
        reject(
            "event_turn_session",
            "SELECT e.id FROM events e JOIN turns t ON e.turn_id=t.id WHERE e.session_id IS DISTINCT FROM t.session_id",
        )
        for table, field in [
            ("sessions", "turn_ids"),
            ("turns", "event_ids"),
            ("turns", "root_ids"),
            ("turns", "sink_ids"),
            ("events", "boundary_predecessors"),
        ]:
            reject(
                f"{table}_{field}_array",
                f"SELECT id FROM {table} WHERE {field} IS NULL OR NOT json_valid({field}) OR json_type({field}) IS DISTINCT FROM 'ARRAY'",
            )
            reject(
                f"{table}_{field}_strings",
                f"SELECT t.id FROM {table} t,json_each(t.{field}) j WHERE json_type(j.value) IS DISTINCT FROM 'VARCHAR'",
            )
            reject(
                f"{table}_{field}_duplicates",
                f"SELECT t.id,j.value FROM {table} t,json_each(t.{field}) j GROUP BY t.id,j.value HAVING count(*)>1",
            )
        connection.execute(
            "CREATE TEMP TABLE session_turns AS SELECT s.id AS session_id,CAST(j.key AS BIGINT) AS position,json_extract_string(j.value,'$') AS turn_id FROM sessions s,json_each(s.turn_ids) j"
        )
        connection.execute(
            "CREATE TEMP TABLE turn_events AS SELECT t.id AS turn_id,json_extract_string(j.value,'$') AS event_id FROM turns t,json_each(t.event_ids) j"
        )
        connection.execute(
            "CREATE TEMP TABLE boundary_ids AS SELECT e.id AS event_id,json_extract_string(j.value,'$') AS predecessor FROM events e,json_each(e.boundary_predecessors) j"
        )
        reject(
            "invalid_boundary_predecessor",
            "SELECT b.event_id FROM boundary_ids b LEFT JOIN events e ON b.predecessor=e.id WHERE b.predecessor='' OR e.id IS NOT NULL",
        )
        reject(
            "session_turn_membership",
            "SELECT st.turn_id FROM session_turns st LEFT JOIN turns t ON st.turn_id=t.id WHERE t.id IS NULL OR t.session_id IS DISTINCT FROM st.session_id",
        )
        reject(
            "turn_session_membership",
            "SELECT t.id FROM turns t ANTI JOIN session_turns st ON st.session_id=t.session_id AND st.turn_id=t.id",
        )
        reject(
            "turn_event_membership",
            "SELECT te.event_id FROM turn_events te LEFT JOIN events e ON te.event_id=e.id WHERE e.id IS NULL OR e.turn_id IS DISTINCT FROM te.turn_id",
        )
        reject(
            "event_turn_membership",
            "SELECT e.id FROM events e ANTI JOIN turn_events te ON te.event_id=e.id AND te.turn_id=e.turn_id WHERE e.turn_id IS NOT NULL",
        )
        reject(
            "turn_completion",
            "SELECT t.id FROM turns t LEFT JOIN turn_events te ON te.turn_id=t.id AND te.event_id=t.completion_event_id WHERE (t.completion_rule='explicit' AND te.event_id IS NULL) OR (t.completion_event_id IS NOT NULL AND te.event_id IS NULL)",
        )
        reject(
            "edge_endpoints",
            "SELECT e.src,e.dst FROM edges e LEFT JOIN events s ON e.src=s.id LEFT JOIN events d ON e.dst=d.id LEFT JOIN boundary_ids b ON b.event_id=e.dst AND b.predecessor=e.src WHERE d.id IS NULL OR (s.id IS NULL AND b.predecessor IS NULL)",
        )
        reject(
            "edge_duplicates",
            "SELECT src,dst,type FROM edges GROUP BY src,dst,type HAVING count(*)>1",
        )
        reject("edge_delay", "SELECT src,dst FROM edges WHERE delay_us<0")
        reject(
            "cross_session_edge",
            "SELECT x.src,x.dst FROM edges x JOIN events s ON x.src=s.id JOIN events d ON x.dst=d.id WHERE x.type='execution' AND s.session_id IS DISTINCT FROM d.session_id",
        )
        reject(
            "backward_turn_dependency",
            "SELECT x.src,x.dst FROM edges x JOIN events s ON x.src=s.id JOIN events d ON x.dst=d.id JOIN session_turns a ON a.turn_id=s.turn_id JOIN session_turns b ON b.turn_id=d.turn_id WHERE x.type='execution' AND a.session_id=b.session_id AND a.position>b.position",
        )
        for field, endpoint, other in [("root_ids", "dst", "src"), ("sink_ids", "src", "dst")]:
            connection.execute(
                f"CREATE OR REPLACE TEMP TABLE declared_boundary AS SELECT t.id AS turn_id,json_extract_string(j.value,'$') AS event_id FROM turns t,json_each(t.{field}) j"
            )
            connection.execute(
                f"CREATE OR REPLACE TEMP TABLE expected_boundary AS SELECT te.turn_id,te.event_id FROM turn_events te WHERE NOT EXISTS(SELECT 1 FROM edges x JOIN events a ON x.{other}=a.id WHERE x.type='execution' AND x.{endpoint}=te.event_id AND a.turn_id=te.turn_id)"
            )
            reject(
                "turn_" + field,
                f"SELECT t.id FROM turns t WHERE json_array_length(t.{field})>0 AND (EXISTS(SELECT event_id FROM declared_boundary WHERE turn_id=t.id EXCEPT SELECT event_id FROM expected_boundary WHERE turn_id=t.id) OR EXISTS(SELECT event_id FROM expected_boundary WHERE turn_id=t.id EXCEPT SELECT event_id FROM declared_boundary WHERE turn_id=t.id))",
            )
        reject(
            "turn_completion_branches",
            "SELECT t.id FROM turns t LEFT JOIN (SELECT turn_id,count(*) n,min(event_id) sink FROM expected_boundary GROUP BY turn_id) b ON b.turn_id=t.id WHERE t.completion_rule='explicit' AND (b.n IS DISTINCT FROM 1 OR b.sink IS DISTINCT FROM t.completion_event_id)",
        )
        acyclic(
            "execution",
            "SELECT id FROM events",
            "SELECT x.src,x.dst FROM edges x JOIN events s ON x.src=s.id JOIN events d ON x.dst=d.id WHERE x.type='execution'",
        )
        for side in ("input", "output"):
            reject(
                side + "_sequence_length",
                f"SELECT r.id FROM requests r JOIN sequences s ON r.{side}_sequence_id=s.id WHERE s.length_exact AND s.length IS NOT NULL AND (((r.planned_{side}_length IS NOT NULL OR r.{side}_length_exact IS DISTINCT FROM FALSE) AND COALESCE(r.planned_{side}_length,r.{side}_length) IS NOT NULL AND COALESCE(r.planned_{side}_length,r.{side}_length)<>s.length) OR (r.actual_{side}_length IS NOT NULL AND r.actual_{side}_length<>s.length))",
            )
            reject(
                side + "_tokenizer",
                f"SELECT r.id FROM requests r JOIN sequences s ON r.{side}_sequence_id=s.id WHERE r.tokenizer IS NOT NULL AND s.tokenizer IS NOT NULL AND r.tokenizer<>s.tokenizer",
            )
        reject(
            "sequence_lengths",
            "SELECT id FROM sequences WHERE length<0 OR unknown_tail_length<0 OR vocab_size<=0",
        )
        reject(
            "parts_array",
            "SELECT id FROM sequences WHERE parts IS NOT NULL AND (NOT json_valid(parts) OR json_type(parts) IS DISTINCT FROM 'ARRAY')",
        )
        reject(
            "part_shapes",
            "SELECT s.id FROM sequences s,json_each(s.parts) p WHERE json_type(p.value) IS DISTINCT FROM 'OBJECT' OR json_type(p.value,'$.sequence_id') IS DISTINCT FROM 'VARCHAR' OR json_type(p.value,'$.start') IS DISTINCT FROM 'UBIGINT' OR (json_type(p.value,'$.stop') NOT IN ('UBIGINT','NULL'))",
        )
        connection.execute(
            "CREATE TEMP TABLE sequence_parts AS SELECT s.id AS child,json_extract_string(p.value,'$.sequence_id') AS parent,CAST(json_extract(p.value,'$.start') AS BIGINT) AS lo,CAST(json_extract(p.value,'$.stop') AS BIGINT) AS hi FROM sequences s,json_each(s.parts) p"
        )
        reject(
            "parts_references",
            "SELECT p.parent FROM sequence_parts p ANTI JOIN sequences s ON p.parent=s.id",
        )
        reject(
            "part_spans",
            "SELECT p.child FROM sequence_parts p JOIN sequences s ON p.parent=s.id WHERE p.lo<0 OR COALESCE(p.hi,s.length)<p.lo OR (p.hi IS NOT NULL AND s.length IS NOT NULL AND p.hi>s.length)",
        )
        reject(
            "composite_length",
            "SELECT child FROM (SELECT p.child,sum(COALESCE(p.hi,s.length)-p.lo) n,count(*) total,count(COALESCE(p.hi,s.length)) known FROM sequence_parts p JOIN sequences s ON p.parent=s.id GROUP BY p.child) p JOIN sequences child ON child.id=p.child WHERE child.length_exact AND child.length IS NOT NULL AND p.total=p.known AND p.n<>child.length",
        )
        reject(
            "empty_composite_length",
            "SELECT id FROM sequences WHERE parts IS NOT NULL AND json_array_length(parts)=0 AND length_exact AND length IS NOT NULL AND length<>0",
        )
        acyclic(
            "composite",
            "SELECT id FROM sequences",
            "SELECT parent AS src,child AS dst FROM sequence_parts",
        )
        for side in ("source", "target"):
            reject(
                "context_" + side + "_span",
                f"SELECT c.{side}_sequence_id FROM contexts c JOIN sequences s ON c.{side}_sequence_id=s.id WHERE c.{side}_start<0 OR COALESCE(c.{side}_stop,s.length)<c.{side}_start OR (c.{side}_stop IS NOT NULL AND s.length IS NOT NULL AND c.{side}_stop>s.length)",
            )
        reject(
            "retained_context_span_length",
            "SELECT c.source_sequence_id FROM contexts c JOIN sequences s ON c.source_sequence_id=s.id JOIN sequences t ON c.target_sequence_id=t.id WHERE c.policy IN ('retain_all','retain_span') AND COALESCE(c.source_stop,s.length)-c.source_start IS DISTINCT FROM COALESCE(c.target_stop,t.length)-c.target_start AND COALESCE(c.source_stop,s.length) IS NOT NULL AND COALESCE(c.target_stop,t.length) IS NOT NULL",
        )
        return {
            "status": "satisfied",
            "scope": "all entity metadata, membership, declared roots/sinks, execution/composite DAG and context spans",
            "counts": counts,
            "checks": checks,
            "graphs": graph_reports,
            "payload_loaded": False,
            "request_objects_loaded": False,
            "duckdb_memory_limit": corpus.memory_limit,
            "threads": corpus.threads,
            "wall_seconds": time.monotonic() - started,
            "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
    except duckdb.OutOfMemoryException as error:
        raise AgentGenError(
            "metadata validation exhausted configured memory",
            status="unavailable",
            details={"memory_limit": corpus.memory_limit, "payload_loaded": False},
        ) from error
    except duckdb.Error as error:
        raise AgentGenError(
            "metadata validation SQL/schema failure", details={"error": str(error)}
        ) from error
    finally:
        connection.close()

"""Immutable, sharded Parquet storage with separately addressable payloads."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Self

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from pydantic import BaseModel, TypeAdapter

from . import prefix_runs
from .errors import AgentGenError
from .schema import (
    ENTITY_TYPES,
    SCHEMA_VERSION,
    CorpusData,
    DatasetRevision,
    Request,
    canonical_json,
)

PAYLOAD_FIELDS = ("tokens", "text", "messages", "blocks")
PAYLOAD_SCHEMA = pa.schema([("id", pa.string()), ("content", pa.large_string())])


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _arrow_schema(model: type[BaseModel]) -> tuple[pa.Schema, set[str]]:
    fields, json_fields = [], set()
    for name, prop in model.model_json_schema()["properties"].items():
        variants = prop.get("anyOf", [prop])
        nonnull = [v for v in variants if v.get("type") != "null"]
        kind = nonnull[0].get("type") if len(nonnull) == 1 else None
        if kind in {"integer", "number", "boolean", "string"}:
            arrow_type = {
                "integer": pa.int64(),
                "number": pa.float64(),
                "boolean": pa.bool_(),
                "string": pa.large_string(),
            }[kind]
        else:
            arrow_type = pa.large_string()
            json_fields.add(name)
        fields.append(pa.field(name, arrow_type))
    return pa.schema(fields), json_fields


SCHEMAS = {table: _arrow_schema(model) for table, model in ENTITY_TYPES.items()}


def _encode(table: str, value: BaseModel | dict) -> dict:
    model = (
        value
        if isinstance(value, ENTITY_TYPES[table])
        else ENTITY_TYPES[table].model_validate(value)
    )
    row = model.model_dump(mode="json")
    for name in SCHEMAS[table][1]:
        if row[name] is not None:
            row[name] = canonical_json(row[name])
    return row


def _decode(table: str, row: dict) -> dict:
    row = dict(row)
    for name in SCHEMAS[table][1]:
        if row.get(name) is not None:
            try:
                row[name] = json.loads(row[name])
            except (TypeError, ValueError) as error:
                raise AgentGenError(f"invalid encoded field: {table}.{name}") from error
    return row


class CorpusWriter:
    """Write a new revision transactionally; no partially published revision exists.

    On failure the staging directory remains for diagnosis/recovery. Existing
    revisions are immutable and must be explicitly reused, never overwritten.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        datasets: list[DatasetRevision] | None = None,
        batch_size: int = 65536,
        metadata: dict | None = None,
        packed_prefix: bool = False,
    ):
        self.path = Path(path).resolve()
        if self.path.exists():
            raise AgentGenError(f"revision already exists: {self.path}")
        if batch_size < 1:
            raise AgentGenError("batch_size must be positive")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.staging = self.path.parent / f".{self.path.name}.partial-{uuid.uuid4().hex}"
        self.staging.mkdir()
        self.batch_size = batch_size
        self.metadata = metadata or {}
        self.format = prefix_runs.FORMAT if packed_prefix else "agentgen-corpus-1"
        self.shards: dict[str, list[dict]] = {}
        self.finished = False
        if datasets:
            self.write("datasets", datasets)

    def _flush(self, table: str, batch: pa.Table) -> None:
        if len(batch) == 0:
            return
        shards = self.shards.setdefault(table, [])
        folder = self.staging / table
        folder.mkdir(exist_ok=True)
        path = folder / f"part-{len(shards):05d}.parquet"
        pq.write_table(batch, path, compression="zstd", row_group_size=self.batch_size)
        shards.append(
            {
                "path": str(path.relative_to(self.staging)),
                "rows": len(batch),
                "bytes": path.stat().st_size,
                "sha256": file_hash(path),
            }
        )

    def write(self, table: str, values: Iterable[BaseModel | dict]) -> None:
        if self.finished or table not in ENTITY_TYPES:
            raise AgentGenError("writer finished or unknown table")
        rows, payloads = [], []
        for value in values:
            row = _encode(table, value)
            if table == "sequences":
                content = {name: row[name] for name in PAYLOAD_FIELDS if row.get(name) is not None}
                if content:
                    payloads.append({"id": row["id"], "content": canonical_json(content)})
                    row.update(dict.fromkeys(PAYLOAD_FIELDS))
                    row["payload_ref"] = row["id"]
            rows.append(row)
            if len(rows) >= self.batch_size:
                self._flush(table, pa.Table.from_pylist(rows, schema=SCHEMAS[table][0]))
                self._flush("payloads", pa.Table.from_pylist(payloads, schema=PAYLOAD_SCHEMA))
                rows, payloads = [], []
        self._flush(table, pa.Table.from_pylist(rows, schema=SCHEMAS[table][0]))
        self._flush("payloads", pa.Table.from_pylist(payloads, schema=PAYLOAD_SCHEMA))

    def write_prefix_runs(self, sequences, payloads) -> None:
        """Write a bounded batch of symbolic sequence metadata and encoded blocks."""
        if self.format != prefix_runs.FORMAT or len(sequences) != len(payloads):
            raise AgentGenError("prefix runs require a matching payload for each sequence")
        rows = [{"id": s.id, "content": canonical_json(payloads[s.id])} for s in sequences]
        self.write("sequences", sequences)
        self._flush("payloads", pa.Table.from_pylist(rows, schema=PAYLOAD_SCHEMA))

    def write_requests_batch(self, batch: pa.Table | pa.RecordBatch) -> None:
        """Columnar fast path for validated length/timing metadata; never loads payload."""
        if self.finished:
            raise AgentGenError("writer finished")
        batch = pa.Table.from_batches([batch]) if isinstance(batch, pa.RecordBatch) else batch
        schema = SCHEMAS["requests"][0]
        extra = set(batch.column_names) - set(schema.names)
        if extra or "id" not in batch.column_names:
            raise AgentGenError(f"invalid request batch columns: {sorted(extra)}; id required")
        defaults = _encode("requests", Request(id="unused"))
        arrays = []
        for field in schema:
            col = (
                batch[field.name]
                if field.name in batch.column_names
                else pa.array([defaults[field.name]] * len(batch), type=field.type)
            )
            arrays.append(pc.cast(col, field.type, safe=True))
        batch = pa.Table.from_arrays(arrays, schema=schema)
        for name in SCHEMAS["requests"][1]:
            adapter = TypeAdapter(Request.model_fields[name].annotation)
            for encoded in pc.unique(batch[name]).to_pylist():
                if encoded is None:
                    adapter.validate_python(None)
                else:
                    adapter.validate_json(encoded)
        for name in ("input_length_semantics", "output_length_semantics"):
            if batch[name].null_count:
                raise AgentGenError(f"{name} cannot be null")
        if batch["id"].null_count or (
            len(batch) and pc.min(pc.utf8_length(batch["id"])).as_py() == 0
        ):
            raise AgentGenError("request IDs must be nonempty")
        for name in schema.names:
            if "length" in name and pa.types.is_integer(schema.field(name).type):
                minimum = pc.min(batch[name]).as_py()
                if minimum is not None and minimum < 0:
                    raise AgentGenError(f"negative {name}")
        if pc.any(
            pc.and_(
                pc.is_valid(batch["input_length"]),
                pc.not_equal(batch["input_length_semantics"], "full"),
            )
        ).as_py():
            raise AgentGenError("input_length must describe full input")
        for part in batch.to_batches(max_chunksize=self.batch_size):
            self._flush("requests", pa.Table.from_batches([part]))

    def finish(self) -> Corpus:
        if self.finished:
            return Corpus(self.path)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "format": self.format,
            "tables": self.shards,
            "metadata": self.metadata,
            "counts": {
                name: sum(s["rows"] for s in shards) for name, shards in self.shards.items()
            },
        }
        manifest["revision"] = hashlib.sha256(canonical_json(manifest).encode()).hexdigest()
        (self.staging / "manifest.json").write_text(canonical_json(manifest) + "\n")
        Corpus(self.staging).validate_structure()
        os.rename(self.staging, self.path)
        self.finished = True
        return Corpus(self.path)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if exc_type is None:
            self.finish()


class Corpus:
    def __init__(
        self, path: str | Path, *, verify: bool = True, memory_limit: str = "2GB", threads: int = 4
    ):
        self.path = Path(path).resolve()
        try:
            self.manifest = json.loads((self.path / "manifest.json").read_text())
        except FileNotFoundError as exc:
            hint = "Check the sources paths relative to the working directory. Run agentgen list --summary to see local data."
            if self.path.name == "quickstart-azure":
                hint += (
                    " From the repository root, run bash examples/azure.sh to prepare this sample."
                )
            raise AgentGenError(
                f"cannot load corpus manifest: {self.path / 'manifest.json'}",
                status="unavailable",
                details={"hint": hint},
            ) from exc
        except (OSError, ValueError) as exc:
            raise AgentGenError(
                f"cannot load corpus manifest: {exc}", status="unavailable"
            ) from exc
        if (
            not isinstance(self.manifest, dict)
            or self.manifest.get("schema_version") != SCHEMA_VERSION
            or self.manifest.get("format") not in ("agentgen-corpus-1", prefix_runs.FORMAT)
        ):
            raise AgentGenError("unsupported corpus version")
        expected = dict(self.manifest)
        revision = expected.pop("revision", None)
        if revision != hashlib.sha256(canonical_json(expected).encode()).hexdigest():
            raise AgentGenError("manifest checksum mismatch")
        self.memory_limit, self.threads = memory_limit, threads
        if verify:
            self.verify()

    @property
    def revision(self) -> str:
        return self.manifest["revision"]

    def _paths(self, table: str) -> list[Path]:
        paths = []
        for shard in self.manifest["tables"].get(table, []):
            path = (self.path / shard["path"]).resolve()
            if not path.is_relative_to(self.path):
                raise AgentGenError("shard path escapes corpus")
            paths.append(path)
        return paths

    def verify(self) -> dict:
        tables, counts = self.manifest.get("tables"), self.manifest.get("counts")
        if (
            not isinstance(tables, dict)
            or not isinstance(counts, dict)
            or set(tables) != set(counts)
            or not set(tables) <= {*ENTITY_TYPES, "payloads"}
        ):
            raise AgentGenError("invalid corpus table/count manifest")
        for table, shards in self.manifest["tables"].items():
            declared = counts[table]
            if isinstance(declared, bool) or not isinstance(declared, int) or declared < 0:
                raise AgentGenError(f"invalid declared row count: {table}")
            total = 0
            for path, shard in zip(self._paths(table), shards, strict=True):
                if not path.is_file() or file_hash(path) != shard["sha256"]:
                    raise AgentGenError(
                        f"missing/corrupt shard: {shard['path']}", status="unavailable"
                    )
                rows = shard.get("rows")
                actual = pq.read_metadata(path)
                if (
                    isinstance(rows, bool)
                    or not isinstance(rows, int)
                    or rows < 0
                    or actual.num_rows != rows
                ):
                    raise AgentGenError(f"shard row count mismatch: {shard['path']}")
                expected_schema = PAYLOAD_SCHEMA if table == "payloads" else SCHEMAS[table][0]
                if not actual.schema.to_arrow_schema().equals(
                    expected_schema, check_metadata=False
                ):
                    raise AgentGenError(f"shard physical schema mismatch: {shard['path']}")
                total += actual.num_rows
            if total != declared:
                raise AgentGenError(
                    f"corpus table row count mismatch: {table}",
                    details={"declared": declared, "actual": total},
                )
        return {"status": "satisfied", "revision": self.revision, "counts": self.manifest["counts"]}

    def dataset(self, table: str) -> ds.Dataset:
        if table not in ENTITY_TYPES and table != "payloads":
            raise AgentGenError(f"unknown table {table}")
        schema = PAYLOAD_SCHEMA if table == "payloads" else SCHEMAS[table][0]
        paths = self._paths(table)
        return (
            ds.dataset([str(p) for p in paths], schema=schema, format="parquet")
            if paths
            else ds.dataset(pa.Table.from_pylist([], schema=schema))
        )

    def scan(
        self,
        table: str = "requests",
        *,
        columns: list[str] | None = None,
        filter: ds.Expression | None = None,
        batch_size: int = 65536,
    ) -> Iterator[pa.RecordBatch]:
        yield from (
            self.dataset(table)
            .scanner(
                columns=columns,
                filter=filter,
                batch_size=batch_size,
                batch_readahead=1,
                fragment_readahead=1,
            )
            .to_batches()
        )

    def query(self, sql: str, parameters: list | None = None) -> pa.Table:
        """Read-only SQL over canonical tables. No file/network SQL functions allowed."""
        spill = Path(os.environ.get("AGENTGEN_TEMP_DIR", str(self.path.parent / ".tmp")))
        spill.mkdir(parents=True, exist_ok=True)
        connection = duckdb.connect(
            config={
                "memory_limit": self.memory_limit,
                "threads": self.threads,
                "temp_directory": str(spill.resolve()),
            }
        )
        try:
            for table in (*ENTITY_TYPES, "payloads"):
                connection.register(table, self.dataset(table))
            statements = connection.extract_statements(sql)
            if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
                raise AgentGenError("query must be a single SELECT")
            connection.execute("SET enable_external_access=false")
            return connection.execute(sql, parameters or []).to_arrow_table()
        except duckdb.Error as exc:
            status = (
                "unavailable"
                if isinstance(
                    exc,
                    (duckdb.OutOfMemoryException, duckdb.IOException, duckdb.ConnectionException),
                )
                else "invalid_spec"
            )
            raise AgentGenError(f"SQL query failed: {exc}", status=status) from exc
        finally:
            connection.close()

    def validate_structure(self) -> dict:
        """Columnar global ID/reference checks, including the fast batch ingestion path."""
        for table in (
            "datasets",
            "requests",
            "sessions",
            "turns",
            "events",
            "sequences",
            "payloads",
        ):
            result = self.query(
                f'SELECT count(*) AS n, count(DISTINCT id) AS unique_n FROM "{table}"'
            ).to_pylist()[0]
            if result["n"] != result["unique_n"]:
                raise AgentGenError(f"duplicate or null IDs in {table}")
        refs = [
            ("requests", "dataset_id", "datasets"),
            ("requests", "session_id", "sessions"),
            ("requests", "turn_id", "turns"),
            ("requests", "event_id", "events"),
            ("requests", "input_sequence_id", "sequences"),
            ("requests", "output_sequence_id", "sequences"),
            ("turns", "session_id", "sessions"),
            ("events", "session_id", "sessions"),
            ("events", "turn_id", "turns"),
            ("events", "request_id", "requests"),
            ("contexts", "source_sequence_id", "sequences"),
            ("contexts", "target_sequence_id", "sequences"),
        ]
        refs.extend([("sequences", "payload_ref", "payloads"), ("payloads", "id", "sequences")])
        for table, field, target in refs:
            if not self.manifest["counts"].get(table):
                continue
            n = self.query(
                f'SELECT count(*) AS n FROM "{table}" a LEFT JOIN "{target}" b ON a."{field}"=b.id WHERE a."{field}" IS NOT NULL AND b.id IS NULL'
            ).to_pylist()[0]["n"]
            if n:
                raise AgentGenError(f"dangling {table}.{field} reference", details={"count": n})
        n = self.query(
            "SELECT count(*) AS n FROM requests WHERE observed_duration_us < 0 OR (observed_start_us IS NOT NULL AND observed_end_us < observed_start_us)"
        ).to_pylist()[0]["n"]
        if n:
            raise AgentGenError("negative request duration/interval")
        # Tokenized prompts and references can outnumber requests and carry
        # substantial conversion metadata even with payloads excluded.
        if sum(self.manifest["counts"].get(t, 0) for t in ENTITY_TYPES) <= 100000:
            from .validation import validate_data

            report = validate_data(self.load(include_payload=False))
            if report.errors:
                raise AgentGenError("cross-table validation failed", details=report.model_dump())
        else:
            from .storage_validation import validate_large_metadata

            validate_large_metadata(self)
        # Request count does not bound prefix payload size. Validate one sequence
        # at a time so repeated long contexts never accumulate as Python objects.
        from .prefix import (
            token_identity_compatible,
            token_identity_conflicts,
            validate_block_relations,
        )

        def resolve_sequence(ident):
            row = next(self.rows("sequences", ids=[ident], include_payload=True), None)
            return ENTITY_TYPES["sequences"].model_validate(row) if row is not None else None

        try:
            if self.manifest["format"] == prefix_runs.FORMAT:
                prefix_runs.validate_runs(self)
            else:
                validate_block_relations(
                    (
                        ENTITY_TYPES["sequences"].model_validate(row)
                        for row in self.rows("sequences", include_payload=True)
                    ),
                    resolver=resolve_sequence,
                )
        except ValueError as error:
            raise AgentGenError(
                "stored prefix identity mismatch", details={"reason": str(error)}
            ) from error
        context_warnings = []
        for row in self.rows("contexts"):
            if row["policy"] not in {"retain_all", "retain_span"}:
                continue
            pair = {
                seq["id"]: ENTITY_TYPES["sequences"].model_validate(seq)
                for seq in self.rows(
                    "sequences",
                    ids=[row["source_sequence_id"], row["target_sequence_id"]],
                    include_payload=True,
                )
            }
            source, target = pair[row["source_sequence_id"]], pair[row["target_sequence_id"]]
            if source.tokens is not None and target.tokens is not None:
                if not token_identity_compatible(source, target):
                    if token_identity_conflicts(source, target):
                        raise AgentGenError("stored context tokenizer/template mismatch")
                    context_warnings.append(
                        {"code": "context_identity_unverified", "entity": target.id}
                    )
                if (
                    source.tokens[row["source_start"] : row["source_stop"]]
                    != target.tokens[row["target_start"] : row["target_stop"]]
                ):
                    raise AgentGenError("stored context content mismatch")
        return {
            "status": "satisfied",
            "scope": "columnar identifiers/references; metadata IR validation; streamed sequence payload/context validation",
            "warnings": context_warnings,
        }

    def rows(
        self, table: str, *, ids: list[str] | None = None, include_payload: bool = False
    ) -> Iterator[dict]:
        """Read logical entity rows or the physical (id, content) payload table."""
        if ids is not None and not ids:
            return
        expr = ds.field("id").isin(ids) if ids is not None else None
        if table == "payloads":
            # Payload shards store encoded columns. They have no entity schema.
            for batch in self.scan(table, filter=expr, batch_size=16):
                yield from batch.to_pylist()
            return
        if include_payload and table == "sequences":
            # Writer emits payload-bearing sequences and their payloads in the
            # same stable order. A streaming merge preserves that order without
            # caching repeated long contexts or indexing all sequence metadata.
            scanner = self.dataset("payloads").scanner(
                filter=expr, batch_size=1, batch_readahead=1, fragment_readahead=1
            )
            payload_rows = (row for batch in scanner.to_batches() for row in batch.to_pylist())
            for batch in self.scan(table, filter=expr):
                for row in batch.to_pylist():
                    if row.get("payload_ref"):
                        payload = next(payload_rows, None)
                        if payload is None or payload["id"] != row["payload_ref"]:
                            raise AgentGenError(
                                "missing or out-of-order sequence payload", status="unavailable"
                            )
                        if self.manifest["format"] == prefix_runs.FORMAT:
                            row = _decode(table, row)
                            row["blocks"] = prefix_runs.expand(row, payload["content"])
                            row["payload_ref"] = None
                            yield row
                            continue
                        row.update(json.loads(payload["content"]))
                        row["payload_ref"] = None
                    yield _decode(table, row)
            if next(payload_rows, None) is not None:
                raise AgentGenError("unreferenced or duplicate payload", status="unavailable")
            return
        for batch in self.scan(table, filter=expr):
            for row in batch.to_pylist():
                yield _decode(table, row)

    def load(
        self,
        *,
        max_requests: int = 100000,
        include_payload: bool = True,
        max_payload_blocks: int = prefix_runs.MAX_BLOCKS,
    ) -> CorpusData:
        if self.manifest["counts"].get("requests", 0) > max_requests:
            raise AgentGenError(
                "bounded CorpusData load exceeded; use column scans or selection",
                status="unavailable",
            )
        if (
            include_payload
            and self.manifest["format"] == prefix_runs.FORMAT
            and self.manifest["metadata"]["prefix_blocks"] > max_payload_blocks
        ):
            raise AgentGenError(
                "expanded block budget exceeded; select sessions or use include_payload=False",
                status="unavailable",
            )
        values = {
            table: list(self.rows(table, include_payload=include_payload)) for table in ENTITY_TYPES
        }
        return CorpusData.model_validate(values)

    @classmethod
    def write(cls, path: str | Path, data: CorpusData, *, batch_size: int = 65536) -> Corpus:
        from .validation import validate_data

        report = validate_data(data)
        if report.errors:
            raise AgentGenError("invalid normalized corpus", details=report.model_dump())
        logical_hash = hashlib.sha256(canonical_json(data).encode()).hexdigest()
        if Path(path).exists():
            existing = cls(path)
            if existing.manifest["metadata"].get("logical_hash") == logical_hash:
                return existing
            raise AgentGenError("existing revision contains different data")
        with CorpusWriter(
            path, batch_size=batch_size, metadata={"logical_hash": logical_hash}
        ) as writer:
            for table in ENTITY_TYPES:
                writer.write(table, getattr(data, table))
        return cls(path)

    def copy_to(self, destination: str | Path) -> Corpus:
        self.verify()
        shutil.copytree(self.path, destination)
        return Corpus(destination)

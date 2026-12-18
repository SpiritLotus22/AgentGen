"""Shared JSONL bundle I/O. Each consumer validates its own data semantics."""

import hashlib
import json
import os
import uuid
from pathlib import Path

from .corpus import file_hash
from .errors import AgentGenError
from .schema import canonical_json


def _digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _staging(destination):
    path = Path(destination).resolve()
    if path.exists():
        raise AgentGenError("export destination already exists; exports are immutable")
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.parent / f".{path.name}.partial-{uuid.uuid4().hex}"
    staging.mkdir()
    return path, staging


def _write_rows(folder, name, rows):
    path = folder / f"{name}.jsonl"
    count = 0
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(canonical_json(row) + "\n")
            count += 1
    return {
        "path": path.name,
        "rows": count,
        "bytes": path.stat().st_size,
        "sha256": file_hash(path),
    }


def _publish(path, staging, manifest):
    manifest["manifest_hash"] = _digest(manifest)
    (staging / "manifest.json").write_text(canonical_json(manifest) + "\n", encoding="utf-8")
    os.rename(staging, path)
    return manifest


def read_manifest(folder: Path, expected: str, *, status: str = "invalid_spec") -> dict:
    try:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AgentGenError(f"cannot read export manifest: {exc}", status="unavailable") from exc
    if (
        not isinstance(manifest, dict)
        or manifest.get("format") != expected
        or manifest.get("manifest_hash")
        != _digest({k: v for k, v in manifest.items() if k != "manifest_hash"})
    ):
        raise AgentGenError("export checksum or version mismatch", status=status)
    return manifest


def verify_file(
    folder: Path,
    record: dict,
    *,
    filename: str | None = None,
    rows: int | None = None,
    status: str = "invalid_spec",
) -> Path:
    """Check metadata and byte integrity. Row readers still check actual counts."""
    if (
        not isinstance(record, dict)
        or not isinstance(record.get("path"), str)
        or any(type(record.get(k)) is not int or record[k] < 0 for k in ("bytes", "rows"))
        or (filename is not None and filename != record["path"])
        or (rows is not None and rows != record["rows"])
    ):
        raise AgentGenError("invalid bundle file metadata", status=status)
    relative = Path(record["path"])
    path = folder / relative
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or not path.resolve().is_relative_to(folder.resolve())
    ):
        raise AgentGenError("export path escapes bundle", status=status)
    if (
        not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != record["bytes"]
        or file_hash(path) != record.get("sha256")
    ):
        raise AgentGenError(
            "export file checksum mismatch", details={"path": str(relative)}, status=status
        )
    return path

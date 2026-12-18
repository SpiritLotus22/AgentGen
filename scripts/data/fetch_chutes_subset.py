"""Read one Chutes Parquet row group over verified bounded HTTP ranges."""

from __future__ import annotations

import hashlib
import io
import json
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
URL = "https://harvardsys-datasets.s3.us-east-1.amazonaws.com/2026_chutes_anonymized/chutes_trace.parquet"
PINNED_ETAG = '"54028e725df855b5258bbba18843dbeb-170"'


class RangeReader(io.RawIOBase):
    def __init__(self, url: str, max_bytes: int = 256 * 1024 * 1024):
        super().__init__()
        self.url = url
        self.position = 0
        self.transferred = 0
        self.max_bytes = max_bytes
        self.ranges = []
        with urllib.request.urlopen(
            urllib.request.Request(url, method="HEAD"), timeout=90
        ) as response:
            self.size = int(response.headers["Content-Length"])
            self.etag = response.headers["ETag"]
            if self.etag != PINNED_ETAG:
                raise ValueError("source changed from pinned Chutes ETag")

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        pos = (
            offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        )
        if pos < 0:
            raise ValueError("negative seek")
        self.position = pos
        return pos

    def read(self, size=-1):
        size = min(self.size - self.position, size if size >= 0 else self.size - self.position)
        if size <= 0:
            return b""
        if size > 64 * 1024 * 1024 or self.transferred + size > self.max_bytes:
            raise ValueError("HTTP range budget exceeded")
        begin = self.position
        end = begin + size - 1
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={begin}-{end}", "If-Match": self.etag}
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            if response.status != 206 or not response.headers.get("Content-Range", "").startswith(
                f"bytes {begin}-{end}/"
            ):
                raise ValueError("remote server did not honor bounded range")
            result = response.read(size + 1)
            if len(result) != size:
                raise OSError("short or excessive range response")
        self.transferred += size
        self.position += size
        self.ranges.append(
            {"start": begin, "end_inclusive": end, "sha256": hashlib.sha256(result).hexdigest()}
        )
        return result


saved = ROOT / "configs/datasets/chutes_source.json"
if saved.exists():
    evidence = json.loads(saved.read_text())
    existing = ROOT / evidence["path"]
    if existing.exists():
        if hashlib.sha256(existing.read_bytes()).hexdigest() != evidence["sha256"]:
            raise ValueError("existing Chutes subset checksum mismatch")
        if pq.read_metadata(existing).num_rows != evidence["selected_rows"]:
            raise ValueError("existing Chutes row count mismatch")
        print(
            json.dumps(
                {
                    "source": "chutes",
                    "path": str(existing.relative_to(ROOT)),
                    "rows": evidence["selected_rows"],
                    "status": "verified_existing",
                }
            )
        )
        raise SystemExit(0)
reader = RangeReader(URL)
out = ROOT / "data/raw/chutes" / reader.etag.strip('"') / "row-group-00000.parquet"
out.parent.mkdir(parents=True, exist_ok=True)
if out.exists():
    raise SystemExit("existing output preserved")
parquet = pq.ParquetFile(reader)
columns = [
    x
    for x in (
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
    if x in parquet.schema_arrow.names
]
table = parquet.read_row_group(0, columns=columns, use_threads=False)
pq.write_table(table, out, compression="zstd")
report = {
    "source": "chutes",
    "source_url": URL,
    "source_etag": reader.etag,
    "source_bytes": reader.size,
    "source_total_rows": parquet.metadata.num_rows,
    "source_row_groups": parquet.metadata.num_row_groups,
    "selected_row_groups": [0],
    "selected_columns": columns,
    "selected_rows": len(table),
    "source_schema": str(table.schema),
    "http_bytes_read": reader.transferred,
    "http_ranges": reader.ranges,
    "path": str(out.relative_to(ROOT)),
    "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    "license": "CC-BY-4.0",
    "selection": "first original row group; deterministic column projection, no cloned records",
}
out.with_suffix(".selection.json").write_text(json.dumps(report, indent=2))

print(json.dumps({k: v for k, v in report.items() if k not in ["http_ranges", "source_schema"]}))

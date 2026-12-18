"""Read complete conversations from one pinned WildChat Parquet row group.

Only the required columns are projected. Range checks, ETag and hashes bind the
result to the source bytes; raw text is never emitted to the terminal.
"""

import hashlib
import io
import json
import tempfile
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
REVISION = "f12f35c1a0a6084770f68fa40a6167d36b1984e1"
URL = f"https://huggingface.co/datasets/allenai/WildChat-1M/resolve/{REVISION}/data/train-00000-of-00014.parquet"


class RangeReader(io.RawIOBase):
    def __init__(self, url, max_bytes=256 * 1024 * 1024):
        super().__init__()
        self.url = url
        self.position = self.transferred = 0
        self.max_bytes = max_bytes
        self.ranges = []
        with urllib.request.urlopen(
            urllib.request.Request(url, method="HEAD"), timeout=90
        ) as response:
            self.size = int(response.headers["Content-Length"])
            self.etag = response.headers["ETag"]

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
        start, end = self.position, self.position + size - 1
        # Distinct query keys avoid a redirect cache replaying a different Range.
        url = f"{self.url}?agentgen_range={start}-{end}"
        request = urllib.request.Request(
            url, headers={"Range": f"bytes={start}-{end}", "If-Match": self.etag}
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            if (
                response.status != 206
                or response.headers.get("Content-Range") != f"bytes {start}-{end}/{self.size}"
            ):
                raise ValueError("source did not honor exact bounded range")
            if response.headers.get("ETag") != self.etag:
                raise ValueError("source ETag changed")
            result = response.read(size + 1)
            if len(result) != size:
                raise OSError("short or excessive range response")
        self.position += size
        self.transferred += size
        self.ranges.append(
            {"start": start, "end_inclusive": end, "sha256": hashlib.sha256(result).hexdigest()}
        )
        return result


def fetch_subset():
    out = ROOT / "data/raw/wildchat" / REVISION / "row-group-00000.parquet"
    evidence = out.with_suffix(".selection.json")
    pin = json.loads((ROOT / "configs/datasets/wildchat_source.json").read_text())
    if (
        pin["source_revision"] != REVISION
        or pin["source_url"] != URL
        or pin["path"] != str(out.relative_to(ROOT))
        or pin["selected_row_groups"] != [0]
    ):
        raise ValueError("unexpected WildChat source pin")
    if evidence.exists():
        saved = json.loads(evidence.read_text())
        if any(saved[k] != pin[k] for k in ("source_revision", "source_url", "sha256", "path")):
            raise ValueError("local selection conflicts with WildChat source pin")
    if out.exists():
        if hashlib.sha256(out.read_bytes()).hexdigest() != pin["sha256"]:
            raise ValueError("existing subset hash mismatch")
        return pin
    reader = RangeReader(URL)
    if reader.etag != pin["source_etag"] or reader.size != pin["source_bytes"]:
        raise ValueError("WildChat source ETag or size mismatch")
    parquet = pq.ParquetFile(reader)
    table = parquet.read_row_group(0, columns=pin["selected_columns"], use_threads=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        temporary = Path(tmp) / out.name
        pq.write_table(table, temporary, compression="zstd")
        checksum = hashlib.sha256(temporary.read_bytes()).hexdigest()
        if checksum != pin["sha256"]:
            raise ValueError("downloaded projection differs from pinned WildChat subset")
        out.hardlink_to(temporary)
    report = {
        **pin,
        "source_total_rows": parquet.metadata.num_rows,
        "source_row_groups": parquet.metadata.num_row_groups,
        "selected_rows": len(table),
        "source_schema": str(table.schema),
        "http_bytes_read": reader.transferred,
        "http_ranges": reader.ranges,
    }
    if not evidence.exists():
        with evidence.open("x") as stream:
            json.dump(report, stream, indent=2)
    return report


if __name__ == "__main__":
    result = fetch_subset()
    print(
        json.dumps({k: v for k, v in result.items() if k not in ["http_ranges", "source_schema"]})
    )

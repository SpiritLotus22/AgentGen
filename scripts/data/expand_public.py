"""Recreate fixed public subsets from the pinned download checksums."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import urllib.request
from pathlib import Path

from agentgen.download import download, file_sha256

CONFIG = json.loads(Path("configs/datasets/public_subsets.json").read_text())
SOURCES = {s["source"]: s for s in CONFIG["sources"]}
PINS_DIR = Path("configs/datasets")
PINS = {s["source"]: s for s in json.loads((PINS_DIR / "downloads.json").read_text())}
for name in ("wildchat", "chutes"):
    PINS[name] = json.loads((PINS_DIR / f"{name}_source.json").read_text())
SOURCES["azure24"] = CONFIG["scale"]
PINS["azure24"] = json.loads((PINS_DIR / "azure_scale_source.json").read_text())
SOURCES["burstgpt"] = next(
    s
    for s in json.loads(Path("configs/datasets/expansion.json").read_text())
    if s["source"] == "burstgpt"
)
burst = SOURCES["burstgpt"]
PINS["burstgpt"] = {
    "source_url": f"https://raw.githubusercontent.com/HPMLL/BurstGPT/{burst['revision']}/data/BurstGPT_1.csv",
    "bytes": 1577953,
    "sha256": burst["sha256"],
}
SOURCES["tracelab"] = {"raw": "data/raw/tracelab/v0.0.2/syfi_coding_trace.jsonl.gz"}
PINS["tracelab"] = {
    "source_url": "https://github.com/uw-syfi/TraceLab/releases/download/v0.0.2/syfi_coding_trace.jsonl.gz",
    "bytes": 100939722,
    "sha256": "11ce51ec0a25e3d1d95b025bca2f7d1647e47571eb7cc968acd5fc64d4b4fb65",
}


def read_range(url, start, end, checksum, *, etag=None, size=None):
    headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    if etag is not None:
        headers["If-Match"] = etag
    if "huggingface.co" in url:
        url += f"?agentgen_range={start}-{end}"
    with urllib.request.urlopen(
        urllib.request.Request(url, headers=headers), timeout=100
    ) as response:
        cr = response.headers.get("Content-Range", "")
        if response.status != 206 or not cr.startswith(f"bytes {start}-{end}/"):
            raise ValueError("range not honored")
        if size is not None and cr != f"bytes {start}-{end}/{size}":
            raise ValueError("different source size")
        if etag and response.headers.get("ETag") != etag:
            raise ValueError("different ETag")
        buf = response.read(end - start + 2)
    if len(buf) != end - start + 1 or hashlib.sha256(buf).hexdigest() != checksum:
        raise ValueError("range checksum mismatch")
    return buf


class PinnedRanges(io.RawIOBase):
    """Expose only the exact byte ranges recorded in the previous source audit."""

    def __init__(self, pin):
        self.pin = pin
        self.pos = 0
        self.used = {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.pin["source_bytes"])[whence]
        return self.pos

    def read(self, size=-1):
        begin = self.pos
        end = begin + size - 1
        if (begin, end) not in self.used:
            item = next(
                (
                    r
                    for r in self.pin["http_ranges"]
                    if (r["start"], r["end_inclusive"]) == (begin, end)
                ),
                None,
            )
            if not item:
                raise ValueError(f"unverified range {begin}-{end}")
            self.used[begin, end] = read_range(
                self.pin["source_url"],
                begin,
                end,
                item["sha256"],
                etag=self.pin["source_etag"],
                size=self.pin["source_bytes"],
            )
        self.pos += size
        return self.used[begin, end]


def fetch(name):
    pin = PINS[name]
    path = Path(SOURCES[name]["raw"])
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        if name in ("mooncake", "bailian", "tracelab", "azure"):
            download(
                pin["source_url"],
                path,
                max_bytes=pin["bytes"],
                expected_sha256=pin["sha256"],
                timeout=120,
            )
        else:
            if name in ("agentx", "azure24", "burstgpt"):
                buf = read_range(pin["source_url"], 0, pin["bytes"] - 1, pin["sha256"])
            else:
                import pyarrow.parquet as pq

                reader = PinnedRanges(pin)
                table = pq.ParquetFile(reader).read_row_group(
                    0, columns=pin["selected_columns"], use_threads=False
                )
                if (
                    len(table) != pin["selected_rows"]
                    or sum(map(len, reader.used.values())) != pin["http_bytes_read"]
                ):
                    raise ValueError("row group verification failed")
                temp = io.BytesIO()
                pq.write_table(table, temp, compression="zstd")
                buf = temp.getvalue()
            if hashlib.sha256(buf).hexdigest() != pin["sha256"]:
                raise ValueError("local subset checksum mismatch")
            with path.open("xb") as f:
                f.write(buf)
    if file_sha256(path) != pin["sha256"]:
        raise ValueError("immutable source mismatch")
    print(name, path, path.stat().st_size, pin["sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "names",
        nargs="+",
        choices=[
            "mooncake",
            "agentx",
            "bailian",
            "chutes",
            "wildchat",
            "azure",
            "azure24",
            "tracelab",
            "burstgpt",
        ],
    )
    args = parser.parse_args()
    errors = []
    for name in args.names:
        try:
            fetch(name)
        except (ValueError, OSError) as e:
            errors.append(name)
            print(
                name,
                type(e).__name__,
                getattr(e, "code", None),
                str(e)[:100] if isinstance(e, ValueError) else "",
                flush=True,
            )
    if errors:
        raise SystemExit(1)

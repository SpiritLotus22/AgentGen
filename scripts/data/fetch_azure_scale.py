"""Save the first million complete source rows from Azure's public 2024 release."""

from __future__ import annotations

import csv
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
URL = "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_conv_1week.csv"
OUT = ROOT / "data/raw/azure/dataset-llm-2024/first-1000000.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)
if OUT.exists():
    saved = json.loads(OUT.with_suffix(".selection.json").read_text())
    if hashlib.sha256(OUT.read_bytes()).hexdigest() != saved["sha256"]:
        raise ValueError("existing Azure subset checksum mismatch")
    print(
        json.dumps(
            {
                "source": "azure",
                "path": str(OUT.relative_to(ROOT)),
                "rows": saved["rows"],
                "status": "verified_existing",
            }
        )
    )
    raise SystemExit(0)
total = 0
digest = hashlib.sha256()
with (
    urllib.request.urlopen(URL, timeout=180) as response,
    OUT.with_suffix(".part").open("wb") as output,
):
    for i in range(1_000_001):
        line = response.readline(16 * 1024)
        if not line or not line.endswith(b"\n"):
            raise RuntimeError("source ended or invalid row before required sample")
        total += len(line)
        if total > 128 * 1024 * 1024:
            raise RuntimeError("bounded sample exceeded byte budget")
        output.write(line)
        digest.update(line)
    etag = response.headers.get("ETag")
if digest.hexdigest() != "2210997eb3f8220939a4d805c4e6b8a74a988dd50bad5c670f797e4b4305c7c0":
    raise ValueError("Azure release prefix differs from pinned SHA256")
OUT.with_suffix(".part").rename(OUT)
with OUT.open(newline="") as stream:
    reader = csv.DictReader(stream)
    count = valid = 0
    input_sum = output_sum = 0
    for row in reader:
        count += 1
        isl, osl = int(row["ContextTokens"]), int(row["GeneratedTokens"])
        valid += isl >= 0 and osl >= 0
        input_sum += isl
        output_sum += osl
report = {
    "source": "azure",
    "source_release": "dataset-llm-2024",
    "source_url": URL,
    "source_byte_range": [0, total],
    "rows": count,
    "valid_nonnegative_lengths": valid,
    "source_fields": reader.fieldnames,
    "input_sum": input_sum,
    "output_sum": output_sum,
    "sha256": digest.hexdigest(),
    "bytes": total,
    "etag": etag,
    "selection": "first 1000000 source rows, header retained",
    "license": "CC-BY-4.0",
    "limits": "chronological prefix, not random or population representative; IDs are file-revision-scoped original row positions",
}
OUT.with_suffix(".selection.json").write_text(json.dumps(report, indent=2))

print(json.dumps(report))

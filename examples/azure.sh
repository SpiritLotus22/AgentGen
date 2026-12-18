#!/usr/bin/env bash
# Run from the repository root with agentgen on PATH. Only the pinned CSV is downloaded.
set -euo pipefail

revision=77ed9f007086c68a9780a2091a1259523fef508d
filename=AzureLLMInferenceTrace_conv.csv
raw="data/raw/azure/$revision/$filename"
corpus=data/processed/quickstart-azure
spec=configs/quickstart-azure.json

mkdir -p outputs
out=$(mktemp -d outputs/azure-XXXXXXXX)
echo "Run directory: $out"

# Keep the full machine-readable response for each step, including failures.
step() {
    local log="$out/$1.json"
    shift
    agentgen "$@" > "$log" || { cat "$log" >&2; return 1; }
}

step download download azure \
    "https://raw.githubusercontent.com/Azure/AzurePublicDataset/$revision/data/$filename" \
    "$raw" --revision "$revision" --max-bytes 1048576 \
    --sha256 2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8
step import import azure "$raw" "$corpus" --revision "$revision" --limit 1000
step query query "$corpus" \
    'SELECT count(*) AS requests, avg(input_length) AS mean_isl, avg(output_length) AS mean_osl FROM requests'
step stats stats "$corpus"
step plan generate "$spec" "$out/artifact" --dry-run
step generate generate "$spec" "$out/artifact"
step validate validate "$out/artifact"
step canonical export "$out/artifact" "$out/canonical" --format canonical
step canonical-validation validate "$out/canonical"
step replay replay "$out/canonical" --service-us 1000
step portable export "$out/artifact" "$out/portable" --format portable
step portable-validation validate "$out/portable"

echo "Validated the 64-request Azure workload. Canonical export: $out/canonical"

#!/usr/bin/env bash
# Requires the local SQuAD validation corpus and pinned tokenizer, no downloads.
set -euo pipefail
if (( $# > 1 )); then
    echo 'Usage: bash examples/rag.sh [trusted-sglang-python]' >&2
    exit 2
fi
rev=7ae557604adf67be50417f59c2c2f167def9a775
tok=data/tokenizers/Qwen2.5-0.5B-Instruct/$rev
if [[ ! -f "$tok/tokenizer.json" || ! -f data/processed/squad-validation/manifest.json ]]; then
    echo 'Prepare SQuAD validation and the Qwen tokenizer as described in docs/TOKEN_TRACE.md.' >&2
    exit 2
fi

mkdir -p outputs
out=$(mktemp -d outputs/rag-XXXXXXXX)
echo "Run directory: $out"
agentgen generate configs/radix/squad.json "$out/qa" --summary
agentgen rag-family "$out/qa" configs/radix/rag.yaml "$out/family" \
    --tokenizer-dir "$tok" --tokenizer-revision "Qwen/Qwen2.5-0.5B-Instruct@$rev"
agentgen validate "$out/family" --summary
cat > "$out/cache.yaml" <<EOF
cases:
  - {name: gold_first, trace: "$out/family/gold_first/tokens"}
  - {name: hot_first, trace: "$out/family/hot_first/tokens"}
  - {name: shuffled, trace: "$out/family/shuffled/tokens"}
page_sizes: [1, 16, 64]
capacities_tokens: [2048, 8192, 32768, null]
EOF
if (( $# == 1 )); then
    agentgen cache-study "$out/cache.yaml" "$out/cache" --python "$1"
fi

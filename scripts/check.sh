#!/usr/bin/env bash
# From a Git checkout with its environment active. Extra arguments go to pytest.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-core}
if (($#)); then shift; fi

case "$mode" in
    core) tests=(tests -m "not integration" scripts/data/test_document_sweep.py scripts/data/test_chat_sources.py) ;;
    full)
        tests=(tests scripts/data/test_document_sweep.py scripts/data/test_chat_sources.py scripts/data/test_growth.py)
        ;;
    package) exec python scripts/check_package.py "$@" ;;
    *) echo "Usage: bash scripts/check.sh [core|full|package] [options]" >&2; exit 2 ;;
esac

uv lock --offline --check
ruff format --check src tests scripts examples
ruff check src tests scripts examples
bash -n examples/azure.sh
bash -n examples/rag.sh
python scripts/check_links.py
python -m pytest "${tests[@]}" -q --hypothesis-seed=20261216 "$@"

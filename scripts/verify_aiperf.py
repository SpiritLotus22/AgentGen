"""Run the pinned, unmodified AIPerf record reader, model parser and loader probe.

This performs no network inference and does not substitute any AIPerf module.
The result deliberately distinguishes parser evidence from generation/runtime.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import json
import subprocess
import sys
from pathlib import Path

from agentgen.corpus import file_hash
from agentgen.exporters import AIPERF_COMMIT, AIPERF_VERSION, _read_manifest
from agentgen.schema import canonical_json


def verify(export, source):
    export, source = Path(export).resolve(), Path(source).resolve()
    manifest = _read_manifest(export, "agentgen-aiperf-1")
    commit = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != AIPERF_COMMIT:
        raise ValueError(f"AIPerf commit differs: {commit}")
    changed = subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip()
    if changed:
        raise ValueError("AIPerf tracked source has modifications")
    from aiperf.common.record_files import iter_records
    from aiperf.dataset.loader.models import MooncakeTrace
    from aiperf.dataset.loader.mooncake_trace import MooncakeTraceDatasetLoader

    version = importlib.metadata.version("aiperf")
    if version != AIPERF_VERSION:
        raise ValueError(f"AIPerf distribution differs: {version}")
    parser_path = Path(inspect.getfile(MooncakeTrace)).resolve()
    source_parser = source / "src/aiperf/dataset/loader/models.py"
    if file_hash(parser_path) != file_hash(source_parser):
        raise ValueError("installed AIPerf parser differs from the pinned source checkout")
    loader_path = Path(inspect.getfile(MooncakeTraceDatasetLoader)).resolve()
    if file_hash(loader_path) != file_hash(source / "src/aiperf/dataset/loader/mooncake_trace.py"):
        raise ValueError("installed AIPerf loader differs from the pinned source checkout")
    path = export / manifest["files"]["requests"]["path"]
    # Independent stdlib input reading provides the expected serialized values;
    # actual AIPerf iter_records + model_validate provide the consumer result.
    expected = [json.loads(line) for line in path.read_text().splitlines()]
    actual = list(iter_records(path))
    if len(actual) != len(expected):
        raise AssertionError("AIPerf reader changed row count")
    ids, hash_blocks = set(), 0
    for row, original in zip(actual, expected, strict=True):
        if not MooncakeTraceDatasetLoader.can_load(row):
            raise AssertionError("genuine loader rejected a row")
        parsed = MooncakeTrace.model_validate(row)
        for field in ("input_length", "output_length", "timestamp", "session_id", "hash_ids"):
            if getattr(parsed, field) != original.get(field):
                raise AssertionError(f"AIPerf changed field: {field}")
        if parsed.delay is not None:
            raise AssertionError("unexpected additive delay")
        if parsed.session_id in ids:
            raise AssertionError("requests merged into a multi-turn session")
        ids.add(parsed.session_id)
        hash_blocks += len(parsed.hash_ids or [])
    if len(expected) != manifest["files"]["requests"]["rows"]:
        raise AssertionError("manifest request count differs")
    # These negative controls ensure the actual parser's input-mode validator
    # was executed, not just a permissive JSON decoder.
    rejected = 0
    for bad in (
        {"output_length": 2},
        {"input_length": 3, "text_input": "x"},
        {"text_input": "x", "hash_ids": [1]},
    ):
        try:
            MooncakeTrace.model_validate(bad)
        except ValueError:
            rejected += 1
    if rejected != 3:
        raise AssertionError("AIPerf negative controls unexpectedly accepted")
    return {
        "status": "PASS",
        "gate": "A23",
        "aiperf_version": version,
        "aiperf_commit": commit,
        "aiperf_source_clean": True,
        "parser_path": "src/aiperf/dataset/loader/models.py",
        "parser_sha256": file_hash(parser_path),
        "loader_sha256": file_hash(loader_path),
        "export_manifest_hash": manifest["manifest_hash"],
        "request_file_sha256": file_hash(path),
        "rows": len(actual),
        "independent_transport_sessions": len(ids),
        "hash_blocks": hash_blocks,
        "negative_controls_rejected": rejected,
        "executed": [
            "aiperf.common.record_files.iter_records",
            "MooncakeTrace.model_validate",
            "MooncakeTraceDatasetLoader.can_load",
        ],
        "not_executed": [
            "prompt synthesis with target tokenizer",
            "convert_to_conversations",
            "model API or serving scheduler",
        ],
        "output_policy": manifest["output_policy"],
        "dropped": manifest["dropped"],
        "python": sys.version.split()[0],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("--source", type=Path, default=Path("aiperf"))
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = verify(args.export, args.source)
    except Exception as exc:  # noqa: BLE001 - CLI boundary records every failed external check.
        result = {
            "status": "BLOCKED" if isinstance(exc, ImportError) else "FAIL",
            "gate": "A23",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(canonical_json(result) + "\n")
    print(canonical_json(result))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

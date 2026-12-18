"""Offline AIPerf writer round trip. Requires the pinned integration environment.

Run with a bound AIPerf export directory. The two sets of metrics are synthetic.
This uses AIPerf's record writer only. It never starts a benchmark.
"""

import argparse
import asyncio
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp

from aiperf.common.messages.inference_messages import MetricRecordsData
from aiperf.common.models.dataset_models import Conversation
from aiperf.common.models.record_models import MetricRecordMetadata
from aiperf.common.record_files import iter_records
from aiperf.config import BenchmarkRun
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.config.flags.resolver import resolve_config
from aiperf.dataset.loader.models import MooncakeTrace
from aiperf.post_processors.record_export_jsonl_writer import RecordExportJSONLWriter

from agentgen.api import compare_results, import_aiperf_results
from agentgen.exporters import AIPERF_VERSION, _read_manifest


async def write_records(folder, traces, ttft_us):
    cfg = resolve_config(
        CLIConfig(model_names=["offline-example"], request_count=len(traces)), None
    ).benchmark
    cfg.artifacts.dir = folder
    run = BenchmarkRun(benchmark_id=folder.name, cfg=cfg, artifact_dir=folder)
    writer = RecordExportJSONLWriter(service_id="offline-example", run=run)
    await writer.initialize()
    await writer.start()
    try:
        # A repeated ID in warmup is separate from its profiling attempt. Reverse completion order.
        for i in [0, *range(len(traces), 0, -1)]:
            trace = traces[max(i - 1, 0)]
            conversation = Conversation(session_id=trace.session_id)
            start_ns = 1_800_000_000_000_000_000 + round(trace.timestamp * 1_000_000)
            output = min(4, trace.output_length)
            latency_ns = (ttft_us + 120 * (output - 1)) * 1000
            metadata = MetricRecordMetadata(
                session_num=i,
                conversation_id=conversation.metadata().conversation_id,
                turn_index=0,
                request_start_ns=start_ns,
                request_end_ns=start_ns + latency_ns + 80_000,
                worker_id="offline",
                record_processor_id="example",
                benchmark_phase="profiling" if i else "warmup",
            )
            await writer.process_record(
                MetricRecordsData(
                    metadata=metadata,
                    metrics={
                        "request_latency": latency_ns,
                        "time_to_first_token": ttft_us * 1000,
                        "usage_prompt_tokens": trace.input_length,
                        "usage_completion_tokens": output,
                        "usage_prompt_cache_read_tokens": trace.input_length // 4,
                    },
                )
            )
        await writer.finalize()
    finally:
        await writer.stop()
    if writer.lines_written != len(traces) + 1:
        raise RuntimeError("AIPerf did not write every example record")
    return writer.output_file


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "export", type=Path, help="directory from export --format aiperf --bind-results"
    )
    args = parser.parse_args()
    m = _read_manifest(args.export, "agentgen-aiperf-1")
    if not m.get("results_binding") or version("aiperf") != AIPERF_VERSION:
        parser.error("use a bound export and the pinned AIPerf version")
    traces = [
        MooncakeTrace.model_validate(row) for row in iter_records(args.export / "requests.jsonl")
    ]
    Path("outputs").mkdir(exist_ok=True)
    root = Path(mkdtemp(prefix="aiperf-synthetic-", dir="outputs"))
    for name, ttft in [("left", 1500), ("right", 1250)]:
        log = await write_records(root / f"{name}-native", traces, ttft)
        import_aiperf_results(
            args.export, log, root / name, backend="offline-example", run_id=name, kind="synthetic"
        )
    report = compare_results(root / "left", root / "right")
    print(
        json.dumps(
            {
                "directory": str(root),
                "kind": "synthetic",
                "paired": report["paired_completed"],
                "mean_ttft_delta_us": report["delta"]["ttft_us"]["mean"],
            }
        )
    )


if __name__ == "__main__":
    asyncio.run(main())

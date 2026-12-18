"""Compare two synthetic logs on the same three requests. No network or GPU."""

import json
from pathlib import Path
from tempfile import mkdtemp

from agentgen.api import (
    Artifact,
    CorpusData,
    RequestResult,
    compare_results,
    import_results,
    results_header,
)
from agentgen.schema import Request


def main():
    Path("outputs").mkdir(exist_ok=True)
    root = Path(mkdtemp(prefix="results-", dir="outputs"))
    requests = [
        Request(
            id=f"r{i}", input_length=n, output_length=4, output_length_semantics="synthetic_budget"
        )
        for i, n in enumerate((64, 128, 256))
    ]
    workload = Artifact.write(
        root / "workload",
        CorpusData(requests=requests),
        kind="portable",
        starts={r.id: 1000 * i for i, r in enumerate(requests)},
    )
    # Only the fixture supplies these timings. A runner would send back actual observations.
    for name, first_token in [("left", (100, 200, 300)), ("right", (120, 150, 210))]:
        header = results_header(workload.path, backend="example", run_id=name, kind="synthetic")
        log = root / f"{name}.jsonl"
        with log.open("x", encoding="utf-8") as stream:
            print(json.dumps(header), file=stream)
            for i, r in enumerate(requests):
                start = 1000 * i
                actual = (4, 1, 3)[i]
                event = RequestResult(
                    request_id=r.id,
                    status="completed",
                    start_us=start,
                    finish_us=start + first_token[i] + 50 * (actual - 1),
                    ttft_us=first_token[i],
                    input_tokens=r.input_length,
                    output_tokens=actual,
                )
                print(event.model_dump_json(exclude_none=True), file=stream)
        import_results(workload.path, log, root / name)
    comparison = compare_results(root / "left", root / "right")
    print(
        json.dumps(
            {
                "directory": str(root),
                "kind": "synthetic",
                "paired_requests": comparison["paired_completed"],
                "mean_ttft_delta_us": comparison["delta"]["ttft_us"]["mean"],
                "tpot_pairs": comparison["delta"]["tpot_us"]["valid_count"],
            }
        )
    )


if __name__ == "__main__":
    main()

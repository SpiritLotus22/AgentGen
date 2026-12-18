"""Construct and read back a tiny synthetic workload with no network or GPU."""

import json
from pathlib import Path
from statistics import mean
from tempfile import mkdtemp

from agentgen.api import (
    Artifact,
    Corpus,
    CorpusData,
    construct,
    export_canonical,
    read_canonical_requests,
)
from agentgen.schema import DatasetRevision, Provenance, Request


def main() -> None:
    # Each run owns its directory. The canonical export is self-contained.
    Path("outputs").mkdir(exist_ok=True)
    root = Path(mkdtemp(prefix="quickstart-", dir="outputs"))
    source = DatasetRevision(
        id="synthetic-example",
        revision="1",
        adapter="example",
        adapter_version="1",
        source_url="urn:agentgen:synthetic-example",
        redistribution_allowed=True,
    )
    synthetic = Provenance(state="synthetic", method="alternating_prompt_lengths")
    requests = [
        Request(
            id=f"r{i}",
            dataset_id=source.id,
            input_length=(256, 768)[i % 2],
            output_length=64,
            output_length_semantics="synthetic_budget",
            provenance={"input_length": synthetic, "output_length": synthetic},
        )
        for i in range(20)
    ]
    corpus = Corpus.write(root / "corpus", CorpusData(datasets=[source], requests=requests))

    # Require a balanced mix in the final eight requests.
    spec = {
        "sources": [str(corpus.path)],
        "target": {
            "count": 8,
            "count_unit": "request",
            "with_replacement": False,
            "seed": 7,
            "constraints": [
                {
                    "feature": "input_length",
                    "estimator": "mean",
                    "unit": "request",
                    "target": 512,
                    "absolute_tolerance": 0,
                    "hard": True,
                }
            ],
        },
        "arrival": {"process": "poisson", "driver": "request", "rate": 5, "seed": 7},
    }
    result = construct(spec, root / "artifact")
    if result["status"] != "satisfied":
        raise RuntimeError(
            f"Construction failed: {result['status']}. See {root}/artifact.report.json"
        )

    artifact = Artifact(root / "artifact")
    if artifact.validate_targets()["status"] != "satisfied":
        raise RuntimeError("Saved workload failed validation")
    export_canonical(artifact, root / "canonical")
    rows = list(read_canonical_requests(root / "canonical"))
    print(
        json.dumps(
            {
                "source": "synthetic",
                "requests": len(rows),
                "mean_input_tokens": mean(row["request"]["input_length"] for row in rows),
                "directory": str(root),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

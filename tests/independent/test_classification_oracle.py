"""Explicit feature/unknown selection and SQL aggregate checks for REQ-L052."""

import pytest

from agentgen.artifact import Artifact
from agentgen.construction import construct
from agentgen.corpus import Corpus
from agentgen.schema import CorpusData, DatasetRevision, Request

FIELDS = [
    "source",
    "model",
    "tokenizer",
    "domain",
    "workflow",
    "harness",
    "thinking_mode",
    "observed_arrival_us",
]


@pytest.mark.parametrize("feature", FIELDS)
def test_classification_and_time_filters_preserve_values_and_unknown(tmp_path, feature):
    datasets = [
        DatasetRevision(
            id=k,
            revision="1",
            adapter="audit",
            adapter_version="1",
            source_url="synthetic://audit",
            license="CC0",
            redistribution_allowed=True,
        )
        for k in ["d1", "d2"]
    ]
    rows = []
    for i, value in enumerate(["left", "right", None]):
        labels = {k: value for k in FIELDS if k not in ["source", "observed_arrival_us"]}
        rows.append(
            Request(
                id=f"r{i}",
                dataset_id=["d1", "d2", None][i],
                input_length=[10, 20, 0][i],
                output_length=[1, 2, 0][i],
                observed_arrival_us=[10, 20, None][i],
                metadata={"raw_category": value},
                **labels,
            )
        )
    corpus = Corpus.write(tmp_path / "source", CorpusData(datasets=datasets, requests=rows))
    column = "dataset_id" if feature == "source" else feature
    left = "d1" if feature == "source" else (10 if feature == "observed_arrival_us" else "left")
    actual = corpus.query(
        f'SELECT "{column}" AS label,count(*) AS n,sum(input_length) AS tokens FROM requests GROUP BY "{column}"'
    ).to_pylist()
    observed = {r["label"]: (r["n"], int(r["tokens"])) for r in actual}
    right = "d2" if feature == "source" else (20 if feature == "observed_arrival_us" else "right")
    assert observed == {left: (1, 10), right: (1, 20), None: (1, 0)}
    for value, rid in [(left, "r0"), (None, "r2")]:
        output = tmp_path / f"out-{rid}"
        spec = {
            "sources": [str(corpus.path)],
            "filters": {feature: value},
            "sampling_method": "random",
            "target": {"count": 1, "seed": 121112},
            "arrival": {"process": "poisson", "rate": 1, "seed": 121113},
        }
        result = construct(spec, output)
        assert result["status"] == "satisfied"
        selected = Artifact(output).load().requests
        assert len(selected) == 1 and selected[0].metadata["canonical_id"] == rid
        assert selected[0].metadata["raw_category"] == ("left" if rid == "r0" else None)

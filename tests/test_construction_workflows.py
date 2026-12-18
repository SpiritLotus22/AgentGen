from collections import Counter

import pytest

from agentgen.artifact import Artifact
from agentgen.construction import construct
from agentgen.corpus import Corpus
from agentgen.schema import CorpusData, DatasetRevision, Request


def source(tmp_path, name, count=30):
    data = CorpusData(
        datasets=[
            DatasetRevision(
                id=name,
                revision="1",
                adapter="test",
                adapter_version="1",
                source_url="generated:test",
                license="synthetic",
                redistribution_allowed=True,
            )
        ],
        requests=[
            Request(
                id=f"{name}:{index}",
                dataset_id=name,
                group_id="local-group",
                task=name,
                input_length=index + 1,
                output_length=1,
                observed_arrival_us=index,
            )
            for index in range(count)
        ],
    )
    return Corpus.write(tmp_path / name, data)


def test_piecewise_composition_selects_and_schedules_observed_labels(tmp_path):
    corpora = [source(tmp_path, label) for label in ("A", "B")]
    result = construct(
        {
            "sources": [str(c.path) for c in corpora],
            "target": {"count": 25, "count_unit": "request", "seed": 1},
            "composition_field": "task",
            "arrival": {
                "process": "piecewise",
                "seed": 41,
                "segments": [
                    {"start_us": 0, "end_us": 1000000, "rate": 10, "mixture": {"A": 1.0}},
                    {"start_us": 1000000, "end_us": 2000000, "rate": 10, "mixture": {"B": 1.0}},
                ],
            },
        },
        tmp_path / "workload",
    )
    assert result["status"] == "satisfied"
    artifact = Artifact(result["artifact"])
    data = artifact.load()
    assert len(data.requests) == 25
    for request in data.requests:
        time = artifact.manifest["starts"][request.id]
        assert request.task == ("A" if time < 1000000 else "B")
    assert Counter(request.task for request in data.requests) == {"A": 17, "B": 8}
    assert artifact.validate_targets()["status"] == "satisfied"


def test_piecewise_mixture_cannot_be_silently_ignored(tmp_path):
    corpus = source(tmp_path, "A")
    with pytest.raises(ValueError, match="composition_field"):
        construct(
            {
                "sources": [str(corpus.path)],
                "target": {"count": 25},
                "arrival": {
                    "process": "piecewise",
                    "segments": [
                        {"start_us": 0, "end_us": 1000000, "rate": 10, "mixture": {"A": 1.0}}
                    ],
                },
            },
            tmp_path / "bad",
        )


def test_stratified_request_source_quotas_are_real_counts(tmp_path):
    corpora = [source(tmp_path, label) for label in ("A", "B")]
    result = construct(
        {
            "sources": [str(c.path) for c in corpora],
            "target": {"count": 10, "count_unit": "request", "seed": 5},
            "sampling_method": "stratified",
            "stratification": {"field": "source", "quotas": {"A": 3, "B": 7}},
        },
        tmp_path / "stratified",
    )
    assert result["status"] == "satisfied"
    assert Counter(
        request.dataset_id for request in Artifact(result["artifact"]).load().requests
    ) == {"A": 3, "B": 7}


def test_group_ids_local_to_sources_do_not_collide(tmp_path):
    corpora = [source(tmp_path, label, count=2) for label in ("A", "B")]
    result = construct(
        {
            "sources": [str(c.path) for c in corpora],
            "target": {"count": 2, "sampling_unit": "group", "min_unique": 2},
        },
        tmp_path / "groups",
    )
    assert result["status"] == "satisfied"
    assert len(Artifact(result["artifact"]).load().requests) == 4

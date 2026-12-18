"""The JSON schemas distributed with the CLI must match its input models."""

import json
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from agentgen.construction import WorkloadSpec
from agentgen.schema import CorpusData, ExecutionProfile
from agentgen.targets import TargetSpec


@pytest.mark.parametrize(
    ("filename", "model"),
    [
        ("corpus-data-1.0.json", CorpusData),
        ("execution-profile-1.0.json", ExecutionProfile),
        ("target-spec-1.0.json", TargetSpec),
        ("workload-spec-1.0.json", WorkloadSpec),
    ],
)
def test_published_schema_matches_model(filename, model):
    path = Path(__file__).parents[1] / "schemas" / filename
    assert json.loads(path.read_text(encoding="utf-8")) == TypeAdapter(model).json_schema()

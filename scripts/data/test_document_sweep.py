"""Bounded fixtures for document composition and failed pairing."""

import json
from pathlib import Path

import document_sweep as docs
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from agentgen.errors import AgentGenError


def test_rotation_keeps_every_passage_and_local_answer_offset(tmp_path):
    raw = tmp_path / "sample.parquet"
    rows = [
        {
            "id": str(i),
            "title": "title",
            "context": text,
            "question": f"q{i}",
            "answers": {"text": ["x"], "answer_start": [text.index("x")]},
        }
        for i, text in enumerate(["αx", "xβ", "xβ", "γx"])
    ]
    pq.write_table(pa.Table.from_pylist(rows), raw)
    groups, stats = docs.select_documents(raw, 42, 1, 3)
    assert stats["eligible_titles"] == 1 and stats["source_rows"] == 4
    source = docs.get_adapter("squad").revision(raw, "1")
    a = docs.compose(source, groups, 0)
    b = docs.compose(source, groups, 2)
    assert {r.source_id for r in a.requests} == {"0", "1", "3"}
    assert [r.id for r in a.requests] == [r.id for r in b.requests]
    for arm, expected in [(a, ["αx", "xβ", "γx"]), (b, ["αx"] * 3)]:
        seq = {s.id: s for s in arm.sequences}
        for first, r in zip(expected, arm.requests, strict=True):
            text = seq[r.input_sequence_id].text
            assert text.startswith(first)
            assert sorted(text.split("\n\n")[:-1]) == sorted(["αx", "xβ", "γx"])
            assert text[r.metadata["answer_start"]] == "x"
            assert r.observed_arrival_us is None
    with pytest.raises(AgentGenError, match="not enough"):
        docs.select_documents(raw, 42, 1, 4)


@pytest.mark.parametrize(
    ("actual", "paired", "status"), [(0.7, "a", "search_exhausted"), (0.9, "b", "violated")]
)
def test_document_contract_rejects_miss_or_control_drift(
    tmp_path, monkeypatch, actual, paired, status
):
    from types import SimpleNamespace

    monkeypatch.setattr(
        docs,
        "inputs",
        lambda: (None, SimpleNamespace(checksum="a", revision="1"), SimpleNamespace(manifest={})),
    )
    monkeypatch.setattr(docs, "select_documents", lambda *args: ([], {}))
    output = iter(
        [{"actual": 0, "paired_fields_hash": "a"}, {"actual": actual, "paired_fields_hash": paired}]
    )
    monkeypatch.setattr(docs, "point", lambda *args: next(output))
    dest = tmp_path / "run"
    result = docs.run(dest, seed=1, documents=1, queries=10, targets=[0, 0.9], tolerance=0.01)
    assert result["status"] == status
    assert json.loads((dest / "experiment.json").read_text())["points"][-1]["status"] == status


def test_fork_skips_colliding_tokens_and_rotates_only_tail(tmp_path):
    from prefix_experiment import Layout, plan_fork

    class Chars(list):
        def encode(self, text):
            return Chars(map(ord, text))

        @property
        def ids(self):
            return self

    rows = [
        {
            "id": str(i),
            "title": "doc",
            "context": ctx,
            "question": str(i),
            "answers": {"text": [ctx[-1]], "answer_start": [1]},
        }
        for i, ctx in enumerate(["ax", "bx", "by", "cz"])
    ]
    raw = tmp_path / "sample.parquet"
    pq.write_table(pa.Table.from_pylist(rows), raw)
    source = docs.get_adapter("squad").revision(raw, "1")
    groups = [(rows, rows)]
    spec = Layout(name="test", depth_tokens=4, tolerance_tokens=0, branch_counts=[1, 3])
    head, offsets = plan_fork(Chars(), rows, spec)
    assert (head, offsets) == (1, [0, 2, 2, 2])
    data = docs.compose(source, groups, layouts=[(head, offsets)])
    seqs = {s.id: s for s in data.sequences}
    for i, req in enumerate(data.requests):
        inp = seqs[req.input_sequence_id]
        assert inp.text.split("\n\n")[:-1] == (
            ["ax", "cz", "bx", "by"] if i else ["ax", "bx", "by", "cz"]
        )
        assert inp.text[req.metadata["answer_start"]] == rows[i]["context"][-1]
        assert inp.provenance["text"].parameters["head_paragraphs"] == 1
    with pytest.raises(AgentGenError) as err:
        plan_fork(Chars(), rows, spec.model_copy(update={"branch_counts": [2, 1, 1]}))
    assert err.value.status == "search_exhausted"


def test_fork_recipe_rejects_unpaired_request_counts():
    from prefix_experiment import Experiment
    from pydantic import ValidationError

    spec = json.loads(Path("configs/radix/document-forks.json").read_text())
    Experiment.model_validate(spec)
    spec["layouts"][1]["branch_counts"] = [1, 2, 3]
    with pytest.raises(ValidationError, match="identical totals"):
        Experiment.model_validate(spec)

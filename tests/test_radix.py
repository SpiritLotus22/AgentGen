import json
from random import Random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from agentgen.api import (
    Artifact,
    CorpusData,
    ExecutionProfile,
    LocalTokenizer,
    export_token_trace,
    ingest,
    read_radix_order,
    read_token_trace,
    study_radix,
)
from agentgen.errors import AgentGenError
from agentgen.radix import _cold_lru, _page_paths
from agentgen.schema import Block, DatasetRevision, Request, Sequence
from agentgen.selection import units_from_data
from agentgen.token_trace import _ordinary_ids, _synthetic


@pytest.fixture
def tok(tmp_path):
    word = Tokenizer(
        models.WordLevel(
            {"[UNK]": 0, "a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6, "[END]": 7},
            unk_token="[UNK]",
        )
    )
    word.pre_tokenizer = pre_tokenizers.Whitespace()
    word.add_special_tokens(["[STOP]"])
    word.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"unk_token": "[UNK]", "eos_token_id": 7})
    )
    return LocalTokenizer(tmp_path, revision="fixture@1")


def task(tmp_path, tok):
    file = tmp_path / "qa.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "id": str(i),
                    "context": ctx,
                    "question": q,
                    "answers": {"text": ["a"], "answer_start": [0]},
                }
                for i, (ctx, q) in enumerate([("a b", "a"), ("a b", "b"), ("a c", "c")])
            ]
        ),
        file,
    )
    corpus = ingest("squad", file, tmp_path / "corpus", source_revision="test", tokenizer=tok)
    data = corpus.load()
    assert len({r.group_id for r in data.requests}) == 2
    assert all(
        r.input_length is None and r.observed_arrival_us is None and r.planned_output_length == 1
        for r in data.requests
    )
    assert [u.records for u in units_from_data(corpus, "group")] == [
        u.records for u in units_from_data(data, "group")
    ]
    return data


def artifact(tmp_path, data, **kwargs):
    return Artifact.write(
        tmp_path / "artifact",
        data,
        kind="portable",
        starts={r.id: i // 2 for i, r in enumerate(data.requests)},
        **kwargs,
    )


def test_import_scheduled_cache_receipt(tmp_path, tok, monkeypatch):
    """A page larger than each prompt gives three known zeros and no generation metrics."""
    import hashlib
    import io
    from contextlib import contextmanager
    from types import SimpleNamespace

    from agentgen import cache_study
    from agentgen._sglang_cpu import SOURCES, VERSION
    from agentgen.api import import_cache_results, read_results, study_cache

    trace, study = tmp_path / "trace", tmp_path / "study"
    a = artifact(tmp_path, task(tmp_path, tok))
    export_token_trace(a, trace, tokenizer=tok, mode="real")
    receipt = {
        "page_size": 64,
        "capacity_tokens": 128,
        "matched_slots_sha256": hashlib.sha256(b"").hexdigest(),
        "events": [{"matched": 0, "requested_eviction": 0, "freed": [], "resident": 0}] * 3,
    }

    @contextmanager
    def worker(_):
        yield (
            SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(json.dumps(receipt) + "\n")),
            {"status": "ready", "device": "cpu", "version": VERSION, "source_sha256": SOURCES},
        )

    monkeypatch.setattr(cache_study, "_worker", worker)
    study_cache(
        {
            "cases": [{"name": "qa", "trace": str(trace)}],
            "page_sizes": [64],
            "capacities_tokens": [128],
        },
        study,
    )
    opts = {"case": "qa", "page_size": 64, "capacity_tokens": 128}
    out = tmp_path / "out"
    import_cache_results(a.path, trace, study, out, **opts)
    manifest, rows = read_results(out)
    assert manifest["header"]["kind"] == "offline_cache"
    assert manifest["summary"]["cache"]["token_fraction"] == 0
    assert len(rows) == 3 and all(row["result"]["output_tokens"] is None for row in rows)
    opts["capacity_tokens"] = 64
    with pytest.raises(AgentGenError, match="not present"):
        import_cache_results(a.path, trace, study, tmp_path / "no", **opts)


def test_real_ids_and_paired_orders(tmp_path, tok):
    data = task(tmp_path, tok)
    profile = ExecutionProfile(
        profiles=["content_replay"], tokenizer=tok.revision, output_policy="live_generation"
    )
    a = artifact(tmp_path, data, profile=profile)
    folder = tmp_path / "trace"
    report = export_token_trace(a, folder, tokenizer=tok, mode="real")
    assert report["input_provenance"] == "retokenized_text"
    _, rows = read_token_trace(folder)
    assert sorted(r["input_ids"][:2] for r in rows) == [[1, 2], [1, 2], [1, 3]]
    out = tmp_path / "study"
    study = study_radix(folder, out, prefix_tokens=2, page_size=1, capacities=[0, 1, 32])
    assert study["prefix_groups"] == 2 and study["runtime_cache_hit"] is None
    for name, order in study["orders"].items():
        new = read_radix_order(folder, out, name)
        assert [r["start_us"] for r in new] == [0, 0, 1]
        assert {r["request_id"]: r["input_ids"] for r in new} == {
            r["request_id"]: r["input_ids"] for r in rows
        }
        assert [c["matched_tokens"] for c in order["reference"]] == [
            0,
            2,
            study["reusable_tokens_unbounded"],
        ]
    with pytest.raises(AgentGenError, match="already exists"):
        study_radix(folder, out)
    (out / "grouped.jsonl").write_text("")
    with pytest.raises(AgentGenError, match="checksum"):
        read_radix_order(folder, out, "grouped")
    (folder / "requests.jsonl").write_text("")
    with pytest.raises(AgentGenError, match="checksum"):
        read_token_trace(folder)


@pytest.mark.parametrize("mode", ["length", "symbolic"])
def test_refuses_content_loss(tmp_path, tok, mode):
    a = artifact(tmp_path, task(tmp_path, tok))
    with pytest.raises(AgentGenError):
        export_token_trace(a, tmp_path / "trace", tokenizer=tok, mode=mode)


def test_changed_token_content(tmp_path, tok):
    data = task(tmp_path, tok)
    data.sequences[0].tokens[0] = 6
    with pytest.raises(AgentGenError, match="retokenization"):
        export_token_trace(artifact(tmp_path, data), tmp_path / "trace", tokenizer=tok, mode="real")


def test_wrong_fingerprint_and_padding(tmp_path, tok):
    a = artifact(tmp_path, task(tmp_path, tok))
    tok.manifest["config_sha256"] = "wrong"
    with pytest.raises(AgentGenError, match="fingerprint"):
        export_token_trace(a, tmp_path / "trace", tokenizer=tok, mode="real")
    tok.tokenizer.enable_padding(length=32)
    with pytest.raises(AgentGenError, match="padding"):
        export_token_trace(a, tmp_path / "trace", tokenizer=tok, mode="real")


def test_bad_span_and_humaneval(tmp_path, tok):
    path = tmp_path / "qa"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "id": "xx",
                    "question": "a",
                    "context": "c",
                    "answers": {"text": ["a"], "answer_start": [0]},
                }
            ]
        ),
        path,
    )
    with pytest.raises(ValueError, match="span"):
        ingest("squad", path, tmp_path / "invalid", source_revision="test", tokenizer=tok)
    assert not (tmp_path / "invalid").exists()
    code = tmp_path / "code"
    pq.write_table(
        pa.Table.from_pylist([{"task_id": "x", "prompt": "a", "canonical_solution": "b c"}]), code
    )
    req = (
        ingest("humaneval", code, tmp_path / "test", source_revision="test", tokenizer=tok)
        .load()
        .requests[0]
    )
    assert req.output_length is None and req.planned_output_length == 2
    assert req.output_length_semantics == "reference_answer_tokens"


def test_synthetic_block_boundaries(tmp_path, tok):
    d = DatasetRevision(
        id="d",
        revision="1",
        adapter="fixture",
        adapter_version="1",
        source_url="fixture",
        redistribution_allowed=True,
    )
    data = CorpusData(datasets=[d])
    for i, ns in enumerate(["x", "x", "y"]):
        data.sequences.append(
            Sequence(
                id=f"s{i}",
                dataset_id=d.id,
                length=5,
                representation="symbolic",
                blocks=[Block(namespace=ns, identity="0", token_count=3)],
                unknown_tail_length=2,
            )
        )
        data.requests.append(
            Request(
                id=str(i),
                dataset_id=d.id,
                input_length=5,
                output_length=1,
                input_sequence_id=f"s{i}",
            )
        )
    a = artifact(tmp_path, data)
    assert _ordinary_ids(tok) == [1, 2, 3, 4, 5, 6]
    with pytest.raises(AgentGenError, match="unknown tail"):
        export_token_trace(a, tmp_path / "trace", tokenizer=tok, mode="symbolic")
    for suffix in ["one", "two"]:
        export_token_trace(
            a, tmp_path / suffix, tokenizer=tok, mode="symbolic", seed=9, allow_unknown_tail=True
        )
    first = read_token_trace(tmp_path / "one")
    assert first == read_token_trace(tmp_path / "two")
    x, y, z = [r["input_ids"] for r in first[1]]
    assert x[:3] == y[:3] and x[3] != y[3] and x[0] != z[0]
    assert set(x + y + z) <= set(range(1, 7))
    assert first[0]["synthesis"]["unknown_tail_tokens"] == 6


def test_exhausted_heads():
    with pytest.raises(AgentGenError) as err:
        _synthetic({"a": [("length", "1", 4)], "b": [("length", "2", 4)]}, [1], 0)
    assert err.value.status == "search_exhausted"


def slow_leaf_reference(inputs, size, cap):
    # Keys are entire prefixes. Compute matched length before modifying the tree.
    live = {}
    matched = evictions = 0
    time = 0
    for ids in inputs:
        path = [tuple(ids[:j]) for j in range(size, min(len(ids), cap * size) + 1, size)]
        matched += sum(key in live for key in path)
        for key in path:
            if key not in live and len(live) == cap:
                internal = {p[:-size] for p in live}
                victims = live.keys() - internal - set(path)
                del live[min(victims, key=live.get)]
                evictions += 1
            live[key] = time
            time += 1
    return matched, evictions


@pytest.mark.parametrize("size", [1, 2, 4])
def test_leaf_lru_matches_independent_prefix_sets(size):
    rng = Random(123)
    for _ in range(12):
        arrays = [[rng.randrange(3) for _ in range(rng.randrange(1, 18))] for _ in range(60)]
        paths, parents = _page_paths(arrays, size)
        for capacity in (0, 1, 2, 5, 10, 40):
            assert _cold_lru(paths, parents, range(len(paths)), capacity) == slow_leaf_reference(
                arrays, size, capacity
            )


def test_rehashed_permutation_must_still_match_declared_order(tmp_path, tok):
    from agentgen.exporters import _publish, _write_rows

    data = task(tmp_path, tok)
    profile = ExecutionProfile(
        profiles=["content_replay"], tokenizer=tok.revision, output_policy="live_generation"
    )
    trace, study = tmp_path / "trace", tmp_path / "study"
    export_token_trace(artifact(tmp_path, data, profile=profile), trace, tokenizer=tok, mode="real")
    manifest = study_radix(trace, study, prefix_tokens=2)
    slots = [json.loads(line) for line in (study / "scheduled.jsonl").read_text().splitlines()]
    slots[0]["request_id"], slots[1]["request_id"] = slots[1]["request_id"], slots[0]["request_id"]
    manifest["orders"]["scheduled"]["schedule"] = _write_rows(study, "scheduled", slots)
    del manifest["manifest_hash"]
    _publish(tmp_path / "altered", study, manifest)
    with pytest.raises(AgentGenError, match="order"):
        read_radix_order(trace, tmp_path / "altered", "scheduled")

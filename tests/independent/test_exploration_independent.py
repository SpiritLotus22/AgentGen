"""Independent selection/cache oracles; production remains unmodified."""

from __future__ import annotations

import shutil

import pytest

from agentgen.artifact import Artifact
from agentgen.construction import construct
from agentgen.corpus import Corpus
from agentgen.errors import AgentGenError
from agentgen.exploration import selection_report
from agentgen.schema import (
    Block,
    ContextRelation,
    CorpusData,
    DatasetRevision,
    Event,
    Request,
    Sequence,
    SequenceSpan,
    Session,
    Turn,
)


def source(tmp_path, name="s", values=None, prefix=True):
    values = values if values is not None else [("a", 2, 1), ("b", 2, 3), ("c", 2, 9)]
    data = CorpusData(
        datasets=[
            DatasetRevision(
                id=name,
                revision="raw-1",
                adapter="oracle",
                adapter_version="1",
                source_url="independent-fixture",
                license="CC0",
                redistribution_allowed=True,
            )
        ]
    )
    for index, (identity, isl, osl) in enumerate(values):
        sid = name + ":" + identity
        seqid = sid + ":input" if prefix else None
        if prefix:
            data.sequences.append(
                Sequence(
                    id=seqid,
                    dataset_id=name,
                    length=isl,
                    blocks=[
                        Block(
                            identity="A" if index in [0, 2] else "B",
                            namespace=name,
                            token_count=isl,
                            hash_kind="content",
                            scope="global",
                        )
                    ],
                )
            )
        data.requests.append(
            Request(
                id=sid,
                dataset_id=name,
                source_id=identity,
                input_length=isl,
                output_length=osl,
                input_sequence_id=seqid,
                observed_arrival_us=index * 10,
            )
        )
    return Corpus.write(tmp_path / name, data), data


def artifact(tmp_path, corpus, original, chosen, *, pool=True, final_outputs=None, name="art"):
    requests = []
    sequences = []
    selection = []
    lookup = {r.id: r for r in original.requests}
    seqs = {s.id: s for s in original.sequences}
    for index, sid in enumerate(chosen):
        request = lookup[sid].model_copy(deep=True)
        request.id = f"out:{index}"
        request.metadata["canonical_id"] = sid
        request.metadata["occurrence_id"] = f"occ:{index}"
        if final_outputs is not None:
            request.planned_output_length = final_outputs[index]
        if request.input_sequence_id is not None:
            seq = seqs[request.input_sequence_id].model_copy(deep=True)
            seq.id = f"outseq:{index}"
            request.input_sequence_id = seq.id
            sequences.append(seq)
        requests.append(request)
        selection.append(
            {
                "source_revision": corpus.revision,
                "source_request_ids": [sid],
                "request_ids": [request.id],
                "source_unit_id": sid,
                "id": f"occ:{index}",
            }
        )
    plan = {
        "spec": {
            "sources": [str(corpus.path)],
            "target": {
                "count": len(chosen),
                "sampling_unit": "request",
                "count_unit": "request",
                "with_replacement": True,
            },
        }
    }
    if pool:
        plan["candidate_pool"] = {
            "version": "1",
            "unit_count": len(original.requests),
            "sources": [
                {
                    "revision": corpus.revision,
                    "path": str(corpus.path),
                    "request_ids": [r.id for r in original.requests],
                }
            ],
        }
    data = CorpusData(datasets=original.datasets, requests=requests, sequences=sequences)
    return Artifact.write(
        tmp_path / name,
        data,
        kind="portable",
        plan=plan,
        selection=selection,
        starts={r.id: i * 10 for i, r in enumerate(requests)},
    )


def layer(report, key):
    return next(x for x in report["layers"] if x["key"] == key)


def cache(report, key):
    return next(x for x in report["cache_layers"] if x["key"] == key)


def test_repeated_occurrences_unique_background_and_transformed_lengths(tmp_path):
    corpus, data = source(tmp_path)
    art = artifact(tmp_path, corpus, data, ["s:a", "s:a", "s:c"], final_outputs=[7, 8, 9])
    report = selection_report(art, capacities=[0, 1, 2])
    assert report["counts"] == {
        "background_rows": 3,
        "selected_source_occurrences": 3,
        "selected_unique_source_requests": 2,
        "final_requests": 3,
        "source_occurrences_available": 3,
    }
    assert {
        r["source_request_id"]: r["selected_count"] for r in layer(report, "candidate")["rows"]
    } == {"s:a": 2, "s:b": 0, "s:c": 1}
    assert [r["output_length"] for r in layer(report, "selected")["rows"]] == [1, 1, 9]
    assert [r["output_length"] for r in layer(report, "final")["rows"]] == [7, 8, 9]
    assert [r["source_request_id"] for r in report["membership"]] == ["s:a", "s:a", "s:c"]
    # Hand LRU: source access order A,B,A; selected/final A,A,A.
    assert cache(report, "candidate")["reuse_distance"] == [None, None, 1]
    assert cache(report, "candidate")["prefix_lcp"] == [0, 0, 2]
    assert [cache(report, "candidate")["capacities"][str(c)]["miss_ratio"] for c in [0, 1, 2]] == [
        1,
        1,
        2 / 3,
    ]
    assert cache(report, "selected")["reuse_distance"] == [None, 0, 0]
    assert [cache(report, "selected")["capacities"][str(c)]["miss_ratio"] for c in [0, 1, 2]] == [
        1,
        1 / 3,
        1 / 3,
    ]


def test_legacy_pool_is_source_background_not_recreated_candidates(tmp_path):
    corpus, data = source(tmp_path, prefix=False)
    report = selection_report(artifact(tmp_path, corpus, data, ["s:a"], pool=False), prefix=False)
    assert report["candidate_scope"]["kind"] == "source_background_not_saved_candidates"
    assert layer(report, "candidate")["label"] == "Source background"
    assert report["candidate_scope"]["unit_count"] is None


@pytest.mark.parametrize("pool", [True, False])
def test_bounded_background_does_not_subsample_selected_or_invent_cache_curve(tmp_path, pool):
    values = [(str(i), 2, i) for i in range(20)]
    corpus, data = source(tmp_path, values=values)
    art = artifact(tmp_path, corpus, data, ["s:0", "s:19"], pool=pool)
    report = selection_report(art, max_rows=3)
    assert len(layer(report, "candidate")["rows"]) == 3
    assert len(layer(report, "selected")["rows"]) == 2
    assert len(layer(report, "final")["rows"]) == 2
    population = report["candidate_scope"]["populations"][0]
    assert (
        population["eligible_requests"] == 20
        and population["displayed_requests"] == 3
        and population["sampled"]
    )
    assert cache(report, "candidate")["status"] == "unavailable"
    assert "sampled" in cache(report, "candidate")["reason"].lower()


def test_no_prefix_and_missing_lengths_remain_unavailable(tmp_path):
    corpus, data = source(tmp_path, prefix=False, values=[("a", None, None), ("b", 0, 0)])
    art = artifact(tmp_path, corpus, data, ["s:b"])
    report = selection_report(art)
    assert layer(report, "candidate")["rows"][0]["input_length"] is None
    for item in report["cache_layers"]:
        assert item["status"] == "unavailable"
        assert item["capacities"] == {} or all(
            v["miss_ratio"] is None for v in item["capacities"].values()
        )
    assert layer(report, "final")["rows"][0]["input_length"] == 0


def test_portable_missing_source_does_not_use_output_as_original(tmp_path):
    corpus, data = source(tmp_path)
    art = artifact(tmp_path, corpus, data, ["s:a"], final_outputs=[50])
    shutil.move(corpus.path, tmp_path / "not-original-location")
    report = selection_report(art)
    assert report["counts"]["source_occurrences_available"] == 0
    assert layer(report, "selected")["rows"][0]["input_length"] is None
    assert layer(report, "selected")["rows"][0]["output_length"] is None
    assert layer(report, "final")["rows"][0]["output_length"] == 50
    assert cache(report, "selected")["status"] == "unavailable"
    assert cache(report, "final")["status"] == "available"


def test_relocated_source_must_match_frozen_revision(tmp_path):
    corpus, data = source(tmp_path)
    art = artifact(tmp_path, corpus, data, ["s:a"])
    moved = tmp_path / "moved"
    shutil.move(corpus.path, moved)
    report = selection_report(art, sources=[moved], prefix=False)
    assert report["counts"]["source_occurrences_available"] == 1
    wrong, _ = source(tmp_path, name="wrong")
    wrong_report = selection_report(art, sources=[wrong.path], prefix=False)
    assert wrong_report["counts"]["source_occurrences_available"] == 0


def test_colliding_local_request_ids_in_distinct_revisions_are_not_merged(tmp_path):
    c1, _ = source(tmp_path / "one", name="shared", values=[("a", 2, 3)], prefix=False)
    c2, _ = source(tmp_path / "two", name="shared", values=[("a", 20, 30)], prefix=False)
    assert c1.revision != c2.revision
    requests = [
        Request(id="out1", input_length=2, output_length=3, metadata={"canonical_id": "shared:a"}),
        Request(
            id="out2", input_length=20, output_length=30, metadata={"canonical_id": "shared:a"}
        ),
    ]
    selections = [
        {
            "source_revision": c.revision,
            "source_request_ids": ["shared:a"],
            "request_ids": [r.id],
            "source_unit_id": "shared:a",
            "id": str(i),
        }
        for i, (c, r) in enumerate(zip([c1, c2], requests))
    ]
    plan = {
        "candidate_pool": {
            "version": "1",
            "unit_count": 2,
            "sources": [
                {"revision": c.revision, "path": str(c.path), "request_ids": ["shared:a"]}
                for c in [c1, c2]
            ],
        }
    }
    art = Artifact.write(
        tmp_path / "art",
        CorpusData(requests=requests),
        kind="portable",
        plan=plan,
        selection=selections,
        starts={"out1": 0, "out2": 1},
    )
    report = selection_report(art, prefix=False)
    assert report["counts"]["selected_unique_source_requests"] == 2
    assert sorted(r["input_length"] for r in layer(report, "selected")["rows"]) == [2, 20]
    assert {r["source_revision"] for r in report["membership"]} == {c1.revision, c2.revision}


def test_constructed_session_mapping_follows_actual_request_lineage_not_lexical_zip(tmp_path):
    data = CorpusData(
        requests=[
            Request(
                id="z", session_id="s", turn_id="tz", event_id="ez", input_length=2, output_length=9
            ),
            Request(
                id="a",
                session_id="s",
                turn_id="ta",
                event_id="ea",
                input_length=20,
                output_length=1,
            ),
        ],
        sessions=[Session(id="s", turn_ids=["tz", "ta"])],
        turns=[
            Turn(id="tz", session_id="s", event_ids=["ez"], think_time_us=1),
            Turn(id="ta", session_id="s", event_ids=["ea"]),
        ],
        events=[
            Event(id="ez", request_id="z", session_id="s", turn_id="tz", type="llm_request"),
            Event(id="ea", request_id="a", session_id="s", turn_id="ta", type="llm_request"),
        ],
    )
    corpus = Corpus.write(tmp_path / "source", data)
    result = construct(
        {
            "sources": [str(corpus.path)],
            "target": {"count": 1, "sampling_unit": "session", "seed": 973},
            "arrival": {"process": "poisson", "driver": "session", "rate": 1, "seed": 421},
            "kind": "portable",
        },
        tmp_path / "constructed",
    )
    assert result["status"] == "satisfied"
    art = Artifact(result["artifact"])
    report = selection_report(art, prefix=False)
    actual = {r.id: r.metadata["canonical_id"] for r in art.load().requests}
    assert {
        row["output_request_id"]: row["source_request_id"] for row in report["membership"]
    } == actual


def test_pool_saved_after_filter_matches_actual_finite_candidate_requests(tmp_path):
    corpus, _ = source(tmp_path, prefix=False, values=[("a", 2, 3), ("b", 5, 7), ("c", 9, 11)])
    result = construct(
        {
            "sources": [str(corpus.path)],
            "filters": {"input_length": 5},
            "target": {"count": 1, "seed": 94},
            "arrival": {"process": "poisson", "rate": 1},
            "kind": "portable",
        },
        tmp_path / "constructed",
    )
    assert result["status"] == "satisfied"
    report = selection_report(result["artifact"], prefix=False)
    assert report["candidate_scope"]["kind"] == "saved_actual_candidate_requests"
    assert [r["source_request_id"] for r in layer(report, "candidate")["rows"]] == ["s:b"]
    assert report["candidate_scope"]["unit_count"] == 1


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_row_budget_rejected(tmp_path, value):
    corpus, data = source(tmp_path, prefix=False)
    art = artifact(tmp_path, corpus, data, ["s:a"])
    with pytest.raises(AgentGenError):
        selection_report(art, max_rows=value, prefix=False)


def unchanged_artifact(tmp_path, corpus, original, *, selection=None, name="art"):
    """Payload-preserving export without a sampling target, as allowed by Artifact API."""
    data = original.model_copy(deep=True)
    for index, request in enumerate(data.requests):
        request.metadata["canonical_id"] = request.id
        request.metadata["occurrence_id"] = f"occ:{index}"
    if selection is None:
        selection = [
            {
                "id": f"occ:{i}",
                "source_revision": corpus.revision,
                "source_request_ids": [r.id],
                "request_ids": [r.id],
                "source_unit_id": r.id,
            }
            for i, r in enumerate(data.requests)
        ]
    plan = {
        "candidate_pool": {
            "version": "1",
            "unit_count": len(data.requests),
            "sources": [
                {
                    "revision": corpus.revision,
                    "path": str(corpus.path),
                    "request_ids": [r.id for r in data.requests],
                }
            ],
        }
    }
    return Artifact.write(
        tmp_path / name,
        data,
        kind="portable",
        plan=plan,
        selection=selection,
        starts={r.id: i * 10 for i, r in enumerate(data.requests)},
    )


def test_legacy_unordered_source_lists_use_frozen_output_lineage(tmp_path):
    corpus, data = source(tmp_path, prefix=False)
    selections = [
        {
            "id": "combined",
            "source_revision": corpus.revision,
            "source_request_ids": ["s:c", "s:a", "s:b"],
            "request_ids": ["s:a", "s:b", "s:c"],
            "source_unit_id": "combined",
        }
    ]
    art = unchanged_artifact(tmp_path, corpus, data, selection=selections)
    report = selection_report(art, prefix=False)
    assert {r["output_request_id"]: r["source_request_id"] for r in report["membership"]} == {
        "s:a": "s:a",
        "s:b": "s:b",
        "s:c": "s:c",
    }


def test_partial_unknown_prefix_preserves_null_and_known_access_denominator(tmp_path):
    _, data = source(tmp_path / "base")
    data.requests[1].input_sequence_id = None
    data.sequences = [s for s in data.sequences if s.id != "s:b:input"]
    corpus = Corpus.write(tmp_path / "partial", data)
    report = selection_report(unchanged_artifact(tmp_path, corpus, data), capacities=[0, 1])
    for key in ["candidate", "selected", "final"]:
        result = cache(report, key)
        assert result["coverage"] == {
            "eligible_requests": 3,
            "valid_requests": 2,
            "known_block_accesses": 2,
        }
        assert result["prefix_lcp"] == [0, None, 2]
        assert result["reuse_distance"] == [None, 0]
        assert result["capacities"]["1"] == {"hits": 1, "misses": 1, "miss_ratio": 0.5}


def test_composite_history_preserves_cumulative_prefix_accesses(tmp_path):
    data = CorpusData(
        sequences=[
            Sequence(
                id="base",
                length=2,
                blocks=[
                    Block(identity="A", namespace="oracle", token_count=2, hash_kind="content")
                ],
            ),
            Sequence(
                id="tail",
                length=1,
                blocks=[
                    Block(identity="B", namespace="oracle", token_count=1, hash_kind="content")
                ],
            ),
            Sequence(
                id="history",
                length=3,
                parts=[
                    SequenceSpan(sequence_id="base", start=0, stop=2),
                    SequenceSpan(sequence_id="tail", start=0, stop=1),
                ],
            ),
            Sequence(
                id="other",
                length=3,
                blocks=[
                    Block(identity="C", namespace="oracle", token_count=2, hash_kind="content"),
                    Block(identity="B", namespace="oracle", token_count=1, hash_kind="content"),
                ],
            ),
        ],
        requests=[
            Request(
                id="first",
                input_sequence_id="base",
                input_length=2,
                output_length=1,
                observed_arrival_us=0,
            ),
            Request(
                id="second",
                input_sequence_id="history",
                input_length=3,
                output_length=1,
                observed_arrival_us=1,
            ),
            Request(
                id="third",
                input_sequence_id="other",
                input_length=3,
                output_length=1,
                observed_arrival_us=2,
            ),
        ],
    )
    corpus = Corpus.write(tmp_path / "source", data)
    report = selection_report(unchanged_artifact(tmp_path, corpus, data), capacities=[0, 1, 2, 5])
    # KV keys are cumulative paths: A, A, AB, C, CB; AB and CB cannot alias.
    for key in ["candidate", "selected", "final"]:
        result = cache(report, key)
        assert result["prefix_lcp"] == [0, 2, 0]
        assert result["reuse_distance"] == [None, 0, None, None, None]
        assert result["capacities"]["5"] == {"hits": 1, "misses": 4, "miss_ratio": 0.8}


@pytest.mark.parametrize("max_prefix_blocks", [1, 2])
def test_prefix_budget_exhaustion_never_returns_partial_cache_as_complete(
    tmp_path, max_prefix_blocks
):
    corpus, data = source(tmp_path)
    report = selection_report(
        artifact(tmp_path, corpus, data, ["s:a", "s:b", "s:c"]), max_prefix_blocks=max_prefix_blocks
    )
    for item in report["cache_layers"]:
        assert item["status"] == "unavailable"
        assert "budget" in item["reason"]
        assert item["capacities"] == {}


def test_actual_tokens_without_tokenizer_do_not_acquire_identity(tmp_path):
    data = CorpusData(
        sequences=[Sequence(id="q", length=2, tokens=[9, 9])],
        requests=[Request(id="r", input_length=2, output_length=1, input_sequence_id="q")],
    )
    corpus = Corpus.write(tmp_path / "source", data)
    report = selection_report(unchanged_artifact(tmp_path, corpus, data))
    for result in report["cache_layers"]:
        assert result["status"] == "unavailable"
        assert result["prefix_lcp"] == [None]
        assert result["reuse_distance"] == []


def test_selected_request_absent_from_frozen_candidate_pool_is_rejected(tmp_path):
    corpus, data = source(tmp_path, prefix=False)
    valid = unchanged_artifact(tmp_path, corpus, data, name="valid")
    plan = {
        "candidate_pool": {
            "version": "1",
            "unit_count": 2,
            "sources": [
                {
                    "revision": corpus.revision,
                    "path": str(corpus.path),
                    "request_ids": ["s:a", "s:b"],
                }
            ],
        }
    }
    art = Artifact.write(
        tmp_path / "bad-pool",
        valid.load(),
        kind="portable",
        plan=plan,
        selection=valid.manifest["selection"],
        starts=valid.manifest["starts"],
    )
    with pytest.raises(AgentGenError, match="candidate pool"):
        selection_report(art, prefix=False)


def test_nonexistent_output_in_saved_selection_cannot_count_as_selected(tmp_path):
    corpus, data = source(tmp_path, prefix=False)
    selections = [
        {
            "id": "combined",
            "source_revision": corpus.revision,
            "source_request_ids": ["s:a", "s:b", "s:c"],
            "request_ids": ["s:a", "s:b", "ghost"],
            "source_unit_id": "combined",
        }
    ]
    art = unchanged_artifact(tmp_path, corpus, data, selection=selections)
    with pytest.raises(AgentGenError):
        selection_report(art, prefix=False)


def test_source_multiset_must_agree_with_all_output_lineages(tmp_path):
    corpus, data = source(tmp_path, prefix=False)
    valid = artifact(tmp_path, corpus, data, ["s:a", "s:a", "s:b"], name="valid")
    selections = [
        {
            "id": "combined",
            "source_revision": corpus.revision,
            "source_request_ids": ["s:a", "s:b", "s:c"],
            "request_ids": ["out:0", "out:1", "out:2"],
            "source_unit_id": "combined",
        }
    ]
    art = Artifact.write(
        tmp_path / "bad-mapping",
        valid.load(),
        kind="portable",
        plan={"candidate_pool": valid.manifest["plan"]["candidate_pool"]},
        selection=selections,
        starts=valid.manifest["starts"],
    )
    with pytest.raises(AgentGenError):
        selection_report(art, prefix=False)


def test_context_relation_without_known_sequence_identity_does_not_invent_prefix(tmp_path):
    data = CorpusData(
        sequences=[Sequence(id="a", length=2), Sequence(id="b", length=2)],
        requests=[
            Request(id="first", input_sequence_id="a", input_length=2, output_length=1),
            Request(id="second", input_sequence_id="b", input_length=2, output_length=1),
        ],
        contexts=[
            ContextRelation(
                source_sequence_id="a",
                target_sequence_id="b",
                policy="retain_all",
                source_stop=2,
                target_stop=2,
            )
        ],
    )
    corpus = Corpus.write(tmp_path / "source", data)
    report = selection_report(unchanged_artifact(tmp_path, corpus, data))
    for result in report["cache_layers"]:
        assert result["status"] == "unavailable"
        assert result["prefix_lcp"] == [None, None]


def test_same_sequence_ids_in_distinct_revisions_keep_their_own_content(tmp_path):
    c1, d1 = source(tmp_path / "first", name="shared", values=[("a", 2, 3)])
    d2 = d1.model_copy(deep=True)
    d2.sequences[0].blocks[0].identity = "B"
    c2 = Corpus.write(tmp_path / "second", d2)
    merged = CorpusData()
    selections = []
    for index, (corpus, data) in enumerate([(c1, d1), (c2, d2)]):
        request = data.requests[0].model_copy(deep=True)
        request.id = f"out:{index}"
        request.metadata["canonical_id"] = "shared:a"
        seq = data.sequences[0].model_copy(deep=True)
        seq.id = f"outseq:{index}"
        request.input_sequence_id = seq.id
        merged.requests.append(request)
        merged.sequences.append(seq)
        selections.append(
            {
                "id": f"occ:{index}",
                "source_revision": corpus.revision,
                "source_request_ids": ["shared:a"],
                "request_ids": [request.id],
                "source_unit_id": "shared:a",
            }
        )
    merged.datasets = d1.datasets
    plan = {
        "candidate_pool": {
            "version": "1",
            "unit_count": 2,
            "sources": [
                {"revision": c.revision, "path": str(c.path), "request_ids": ["shared:a"]}
                for c in [c1, c2]
            ],
        }
    }
    art = Artifact.write(
        tmp_path / "art",
        merged,
        kind="portable",
        plan=plan,
        selection=selections,
        starts={"out:0": 0, "out:1": 1},
    )
    report = selection_report(art, capacities=[1, 2])
    for result in report["cache_layers"]:
        assert result["prefix_lcp"] == [0, 0]
        assert result["reuse_distance"] == [None, None]
        assert result["capacities"]["2"]["miss_ratio"] == 1

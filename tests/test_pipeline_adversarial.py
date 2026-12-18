"""Independent finite-workload and artifact integration review (not implementation-owned)."""

import hashlib
import json
import os
import subprocess
import sys
import time

import psutil
import pytest

from agentgen.analysis import analyze
from agentgen.artifact import Artifact
from agentgen.cli import main
from agentgen.construction import construct, merge_data
from agentgen.corpus import Corpus
from agentgen.errors import AgentGenError
from agentgen.schema import (
    ContextRelation,
    CorpusData,
    DatasetRevision,
    Event,
    Provenance,
    Request,
    Sequence,
    Session,
    Turn,
    canonical_json,
)
from agentgen.selection import (
    dependency_request_closure,
    load_selected,
)
from agentgen.transforms import clone
from agentgen.validation import validate_data


def tiny_data():
    return CorpusData(
        datasets=[
            DatasetRevision(
                id="d",
                revision="1",
                adapter="test",
                adapter_version="1",
                source_url="generated:independent-pipeline-test",
                license="synthetic",
                redistribution_allowed=True,
            )
        ],
        requests=[
            Request(
                id="r",
                dataset_id="d",
                input_length=10,
                output_length=2,
                input_sequence_id="i",
                output_sequence_id="o",
                provenance={"*": Provenance(state="observed")},
            )
        ],
        sequences=[
            Sequence(
                id="i",
                dataset_id="d",
                length=10,
                tokens=list(range(10)),
                representation="tokens",
                tokenizer="fixture",
            ),
            Sequence(
                id="o",
                dataset_id="d",
                length=2,
                tokens=[10, 11],
                representation="tokens",
                tokenizer="fixture",
            ),
        ],
    )


def tiny_structured_data():
    data = tiny_data()
    data.requests[0].session_id = "s"
    data.requests[0].turn_id = "t"
    data.requests[0].event_id = "e"
    data.sessions = [Session(id="s", turn_ids=["t"])]
    data.turns = [Turn(id="t", session_id="s", event_ids=["e"], root_ids=["e"], sink_ids=["e"])]
    data.events = [Event(id="e", type="llm_request", request_id="r", session_id="s", turn_id="t")]
    return data


@pytest.mark.parametrize(
    "unit,count,transform",
    [
        ("input_token", 10, {"method": "suffix_resize", "new_length": 20}),
        ("output_token", 2, {"method": "output_resize", "length": 5}),
    ],
)
def test_final_finite_token_budget_is_rechecked_after_transform(tmp_path, unit, count, transform):
    corpus = Corpus.write(tmp_path / "source", tiny_structured_data())
    report = construct(
        {
            "sources": [str(corpus.path)],
            "target": {"count": count, "count_unit": unit},
            "transforms": [transform],
        },
        tmp_path / "workload",
    )
    assert report["status"] != "satisfied", report
    assert not (tmp_path / "workload").exists()


def test_cli_validate_does_not_claim_approximate_target_is_satisfied(tmp_path, capsys):
    artifact = Artifact.write(
        tmp_path / "approximate",
        tiny_data(),
        starts={"r": 0},
        validation={
            "status": "violated",
            "constraints": [{"hard": True, "status": "violated", "target": 20, "observed": 10}],
        },
        allow_approximate=True,
    )
    code = main(["validate", str(artifact.path)])
    report = json.loads(capsys.readouterr().out)
    assert code != 0, report
    assert report["status"] != "satisfied"
    assert report["target_validation"]["status"] == "violated"


def test_unstructured_request_construction_handles_empty_entity_tables(tmp_path):
    corpus = Corpus.write(tmp_path / "source", tiny_data())
    report = construct(
        {"sources": [str(corpus.path)], "target": {"count": 1}}, tmp_path / "workload"
    )
    assert report["status"] == "satisfied"


def test_session_selection_preserves_turns_with_only_external_events(tmp_path):
    data = tiny_structured_data()
    data.sessions[0].turn_ids = ["tool-turn", "t"]
    data.turns.insert(
        0,
        Turn(
            id="tool-turn",
            session_id="s",
            index=0,
            event_ids=["tool"],
            root_ids=["tool"],
            sink_ids=["tool"],
            think_time_us=5,
        ),
    )
    data.turns[1].index = 1
    data.events.insert(
        0,
        Event(
            id="tool",
            type="external_tool",
            session_id="s",
            turn_id="tool-turn",
            external_duration_us=7,
        ),
    )
    corpus = Corpus.write(tmp_path / "source", data)
    report = construct(
        {
            "sources": [str(corpus.path)],
            "target": {"count": 1, "sampling_unit": "session"},
            "execution": {"profiles": ["session_dag"]},
            "arrival": {"process": "gamma", "cv": 0, "first_at_zero": True, "driver": "session"},
        },
        tmp_path / "workload",
    )
    assert report["status"] == "satisfied", report
    loaded = Artifact(tmp_path / "workload").load()
    assert len(loaded.turns) == 2
    assert len(loaded.events) == 2
    assert not loaded.sessions[0].truncated
    from agentgen.replay import replay

    result = replay(loaded, {loaded.sessions[0].id: 0}, {loaded.requests[0].id: 3})
    assert result.session_finishes_us[loaded.sessions[0].id] == 15


def test_planned_features_honor_canonical_wildcard_provenance(tmp_path):
    data = tiny_data()
    data.requests[0].planned_input_length = 10
    corpus = Corpus.write(tmp_path / "source", data)
    report = construct(
        {
            "sources": [str(corpus.path)],
            "target": {
                "count": 1,
                "constraints": [
                    {
                        "feature": "input_length",
                        "estimator": "mean",
                        "target": 10,
                        "allowed_provenance": ["observed"],
                    }
                ],
            },
        },
        tmp_path / "workload",
    )
    assert report["status"] == "satisfied", report


def test_length_preserving_prefix_transform_marks_planned_provenance(tmp_path):
    data = tiny_data()
    data.requests[0].provenance = {"*": Provenance(state="synthetic")}
    corpus = Corpus.write(tmp_path / "source", data)
    report = construct(
        {
            "sources": [str(corpus.path)],
            "target": {
                "count": 1,
                "constraints": [
                    {
                        "feature": "input_length",
                        "estimator": "mean",
                        "target": 10,
                        "allowed_provenance": ["synthetic"],
                    }
                ],
            },
            "transforms": [
                {
                    "method": "inject_prefix",
                    "preserve_length": True,
                    "prefix": {
                        "id": "shared",
                        "length": 2,
                        "tokens": [90, 91],
                        "representation": "tokens",
                        "tokenizer": "fixture",
                    },
                }
            ],
        },
        tmp_path / "workload",
    )
    assert report["status"] == "satisfied", report


def test_artifact_recomputes_target_instead_of_trusting_supplied_status(tmp_path):
    data = clone(tiny_data(), "a")
    selection = [
        {
            "id": "a",
            "source_unit_id": "r",
            "source_request_ids": ["r"],
            "request_ids": [data.requests[0].id],
        }
    ]
    with pytest.raises(AgentGenError):
        Artifact.write(
            tmp_path / "wrong-budget",
            data,
            starts={data.requests[0].id: 0},
            selection=selection,
            plan={"spec": {"target": {"count": 20, "count_unit": "input_token"}}},
            validation={"status": "satisfied"},
        )


def test_effective_target_cannot_replace_original_hard_budget(tmp_path):
    data = clone(tiny_data(), "a")
    selection = [
        {
            "id": "a",
            "source_unit_id": "r",
            "source_request_ids": ["r"],
            "request_ids": [data.requests[0].id],
        }
    ]
    with pytest.raises(AgentGenError):
        Artifact.write(
            tmp_path / "weakened-target",
            data,
            starts={data.requests[0].id: 0},
            selection=selection,
            plan={
                "spec": {"target": {"count": 20, "count_unit": "input_token"}},
                "effective_target": {"count": 10, "count_unit": "input_token"},
            },
        )


@pytest.mark.parametrize("also_change_entity_order", [False, True])
def test_artifact_rechecks_realized_composition_schedule(tmp_path, also_change_entity_order):
    source = Corpus.write(
        tmp_path / "composition-source",
        CorpusData(
            requests=[
                Request(id=f"{label}-{i}", task=label, input_length=1, output_length=1)
                for label in ("A", "B")
                for i in range(30)
            ]
        ),
    )
    result = construct(
        {
            "sources": [str(source.path)],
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
        tmp_path / "scheduled",
    )
    assert result["status"] == "satisfied"
    artifact = Artifact(result["artifact"])
    data = artifact.load()
    starts = dict(artifact.manifest["starts"])
    first_a = next(r.id for r in data.requests if r.task == "A")
    first_b = next(r.id for r in data.requests if r.task == "B")
    assert starts[first_a] < 1000000 <= starts[first_b]
    starts[first_a], starts[first_b] = starts[first_b], starts[first_a]
    plan = json.loads(json.dumps(artifact.manifest["plan"]))
    if also_change_entity_order:
        order = plan["arrival"]["entity_order"]
        a, b = order.index(first_a), order.index(first_b)
        order[a], order[b] = order[b], order[a]
    # Counts and global task shares are unchanged. Only the per-arrival label
    # constraint is broken; checking finite aggregate targets cannot catch this.
    with pytest.raises(AgentGenError):
        Artifact.write(
            tmp_path / "invalid-schedule",
            data,
            starts=starts,
            selection=artifact.manifest["selection"],
            plan=plan,
        )


@pytest.mark.parametrize("invalid_field", ["original_target", "realized_schedule"])
def test_cli_rechecks_self_consistent_artifact_semantics(tmp_path, capsys, invalid_field):
    source = Corpus.write(tmp_path / "source", tiny_data())
    result = construct(
        {
            "sources": [str(source.path)],
            "target": {"count": 1},
            "arrival": {"process": "gamma", "cv": 0, "first_at_zero": True},
        },
        tmp_path / "artifact",
    )
    assert result["status"] == "satisfied"
    artifact = Artifact(result["artifact"])
    data = artifact.load()
    manifest = artifact.manifest
    if invalid_field == "original_target":
        manifest["plan"]["spec"]["target"]["count"] = 2
    else:
        manifest["starts"][data.requests[0].id] += 1
    # Model a semantically invalid artifact emitted by an earlier buggy writer.
    # It has valid checksums; validation must still enforce the saved contract.
    semantic = {
        "data": data.model_dump(mode="json"),
        **{key: manifest[key] for key in ("starts", "profile", "plan", "selection", "validation")},
    }
    manifest["semantic_hash"] = hashlib.sha256(canonical_json(semantic).encode()).hexdigest()
    manifest.pop("manifest_hash")
    manifest["manifest_hash"] = hashlib.sha256(canonical_json(manifest).encode()).hexdigest()
    (artifact.path / "manifest.json").write_text(canonical_json(manifest) + "\n")
    assert main(["validate", str(artifact.path)]) != 0
    output = json.loads(capsys.readouterr().out)
    assert output["status"] != "satisfied"


@pytest.mark.parametrize("invent_request_ids", [True, False])
def test_source_diversity_cannot_be_increased_by_inconsistent_selection_lineage(
    tmp_path, invent_request_ids
):
    data = merge_data([clone(tiny_data(), "a"), clone(tiny_data(), "b")])
    selection = [
        {
            "id": name,
            "source_unit_id": f"invented-{name}",
            "source_request_ids": [f"invented-{name}"] if invent_request_ids else ["r"],
            "request_ids": [r.id for r in data.requests if r.metadata["occurrence_id"] == name],
        }
        for name in ("a", "b")
    ]
    # Both actual copies still carry canonical_id='r'; arbitrary selection labels
    # cannot turn that one observed source request into two distinct originals.
    with pytest.raises(AgentGenError):
        Artifact.write(
            tmp_path / "false-diversity",
            data,
            starts={r.id: 0 for r in data.requests},
            selection=selection,
            plan={
                "spec": {
                    "target": {
                        "count": 2,
                        "with_replacement": True,
                        "min_unique": 2,
                        "max_duplicate_fraction": 0,
                        "allow_overlap": True,
                    }
                }
            },
        )


def test_reference_detects_source_corruption_and_portable_loads_without_source(tmp_path):
    corpus = Corpus.write(tmp_path / "source", tiny_data())
    source = corpus.load()
    reference = Artifact.write(tmp_path / "reference", source, starts={"r": 0}, sources=[corpus])
    portable = reference.portable(tmp_path / "portable")
    assert portable.manifest["semantic_hash"] == reference.manifest["semantic_hash"]
    expected = portable.load().model_dump()
    relocated = tmp_path / "source-moved"
    corpus.path.rename(relocated)
    assert Artifact(portable.path).load().model_dump() == expected
    with pytest.raises(AgentGenError):
        Artifact(reference.path)
    relocated.rename(corpus.path)
    shard = next((corpus.path / "payloads").glob("*.parquet"))
    shard.write_bytes(shard.read_bytes() + b"independent corruption check")
    with pytest.raises(AgentGenError):
        Artifact(reference.path)
    assert Artifact(portable.path).load().model_dump() == expected


def test_merge_rejects_conflicting_canonical_payload():
    first, second = tiny_data(), tiny_data()
    second.sequences[0].tokens[0] = 99
    with pytest.raises(AgentGenError, match="conflicting canonical identity"):
        merge_data([first, second])


def test_lazy_selection_retains_explicit_inherited_output_producer(tmp_path):
    data = tiny_data()
    data.requests.append(
        Request(id="r2", dataset_id="d", input_sequence_id="i2", input_length=3, output_length=1)
    )
    data.sequences.append(
        Sequence(
            id="i2",
            dataset_id="d",
            length=3,
            tokens=[10, 11, 12],
            representation="tokens",
            tokenizer="fixture",
        )
    )
    data.contexts.append(
        ContextRelation(
            source_sequence_id="o",
            target_sequence_id="i2",
            source_start=0,
            source_stop=2,
            target_start=0,
            target_stop=2,
            policy="retain_all",
        )
    )
    assert validate_data(data).status == "satisfied"
    assert dependency_request_closure(data, {"r2"}) == {"r", "r2"}
    corpus = Corpus.write(tmp_path / "source", data)
    loaded = load_selected(corpus, ["r2"])
    assert {r.id for r in loaded.requests} == {"r", "r2"}
    assert validate_data(loaded).status == "satisfied"


def test_equal_local_window_bounds_are_namespaced_across_sources(tmp_path):
    paths = []
    for index in range(2):
        data = tiny_data()
        dataset_id = f"d{index}"
        data.datasets[0].id = dataset_id
        data.requests[0].id = f"r{index}"
        data.requests[0].dataset_id = dataset_id
        data.requests[0].observed_arrival_us = 0
        data.requests[0].input_sequence_id = f"i{index}"
        data.requests[0].output_sequence_id = f"o{index}"
        for seq, kind in zip(data.sequences, ("i", "o"), strict=True):
            seq.id = f"{kind}{index}"
            seq.dataset_id = dataset_id
        paths.append(str(Corpus.write(tmp_path / f"source-{index}", data).path))
    report = construct(
        {"sources": paths, "window_us": 10, "target": {"count": 2, "sampling_unit": "window"}},
        tmp_path / "workload",
    )
    assert report["status"] == "satisfied", report
    assert len(Artifact(tmp_path / "workload").load().requests) == 2


def test_piecewise_arrival_constructs_matching_finite_realization(tmp_path):
    # PCG64 seed 42 yields 13 events for this declared Poisson(10) interval.
    # A finite-count mismatch may fail, but this matching realization must work.
    data = CorpusData(
        requests=[Request(id=f"r{i}", input_length=1, output_length=1) for i in range(13)]
    )
    corpus = Corpus.write(tmp_path / "source", data)
    report = construct(
        {
            "sources": [str(corpus.path)],
            "target": {"count": 13},
            "arrival": {
                "process": "piecewise",
                "seed": 42,
                "segments": [{"start_us": 0, "end_us": 1_000_000, "rate": 10}],
            },
        },
        tmp_path / "workload",
    )
    assert report["status"] == "satisfied", report
    starts = Artifact(tmp_path / "workload").manifest["starts"]
    assert len(starts) == 13
    assert all(0 <= t < 1_000_000 for t in starts.values())


def test_realized_duplicates_keep_source_diversity_and_reproducible_semantics(tmp_path):
    data = tiny_data()
    data.requests.append(
        Request(
            id="r2",
            dataset_id="d",
            input_sequence_id="i2",
            input_length=20,
            output_length=2,
            provenance={"*": Provenance(state="observed")},
        )
    )
    data.sequences.append(
        Sequence(
            id="i2",
            dataset_id="d",
            length=20,
            tokens=list(range(20)),
            representation="tokens",
            tokenizer="fixture",
        )
    )
    corpus = Corpus.write(tmp_path / "source", data)
    spec = {
        "sources": [str(corpus.path)],
        "target": {
            "count": 3,
            "count_unit": "request",
            "with_replacement": True,
            "max_copies": 2,
            "min_unique": 2,
            "max_duplicate_fraction": 1 / 3,
            "max_weight": 2 / 3,
            "ess_floor": 1.8,
            "constraints": [
                {
                    "feature": "input_length",
                    "estimator": "mean",
                    "target": 40 / 3,
                    "absolute_tolerance": 1e-9,
                }
            ],
        },
    }
    first = construct(spec, tmp_path / "first")
    second = construct(spec, tmp_path / "second")
    assert first["status"] == second["status"] == "satisfied"
    assert first["semantic_hash"] == second["semantic_hash"]
    artifact = Artifact(tmp_path / "first")
    loaded = artifact.load()
    canonical = [r.metadata["canonical_id"] for r in loaded.requests]
    assert sorted(canonical) == ["r", "r", "r2"]
    actual_lengths = [
        r.planned_input_length if r.planned_input_length is not None else r.input_length
        for r in loaded.requests
    ]
    assert len(actual_lengths) == 3
    assert sum(actual_lengths) == 40
    diversity = artifact.validate_targets()["source_diversity"]["diagnostics"]
    assert diversity["unique_source_units"] == 2
    assert diversity["duplicate_fraction_occurrences_beyond_first"] == pytest.approx(1 / 3)
    assert diversity["weight_ess"] == pytest.approx(1.8)


def test_analysis_uses_planned_lengths_without_overwriting_source():
    data = CorpusData(
        requests=[
            Request(
                id="r",
                input_length=10,
                output_length=2,
                source_input_length=10,
                planned_input_length=20,
            )
        ]
    )
    before = data.model_dump()
    report = analyze(data)
    assert report["features"]["input_length"]["mean"] == 20
    assert data.model_dump() == before


def test_dataset_revision_logical_source_id_is_not_a_revision_foreign_key(tmp_path):
    data = tiny_data()
    data.datasets[0].dataset_id = "logical-source-name"
    corpus = Corpus.write(tmp_path / "source", data)
    report = construct(
        {"sources": [str(corpus.path)], "target": {"count": 1}}, tmp_path / "workload"
    )
    assert report["status"] == "satisfied", report


def test_minimum_unique_above_source_support_has_exact_infeasibility_certificate(tmp_path):
    corpus = Corpus.write(tmp_path / "source", tiny_structured_data())
    report = construct(
        {
            "sources": [str(corpus.path)],
            "target": {
                "count": 2,
                "sampling_unit": "session",
                "count_unit": "session",
                "with_replacement": True,
                "max_copies": 2,
                "min_unique": 2,
                "ess_floor": 1,
                "max_duplicate_fraction": 0.5,
                "constraints": [{"feature": "input_length", "estimator": "mean", "target": 10}],
            },
        },
        tmp_path / "impossible",
    )
    assert report["status"] == "proven_infeasible", report
    assert not (tmp_path / "impossible").exists()


def test_large_milp_diversity_bounds_terminate_and_match_independent_minimum_sum_oracle():
    # 256 choose 32 is outside the tiny exhaustive path.  Among 32 distinct
    # nonnegative integers, sum=0+...+31=496 forces exactly the first 32 IDs.
    # Run under a timeout/RSS ceiling so an append-while-iterating
    # regression fails this test without exhausting the surrounding worker.
    program = """
import json
from agentgen.sampling import solve
from agentgen.targets import Constraint, SamplingUnit, TargetSpec
units = [SamplingUnit(f'u{i}', [{'id': f'r{i}', 'input_length': i}]) for i in range(256)]
target = TargetSpec(count=32, min_unique=32, max_duplicate_fraction=0,
                    max_weight=1/32, time_limit_s=8,
                    constraints=[Constraint('input_length', 'mean', 15.5)])
result = solve(units, target)
print(json.dumps(result.to_dict()))
"""
    with subprocess.Popen(
        [sys.executable, "-c", program],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
    ) as child:
        deadline = time.monotonic() + 20
        process = psutil.Process(child.pid)
        while child.poll() is None:
            try:
                rss = process.memory_info().rss
            except psutil.NoSuchProcess:
                break
            if time.monotonic() > deadline or rss > 2 * 1024**3:
                child.kill()
                child.communicate()
                pytest.fail("256-candidate solve exceeded 20 seconds or 2 GiB RSS")
            time.sleep(0.05)
        stdout, stderr = child.communicate()
        assert child.returncode == 0, stderr
    result = json.loads(stdout)
    assert result["status"] == "satisfied", result
    actual = sorted(int(uid[1:]) for uid, copies in result["counts"].items() for _ in range(copies))
    assert actual == list(range(32))
    assert len(set(actual)) == 32
    assert sum(actual) == 496
    assert result["diagnostics"]["method"] == "scipy.optimize.milp/HiGHS"

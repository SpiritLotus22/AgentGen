"""Independent small timelines for versioned initialization and artifact consumers."""

import json
import subprocess
import sys

import pytest

from agentgen.api import Artifact, Corpus, ExecutionProfile, InitialStateRecipe, construct
from agentgen.exporters import export_aiperf, export_canonical, load_canonical
from agentgen.initial_state import freeze_initial_state, validate_initial_state
from agentgen.replay import replay
from agentgen.schema import (
    ContextRelation,
    CorpusData,
    Edge,
    Event,
    Request,
    Sequence,
    Session,
    Turn,
)


def history():
    return CorpusData(
        sessions=[Session(id="s", turn_ids=["t0", "t1", "t2"])],
        turns=[
            Turn(id="t0", session_id="s", event_ids=["e0", "tool0"], think_time_us=3),
            Turn(id="t1", session_id="s", event_ids=["e1"], think_time_us=7),
            Turn(id="t2", session_id="s", event_ids=["e2"]),
        ],
        events=[
            Event(id="e0", type="llm_request", request_id="r0", session_id="s", turn_id="t0"),
            Event(
                id="tool0",
                type="external_tool",
                external_duration_us=5,
                session_id="s",
                turn_id="t0",
            ),
            Event(id="e1", type="llm_request", request_id="r1", session_id="s", turn_id="t1"),
            Event(id="e2", type="llm_request", request_id="r2", session_id="s", turn_id="t2"),
        ],
        edges=[Edge(src="e0", dst="tool0")],
        requests=[
            Request(
                id=f"r{i}",
                session_id="s",
                turn_id=f"t{i}",
                event_id=f"e{i}",
                input_sequence_id=f"q{i}",
                input_length=i + 2,
                output_length=1,
            )
            for i in range(3)
        ],
        sequences=[
            Sequence(id=f"q{i}", length=i + 2, tokens=list(range(1, i + 3)), tokenizer="T")
            for i in range(3)
        ],
        contexts=[
            ContextRelation(
                source_sequence_id="q0", target_sequence_id="q1", target_stop=2, policy="retain_all"
            )
        ],
    )


def clock(result):
    return [(event.id, event.start_us, event.finish_us) for event in result.events]


def test_cold_and_legacy_profile_preserve_complete_timeline():
    data = history()
    expected = [("e0", 0, 10), ("tool0", 10, 15), ("e1", 18, 38), ("e2", 45, 75)]
    durations = {"r0": 10, "r1": 20, "r2": 30}
    assert clock(replay(data, {"s": 0}, durations)) == expected
    actual = replay(data, {"s": 0}, durations, initial_state={"mode": "cold"})
    assert clock(actual) == expected
    assert actual.metadata["measurement_requests"] == 3
    assert "initial_state" not in ExecutionProfile().model_dump()


@pytest.mark.parametrize(
    "first_duration,expected",
    [(10, [("e1", 18, 38), ("e2", 45, 75)]), (100, [("e1", 108, 128), ("e2", 135, 165)])],
)
def test_session_offset_executes_history_and_uses_actual_completion(first_duration, expected):
    data = history()
    result = replay(
        data,
        {"s": 0},
        {"r0": first_duration, "r1": 20, "r2": 30},
        initial_state={"mode": "session_offset", "session_turn_offsets": {"s": 1}},
    )
    assert clock(result)[2:] == expected
    assert len(result.events) == 4
    assert result.metadata["measurement_requests"] == 2
    assert result.metadata["warmup_event_ids"] == ["e0", "tool0"]
    assert result.metadata["offset_selected_request_ids"] == ["r1", "r2"]


def test_failed_history_does_not_invent_ready_measurement_context():
    result = replay(
        history(),
        {"s": 0},
        {"r0": 10, "r1": 20, "r2": 30},
        failures={"r0": "failed"},
        initial_state={"mode": "session_offset", "session_turn_offsets": {"s": 1}},
    )
    assert [event.status for event in result.events] == [
        "failed",
        "not_executed",
        "not_executed",
        "not_executed",
    ]
    assert result.metadata["offset_unexecuted_requests"] == 2
    assert result.metadata["measurement_requests"] == 0


def truncated_history():
    data = history()
    data.sessions[0].turn_ids = ["t1", "t2"]
    data.sessions[0].truncated = True
    data.turns = data.turns[1:]
    data.requests = data.requests[1:]
    data.events = data.events[2:]
    data.events[0].boundary_predecessors = ["tool0"]
    data.edges = [Edge(src="tool0", dst="e1", delay_us=3)]
    return data


def test_explicit_context_slice_matches_full_history_without_double_wait():
    full = replay(history(), {"s": 0}, {"r0": 10, "r1": 20, "r2": 30})
    sliced = truncated_history()
    result = replay(
        sliced,
        {"s": 0},
        {"r1": 20, "r2": 30},
        initial_state={
            "mode": "explicit_context",
            "context_sequence_ids": ["q0"],
            "boundary_times": {"tool0": 15},
        },
    )
    assert clock(result) == [("e1", 18, 38), ("e2", 45, 75)]
    assert clock(result) == clock(full)[2:]
    assert result.metadata["initial_context_sequence_ids"] == ["q0"]
    # The established low-level boundary API remains usable without a recipe.
    assert clock(
        replay(sliced, {"s": 0}, {"r1": 20, "r2": 30}, boundary_times={"tool0": 15})
    ) == clock(result)


@pytest.mark.parametrize(
    "recipe",
    [
        {"mode": "cold"},
        {"mode": "explicit_context", "context_sequence_ids": ["q0"], "boundary_times": {}},
        {
            "mode": "explicit_context",
            "context_sequence_ids": ["missing"],
            "boundary_times": {"tool0": 15},
        },
        {
            "mode": "explicit_context",
            "context_sequence_ids": ["q0"],
            "boundary_times": {"tool0": 15, "extra": 2},
        },
    ],
)
def test_slice_requires_complete_explicit_boundary_and_context(recipe):
    with pytest.raises(ValueError):
        replay(truncated_history(), {"s": 0}, {"r1": 20, "r2": 30}, initial_state=recipe)


@pytest.mark.parametrize(
    "recipe",
    [
        {"mode": "session_offset", "session_turn_offsets": {"s": 3}},
        {"mode": "session_offset", "session_turn_offsets": {"unknown": 1}},
        {"mode": "session_offset", "session_turn_offsets": {"s": True}},
        {"mode": "session_offset", "random_seed": 1, "session_turn_offsets": {"s": 1}},
    ],
)
def test_invalid_offsets_are_rejected(recipe):
    with pytest.raises(ValueError):
        freeze_initial_state(history(), recipe, policy="session")


def test_offset_cannot_skip_unavailable_history():
    data = history()
    data.sessions[0].truncated = True
    with pytest.raises(ValueError, match="complete"):
        freeze_initial_state(data, {"mode": "session_offset", "random_seed": 4}, policy="session")
    with pytest.raises(ValueError, match="session-driven"):
        freeze_initial_state(
            history(), {"mode": "session_offset", "random_seed": 4}, policy="request"
        )


def test_primers_execute_and_measurement_drains():
    data = CorpusData(
        requests=[Request(id=f"r{i}", input_length=2, output_length=1) for i in range(3)]
    )
    result = replay(
        data,
        {"r0": 0, "r1": 100, "r2": 200},
        {"r0": 10, "r1": 20, "r2": 80},
        policy="request",
        initial_state={
            "mode": "warmup",
            "primer_request_ids": ["r0"],
            "measurement_start_us": 100,
            "measurement_end_us": 250,
        },
    )
    assert clock(result) == [("r0", 0, 10), ("r1", 100, 120), ("r2", 200, 280)]
    assert result.metadata["warmup_event_ids"] == ["r0"]
    assert result.metadata["measurement_requests"] == 2
    assert result.metadata["unfinished_at_measurement_end"] == 1


def test_prefix_primer_payload_survives_canonical_and_runs_before_measurement(tmp_path):
    data = CorpusData(
        requests=[
            Request(id="primer", input_length=2, output_length=1, input_sequence_id="p"),
            Request(id="measured", input_length=3, output_length=1, input_sequence_id="m"),
        ],
        sequences=[
            Sequence(id="p", length=2, tokens=[1, 2], tokenizer="T", representation="tokens"),
            Sequence(id="m", length=3, tokens=[1, 2, 3], tokenizer="T", representation="tokens"),
        ],
    )
    profile = ExecutionProfile(
        profiles=["prefix_open_loop"],
        initial_state=InitialStateRecipe(
            mode="warmup", primer_request_ids=["primer"], measurement_start_us=100
        ),
    )
    export_canonical(
        data, tmp_path / "prefix-primer", starts={"primer": 0, "measured": 100}, profile=profile
    )
    restored, starts, restored_profile = load_canonical(tmp_path / "prefix-primer")
    sequences = {sequence.id: sequence for sequence in restored.sequences}
    assert sequences["p"].tokens == sequences["m"].tokens[:2] == [1, 2]
    result = replay(
        restored,
        starts,
        {"primer": 10, "measured": 20},
        policy="request",
        initial_state=restored_profile.initial_state,
    )
    assert clock(result) == [("primer", 0, 10), ("measured", 100, 120)]
    assert result.metadata["warmup_event_ids"] == ["primer"]
    assert result.metadata["measurement_requests"] == 1


def test_construction_freezes_offsets_for_generated_session_ids(tmp_path):
    source = Corpus.write(tmp_path / "source", history())
    spec = {
        "sources": [str(source.path)],
        "target": {"count": 1, "sampling_unit": "session", "seed": 12},
        "arrival": {"driver": "session", "process": "poisson", "first_at_zero": True},
        "execution": {
            "profiles": ["session_dag"],
            "initial_state": {"mode": "session_offset", "random_seed": 21},
        },
    }
    result = construct(spec, tmp_path / "constructed")
    assert result["status"] == "satisfied"
    artifact = Artifact(result["artifact"])
    data = artifact.load()
    offsets = artifact.manifest["profile"]["initial_state"]["session_turn_offsets"]
    assert set(offsets) == {session.id for session in data.sessions}
    assert "s" not in offsets


@pytest.mark.parametrize("duration,failures", [(101, None), (10, {"r0": "failed"})])
def test_incomplete_or_failed_primer_cannot_certify_initial_state(duration, failures):
    data = CorpusData(requests=[Request(id="r0", input_length=2, output_length=1)])
    with pytest.raises(ValueError, match="primer must complete"):
        replay(
            data,
            {"r0": 0},
            {"r0": duration},
            policy="request",
            failures=failures,
            initial_state={
                "mode": "warmup",
                "primer_request_ids": ["r0"],
                "measurement_start_us": 100,
            },
        )


def test_random_offset_is_frozen_and_portable_canonical_cli_consume_it(tmp_path, monkeypatch):
    data = history()
    profile = ExecutionProfile(
        profiles=["session_dag"],
        initial_state=InitialStateRecipe(mode="session_offset", random_seed=21),
    )
    artifact = Artifact.write(
        tmp_path / "original",
        data,
        kind="portable",
        starts={"s": 0},
        plan={"arrival": {"driver": "session"}},
        profile=profile,
    )
    frozen = artifact.manifest["profile"]["initial_state"]
    assert frozen["offsets_resolved"] and frozen["random_seed"] == 21
    assert set(frozen["session_turn_offsets"]) == {"s"}
    offset = frozen["session_turn_offsets"]["s"]
    assert 0 <= offset < 3
    # Once emitted, a consumer must not call an RNG again.
    monkeypatch.setattr(
        "agentgen.initial_state.np.random.PCG64",
        lambda *a, **kw: pytest.fail("consumer resampled offset"),
    )
    moved = artifact.portable(tmp_path / "portable")
    assert moved.manifest["semantic_hash"] == artifact.manifest["semantic_hash"]
    export_canonical(moved, tmp_path / "canonical")
    loaded, starts, saved_profile = load_canonical(tmp_path / "canonical")
    durations = {"r0": 10, "r1": 20, "r2": 30}
    expected = replay(loaded, starts, durations, initial_state=saved_profile.initial_state)
    assert expected.metadata["measurement_requests"] == 3 - offset
    assert clock(expected) == [("e0", 0, 10), ("tool0", 10, 15), ("e1", 18, 38), ("e2", 45, 75)]
    duration_file = tmp_path / "durations.json"
    duration_file.write_text(json.dumps(durations))
    process = subprocess.run(
        [sys.executable, "-m", "agentgen", "replay", str(moved.path), str(duration_file)],
        check=False,
        text=True,
        capture_output=True,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    assert json.loads(process.stdout)["runtime"] == expected.model_dump(mode="json")


@pytest.mark.parametrize("nested_driver", [False, True])
def test_artifact_validates_recipe_and_explicit_context_cli(tmp_path, nested_driver):
    data = truncated_history()
    profile = ExecutionProfile(
        profiles=["session_dag"],
        initial_state=InitialStateRecipe(
            mode="explicit_context", context_sequence_ids=["q0"], boundary_times={"tool0": 15}
        ),
    )
    plan = (
        {"spec": {"arrival": {"driver": "session"}}}
        if nested_driver
        else {"arrival": {"driver": "session"}}
    )
    artifact = Artifact.write(
        tmp_path / "sliced", data, starts={"s": 0}, plan=plan, profile=profile
    )
    exported = export_canonical(artifact, tmp_path / "canonical")
    assert exported["timing"]["driver"] == "session"
    restored, starts, restored_profile = load_canonical(tmp_path / "canonical")
    restored_result = replay(
        restored, starts, {"r1": 20, "r2": 30}, initial_state=restored_profile.initial_state
    )
    assert clock(restored_result) == [("e1", 18, 38), ("e2", 45, 75)]
    durations = tmp_path / "durations.json"
    durations.write_text(json.dumps({"r1": 20, "r2": 30}))
    process = subprocess.run(
        [sys.executable, "-m", "agentgen", "replay", str(artifact.path), str(durations)],
        check=False,
        text=True,
        capture_output=True,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    actual = json.loads(process.stdout)["runtime"]["events"]
    assert [(event["start_us"], event["finish_us"]) for event in actual] == [(18, 38), (45, 75)]
    with pytest.raises(ValueError):
        Artifact.write(
            tmp_path / "invalid",
            data,
            starts={"s": 0},
            plan={"arrival": {"driver": "session"}},
            profile=ExecutionProfile(
                profiles=["session_dag"], initial_state=InitialStateRecipe(mode="cold")
            ),
        )


def test_arrival_driver_precedence_and_conflicts():
    from agentgen.artifact import resolve_arrival_driver

    assert resolve_arrival_driver({}) == "request"
    assert resolve_arrival_driver({"spec": {"arrival": {"driver": "turn"}}}) == "turn"
    assert (
        resolve_arrival_driver(
            {"arrival": {"driver": "session"}, "spec": {"arrival": {"driver": "session"}}}
        )
        == "session"
    )
    with pytest.raises(Exception, match="differs"):
        resolve_arrival_driver(
            {"arrival": {"driver": "request"}, "spec": {"arrival": {"driver": "session"}}}
        )


def test_unrelated_context_cannot_cover_a_boundary_request():
    data = truncated_history()
    data.requests[0].input_sequence_id = None
    # q2 remains a valid input of another request, but is not the boundary input.
    with pytest.raises(ValueError, match="boundary-entry request r1"):
        freeze_initial_state(
            data,
            {
                "mode": "explicit_context",
                "boundary_times": {"tool0": 15},
                "context_sequence_ids": ["q2"],
            },
            policy="session",
        )


@pytest.mark.parametrize("representation", ["length_only", "composite", "unknown_tail"])
def test_initial_context_requires_actual_leaf_identity(representation):
    from agentgen.schema import SequenceSpan

    data = truncated_history()
    source = data.sequences[0]
    source.tokens = None
    source.representation = "length_only"
    if representation == "composite":
        data.sequences.append(Sequence(id="length-leaf", length=2))
        source.parts = [SequenceSpan(sequence_id="length-leaf")]
        source.representation = "composite"
    elif representation == "unknown_tail":
        data.sequences[0] = Sequence(
            id=source.id, length=2, blocks=[], unknown_tail_length=2, representation="symbolic"
        )
    with pytest.raises(ValueError, match="content or symbolic identity"):
        freeze_initial_state(
            data,
            {
                "mode": "explicit_context",
                "boundary_times": {"tool0": 15},
                "context_sequence_ids": ["q0"],
            },
            policy="session",
        )


def test_zero_span_does_not_supply_boundary_context():
    data = truncated_history()
    data.contexts[0].source_stop = 0
    data.contexts[0].target_stop = 0
    with pytest.raises(ValueError, match="retained input"):
        freeze_initial_state(
            data,
            {
                "mode": "explicit_context",
                "boundary_times": {"tool0": 15},
                "context_sequence_ids": ["q0"],
            },
            policy="session",
        )


@pytest.mark.parametrize("retained,valid", [((0, 2), True), ((2, 3), False)])
@pytest.mark.parametrize("declare_wrapper", [False, True])
def test_only_identity_in_actual_retained_span_can_initialize(retained, valid, declare_wrapper):
    from agentgen.schema import Block, SequenceSpan

    start, stop = retained
    data = CorpusData(
        sessions=[Session(id="s", turn_ids=["t"], truncated=True)],
        turns=[Turn(id="t", session_id="s", event_ids=["e"])],
        events=[
            Event(
                id="e",
                type="llm_request",
                request_id="r",
                session_id="s",
                turn_id="t",
                boundary_predecessors=["old"],
            )
        ],
        requests=[
            Request(
                id="r",
                input_length=stop - start,
                output_length=1,
                input_sequence_id="wrapper",
                event_id="e",
                turn_id="t",
                session_id="s",
            )
        ],
        sequences=[
            Sequence(
                id="source",
                length=3,
                representation="symbolic",
                unknown_tail_length=1,
                blocks=[Block(identity="known", namespace="n", token_count=2)],
            ),
            Sequence(
                id="wrapper",
                length=stop - start,
                representation="composite",
                parts=[SequenceSpan(sequence_id="source", start=start, stop=stop)],
            ),
        ],
    )
    recipe = {
        "mode": "explicit_context",
        "boundary_times": {"old": 10},
        "context_sequence_ids": ["wrapper" if declare_wrapper else "source"],
    }
    if valid:
        result = replay(data, {"s": 0}, {"r": 3}, initial_state=recipe)
        assert clock(result) == [("e", 10, 13)]
    else:
        with pytest.raises(ValueError):
            replay(data, {"s": 0}, {"r": 3}, initial_state=recipe)


@pytest.mark.parametrize("offset", [-1, True, 1.5])
def test_nested_mutation_cannot_bypass_initial_state_validation(offset):
    recipe = InitialStateRecipe(mode="session_offset", session_turn_offsets={"s": 0})
    recipe.session_turn_offsets["s"] = offset
    with pytest.raises(ValueError):
        freeze_initial_state(history(), recipe, policy="session")


def test_frozen_offset_is_required_at_read_boundary():
    with pytest.raises(ValueError, match="frozen"):
        validate_initial_state(
            history(), {"mode": "session_offset", "random_seed": 21}, policy="session"
        )


def test_canonical_checks_explicit_profile_and_preserves_normalized_exchange(tmp_path):
    data = CorpusData(
        sequences=[
            Sequence(id="a", tokens=[1, 2], length=2),
            Sequence(id="b", tokens=[1, 2], length=2),
        ],
        contexts=[
            ContextRelation(source_sequence_id="a", target_sequence_id="b", policy="retain_all")
        ],
        requests=[Request(id="r", input_sequence_id="b", input_length=2, output_length=1)],
    )
    with pytest.raises(Exception, match="tokenizer"):
        export_canonical(
            data,
            tmp_path / "executable",
            starts={"r": 0},
            profile=ExecutionProfile(profiles=["prefix_open_loop"]),
        )
    manifest = export_canonical(data, tmp_path / "normalized", starts={"r": 0})
    assert manifest["validation"]["profile_checked"] is False
    restored, _, _ = load_canonical(tmp_path / "normalized")
    assert restored.model_dump() == data.model_dump()


@pytest.mark.parametrize("profile_checked", [True, False, None])
def test_canonical_reader_rechecks_declared_profile(tmp_path, profile_checked):
    import hashlib

    from agentgen.schema import canonical_json

    data = CorpusData(
        sequences=[
            Sequence(id="a", tokens=[1, 2], length=2),
            Sequence(id="b", tokens=[1, 2], length=2),
        ],
        contexts=[
            ContextRelation(source_sequence_id="a", target_sequence_id="b", policy="retain_all")
        ],
        requests=[Request(id="r", input_sequence_id="b", input_length=2, output_length=1)],
    )
    folder = tmp_path / "external"
    manifest = export_canonical(data, folder, starts={"r": 0})
    manifest["profile"]["profiles"] = ["prefix_open_loop"]
    if profile_checked is None:
        manifest["validation"].pop("profile_checked")
    else:
        manifest["validation"]["profile_checked"] = profile_checked
    manifest.pop("manifest_hash")
    manifest["manifest_hash"] = hashlib.sha256(canonical_json(manifest).encode()).hexdigest()
    (folder / "manifest.json").write_text(canonical_json(manifest) + "\n")
    with pytest.raises(Exception, match="unchecked" if profile_checked is False else "tokenizer"):
        load_canonical(folder)


def test_aiperf_does_not_silently_claim_initializer_support(tmp_path):
    data = CorpusData(requests=[Request(id="r", input_length=2, output_length=1)])
    profile = ExecutionProfile(
        initial_state=InitialStateRecipe(mode="warmup", measurement_start_us=100)
    )
    with pytest.raises(Exception, match="loses semantics"):
        export_aiperf(data, tmp_path / "aiperf", starts={"r": 0}, profile=profile)


def test_explicit_lossy_aiperf_projection_can_drop_session_initializer(tmp_path):
    artifact = Artifact.write(
        tmp_path / "offset",
        history(),
        kind="portable",
        starts={"s": 0},
        plan={"arrival": {"driver": "session"}},
        profile=ExecutionProfile(
            profiles=["session_dag"],
            initial_state=InitialStateRecipe(mode="session_offset", session_turn_offsets={"s": 1}),
        ),
    )
    result = export_aiperf(
        artifact,
        tmp_path / "projection",
        starts={"r0": 0, "r1": 1000, "r2": 2000},
        allow_lossy=True,
    )
    assert any("initialization recipe" in loss for loss in result["dropped"])


@pytest.mark.parametrize(
    "values",
    [
        {"mode": "warmup"},
        {"mode": "warmup", "measurement_start_us": True},
        {"mode": "cold", "measurement_start_us": 20, "measurement_end_us": 20},
        {"version": "2"},
        {"mode": "cold", "primer_request_ids": ["r"]},
        {"mode": "explicit_context", "context_sequence_ids": []},
    ],
)
def test_malformed_recipes_rejected(values):
    with pytest.raises(ValueError):
        InitialStateRecipe.model_validate(values)

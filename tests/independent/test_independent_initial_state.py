"""Independent §5 oracles: hand-computed clocks, closure and serialized consumers."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from agentgen.artifact import Artifact
from agentgen.errors import AgentGenError
from agentgen.exporters import export_canonical, load_canonical
from agentgen.initial_state import freeze_initial_state, validate_initial_state
from agentgen.replay import replay
from agentgen.schema import (
    Block,
    ContextRelation,
    CorpusData,
    Edge,
    Event,
    ExecutionProfile,
    InitialStateRecipe,
    Request,
    Sequence,
    SequenceSpan,
    Session,
    Turn,
)
from agentgen.validation import validate_data

DURATIONS = {"a1": 7, "a2": 19, "a3": 13, "a4": 17, "b1": 9, "b2": 20}
STARTS = {"alpha": 11, "beta": 3}
EXPECTED = {
    "ea1": (11, 18),
    "ea2": (11, 30),
    "tool": (20, 25),
    "join": (33, 33),
    "ea3": (37, 50),
    "ea4": (58, 75),
    "eb1": (3, 12),
    "eb2": (18, 38),
}


def history():
    membership = {
        "a1": ("alpha", "ta0"),
        "a2": ("alpha", "ta0"),
        "a3": ("alpha", "ta1"),
        "a4": ("alpha", "ta2"),
        "b1": ("beta", "tb0"),
        "b2": ("beta", "tb1"),
    }
    tokens = {
        "a1": [11, 12],
        "a2": [91],
        "a3": [11, 12, 13],
        "a4": [11, 12, 13, 14],
        "b1": [40],
        "b2": [40, 41],
    }
    return CorpusData(
        sessions=[
            Session(id="alpha", turn_ids=["ta0", "ta1", "ta2"]),
            Session(id="beta", turn_ids=["tb0", "tb1"]),
        ],
        turns=[
            Turn(
                id="ta0",
                session_id="alpha",
                event_ids=["ea1", "ea2", "tool", "join"],
                think_time_us=4,
            ),
            Turn(id="ta1", session_id="alpha", event_ids=["ea3"], think_time_us=8),
            Turn(id="ta2", session_id="alpha", event_ids=["ea4"]),
            Turn(id="tb0", session_id="beta", event_ids=["eb1"], think_time_us=6),
            Turn(id="tb1", session_id="beta", event_ids=["eb2"]),
        ],
        events=[
            Event(id="e" + rid, type="llm_request", request_id=rid, session_id=sid, turn_id=tid)
            for rid, (sid, tid) in membership.items()
        ]
        + [
            Event(
                id="tool",
                type="external_tool",
                session_id="alpha",
                turn_id="ta0",
                external_duration_us=5,
            ),
            Event(id="join", type="response_complete", session_id="alpha", turn_id="ta0"),
        ],
        edges=[
            Edge(src="ea1", dst="tool", delay_us=2),
            Edge(src="tool", dst="join"),
            Edge(src="ea2", dst="join", delay_us=3),
        ],
        requests=[
            Request(
                id=rid,
                session_id=sid,
                turn_id=tid,
                event_id="e" + rid,
                input_sequence_id="q" + rid,
                input_length=len(tokens[rid]),
                output_length=1,
            )
            for rid, (sid, tid) in membership.items()
        ],
        sequences=[
            Sequence(
                id="q" + rid,
                tokens=value,
                length=len(value),
                tokenizer="oracle-v1",
                representation="tokens",
            )
            for rid, value in tokens.items()
        ],
        contexts=[
            ContextRelation(
                source_sequence_id="qa1",
                target_sequence_id="qa3",
                policy="retain_all",
                target_stop=2,
            ),
            ContextRelation(
                source_sequence_id="qa3",
                target_sequence_id="qa4",
                policy="retain_all",
                target_stop=3,
            ),
            ContextRelation(
                source_sequence_id="qb1",
                target_sequence_id="qb2",
                policy="retain_all",
                target_stop=1,
            ),
        ],
    )


def clocks(result):
    return {event.id: (event.start_us, event.finish_us) for event in result.events}


def profile(recipe):
    return ExecutionProfile(
        profiles=["session_dag"], initial_state=InitialStateRecipe.model_validate(recipe)
    )


def sliced():
    data = history()
    data.sessions[0].turn_ids = ["ta1", "ta2"]
    data.sessions[0].truncated = True
    data.turns = [turn for turn in data.turns if turn.id != "ta0"]
    data.requests = [request for request in data.requests if request.id not in {"a1", "a2"}]
    data.events = [event for event in data.events if event.turn_id != "ta0"]
    next(event for event in data.events if event.id == "ea3").boundary_predecessors = ["join"]
    data.edges = [Edge(src="join", dst="ea3", delay_us=4)]
    return data


def explicit():
    return {
        "mode": "explicit_context",
        "context_sequence_ids": ["qa1"],
        "boundary_times": {"join": 33},
    }


@pytest.mark.parametrize(
    "recipe", [None, {"mode": "cold"}, {"mode": "warmup", "measurement_start_us": 37}]
)
def test_complete_history_has_hand_computed_parallel_join_and_waits(recipe):
    actual = replay(history(), STARTS, DURATIONS, initial_state=recipe)
    assert clocks(actual) == EXPECTED
    assert actual.session_finishes_us == {"alpha": 75, "beta": 38}
    assert actual.metadata["measurement_requests"] == (
        2 if recipe and recipe["mode"] == "warmup" else 6
    )


@pytest.mark.parametrize("alpha_offset,beta_offset", [(0, 0), (1, 0), (2, 1)])
def test_offset_changes_population_only_not_history_clock(alpha_offset, beta_offset):
    actual = replay(
        history(),
        STARTS,
        DURATIONS,
        initial_state={
            "mode": "session_offset",
            "session_turn_offsets": {"alpha": alpha_offset, "beta": beta_offset},
        },
    )
    assert clocks(actual) == EXPECTED
    expected_count = [4, 2, 1][alpha_offset] + [2, 1][beta_offset]
    assert actual.metadata["measurement_requests"] == expected_count
    assert actual.metadata["offset_unexecuted_requests"] == 0


def test_failed_branch_retains_independent_work_and_blocks_offset_population():
    actual = replay(
        history(),
        STARTS,
        DURATIONS,
        failures={"a2": "failed"},
        initial_state={"mode": "session_offset", "session_turn_offsets": {"alpha": 1, "beta": 1}},
    )
    statuses = {event.id: event.status for event in actual.events}
    assert statuses == {
        "ea1": "completed",
        "ea2": "failed",
        "tool": "completed",
        "join": "not_executed",
        "ea3": "not_executed",
        "ea4": "not_executed",
        "eb1": "completed",
        "eb2": "completed",
    }
    assert actual.metadata["measurement_requests"] == 1
    assert actual.metadata["offset_unexecuted_requests"] == 2
    assert actual.session_finishes_us == {"alpha": None, "beta": 38}


def test_slice_boundary_uses_finish_plus_delay_and_retains_token_context(tmp_path):
    data = sliced()
    recipe = explicit()
    artifact = Artifact.write(
        tmp_path / "slice",
        data,
        kind="portable",
        starts=STARTS,
        plan={"arrival": {"driver": "session"}},
        profile=profile(recipe),
    )
    export_canonical(artifact, tmp_path / "canonical")
    loaded, starts, saved_profile = load_canonical(tmp_path / "canonical")
    result = replay(loaded, starts, DURATIONS, initial_state=saved_profile.initial_state)
    assert clocks(result) == {key: EXPECTED[key] for key in ("ea3", "ea4", "eb1", "eb2")}
    by_sequence = {sequence.id: sequence for sequence in loaded.sequences}
    assert by_sequence["qa1"].tokens == by_sequence["qa3"].tokens[:2] == [11, 12]
    assert saved_profile.initial_state.context_sequence_ids == ["qa1"]
    assert result.metadata["measurement_requests"] == 4


@pytest.mark.parametrize(
    "change", ["missing_boundary", "extra_boundary", "wrong_explicit_boundary", "wrong_window"]
)
def test_conflicting_or_missing_explicit_inputs_rejected(change):
    recipe = explicit()
    kwargs = {}
    if change == "missing_boundary":
        recipe["boundary_times"] = {}
    elif change == "extra_boundary":
        recipe["boundary_times"]["foreign"] = 5
    elif change == "wrong_explicit_boundary":
        kwargs["boundary_times"] = {"join": 30}
    else:
        recipe["measurement_start_us"] = 40
        kwargs["measurement_start_us"] = 41
    with pytest.raises(ValueError):
        replay(sliced(), STARTS, DURATIONS, initial_state=recipe, **kwargs)


@pytest.mark.parametrize("status,duration", [(None, 10), ("failed", 4), ("cancelled", 4)])
def test_failed_or_cross_window_primer_rejected(status, duration):
    data = CorpusData(
        requests=[
            Request(id="p", input_length=1, output_length=1),
            Request(id="m", input_length=1, output_length=1),
        ]
    )
    with pytest.raises(ValueError, match="primer must complete"):
        replay(
            data,
            {"p": 2, "m": 11},
            {"p": duration, "m": 2},
            policy="request",
            failures={} if status is None else {"p": status},
            initial_state={
                "mode": "warmup",
                "primer_request_ids": ["p"],
                "measurement_start_us": 11,
            },
        )


def test_primer_at_boundary_and_measurement_failure_drain_are_counted():
    data = CorpusData(
        requests=[Request(id=rid, input_length=1, output_length=1) for rid in ["p", "m", "end"]]
    )
    actual = replay(
        data,
        {"p": 2, "m": 11, "end": 20},
        {"p": 9, "m": 15, "end": 2},
        policy="request",
        failures={"m": "failed"},
        initial_state={
            "mode": "warmup",
            "primer_request_ids": ["p"],
            "measurement_start_us": 11,
            "measurement_end_us": 20,
        },
    )
    assert clocks(actual) == {"p": (2, 11), "m": (11, 26), "end": (20, 22)}
    assert actual.metadata["measurement_requests"] == 1
    assert actual.metadata["measurement_failures"] == 1
    assert actual.metadata["unfinished_at_measurement_end"] == 1
    assert actual.metadata["warmup_event_ids"] == ["p"]


@pytest.mark.parametrize("seed", [0, 3, 104729])
def test_frozen_selection_is_order_independent_and_consumed_without_rng(
    tmp_path, monkeypatch, seed
):
    data = history()
    recipe = {"mode": "session_offset", "random_seed": seed}
    frozen = freeze_initial_state(data, recipe, policy="session")
    shuffled = data.model_copy(deep=True)
    shuffled.sessions.reverse()
    assert frozen == freeze_initial_state(shuffled, recipe, policy="session")
    artifact = Artifact.write(
        tmp_path / "artifact",
        data,
        kind="portable",
        starts=STARTS,
        plan={"arrival": {"driver": "session"}},
        profile=profile(recipe),
    )
    saved = artifact.manifest["profile"]["initial_state"]
    assert saved["random_seed"] == seed and saved["offsets_resolved"] is True
    assert saved["random_algorithm"] == "numpy.PCG64-session-offset-v1"
    assert saved["session_turn_offsets"] == frozen.session_turn_offsets
    monkeypatch.setattr(
        "agentgen.initial_state.np.random.PCG64", lambda *a, **k: pytest.fail("reader resampled")
    )
    portable = artifact.portable(tmp_path / "portable")
    assert portable.manifest["semantic_hash"] == artifact.manifest["semantic_hash"]
    export_canonical(portable, tmp_path / "canonical")
    loaded, starts, saved_profile = load_canonical(tmp_path / "canonical")
    result = replay(loaded, starts, DURATIONS, initial_state=saved_profile.initial_state)
    assert clocks(result) == EXPECTED
    offsets = saved["session_turn_offsets"]
    assert (
        result.metadata["measurement_requests"]
        == [4, 2, 1][offsets["alpha"]] + [2, 1][offsets["beta"]]
    )
    durations = tmp_path / "durations.json"
    durations.write_text(json.dumps(DURATIONS))
    command = subprocess.run(
        [sys.executable, "-m", "agentgen", "replay", str(portable.path), str(durations)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert command.returncode == 0, command.stdout + command.stderr
    cli = json.loads(command.stdout)["runtime"]
    assert {e["id"]: (e["start_us"], e["finish_us"]) for e in cli["events"]} == EXPECTED
    assert cli["metadata"]["initial_state"] == saved
    assert cli["metadata"]["measurement_requests"] == result.metadata["measurement_requests"]


def test_legacy_existing_artifact_hash_and_absent_initializer_survive(tmp_path):
    legacy = Artifact(Path(__file__).parents[1] / "fixtures/legacy-artifact")
    assert "initial_state" not in legacy.manifest["profile"]
    old_hash = legacy.manifest["semantic_hash"]
    original = legacy.load()
    moved = legacy.portable(tmp_path / "legacy")
    assert legacy.manifest["semantic_hash"] == old_hash
    assert (
        ExecutionProfile.model_validate(legacy.manifest["profile"]).model_dump(mode="json")
        == legacy.manifest["profile"]
    )
    assert moved.load().model_dump() == original.model_dump()
    assert "initial_state" not in moved.manifest["profile"]


@pytest.mark.parametrize("mode", ["cold", "session_offset"])
def test_missing_full_history_rejected(mode):
    recipe = {"mode": mode}
    if mode == "session_offset":
        recipe["session_turn_offsets"] = {"alpha": 0, "beta": 0}
    with pytest.raises(ValueError):
        replay(sliced(), STARTS, DURATIONS, initial_state=recipe)


# Concrete adversarial regressions, expected to fail until the identified defects are fixed.
@pytest.mark.parametrize("representation", ["missing", "length_only", "composite_length_only"])
@pytest.mark.parametrize("consumer", ["validator", "replay", "artifact", "canonical"])
def test_unrelated_context_cannot_certify_missing_boundary_input(
    tmp_path, representation, consumer
):
    data = sliced()
    boundary_request = next(request for request in data.requests if request.id == "a3")
    boundary_request.input_sequence_id = None if representation == "missing" else "qa3"
    data.contexts = [ctx for ctx in data.contexts if ctx.source_sequence_id not in {"qa1", "qa3"}]
    data.sequences = [seq for seq in data.sequences if seq.id != "qa3"]
    if representation != "missing":
        data.sequences.append(Sequence(id="qa3", length=3))
    if representation == "composite_length_only":
        data.sequences[-1].parts = [SequenceSpan(sequence_id="length_leaf", stop=3)]
        data.sequences.append(Sequence(id="length_leaf", length=3))
    recipe = {
        "mode": "explicit_context",
        "context_sequence_ids": ["qb1"],
        "boundary_times": {"join": 33},
    }
    assert not validate_data(data, profile(recipe)).errors
    with pytest.raises((ValueError, AgentGenError)):
        if consumer == "validator":
            validate_initial_state(data, recipe, policy="session")
        elif consumer == "replay":
            replay(data, STARTS, DURATIONS, initial_state=recipe)
        elif consumer == "artifact":
            Artifact.write(
                tmp_path / "invalid",
                data,
                starts=STARTS,
                plan={"arrival": {"driver": "session"}},
                profile=profile(recipe),
            )
        else:
            export_canonical(
                data,
                tmp_path / "invalid",
                starts=STARTS,
                arrival_driver="session",
                profile=profile(recipe),
            )


@pytest.mark.parametrize("consumer", ["canonical", "cli"])
def test_artifact_supported_nested_driver_consumed_consistently(tmp_path, consumer):
    artifact = Artifact.write(
        tmp_path / "nested",
        history(),
        kind="portable",
        starts=STARTS,
        plan={"spec": {"arrival": {"driver": "session"}}},
        profile=profile(
            {"mode": "session_offset", "session_turn_offsets": {"alpha": 1, "beta": 0}}
        ),
    )
    artifact.load()
    if consumer == "canonical":
        export_canonical(artifact, tmp_path / "canonical")
        data, starts, saved_profile = load_canonical(tmp_path / "canonical")
        assert (
            clocks(replay(data, starts, DURATIONS, initial_state=saved_profile.initial_state))
            == EXPECTED
        )
    else:
        durations = tmp_path / "durations.json"
        durations.write_text(json.dumps(DURATIONS))
        process = subprocess.run(
            [sys.executable, "-m", "agentgen", "replay", str(artifact.path), str(durations)],
            check=False,
            capture_output=True,
            text=True,
        )
        assert process.returncode == 0, process.stdout + process.stderr
        assert json.loads(process.stdout)["runtime"]["metadata"]["measurement_requests"] == 4


@pytest.mark.parametrize(
    "representation", ["composite_length_only", "empty_blocks_unknown_tail", "zero_span_ancestor"]
)
def test_declared_context_must_contribute_content_or_identity(representation):
    data = sliced()
    data.contexts = [ctx for ctx in data.contexts if ctx.source_sequence_id not in {"qa1", "qa3"}]
    recipe = explicit()
    recipe["context_sequence_ids"] = ["qa3"]
    data.sequences = [seq for seq in data.sequences if seq.id != "qa3"]
    if representation == "composite_length_only":
        data.sequences += [
            Sequence(id="qa3", length=3, parts=[SequenceSpan(sequence_id="length_leaf", stop=3)]),
            Sequence(id="length_leaf", length=3),
        ]
    elif representation == "empty_blocks_unknown_tail":
        data.sequences.append(Sequence(id="qa3", length=3, blocks=[], unknown_tail_length=3))
    else:
        data.sequences.append(
            Sequence(id="qa3", length=3, tokens=[80, 81, 82], tokenizer="oracle-v1")
        )
        data.contexts.append(
            ContextRelation(
                source_sequence_id="qa1",
                source_stop=0,
                target_sequence_id="qa3",
                target_stop=0,
                policy="retain_span",
            )
        )
        recipe["context_sequence_ids"] = ["qa1"]
    assert not validate_data(data, profile(recipe)).errors
    with pytest.raises(ValueError):
        validate_initial_state(data, recipe, policy="session")


@pytest.mark.parametrize("gate_type", ["external_tool", "barrier"])
@pytest.mark.parametrize("complete", [False, True])
def test_external_boundary_through_gate_covers_every_entry_branch(gate_type, complete):
    data = sliced()
    ea3 = next(event for event in data.events if event.id == "ea3")
    ea3.boundary_predecessors = []
    ta1 = next(turn for turn in data.turns if turn.id == "ta1")
    ta1.event_ids += ["gate", "ebranch"]
    data.events += [
        Event(
            id="gate",
            type=gate_type,
            turn_id="ta1",
            session_id="alpha",
            external_duration_us=5,
            boundary_predecessors=["join"],
        ),
        Event(
            id="ebranch", type="llm_request", request_id="branch", turn_id="ta1", session_id="alpha"
        ),
    ]
    data.requests.append(
        Request(
            id="branch",
            event_id="ebranch",
            turn_id="ta1",
            session_id="alpha",
            input_length=1,
            output_length=1,
            input_sequence_id="qbranch" if complete else None,
        )
    )
    data.edges = [
        Edge(src="join", dst="gate", delay_us=4),
        Edge(src="gate", dst="ea3"),
        Edge(src="gate", dst="ebranch"),
    ]
    recipe = explicit()
    if complete:
        data.sequences.append(Sequence(id="qbranch", tokens=[99], length=1, tokenizer="oracle-v1"))
        recipe["context_sequence_ids"].append("qbranch")
    assert not validate_data(data, profile(recipe)).errors
    if complete:
        actual = replay(data, STARTS, {**DURATIONS, "branch": 9}, initial_state=recipe)
        assert clocks(actual) == {
            "gate": (37, 42),
            "ea3": (42, 55),
            "ebranch": (42, 51),
            "ea4": (63, 80),
            "eb1": (3, 12),
            "eb2": (18, 38),
        }
    else:
        with pytest.raises(ValueError):
            replay(data, STARTS, {**DURATIONS, "branch": 9}, initial_state=recipe)


@pytest.mark.parametrize("boundary_declaration", [True, False])
def test_truncated_session_cannot_borrow_unrelated_context_without_direct_llm_boundary(
    boundary_declaration,
):
    data = sliced()
    next(event for event in data.events if event.id == "ea3").boundary_predecessors = []
    data.edges = []
    data.turns.insert(
        0, Turn(id="prelude", session_id="alpha", event_ids=["gate"], think_time_us=2)
    )
    data.sessions[0].turn_ids.insert(0, "prelude")
    data.events.insert(
        0,
        Event(
            id="gate",
            type="external_tool",
            external_duration_us=1,
            session_id="alpha",
            turn_id="prelude",
            boundary_predecessors=["join"] if boundary_declaration else [],
        ),
    )
    if boundary_declaration:
        data.edges.append(Edge(src="join", dst="gate"))
    next(request for request in data.requests if request.id == "a3").input_sequence_id = None
    recipe = {
        "mode": "explicit_context",
        "context_sequence_ids": ["qb1"],
        "boundary_times": {"join": 33} if boundary_declaration else {},
    }
    assert not validate_data(data, profile(recipe)).errors
    with pytest.raises(ValueError):
        replay(data, STARTS, DURATIONS, initial_state=recipe)


@pytest.mark.parametrize("reader", ["artifact", "canonical"])
def test_readers_recheck_initial_context_binding_not_only_file_integrity(tmp_path, reader):
    import hashlib

    from agentgen.schema import canonical_json

    artifact = Artifact.write(
        tmp_path / "artifact",
        sliced(),
        kind="portable",
        starts=STARTS,
        plan={"arrival": {"driver": "session"}},
        profile=profile(explicit()),
    )
    if reader == "artifact":
        original_data = artifact.load()
        destination = artifact.path
        manifest = artifact.manifest
        manifest["profile"]["initial_state"]["context_sequence_ids"] = ["qb1"]
        semantic = {
            "data": original_data.model_dump(mode="json"),
            **{
                key: manifest[key]
                for key in ("starts", "profile", "plan", "selection", "validation")
            },
        }
        manifest["semantic_hash"] = hashlib.sha256(canonical_json(semantic).encode()).hexdigest()
    else:
        destination = tmp_path / "canonical"
        manifest = export_canonical(artifact, destination)
        manifest["profile"]["initial_state"]["context_sequence_ids"] = ["qb1"]
    manifest.pop("manifest_hash")
    manifest["manifest_hash"] = hashlib.sha256(canonical_json(manifest).encode()).hexdigest()
    (destination / "manifest.json").write_text(canonical_json(manifest) + "\n")
    with pytest.raises((ValueError, AgentGenError)):
        if reader == "artifact":
            Artifact(destination).load()
        else:
            load_canonical(destination)


def test_fixed_active_offset_preserves_user_release_based_on_all_history():
    data = history()
    data.sessions.reverse()  # Fixed-active consumes the explicit finite Session queue.
    actual = replay(
        data,
        STARTS,
        DURATIONS,
        policy="fixed_active",
        population=1,
        reentry_delay_us=2,
        initial_state={"mode": "session_offset", "session_turn_offsets": {"alpha": 1, "beta": 1}},
    )
    # beta starts at 3, completes at 38; the sole user can enter alpha at 40.
    expected = {key: value for key, value in EXPECTED.items() if key.startswith("eb")}
    expected.update(
        {
            key: (begin + 29, end + 29)
            for key, (begin, end) in EXPECTED.items()
            if not key.startswith("eb")
        }
    )
    assert clocks(actual) == expected
    assert actual.session_finishes_us == {"beta": 38, "alpha": 104}
    assert actual.metadata["measurement_requests"] == 3


@pytest.mark.parametrize("declared", ["qa1", "qa3"])
def test_identity_outside_retained_span_cannot_certify_unknown_tail(declared):
    data = sliced()
    data.contexts = [ctx for ctx in data.contexts if ctx.source_sequence_id not in {"qa1", "qa3"}]
    data.sequences = [seq for seq in data.sequences if seq.id not in {"qa1", "qa3"}]
    data.sequences += [
        Sequence(
            id="qa1",
            length=3,
            blocks=[Block(identity="known-prefix", namespace="review", token_count=2)],
            unknown_tail_length=1,
            representation="symbolic",
        ),
        Sequence(
            id="qa3",
            length=1,
            parts=[SequenceSpan(sequence_id="qa1", start=2, stop=3)],
            representation="composite",
        ),
    ]
    next(request for request in data.requests if request.id == "a3").input_length = 1
    recipe = explicit()
    recipe["context_sequence_ids"] = [declared]
    assert not validate_data(data, profile(recipe)).errors
    with pytest.raises(ValueError):
        validate_initial_state(data, recipe, policy="session")


@pytest.mark.parametrize("route", ["direct_part", "nested_part", "context_relation"])
@pytest.mark.parametrize("known_span", [True, False])
def test_contribution_span_survives_nested_parts_and_context_relations(route, known_span):
    data = sliced()
    data.contexts = [ctx for ctx in data.contexts if ctx.source_sequence_id not in {"qa1", "qa3"}]
    data.sequences = [seq for seq in data.sequences if seq.id not in {"qa1", "qa3"}]
    block = Block(identity="known-prefix", namespace="review", token_count=2)
    data.sequences.append(
        Sequence(
            id="qa1", length=3, blocks=[block], unknown_tail_length=1, representation="symbolic"
        )
    )
    start, stop = (0, 2) if known_span else (2, 3)
    length = stop - start
    if route == "context_relation":
        data.sequences.append(
            Sequence(id="qa3", length=length, blocks=[block] if known_span else None)
        )
        data.contexts.append(
            ContextRelation(
                source_sequence_id="qa1",
                source_start=start,
                source_stop=stop,
                target_sequence_id="qa3",
                target_stop=length,
                policy="retain_span",
            )
        )
    else:
        parent = "qa1"
        if route == "nested_part":
            parent = "middle"
            data.sequences.append(
                Sequence(id="middle", length=3, parts=[SequenceSpan(sequence_id="qa1", stop=3)])
            )
        data.sequences.append(
            Sequence(
                id="qa3",
                length=length,
                parts=[SequenceSpan(sequence_id=parent, start=start, stop=stop)],
            )
        )
    next(request for request in data.requests if request.id == "a3").input_length = length
    recipe = explicit()
    assert not validate_data(data, profile(recipe)).errors
    if known_span:
        actual = replay(data, STARTS, DURATIONS, initial_state=recipe)
        assert clocks(actual) == {key: EXPECTED[key] for key in ("ea3", "ea4", "eb1", "eb2")}
    else:
        with pytest.raises(ValueError):
            replay(data, STARTS, DURATIONS, initial_state=recipe)


@pytest.mark.parametrize("invalid_offset", [-1, True, 1.5])
@pytest.mark.parametrize("consumer", ["freeze", "replay", "artifact", "canonical"])
def test_mutable_recipe_revalidates_offset_values_at_execution_boundaries(
    tmp_path, invalid_offset, consumer
):
    recipe = InitialStateRecipe(mode="session_offset", session_turn_offsets={"alpha": 0, "beta": 0})
    recipe.session_turn_offsets["alpha"] = invalid_offset
    requested_profile = ExecutionProfile(profiles=["session_dag"], initial_state=recipe)
    with pytest.raises((ValueError, AgentGenError)):
        if consumer == "freeze":
            freeze_initial_state(history(), recipe, policy="session")
        elif consumer == "replay":
            replay(history(), STARTS, DURATIONS, initial_state=recipe)
        elif consumer == "artifact":
            Artifact.write(
                tmp_path / "invalid",
                history(),
                starts=STARTS,
                plan={"arrival": {"driver": "session"}},
                profile=requested_profile,
            )
        else:
            export_canonical(
                history(),
                tmp_path / "invalid",
                starts=STARTS,
                arrival_driver="session",
                profile=requested_profile,
            )


def test_canonical_preserves_fixed_active_queue_and_offset_measurement(tmp_path):
    data = history()
    data.sessions.reverse()
    recipe = {
        "mode": "session_offset",
        "session_turn_offsets": {"alpha": 1, "beta": 1},
        "measurement_start_us": 50,
        "measurement_end_us": 90,
    }
    export_canonical(
        data,
        tmp_path / "canonical",
        starts=STARTS,
        arrival_driver="session",
        profile=profile(recipe),
    )
    restored, starts, saved_profile = load_canonical(tmp_path / "canonical")
    actual = replay(
        restored,
        starts,
        DURATIONS,
        policy="fixed_active",
        population=1,
        reentry_delay_us=2,
        initial_state=saved_profile.initial_state,
    )
    # beta must release the sole user at 38+2, preserving alpha request starts 66 and 87.
    assert actual.session_finishes_us == {"beta": 38, "alpha": 104}
    assert actual.metadata["measurement_requests"] == 2
    assert actual.metadata["unfinished_at_measurement_end"] == 1


@pytest.mark.parametrize(
    "invalid_order",
    [["alpha"], ["alpha", "alpha"], ["alpha", "ghost"], "alpha,beta", ["alpha", 17]],
)
def test_canonical_session_order_requires_exact_session_permutation(tmp_path, invalid_order):
    import hashlib

    from agentgen.schema import canonical_json

    destination = tmp_path / "canonical"
    manifest = export_canonical(history(), destination, starts=STARTS, arrival_driver="session")
    manifest["timing"]["session_order"] = invalid_order
    manifest.pop("manifest_hash")
    manifest["manifest_hash"] = hashlib.sha256(canonical_json(manifest).encode()).hexdigest()
    (destination / "manifest.json").write_text(canonical_json(manifest) + "\n")
    with pytest.raises((ValueError, AgentGenError)):
        load_canonical(destination)

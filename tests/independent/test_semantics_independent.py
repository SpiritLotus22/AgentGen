"""Independent checks of graph, prefix, provenance and replay semantics."""

from __future__ import annotations

import json
import math
import random
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

from agentgen.arrival import generate_arrivals
from agentgen.artifact import Artifact
from agentgen.errors import AgentGenError
from agentgen.graph import validate_graph
from agentgen.prefix import lcp_sequences, materialize_many, prefix_metrics, reference_cache
from agentgen.reconstruction import derive_lengths, empirical_impute
from agentgen.replay import replay
from agentgen.schema import (
    Block,
    ContextRelation,
    CorpusData,
    Edge,
    Event,
    ExecutionProfile,
    Provenance,
    Request,
    Sequence,
    Session,
    Turn,
)
from agentgen.transforms import (
    clone,
    inject_prefix,
    output_resize,
    resize_prefix,
    slice_corpus,
    suffix_resize,
    time_transform,
)
from agentgen.validation import validate_data

ROOT = Path(__file__).resolve().parents[2]
VECTORS = {
    v["id"]: v
    for v in json.loads((ROOT / "tests/fixtures/reference_cases.json").read_text())["cases"]
}


def symbolic(sid, values, namespace="n", count=4, scopes=None, cumulative=False):
    return Sequence(
        id=sid,
        length=count * len(values),
        representation="symbolic",
        blocks=[
            Block(
                identity=str(v),
                namespace=namespace,
                token_count=count,
                hash_kind="cumulative_prefix" if cumulative else "content",
                scope=(scopes or ["global"] * len(values))[i],
            )
            for i, v in enumerate(values)
        ],
    )


def vector_dag():
    v = VECTORS["parallel_dag"]
    sessions = [Session(id="s", turn_ids=["t1", "t2"])]
    turns, events, requests, edges = [], [], [], []
    for tid, spec in [("t1", v["turn1"]), ("t2", v["turn2"])]:
        ids = [r["id"] for r in spec["nodes"]]
        turns.append(
            Turn(id=tid, session_id="s", event_ids=ids, think_time_us=7000 if tid == "t1" else None)
        )
        for r in spec["nodes"]:
            kind = "llm_request" if r["type"] == "llm" else r["type"]
            events.append(
                Event(
                    id=r["id"],
                    type=kind,
                    session_id="s",
                    turn_id=tid,
                    request_id="q" + r["id"] if kind == "llm_request" else None,
                    external_duration_us=r["duration"] * 1000 if kind != "llm_request" else None,
                    observed_duration_us=999000 if kind == "llm_request" else None,
                )
            )
            if kind == "llm_request":
                requests.append(
                    Request(
                        id="q" + r["id"],
                        session_id="s",
                        turn_id=tid,
                        event_id=r["id"],
                        input_length=4,
                        output_length=2,
                    )
                )
        edges += [Edge(src=a, dst=b) for a, b in spec["edges"]]
    return CorpusData(sessions=sessions, turns=turns, events=events, requests=requests, edges=edges)


def profile_data(sequences):
    return CorpusData(
        sequences=sequences,
        requests=[
            Request(id="r" + s.id, input_sequence_id=s.id, input_length=s.length, output_length=0)
            for s in sequences
        ],
    )


def test_normalized_missing_zero_and_ir_roundtrip():
    d = CorpusData(
        requests=[
            Request(id="unknown", uncached_input_length=4),
            Request(id="zero", input_length=0, output_length=0),
        ]
    )
    reread = CorpusData.model_validate_json(d.model_dump_json())
    assert reread.model_dump() == d.model_dump()
    assert reread.requests[0].input_length is None and reread.requests[0].session_id is None
    assert reread.requests[1].output_length == 0
    assert validate_data(d).status == "satisfied"
    assert validate_data(d, ExecutionProfile()).status == "violated"


@pytest.mark.parametrize("version", ["0.9", "2.0", "bogus"])
def test_incompatible_top_level_versions_rejected(version):
    with pytest.raises(ValueError):
        CorpusData(schema_version=version)


def test_duplicate_dangling_and_cycle_rejected():
    assert validate_data(CorpusData(requests=[Request(id="r"), Request(id="r")])).errors
    assert validate_data(CorpusData(requests=[Request(id="r", input_sequence_id="absent")])).errors
    with pytest.raises(ValueError):
        validate_graph(["a", "b"], [("a", "b"), ("b", "a")])
    with pytest.raises(ValueError):
        validate_graph(["b"], [("a", "b")])
    assert validate_graph(["b"], [("a", "b")], {"a"}).external_predecessors == ("a",)


def test_reference_prefix_nonadjacent_namespace_and_cache():
    v = VECTORS["prefix_nonadjacent"]
    seq = [symbolic(k, bs, namespace=v["namespace"]) for k, bs in v["sequences"].items()]
    assert [lcp_sequences(seq[a], seq[b])["known_tokens"] for a, b in [(0, 1), (1, 2), (0, 2)]] == [
        8,
        8,
        16,
    ]
    assert prefix_metrics(seq)["best_previous_lcp_tokens"] == [0, 8, 16]
    foreign = symbolic("foreign", v["sequences"]["R1"], namespace="other")
    assert lcp_sequences(seq[0], foreign)["precision"] == "cross_namespace_unknown"
    out, _ = materialize_many(seq + [foreign], seed=94017, vocab_size=65536)
    assert out["R1"][:16] == out["R3"][:16] and out["foreign"][:4] != out["R1"][:4]
    accesses = VECTORS["reference_cache"]["sequence"]
    for capacity in range(4):
        cache = []
        hits = 0
        for x in accesses:
            if x in cache:
                hits += 1
                cache.remove(x)
            cache.append(x)
            if len(cache) > capacity:
                cache.pop(0)
        assert reference_cache(accesses, [capacity])["capacities"][str(capacity)]["hits"] == hits


def test_clone_global_group_private_vector():
    v = VECTORS["clone_policy"]
    seq = []
    for r in v["source_session"]["requests"]:
        seq.append(symbolic(r["id"], r["blocks"], scopes=[x.split(":")[0] for x in r["blocks"]]))
    d = profile_data(seq)
    d.sessions = [Session(id="s")]
    for request in d.requests:
        request.session_id = "s"
    before = d.model_dump()
    first, second = clone(d, "copy-a"), clone(d, "copy-b")
    assert len({r.id for r in first.requests + second.requests}) == 4
    assert len({s.id for s in first.sessions + second.sessions}) == 2
    out, _ = materialize_many(first.sequences + second.sequences, vocab_size=65536, seed=94017)
    a, b, c, e = [out[s.id] for s in first.sequences + second.sequences]
    assert a[:12] == b[:12] and c[:12] == e[:12]
    assert a[:8] == c[:8] and a[8:12] != c[8:12]
    assert d.model_dump() == before


def test_parallel_dag_fixture_and_injected_counterfactual():
    d = vector_dag()
    v = VECTORS["parallel_dag"]
    for change in [False, True]:
        durations = {"r1": 20000 if change else 10000, "sub": 4000, "r2": 5000, "r3": 2000}
        actual = replay(d, {"s": 0}, durations)
        expected = v["counterfactual"]["expected"] if change else v["expected"]
        assert {e.id: e.start_us for e in actual.events} == {
            k: t * 1000 for k, t in expected["starts"].items()
        }
        assert {e.id: e.finish_us for e in actual.events} == {
            k: t * 1000 for k, t in expected["finishes"].items()
        }


def test_random_dags_against_recursive_integer_oracle():
    rng = random.Random(94017)
    for trial in range(30):
        names = [f"e{i}" for i in range(9)]
        edges = [
            Edge(src=names[i], dst=names[j], delay_us=rng.randrange(4))
            for i in range(9)
            for j in range(i + 1, 9)
            if rng.random() < 0.2
        ]
        durations = {e: rng.randrange(1, 20) for e in names}
        d = CorpusData(
            sessions=[Session(id="s", turn_ids=["t"])],
            turns=[Turn(id="t", session_id="s", event_ids=names)],
            events=[
                Event(id=e, type="llm_request", request_id="r" + e, session_id="s", turn_id="t")
                for e in names
            ],
            edges=edges,
            requests=[
                Request(
                    id="r" + e,
                    event_id=e,
                    session_id="s",
                    turn_id="t",
                    input_length=1,
                    output_length=0,
                )
                for e in names
            ],
        )
        expected = {}
        for e in names:
            start = max([7] + [expected[x.src][1] + x.delay_us for x in edges if x.dst == e])
            expected[e] = (start, start + durations[e])
        actual = replay(d, {"s": 7}, durations)
        assert {e.id: (e.start_us, e.finish_us) for e in actual.events} == expected


def test_recorded_timeline_no_double_wait_and_failure_propagation():
    d = vector_dag()
    actual = replay(
        d,
        {"qr1": 0, "qsub": 10000, "qr2": 16000, "qr3": 28000},
        {"r1": 20000, "sub": 4000, "r2": 5000, "r3": 2000},
        policy="request",
    )
    assert next(e.start_us for e in actual.events if e.id == "r2") == 16000
    failed = replay(
        d, {"s": 0}, {"r1": 10000, "sub": 4000, "r2": 5000, "r3": 2000}, failures={"tool": "failed"}
    )
    status = {e.id: e.status for e in failed.events}
    assert status == {
        "r1": "completed",
        "tool": "failed",
        "sub": "completed",
        "join": "not_executed",
        "r2": "not_executed",
        "r3": "not_executed",
    }
    with pytest.raises(ValueError):
        replay(d, {"s": 0}, {"sub": 1, "r2": 1, "r3": 1})


def test_fixed_active_responds_to_service_times():
    a = clone(vector_dag(), "one")
    b = clone(vector_dag(), "two")
    d = CorpusData(
        **{
            k: getattr(a, k) + getattr(b, k)
            for k in ["sessions", "turns", "events", "requests", "edges"]
        }
    )
    fast = replay(d, {}, lambda e: 1000, policy="fixed_active", population=1)
    slow = replay(d, {}, lambda e: 10000, policy="fixed_active", population=1)
    assert min(e.start_us for e in slow.events if e.session_id == b.sessions[0].id) > min(
        e.start_us for e in fast.events if e.session_id == b.sessions[0].id
    )


def test_context_resize_vector_and_unknown_rejection():
    d = CorpusData(
        requests=[
            Request(
                id="r1",
                input_sequence_id="i1",
                output_sequence_id="o1",
                input_length=2,
                output_length=2,
            ),
            Request(id="r2", input_sequence_id="i2", input_length=5, output_length=0),
        ],
        sequences=[
            Sequence(id="i1", tokens=[1, 2], length=2, tokenizer="T"),
            Sequence(id="o1", tokens=[3, 4], length=2, tokenizer="T"),
            Sequence(id="i2", tokens=[1, 2, 3, 4, 5], length=5, tokenizer="T"),
        ],
        contexts=[
            ContextRelation(
                source_sequence_id="o1",
                target_sequence_id="i2",
                source_stop=2,
                target_start=2,
                target_stop=4,
                policy="retain_all",
            )
        ],
    )
    before = d.model_dump()
    after = output_resize(d, "r1", tokens=[3, 4, 6])
    assert next(s.tokens for s in after.sequences if s.id == "i2") == [1, 2, 3, 4, 6, 5]
    assert after.requests[1].planned_input_length == 6 and d.model_dump() == before
    assert validate_data(after).status == "satisfied"


def test_slicing_cannot_drop_ancestors_silently():
    d = vector_dag()
    with pytest.raises(ValueError):
        slice_corpus(d, ["qr2"], dependency_policy="reject")
    cut = slice_corpus(d, ["qr2"])
    assert {e.id for e in cut.events} == {"r1", "sub", "tool", "join", "r2"}
    assert cut.sessions[0].truncated is True
    with pytest.raises(ValueError):
        slice_corpus(d, ["qr2"], dependency_policy="boundary")


def test_transform_success_and_refusal_paths():
    d = profile_data([symbolic("i", ["a", "b"])])
    before = d.model_dump()
    bigger = suffix_resize(d, "ri", 10)
    assert bigger.sequences[0].unknown_tail_length == 2
    with pytest.raises(ValueError):
        suffix_resize(d, "ri", 7)
    p = symbolic("prefix", ["public"])
    injected = inject_prefix(d, ["ri"], p)
    assert injected.requests[0].planned_input_length == 12
    shrunk = resize_prefix(d, ["ri"], symbolic("prefix2", ["x", "y"]), 4)
    assert shrunk.requests[0].planned_input_length == 12
    with pytest.raises(ValueError):
        resize_prefix(d, ["ri"], p, 2)
    timed = vector_dag()
    timed.events[1].external_duration_us = 6
    scaled = time_transform(timed, factor=2, targets=("tool_wait",))
    assert scaled.events[1].external_duration_us == 12
    assert scaled.events[0].observed_duration_us == timed.events[0].observed_duration_us
    assert d.model_dump() == before


def test_reconstruction_missing_zero_and_conditional_provenance():
    d = CorpusData(
        requests=[
            Request(
                id="zero",
                output_length=0,
                task="a",
                provenance={"output_length": Provenance(state="observed")},
            ),
            Request(id="missing", task="a"),
            Request(id="unknown"),
        ]
    )
    got, report = empirical_impute(
        d, table="requests", field="output_length", condition_fields=("task",), seed=94017
    )
    assert (
        got.requests[1].output_length == 0
        and got.requests[1].provenance["output_length"].state == "sampled"
    )
    assert got.requests[2].output_length is None and report["status"] == "partial"
    d = CorpusData(
        requests=[Request(id="r", input_sequence_id="q")],
        sequences=[Sequence(id="q", tokens=[1, 2, 3])],
    )
    got, _ = derive_lengths(d)
    assert got.requests[0].input_length == 3 and d.requests[0].input_length is None


@pytest.mark.parametrize("process,cv", [("poisson", 1), ("gamma", 0.5), ("gamma", 2)])
def test_arrival_100k_intervals_standard_library_oracle(process, cv):
    result = generate_arrivals(
        {"process": process, "cv": cv, "rate": 10, "count": 100000, "seed": 94017}
    )
    times = result.times_us
    gaps = [b - a for a, b in zip([0] + times, times)]
    mean = statistics.mean(gaps)
    actual_cv = statistics.pstdev(gaps) / mean
    assert abs(mean / 100000 - 1) <= 0.02
    assert abs(actual_cv / cv - 1) <= 0.05


def test_piecewise_intensity_zero_gap_and_mixture_oracle():
    p = generate_arrivals(
        {
            "process": "piecewise",
            "seed": 94017,
            "segments": [
                {
                    "start_us": 0,
                    "end_us": 1000000000,
                    "rate": 100,
                    "mixture": {"a": 0.25, "b": 0.75},
                },
                {"start_us": 1000000000, "end_us": 2000000000, "rate": 0},
                {"start_us": 2000000000, "end_us": 3000000000, "rate": 200},
            ],
        }
    )
    first = [(t, label) for t, label in zip(p.times_us, p.labels) if t < 1000000000]
    last = [t for t in p.times_us if t >= 2000000000]
    assert not any(1000000000 <= t < 2000000000 for t in p.times_us)
    assert abs(len(first) - 100000) <= 6 * math.sqrt(100000)
    assert abs(len(last) - 200000) <= 6 * math.sqrt(200000)
    assert abs(sum(label == "a" for _, label in first) / len(first) - 0.25) < 0.01


def test_recorded_ties_windows_zero_and_invalid_parameters():
    assert generate_arrivals({"process": "recorded", "recorded_us": [3, 0, 0, 6, 3]}).times_us == [
        0,
        0,
        3,
        3,
        6,
    ]
    assert (
        generate_arrivals({"process": "poisson", "rate": 0, "horizon_us": 1000000}).times_us == []
    )
    with pytest.raises(ValueError):
        generate_arrivals({"process": "poisson", "rate": -1, "count": 1})
    w = generate_arrivals(
        {
            "process": "repeat_jitter",
            "windows": [[0, 3, 3, 7]],
            "window_width_us": 10,
            "window_count": 3,
            "jitter_us": 2,
            "seed": 94017,
        }
    )
    assert [w.times_us[i + 3] - w.times_us[i] for i in [0, 4, 8]] == [7, 7, 7]


def test_portable_independent_process_corruption_and_version(tmp_path):
    d = profile_data([Sequence(id="s", tokens=[1, 2], length=2, tokenizer="T")])
    art = Artifact.write(tmp_path / "a", d, kind="portable", starts={"rs": 0})
    moved = tmp_path / "isolated"
    shutil.copytree(art.path, moved)
    code = 'from agentgen.artifact import Artifact; import sys; a=Artifact(sys.argv[1]); assert a.load().requests[0].input_length==2; print(a.manifest["semantic_hash"])'
    result = subprocess.run(
        [sys.executable, "-c", code, str(moved)],
        capture_output=True,
        text=True,
        check=True,
        cwd="/tmp",
    )
    assert art.manifest["semantic_hash"] in result.stdout
    (moved / "data.json").write_text("{}")
    with pytest.raises(AgentGenError):
        Artifact(moved)


# Negative oracles below are MUST invariants; failures are audit findings, never xfail.
def test_conflicting_cumulative_prefix_rejected_before_artifact(tmp_path):
    a = symbolic("a", ["A", "S"], cumulative=True)
    b = symbolic("b", ["B", "S"], cumulative=True)
    d = profile_data([a, b])
    with pytest.raises(AgentGenError):
        Artifact.write(
            tmp_path / "invalid-prefix",
            d,
            kind="portable",
            starts={"ra": 0, "rb": 1},
            profile=ExecutionProfile(profiles=["prefix_open_loop"]),
        )


def test_token_and_block_representations_cannot_disagree(tmp_path):
    a = symbolic("a", ["shared"], count=2)
    b = symbolic("b", ["shared"], count=2)
    a.tokens = [1, 2]
    b.tokens = [3, 4]
    a.tokenizer = b.tokenizer = "T"
    d = profile_data([a, b])
    with pytest.raises(AgentGenError):
        Artifact.write(
            tmp_path / "invalid-multi-representation",
            d,
            kind="portable",
            starts={"ra": 0, "rb": 1},
            profile=ExecutionProfile(profiles=["prefix_open_loop"]),
        )


def test_materialization_rejects_same_block_with_different_real_content():
    a = symbolic("a", ["shared"], count=2)
    b = symbolic("b", ["shared"], count=2)
    a.tokens = [1, 2]
    b.tokens = [3, 4]
    a.tokenizer = b.tokenizer = "T"
    with pytest.raises(ValueError):
        materialize_many([a, b], vocab_size=10, target_tokenizer="T")


def test_context_token_ids_need_compatible_tokenizer():
    a = Sequence(id="a", tokens=[1, 2], length=2, tokenizer="tokenizer-a")
    b = Sequence(id="b", tokens=[1, 2], length=2, tokenizer="tokenizer-b")
    d = CorpusData(
        sequences=[a, b],
        contexts=[
            ContextRelation(source_sequence_id="a", target_sequence_id="b", policy="retain_all")
        ],
    )
    assert validate_data(d).status == "violated", (
        "same integer IDs from different vocabularies cannot certify retained token identity"
    )


def test_explicit_completion_must_join_all_branches_before_artifact(tmp_path):
    d = vector_dag()
    d.turns[0].completion_rule = "explicit"
    d.turns[0].completion_event_id = "sub"
    with pytest.raises(AgentGenError):
        Artifact.write(
            tmp_path / "invalid-completion",
            d,
            kind="portable",
            starts={"s": 0},
            plan={"arrival": {"driver": "session"}},
            profile=ExecutionProfile(profiles=["session_dag"]),
        )


def test_symbolic_count_derivation_does_not_invent_actual_payload_length():
    d = CorpusData(
        sequences=[symbolic("s", ["x"])], requests=[Request(id="r", input_sequence_id="s")]
    )
    result, _ = derive_lengths(d)
    assert result.requests[0].input_length == 4
    assert result.requests[0].actual_input_length is None, "no token payload has been materialized"


def test_transformed_actual_length_cannot_remain_observed():
    d = profile_data([Sequence(id="s", tokens=[1, 2], length=2, tokenizer="T")])
    d.requests[0].actual_input_length = 2
    d.requests[0].provenance["actual_input_length"] = Provenance(
        state="observed", source="source-row"
    )
    result = suffix_resize(d, "rs", 3, vocab_size=100)
    assert result.requests[0].actual_input_length == 3
    assert result.requests[0].provenance["actual_input_length"].state in {"derived", "synthetic"}


def test_reconstructed_turn_membership_cannot_inherit_observed_default():
    from agentgen.reconstruction import reconstruct_agent_structure

    d = CorpusData(
        requests=[
            Request(
                id="r",
                input_length=2,
                output_length=1,
                provenance={"*": Provenance(state="observed", source="source-row")},
                metadata={"session_id": "s", "turn_id": "t", "dependency_request_ids": []},
            )
        ]
    )
    result, _ = reconstruct_agent_structure(d)
    row = result.requests[0]
    actual = row.provenance.get("turn_id", row.provenance["*"]).state
    assert row.turn_id is not None and actual == "inferred"


def test_prefix_unknown_tail_granularity_and_invalid_vocabulary():
    source = symbolic("s", ["x"])
    tail = Sequence(
        id="tail", length=6, blocks=source.blocks, unknown_tail_length=2, representation="symbolic"
    )
    with pytest.raises(ValueError):
        materialize_many([tail])
    materialized, report = materialize_many([tail], seed=94017, allow_unknown_tail=True)
    assert len(materialized["tail"]) == 6 and report["unknown_tail_synthesis"] is True
    mismatch = symbolic("different-block-size", ["x"], count=8)
    assert lcp_sequences(source, mismatch)["precision"] == "incompatible_granularity_or_encoding"
    with pytest.raises(ValueError):
        Sequence(id="bad", tokens=[4], vocab_size=4)
    with pytest.raises(ValueError):
        materialize_many([Sequence(id="real", tokens=[1], tokenizer="A")], target_tokenizer="B")


def test_unknown_output_inheritance_requires_explicit_counterfactual():
    d = CorpusData(
        sessions=[Session(id="s")],
        requests=[
            Request(id="r1", session_id="s", output_sequence_id="out", output_length=2),
            Request(id="r2", session_id="s", input_sequence_id="later", input_length=2),
        ],
        sequences=[
            Sequence(id="out", tokens=[1, 2], length=2, tokenizer="T"),
            Sequence(id="later", tokens=[1, 2], length=2, tokenizer="T"),
        ],
    )
    with pytest.raises(ValueError):
        output_resize(d, "r1", tokens=[1, 2, 3])
    transformed = output_resize(d, "r1", tokens=[1, 2, 3], policy="fixed_input_counterfactual")
    assert transformed.sequences[1].tokens == [1, 2]
    assert "fixed_input_counterfactual" in transformed.requests[0].metadata["context_policy"]

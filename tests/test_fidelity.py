"""Finite counterexamples with hand-computed answers and independent oracles."""

import json
from collections import defaultdict
from itertools import product
from os.path import commonprefix

import numpy as np
import pytest
from pydantic import ValidationError

from agentgen._bundle import _publish, _write_rows
from agentgen._fidelity_profile import _bursts, _trie
from agentgen.api import (
    Corpus,
    CorpusData,
    FidelitySpec,
    control_prefix,
    export_canonical,
    fidelity_report,
)
from agentgen.cli import main
from agentgen.errors import AgentGenError
from agentgen.fidelity import METRICS
from agentgen.schema import DatasetRevision, Request, Sequence, Session, TimeInfo, Turn
from agentgen.token_trace import FORMAT


def sample(outputs=(2, 4), tokenizer="tok"):
    source = DatasetRevision(
        id="set",
        revision="v1",
        adapter="test",
        adapter_version="1",
        source_url="test",
        redistribution_allowed=True,
    )
    return CorpusData(
        datasets=[source],
        requests=[
            Request(
                id=f"private-{i}",
                dataset_id="set",
                input_length=90,
                planned_input_length=i + 1,
                output_length=n,
                output_length_semantics="generated_source_tokens",
                tokenizer=tokenizer,
                observed_arrival_us=i * 2,
                time_info=TimeInfo(clock_domain="epoch"),
            )
            for i, n in enumerate(outputs)
        ],
    )


def compare(tmp_path, a, b, **spec):
    left, right = tmp_path / "a", tmp_path / "b"
    Corpus.write(left, a)
    Corpus.write(right, b)
    return fidelity_report(left, right, spec)


def test_opposite_joint_with_identical_marginals(tmp_path):
    report = compare(
        tmp_path,
        sample(),
        sample((4, 2)),
        intentional=["joint.spearman"],
        preserve={
            "input_length.ks": 0,
            "output_length.w1": 0,
            "joint.tv": 0.99,
            "paired.output_length": 0,
            "lcp.p95": 0,
        },
    )
    assert report["status"] == "violated"
    assert report["checks"] == {
        "input_length.ks": "passed",
        "output_length.w1": "passed",
        "joint.tv": "violated",
        "paired.output_length": "violated",
        "lcp.p95": "unavailable",
    }
    metrics = report["metrics"]
    assert set(metrics) == METRICS
    assert metrics["joint.spearman"]["delta"] == -2
    assert metrics["joint.tv"]["delta"] == 1
    assert metrics["paired.output_length"]["delta"] == 1
    assert report["candidate"]["distributions"]["input_length"]["mean"] == 1.5
    assert "private-" not in json.dumps(report)


def test_incomplete_pairs_cannot_pass_even_with_relaxed_limit(tmp_path):
    report = compare(
        tmp_path, sample(), sample((2, None)), preserve={"joint.tv": 1, "output_length.ks": 1}
    )
    assert report["status"] == "unavailable"
    assert report["candidate"]["valid_pairs"] == 1
    assert report["candidate"]["distributions"]["output_length"]["coverage"] == 0.5
    assert report["metrics"]["joint.tv"]["delta"] is None


def test_mismatched_scope_and_clock(tmp_path):
    b = sample(tokenizer="other")
    b.requests[0].time_info.clock_domain = "foreign"
    report = compare(
        tmp_path, sample(), b, preserve={"input_length.ks": 1, "interarrival_us.ks": 1}
    )
    assert set(report["checks"].values()) == {"unavailable"}
    assert report["candidate"]["observed_arrivals"] == 2
    assert report["candidate"]["timed_requests"] == 0


def test_unknown_tokenizer_cannot_certify_shared_prefix(tmp_path):
    data = sample(tokenizer="unknown")
    for r in data.requests:
        r.input_sequence_id = "seq-" + r.id
        data.sequences.append(
            Sequence(
                id=r.input_sequence_id,
                representation="tokens",
                length=r.planned_input_length,
                tokenizer="unknown",
                tokens=[1] * r.planned_input_length,
            )
        )
    report = compare(
        tmp_path,
        data,
        data,
        preserve={"input_length.ks": 0, "paired.input_tokens": 0, "prefix.reuse_ratio": 0},
    )
    assert report["checks"] == {
        "input_length.ks": "passed",
        "paired.input_tokens": "unavailable",
        "prefix.reuse_ratio": "unavailable",
    }
    assert "prefix.reuse_ratio" not in report["candidate"]["values"]


def test_two_origins_in_one_clock_domain_do_not_define_arrival_gaps(tmp_path):
    data = sample()
    for i, r in enumerate(data.requests):
        r.time_info.relative = True
        r.time_info.base = f"session-{i}"
    report = compare(tmp_path, data, data, preserve={"interarrival_us.ks": 0})
    assert report["checks"]["interarrival_us.ks"] == "unavailable"
    assert report["reference"]["timed_requests"] == 0


def test_same_gaps_with_different_origins_do_not_certify_equal_starts(tmp_path):
    a, b = sample(), sample()
    for r in b.requests:
        r.time_info.base = "another-origin"
    report = compare(
        tmp_path, a, b, preserve={"interarrival_us.ks": 0, "paired.start_us": 0, "arrival.slots": 0}
    )
    assert report["checks"] == {
        "interarrival_us.ks": "passed",
        "paired.start_us": "unavailable",
        "arrival.slots": "unavailable",
    }


def test_source_repetitions_and_partial_id_overlap(tmp_path):
    a, b = sample(), sample((2, 4, 2))
    b.requests[2].metadata["canonical_id"] = "private-0"
    out = compare(tmp_path, a, b, preserve={"source.tv": 0, "source.duplicate_fraction": 1 / 3})
    assert out["status"] == "passed"
    assert out["candidate"]["values"]["source.ess"] == 9 / 5
    assert out["metrics"]["paired.request_ids"]["delta"] == 1 / 3
    assert out["metrics"]["paired.input_length"]["status"] == "unavailable"


def test_session_membership_and_recorded_duration(tmp_path):
    a = sample()
    a.sessions = [Session(id="s", turn_ids=["t"], observed_start_us=2, observed_end_us=12)]
    a.turns = [Turn(id="t", session_id="s")]
    for r in a.requests:
        r.session_id = "s"
    b = a.model_copy(deep=True)
    b.sessions[0].observed_end_us = 7
    out = compare(tmp_path, a, b, preserve={"session_duration_us.p95": 4, "session_turns.ks": 0})
    assert out["metrics"]["session_duration_us.p95"]["delta"] == -5
    assert out["metrics"]["session_duration_us.w1"]["delta"] == 5
    assert out["checks"] == {"session_duration_us.p95": "violated", "session_turns.ks": "passed"}


def test_canonical_and_corpus_different_origins(tmp_path):
    a = sample()
    Corpus.write(tmp_path / "a", a)
    export_canonical(a, tmp_path / "b", starts={"private-0": 8, "private-1": 10})
    report = fidelity_report(
        tmp_path / "a",
        tmp_path / "b",
        FidelitySpec(preserve={"interarrival_us.ks": 0, "paired.start_us": 0}),
    )
    assert report["checks"] == {"interarrival_us.ks": "passed", "paired.start_us": "unavailable"}


@pytest.mark.parametrize(
    "config",
    [
        {"intentional": ["joint.tv"], "preserve": {"joint.tv": 0}},
        {"preserve": {"unknown": 0}},
        {"preserve": {"joint.tv": True}},
        {"preserve": {"joint.tv": -1}},
        {"preserve": {"joint.tv": float("nan")}},
        {"page_size": 0},
        {"window_us": False},
        {"prefix_tokens": 0},
    ],
)
def test_invalid_spec(config):
    with pytest.raises(ValidationError):
        FidelitySpec.model_validate(config)


def test_dense_oracle_with_ties_and_empty_bins():
    for times in product(range(5), repeat=4):
        t = sorted(times)
        v = _bursts(t, 1)
        bins = np.bincount(np.array(t) - t[0])
        x = bins - bins.mean()
        assert v["arrival.fano"] == pytest.approx(bins.var() / bins.mean())
        if x @ x:
            assert v["arrival.acf1"] == pytest.approx((x[1:] @ x[:-1]) / (x @ x))
        else:
            assert v["arrival.acf1"] is None
    assert _bursts([0, 10**15], 1)["arrival.bins"] == 10**15 + 1


def test_compressed_trie_vs_all_pairs_and_literal_children():
    for inputs in product([[], [1], [1, 2], [1, 2, 3], [1, 2, 4], [2]], repeat=4):
        matches, degrees = _trie(inputs)
        children = defaultdict(set)
        for i, ids in enumerate(inputs):
            assert matches[i] == max((len(commonprefix([ids, s])) for s in inputs[:i]), default=0)
            for j, value in enumerate(ids):
                children[tuple(ids[:j])].add(value)
        assert sorted(degrees) == sorted(len(v) for v in children.values() if len(v) > 1)


def trace(folder, inputs, revision="tok"):
    staging = folder.with_suffix(".partial")
    staging.mkdir()
    rows = [
        {
            "request_id": str(i),
            "dataset_id": "set",
            "start_us": i,
            "input_ids": x,
            "input_length": len(x),
            "output_length": 1,
            "output_length_semantics": "reference_answer_tokens",
        }
        for i, x in enumerate(inputs)
    ]
    _publish(
        folder,
        staging,
        {
            "format": FORMAT,
            "mode": "real",
            "driver": "request",
            "tokenizer": {"revision": revision},
            "total_input_tokens": sum(map(len, inputs)),
            "independent_requests": True,
            "requires_artifact_for_dependencies": False,
            "requests": _write_rows(staging, "requests", rows),
        },
    )
    return folder


def test_real_trace_needs_known_tokenizer_revision(tmp_path):
    src = trace(tmp_path / "trace", [[1], [1]], revision="unknown")
    with pytest.raises(AgentGenError) as exc:
        fidelity_report(src, src)
    assert exc.value.status == "unavailable"


def test_prefix_reordering_and_hash_binding(tmp_path):
    inputs = [[1, 2, 3], [1, 3, 4], [1, 2, 3], [1, 2, 4]]
    src = trace(tmp_path / "src", inputs)
    order = tmp_path / "order"
    control_prefix(src, {"anchor_tokens": 1, "prefix_tokens": 2, "within_us": 2}, order)
    report = fidelity_report(
        src,
        src,
        {
            "prefix_tokens": 2,
            "page_size": 1,
            "window_us": 2,
            "preserve": {"paired.input_tokens": 0, "prefix.reuse_ratio": 0},
        },
        right_order=order,
    )
    assert report["status"] == "passed"
    a = report["reference"]
    assert a["values"]["prefix.peak_tokens"] == 5
    # Second request shares 1 Token, third repeats the first, fourth shares 2.
    assert a["values"]["prefix.reuse_ratio"] == (0 + 1 + 3 + 2) / 12
    assert a["distributions"]["reuse_distance"]["mean"] == 0.5
    assert a["distributions"]["lcp"]["max"] == 3
    assert a["order_hash"] is None and report["candidate"]["order_hash"]
    assert "input_ids" not in json.dumps(report)
    other = trace(tmp_path / "other", inputs, "other")
    assert (
        fidelity_report(src, other, {"preserve": {"paired.input_tokens": 0}})["status"]
        == "unavailable"
    )
    with pytest.raises(AgentGenError, match="mismatched"):
        fidelity_report(src, other, right_order=order)


def test_short_request_is_not_dropped(tmp_path):
    src = trace(tmp_path / "src", [[1], [1, 2], [1, 2]])
    out = fidelity_report(src, src, {"prefix_tokens": 2, "preserve": {"reuse_distance.ks": 0}})
    assert out["status"] == "unavailable"
    assert out["reference"]["distributions"]["lcp"]["valid_count"] == 3


def test_cli_summary_failure_and_exclusive_markdown(tmp_path, capsys):
    compare(tmp_path, sample(), sample((4, 2)))
    args = ["fidelity", str(tmp_path / "a"), str(tmp_path / "b"), "--summary"]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "descriptive"
    config = tmp_path / "checks.yaml"
    dest = tmp_path / "check.md"
    args += ["--config", str(config), "--report", str(dest)]
    config.write_text("preserve: {joint.tv: 0}")
    assert main(args) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "violated"
    original = dest.read_text()
    assert "| `joint.tv` | preserve" in original and "private-" not in original
    assert main(args) == 2
    assert dest.read_text() == original


def test_integer_boundaries_and_above_float_precision(tmp_path):
    a = sample([1] * 2 + [2] * 8)
    b = sample([1] * 3 + [2] * 7)
    a.requests[-1].observed_arrival_us = 2**54 + 16
    b.requests[-1].observed_arrival_us = 2**54 + 17
    out = compare(
        tmp_path,
        a,
        b,
        preserve={"output_length.ks": 0.1, "output_length.w1": 0.1, "interarrival_us.p999": 0},
    )
    assert out["checks"] == {
        "output_length.ks": "passed",
        "output_length.w1": "passed",
        "interarrival_us.p999": "violated",
    }
    assert out["metrics"]["interarrival_us.p999"]["delta"] == 1
    assert out["metrics"]["interarrival_us.w1"]["delta"] == 1 / 9
    assert out["metrics"]["arrival.slots"]["delta"] == 0.1


def test_cli_unavailable_and_unchanged_distributions(tmp_path, capsys):
    a = sample((7, 2, 4, 5, 7))
    b = a.model_copy(deep=True)
    for i, row in enumerate(b.requests):
        row.observed_arrival_us = 10 - i
    out = compare(tmp_path, a, b, preserve={"joint.pearson": 0, "joint.spearman": 0})
    assert out["status"] == "passed"
    config = tmp_path / "config.yaml"
    config.write_text("preserve: {prefix.reuse_ratio: 0}")
    assert (
        main(["fidelity", str(tmp_path / "a"), str(tmp_path / "b"), "--config", str(config)]) == 2
    )
    assert json.loads(capsys.readouterr().out)["status"] == "unavailable"

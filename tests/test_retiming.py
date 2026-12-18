"""Finite clock oracles, identity invariants and rejection of corrupted schedules."""

import json
from itertools import accumulate, pairwise

import pytest
from pydantic import ValidationError

from agentgen.api import (
    Artifact,
    Corpus,
    CorpusData,
    Retime,
    export_canonical,
    open_canonical,
    retime,
)
from agentgen.artifact import _validate_arrival
from agentgen.cli import main
from agentgen.errors import AgentGenError
from agentgen.schema import DatasetRevision, Request, Sequence, Session, TimeInfo

SCALE = {"method": "scale", "rate": 500000, "bin_us": 2}
BOOT = {"method": "bootstrap", "block_gaps": 2, "budget": 40, "seed": 42}


def workload(folder, times=(10, 12, 12, 18), *, tokens=None, driver="request"):
    data = CorpusData()
    for i, t in enumerate(times):
        r = Request(id=str(i), input_length=2, output_length=7, observed_arrival_us=t)
        if tokens:
            r.tokenizer = "v1"
            r.input_sequence_id = f"seq-{i}"
            data.sequences.append(
                Sequence(
                    id=r.input_sequence_id,
                    representation="tokens",
                    length=2,
                    tokenizer="v1",
                    tokens=tokens[i],
                )
            )
        if driver == "session":
            r.session_id = r.id
            data.sessions.append(Session(id=r.id))
        data.requests.append(r)
    # Deliberately give the reader a different file order from the schedule.
    data.requests.reverse()
    return Artifact.write(
        folder,
        data,
        starts={str(i): t for i, t in enumerate(times)},
        plan={"arrival": {"driver": driver}},
    )


def clock(folder, *, allowed=True, mixed=False, missing=False, split_base=False):
    d = DatasetRevision(
        id="fixture",
        adapter="test",
        adapter_version="1",
        revision="1",
        license="test",
        source_url="urn:test",
        redistribution_allowed=allowed,
    )
    data = CorpusData(datasets=[d])
    for i, t in enumerate([0, 1, 1, 7, 10, 16, 19, 25]):
        data.requests.append(
            Request(
                id=str(i),
                dataset_id=d.id,
                input_length=2,
                observed_arrival_us=None if missing and i == 1 else t + 2**55,
                time_info=TimeInfo(
                    clock_domain="foreign" if mixed and i == 3 else "known",
                    base="other" if split_base and i == 3 else "common",
                ),
            )
        )
    return Corpus.write(folder, data).path


def test_hand_counted_ties_half_even_rates_and_prefix(tmp_path):
    parent = workload(tmp_path / "p", tokens=[[1, 2], [3, 4], [1, 5], [3, 6]])
    cfg = {
        **SCALE,
        "prefix": {"prefix_tokens": 1, "window_us": 2, "page_size": 1},
        "bounds": {
            "rate": [500000, 500000],
            "fano": [0.5, 0.5],
            "acf1": [-0.5, -0.5],
            "peak": [2, 2],
            "within_window_fraction": [0.5, 0.5],
            "peak_tokens": [4, 4],
        },
    }
    report = retime(parent, cfg, tmp_path / "child")
    result = Artifact(tmp_path / "child")
    assert result.manifest["starts"] == {"0": 10, "1": 12, "2": 12, "3": 16}
    assert parent.manifest["starts"]["3"] == 18
    assert result.load() == parent.load()
    measured = report["actual"]
    assert measured["span_us"] == 6 and measured["distinct_times"] == 3
    assert measured["bins"] == 4 and measured["p99_us"] == 4
    assert measured["gap_ks"] == 1 / 3 and measured["gap_w1_us"] == 2 / 3
    assert measured["reuses"] == 2 and measured["within_window_fraction"] == 0.5
    assert measured["p95_tokens"] == 4
    for raw_field in ("tokens", "input_ids", "entity_order", "times_us", "gaps_us"):
        assert f'"{raw_field}":' not in json.dumps(report)


def test_bootstrap_positions_reconstructed_by_hand_and_portable(tmp_path):
    parent = workload(tmp_path / "p", [2, 5, 7, 7, 10, 11, 12])
    ref = clock(tmp_path / "clock")
    report = retime(parent, BOOT, tmp_path / "a", reference=ref)
    retime(parent.path, Retime(**BOOT), tmp_path / "b", reference=ref)
    child = Artifact(tmp_path / "a")
    assert child.manifest == Artifact(tmp_path / "b").manifest
    offsets = child.manifest["plan"]["retiming"]["blocks"]
    assert len(offsets) == 3
    pool = [1, 6, 3, 6, 3, 6]
    sampled = [x for i in offsets for x in pool[i : i + 2]][:5]
    # 6 target intervals, reference span 25 over 7 intervals. Ties stay together.
    assert report["reference_rate"] == 280000
    times = [2 + round(x * 21 / sum(sampled)) for x in accumulate(sampled, initial=0)]
    times.insert(3, times[2])
    assert child.manifest["starts"] == {str(i): t for i, t in enumerate(times)}
    assert report["search"]["evaluated"] == 40 and report["actual"]["events"] == 7
    export_canonical(child, tmp_path / "stream")
    ref.rename(tmp_path / "old-clock")
    parent.path.rename(tmp_path / "old-parent")
    assert open_canonical(tmp_path / "stream").starts == child.manifest["starts"]
    assert child.load().requests[0].observed_arrival_us == 12


def test_minimum_ks_then_w1_for_every_draw(tmp_path):
    import numpy as np
    from scipy.stats import wasserstein_distance

    src = workload(tmp_path / "p", [0, 1, 3, 6, 10])
    cfg = {**BOOT, "rate": 400000, "bin_us": 3, "bounds": {"peak": [1, 2]}}
    report = retime(src, cfg, tmp_path / "r")
    rng = np.random.default_rng(42)
    candidates = []
    for i in range(40):
        a, b = rng.integers(0, 3, size=2).tolist()
        weights = [a + 1, a + 2, b + 1, b + 2]
        times = [round(10 * x / sum(weights)) for x in accumulate(weights, initial=0)]
        if len(set(times)) < 5 or max(np.bincount(np.array(times) // 3)) > 2:
            continue
        g = [y - x for x, y in pairwise(times)]
        ks = max(abs(sum(d <= x for d in g) - min(x, 4)) for x in range(11)) / 4
        candidates.append((ks, wasserstein_distance(g, [1, 2, 3, 4]), i))
    ks, w1, trial = min(candidates)
    assert report["search"]["selected_trial"] == trial
    assert report["actual"]["gap_ks"] == ks and report["actual"]["gap_w1_us"] == w1


@pytest.mark.parametrize(
    "key", ["blocks", "driver", "config", "actual", "times", "parent", "trial"]
)
def test_verify_rebuilds_the_saved_selection(tmp_path, key):
    parent = workload(tmp_path / "p", [0, 1, 3, 6, 10])
    retime(parent, BOOT, tmp_path / "child")
    m = Artifact(tmp_path / "child").manifest
    plan = m["plan"]
    record = plan["retiming"]
    if key == "blocks":
        record["blocks"][0] = -1
    elif key == "driver":
        record["driver"] = "session"
    elif key == "config":
        record["config"]["bounds"] = {"peak": [0, 0]}
    elif key == "actual":
        record["actual"]["gap_ks"] = 12
    elif key == "parent":
        record["parent_times_us"][0] = 1
    elif key == "trial":
        record["search"]["selected_trial"] = 40
    else:
        m["starts"]["4"] += 1
        plan["arrival"]["realized"]["times_us"][-1] += 1
    with pytest.raises(AgentGenError):
        _validate_arrival(parent.load(), plan, m["starts"])


@pytest.mark.parametrize(
    ("settings", "status"),
    [
        ({"method": "scale", "rate": 4_000_000}, "proven_infeasible"),
        ({"method": "scale", "rate": 1e-20}, "invalid_spec"),
        ({"method": "scale", "bounds": {"peak": [0, 0]}}, "violated"),
        ({"method": "scale", "bounds": {"acf1": [0, 1]}}, "unavailable"),
        ({**BOOT, "bounds": {"p99_us": [90, 100]}}, "search_exhausted"),
        ({**BOOT, "block_gaps": 5}, "invalid_spec"),
        ({**SCALE, "prefix": {"prefix_tokens": 1, "window_us": 9}}, "unavailable"),
    ],
)
def test_failures_never_publish(tmp_path, settings, status):
    src = workload(tmp_path / "p")
    with pytest.raises(AgentGenError) as error:
        retime(src, settings, tmp_path / "failed")
    assert error.value.status == status and not (tmp_path / "failed").exists()


@pytest.mark.parametrize(
    "args", [{"allowed": False}, {"mixed": True}, {"missing": True}, {"split_base": True}]
)
def test_never_guess_a_clock_or_embed_restricted_intervals(tmp_path, args):
    parent = workload(tmp_path / "p")
    with pytest.raises(AgentGenError) as error:
        retime(parent, BOOT, tmp_path / "child", reference=clock(tmp_path / "clock", **args))
    assert error.value.status == "unavailable"


@pytest.mark.parametrize(
    "extra",
    [
        {"rate": True},
        {"rate": 0},
        {"rate": "4"},
        {"rate": float("nan")},
        {"budget": 0},
        {"seed": 1.5},
        {"bounds": {"acf1": [1, 0]}},
        {"bounds": {"peak_tokens": [1, 1]}},
        {"bounds": {"typo": [0, 0]}},
        {"bounds": {"gap_ks": [0, 1.1]}},
    ],
)
def test_invalid_settings(extra):
    with pytest.raises(ValidationError):
        Retime(method="bootstrap", **extra)


def test_session_clock_preserved_and_cannot_import_request_clock(tmp_path):
    p = workload(tmp_path / "p", [1, 5, 11], driver="session")
    report = retime(p, {"method": "scale", "rate": 2}, tmp_path / "a")
    assert report["rate_unit"] == "sessions/s"
    assert report["actual"]["span_us"] == 1_000_000
    assert Artifact(tmp_path / "a").load() == p.load()
    with pytest.raises(AgentGenError, match="request arrivals"):
        retime(p, BOOT, tmp_path / "b", reference=clock(tmp_path / "c"))


def test_large_clock_with_empty_bins_and_microsecond_rate_limit(tmp_path):
    t = 2**56
    p = workload(tmp_path / "p", [t, t + 1, t + 10**14])
    report = retime(p, {"method": "scale", "bin_us": 1}, tmp_path / "r")
    assert report["actual"]["bins"] == 10**14 + 1
    assert Artifact(tmp_path / "r").manifest["starts"] == p.manifest["starts"]
    with pytest.raises(AgentGenError) as exc:
        retime(p, {"method": "scale", "rate": 1_000_000}, tmp_path / "collapsed")
    assert exc.value.details["miss_counts"] == {"collapsed_slots": 1}


def test_cli_report_and_immutable_destination(tmp_path, capsys):
    p = workload(tmp_path / "p")
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(SCALE))
    dest = tmp_path / "out"
    report = tmp_path / "result.json"
    args = ["retime", str(p.path), str(cfg), str(dest), "--summary"]
    assert main([*args, "--report", str(report)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["actual"] == json.loads(report.read_text())["actual"]
    assert main(args) == 2
    assert main([*args[:-2], str(tmp_path / "other"), "--report", str(report)]) == 2
    assert not (tmp_path / "other").exists()


def test_all_simultaneous_or_no_reuse_is_unavailable(tmp_path):
    same = workload(tmp_path / "same", [1, 1])
    other = workload(tmp_path / "distinct", [1, 2], tokens=[[1, 2], [3, 4]])
    with pytest.raises(AgentGenError) as error:
        retime(same, SCALE, tmp_path / "a")
    assert error.value.status == "unavailable"
    cfg = {
        **BOOT,
        "block_gaps": 1,
        "prefix": {"prefix_tokens": 1, "window_us": 1},
        "bounds": {"within_window_fraction": [0, 1]},
    }
    with pytest.raises(AgentGenError) as error:
        retime(other, cfg, tmp_path / "b")
    assert error.value.status == "unavailable"


def test_validation_rejects_modified_canonical_timing_plan(tmp_path):
    from agentgen._bundle import _digest

    parent = workload(tmp_path / "p")
    retime(parent, SCALE, tmp_path / "child")
    stream = tmp_path / "canonical"
    export_canonical(Artifact(tmp_path / "child"), stream)
    file = stream / "manifest.json"
    manifest = json.loads(file.read_text())
    manifest["origin"]["construction"]["plan"]["retiming"]["actual"]["peak"] += 1
    del manifest["manifest_hash"]
    manifest["manifest_hash"] = _digest(manifest)
    file.write_text(json.dumps(manifest))
    with pytest.raises(AgentGenError, match="retiming bounds"):
        open_canonical(stream)

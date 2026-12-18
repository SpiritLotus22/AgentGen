"""Hand-counted token forks, exact locality, failure states and replay checks."""

import json
from collections import Counter
from itertools import product

import pytest
from pydantic import ValidationError

from agentgen.api import PrefixControl, control_prefix, read_prefix_order
from agentgen.cli import main
from agentgen.errors import AgentGenError
from agentgen.exporters import _digest, _publish, _write_rows
from agentgen.prefix_control import _locality
from agentgen.token_trace import FORMAT

CONFIG = {"anchor_tokens": 1, "prefix_tokens": 2, "within_us": 9}


def trace(tmp_path, inputs, starts=None, **overrides):
    folder = tmp_path / "trace"
    staging = tmp_path / "staging"
    staging.mkdir()
    starts = range(len(inputs)) if starts is None else starts
    rows = [
        {"request_id": str(i), "input_ids": ids, "input_length": len(ids), "start_us": starts[i]}
        for i, ids in enumerate(inputs)
    ]
    _publish(
        folder,
        staging,
        {
            "format": FORMAT,
            "total_input_tokens": sum(map(len, inputs)),
            "requests": _write_rows(staging, "requests", rows),
            "independent_requests": True,
            "driver": "request",
            "mode": "symbolic",
            "requires_artifact_for_dependencies": False,
            **overrides,
        },
    )
    return folder


@pytest.fixture
def sample(tmp_path):
    # A A B C B A. Repeated intervals contain {}, {C}, {B,C}.
    return trace(
        tmp_path,
        [[1, 2, 3], [1, 2, 4], [1, 3, 1], [1, 4, 1], [1, 3, 2], [1, 2, 5]],
        [0, 0, 2, 5, 11, 50],
    )


def test_paired_reverse_and_equal_time_ties(sample, tmp_path):
    target = PrefixControl(
        **CONFIG,
        branch_depth_tokens=(1, 1),
        fanout=3,
        hot_counts=[3, 2, 1],
        shared_input_fraction=(8 / 18, 8 / 18),
        within_window_fraction=(2 / 3, 2 / 3),
        reverse_within_window_fraction=(1 / 3, 1 / 3),
        mean_reuse_distance=(1, 1),
    )
    out = tmp_path / "order"
    report = control_prefix(sample, target, out)
    assert report["status"] == "satisfied" and report["runtime_cache_hit"] is None
    assert report["actual"] == report["baseline"]
    assert report["actual"]["cold"] == 3 and report["actual"]["reuses"] == 3
    assert report["actual"]["mean_age_us"] == (0 + 9 + 50) / 3
    assert report["reverse"]["actual"]["mean_age_us"] == (5 + 11 + 39) / 3
    assert report["reverse"]["actual"]["distance_counts"] == {"0": 1, "1": 1, "2": 1}
    assert report["structure"]["top1_request_fraction"] == 0.5
    assert report["structure"]["reusable_tokens_unbounded"] == 8
    rows = read_prefix_order(sample, out)
    reverse = read_prefix_order(sample, out, reverse=True)
    assert [r["start_us"] for r in reverse] == [0, 0, 2, 5, 11, 50]
    assert [r["input_ids"] for r in rows] == [r["input_ids"] for r in reverse[::-1]]
    assert report == control_prefix(sample, target.model_dump(mode="json"), tmp_path / "copy")
    with pytest.raises(AgentGenError, match="already exists"):
        control_prefix(sample, target, out)


def test_distinct_intervening_keys_and_reversal_exhaustive():
    slots = [0, 0, 3, 9, 10]
    for keys in product(range(3), repeat=len(slots)):
        result = _locality(keys, slots, range(len(keys)), 3)
        intervals = [
            (i, j)
            for i in range(len(keys))
            for j in range(i + 1, len(keys))
            if keys[i] == keys[j] and keys[i] not in keys[i + 1 : j]
        ]
        counts = Counter(str(len(set(keys[i + 1 : j]))) for i, j in intervals)
        assert result["distance_counts"] == dict(counts)
        assert result["cold"] == len(set(keys))
        assert result["reverse_within_window_fraction"] == sum(
            slots[4 - i] - slots[4 - j] <= 3 for i, j in intervals
        ) / len(intervals)
        assert _locality(keys, slots, reversed(range(5)), 3)["distance_counts"] == dict(counts)


@pytest.mark.parametrize(
    "field,value",
    [
        ("anchor_tokens", 2),
        ("prefix_tokens", True),
        ("within_us", -1),
        ("seed", "0"),
        ("mean_reuse_distance", [2, 1]),
        ("reverse_within_window_fraction", [0, 1.001]),
        ("within_window_fraction", [0, float("nan")]),
        ("branch_depth_tokens", [0.5, 1]),
        ("hot_counts", []),
        ("hot_counts", [0]),
        ("hot_counts", [1, 2]),
        ("candidate_budget", 0),
        ("unknown", 1),
    ],
)
def test_invalid_bounds(field, value):
    with pytest.raises(ValidationError):
        PrefixControl.model_validate(CONFIG | {field: value})


def test_control_failure_is_scoped_to_fixed_inputs(sample, tmp_path):
    out = tmp_path / "none"
    config = CONFIG | {
        "branch_depth_tokens": [2, 4],
        "fanout": 2,
        "hot_counts": [2, 2, 2],
        "shared_input_fraction": [0.8, 1],
    }
    result = control_prefix(sample, config, out)
    assert result["status"] == "proven_infeasible"
    assert set(result["fixed_misses"]) == config.keys() - CONFIG.keys()
    assert result["evaluated"] == 0 and not out.exists()


def test_undefined_forks_and_terminal_edge(tmp_path):
    folder = trace(tmp_path, [[1, 2], [1, 2, 3], [2, 3], [2, 3], [3, 4]])
    result = control_prefix(folder, CONFIG, tmp_path / "order")
    assert result["structure"]["anchors"] == [
        {"requests": 2, "branch_depth_tokens": 2, "fanout": 2},
        {"requests": 2, "branch_depth_tokens": None, "fanout": None},
        {"requests": 1, "branch_depth_tokens": None, "fanout": None},
    ]
    assert (
        control_prefix(folder, CONFIG | {"fanout": 2}, tmp_path / "none")["status"]
        == "proven_infeasible"
    )


def test_missing_repeats_and_short_inputs_are_not_zero(tmp_path):
    folder = trace(tmp_path, [[1, 2], [1, 3]])
    result = control_prefix(folder, CONFIG, tmp_path / "order")
    assert (
        result["actual"]["mean_reuse_distance"]
        is result["actual"]["within_window_fraction"]
        is None
    )
    for goal in [{"mean_reuse_distance": [0, 0]}, {"prefix_tokens": 3}]:
        with pytest.raises(AgentGenError) as err:
            control_prefix(folder, CONFIG | goal, tmp_path / "none")
        assert err.value.status == "unavailable"
        assert not (tmp_path / "none").exists()


@pytest.mark.parametrize(
    "flag",
    [
        {"independent_requests": False},
        {"driver": "session"},
        {"requires_artifact_for_dependencies": True},
    ],
)
def test_no_dependency_reorder(tmp_path, flag):
    folder = trace(tmp_path, [[1, 2], [1, 3]], **flag)
    with pytest.raises(AgentGenError, match="independent"):
        control_prefix(folder, CONFIG, tmp_path / "order")


def test_cli_budget_does_not_publish_closest_candidate(tmp_path, sample, capsys):
    cfg = tmp_path / "spec.yaml"
    output = tmp_path / "output"
    args = ["prefix-control", str(sample), str(cfg), str(output)]
    cfg.write_text(json.dumps(CONFIG | {"candidate_budget": 1, "mean_reuse_distance": [0, 0]}))
    assert main(args) == 2
    failure = json.loads(capsys.readouterr().out)
    assert failure["status"] == "search_exhausted" and failure["gaps"] == {"mean_reuse_distance": 1}
    assert not output.exists()
    cfg.write_text(json.dumps(CONFIG | {"candidate_budget": 2, "mean_reuse_distance": [0, 0]}))
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["actual"]["distance_counts"] == {"0": 3}
    with pytest.raises(AgentGenError, match="not requested"):
        read_prefix_order(sample, output, reverse=True)


@pytest.mark.parametrize(
    "damage", ["file", "slot", "identity", "metric", "constraint", "trace", "reference"]
)
def test_reject_damaged_or_rehashed_schedules(sample, tmp_path, damage):
    folder = tmp_path / "run"
    report = control_prefix(sample, CONFIG, folder)
    path = folder / "schedule.jsonl"
    if damage == "file":
        path.write_text("")
    elif damage in ("slot", "identity"):
        data = [json.loads(line) for line in path.read_text().splitlines()]
        if damage == "slot":
            data[0]["start_us"] = False
        else:
            data[0]["request_id"] = data[1]["request_id"]
        report["schedule"] = _write_rows(folder, "schedule", data)
    elif damage == "metric":
        report["actual"]["mean_age_us"] += 1
    elif damage == "constraint":
        report["config"]["mean_reuse_distance"] = [0, 0]
    elif damage == "trace":
        report["token_trace_hash"] = "x" * 64
    else:
        report["reference"]["matched_tokens"] += 1
    report.pop("manifest_hash")
    report["manifest_hash"] = _digest(report)
    (folder / "manifest.json").write_text(json.dumps(report))
    with pytest.raises(AgentGenError):
        read_prefix_order(sample, folder)


def test_active_pages_use_full_paths_and_tied_arrivals(tmp_path):
    # At t=0 both inputs share page [1,2], with two different children.
    # At t=5 the first two requests expire together. The same [3,4] after
    # different parents denotes different KV pages. Odd trailing tokens do not count.
    folder = trace(
        tmp_path,
        [[1, 2, 3, 4, 7], [1, 2, 5, 6], [1, 2, 3, 4], [9, 9, 3, 4], [9, 9, 3, 4, 2]],
        [0, 0, 4, 5, 10],
    )
    cfg = CONFIG | {
        "working_set": {"window_us": 5, "peak_tokens": [8, 8], "p95_tokens": [8, 8]},
        "page_size": 2,
        "capacity_pages": 3,
        "reverse_within_window_fraction": [0, 1],
    }
    path = tmp_path / "order"
    report = control_prefix(folder, cfg, path)
    assert report["structure"]["distinct_page_tokens"] == 10
    assert report["actual"]["working_set"] == {
        "windows": 4,
        "peak_tokens": 8,
        "p95_tokens": 8,
        "mean_tokens": (6 + 6 + 8 + 4) / 4,
        "over_capacity_windows": 1,
    }
    assert report["reverse"]["actual"]["working_set"]["peak_tokens"] == 8
    assert len(read_prefix_order(folder, path, reverse=True)) == 5


def test_all_short_window_permutations_match_literal_prefix_unions():
    from itertools import permutations

    from agentgen.prefix_control import _metrics

    inputs = [[1, 2, 3], [1, 4, 3], [1, 2, 3], [5, 2, 3], [1, 2]]
    slots = [0, 0, 2, 3, 7]
    rows = [
        {"input_ids": ids, "start_us": time, "input_length": len(ids)}
        for ids, time in zip(inputs, slots, strict=True)
    ]
    for size in [1, 2, 4]:
        spec = PrefixControl(**CONFIG, page_size=size, working_set={"window_us": 3})
        _, _, measure, _ = _metrics(rows, spec)
        for order in permutations(range(5)):
            counts = []
            for now in sorted(set(slots)):
                identities = {
                    tuple(inputs[i][:end])
                    for time, i in zip(slots, order, strict=True)
                    if now - 3 < time <= now
                    for end in range(size, len(inputs[i]) + 1, size)
                }
                counts.append(len(identities) * size)
            actual = measure(order)["working_set"]
            assert actual["peak_tokens"] == max(counts)
            assert actual["mean_tokens"] == sum(counts) / len(counts)


def test_p95_nearest_rank_excludes_one_outlier(tmp_path):
    folder = trace(tmp_path, [[1, 2]] * 19 + [[3, 4, 5, 6]])
    report = control_prefix(
        folder,
        CONFIG | {"page_size": 2, "working_set": {"window_us": 1, "p95_tokens": [2, 2]}},
        tmp_path / "p",
    )
    assert report["actual"]["working_set"]["p95_tokens"] == 2
    assert report["actual"]["working_set"]["peak_tokens"] == 4


def test_joint_distance_histogram_and_pressure_require_intermediate_width(tmp_path, capsys):
    folder = trace(tmp_path, [[1, i] for i in range(4) for _ in range(3)])
    cfg = CONFIG | {
        "page_size": 1,
        "capacity_pages": 2,
        "candidate_budget": 5,
        "distance_counts": {1: 8},
        "p95_reuse_distance": [1, 1],
        "working_set": {"window_us": 3, "peak_tokens": [4, 4]},
    }
    config = tmp_path / "spec.json"
    path = tmp_path / "schedule"
    args = ["prefix-control", str(folder), str(config), str(path)]
    config.write_text(json.dumps(cfg | {"candidate_budget": 1}))
    assert main(args) == 2
    failed = json.loads(capsys.readouterr().out)
    assert failed["status"] == "search_exhausted" and failed["gaps"]["distance_counts"] == 8
    assert not path.exists()
    config.write_text(json.dumps(cfg))
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["actual"]["distance_counts"] == {"1": 8}
    assert report["actual"]["p95_reuse_distance"] == 1
    assert report["actual"]["working_set"]["peak_tokens"] == 4
    assert [r["input_ids"][1] for r in read_prefix_order(folder, path)] == [0, 1] * 3 + [2, 3] * 3


@pytest.mark.parametrize(
    "extra",
    [
        {"distance_counts": {"0": 2}},
        {"distance_counts": {"3": 3}},
        {"p95_reuse_distance": [3, 4]},
        {"working_set": {"window_us": 1, "peak_tokens": [0, 1]}},
        {"working_set": {"window_us": 1, "peak_tokens": [7, 7]}},
        {"working_set": {"window_us": 1, "p95_tokens": [3, 3]}},
    ],
)
def test_fixed_bounds_have_proof_and_no_schedule(sample, tmp_path, extra):
    path = tmp_path / "none"
    result = control_prefix(sample, CONFIG | {"page_size": 2} | extra, path)
    assert result["status"] == "proven_infeasible" and result["evaluated"] == 0
    assert result["fixed_misses"] and not path.exists()


@pytest.mark.parametrize(
    "extra",
    [
        {"distance_counts": {}},
        {"distance_counts": {"00": 1}},
        {"distance_counts": {0: 1, "0": 2}},
        {"distance_counts": {"-1": 1}},
        {"distance_counts": {True: 1}},
        {"distance_counts": {"0": True}},
        {"distance_counts": {"0": 0}},
        {"p95_reuse_distance": [2, 1]},
        {"working_set": {"window_us": 0}},
        {"working_set": {"window_us": 2, "peak_tokens": [10, 1]}},
        {"working_set": {"window_us": 1, "p95_tokens": [1.0, 2]}},
    ],
)
def test_bad_window_and_distribution_specs(extra):
    with pytest.raises(ValidationError):
        PrefixControl.model_validate(CONFIG | extra)


def test_no_distance_sample_and_single_request_window(tmp_path):
    folder = trace(tmp_path, [[0, 1, 2]])
    with pytest.raises(AgentGenError) as error:
        control_prefix(folder, CONFIG | {"p95_reuse_distance": [0, 0]}, tmp_path / "no")
    assert error.value.status == "unavailable"
    out = tmp_path / "out"
    report = control_prefix(folder, CONFIG | {"working_set": {"window_us": 1}}, out)
    assert report["actual"]["p95_reuse_distance"] is None
    assert report["actual"]["working_set"]["peak_tokens"] == 0
    assert read_prefix_order(folder, out)[0]["input_length"] == 3


@pytest.mark.parametrize("damage", ["actual", "baseline", "config", "reverse"])
def test_rehashed_window_data_and_constraints_are_recomputed(sample, tmp_path, damage):
    out = tmp_path / "control"
    report = control_prefix(
        sample,
        CONFIG
        | {
            "working_set": {"window_us": 5},
            "page_size": 1,
            "reverse_within_window_fraction": [0, 1],
        },
        out,
    )
    if damage == "config":
        report["config"]["working_set"]["peak_tokens"] = [3, 3]
    else:
        record = report["reverse"]["actual"] if damage == "reverse" else report[damage]
        record["working_set"]["peak_tokens"] += 1
    report.pop("manifest_hash")
    report["manifest_hash"] = _digest(report)
    (out / "manifest.json").write_text(json.dumps(report))
    with pytest.raises(AgentGenError, match="verification"):
        read_prefix_order(sample, out)

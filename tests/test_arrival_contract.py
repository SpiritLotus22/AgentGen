import json
import math
import statistics
from pathlib import Path

import pytest

from agentgen.arrival import ArrivalSpec, generate_arrivals, time_features


@pytest.mark.parametrize(
    "process,cv,seed", [("poisson", 1.0, 202601), ("gamma", 0.5, 202602), ("gamma", 1.5, 202603)]
)
def test_100k_intervals_independent_statistics_oracle(process, cv, seed):
    plan = generate_arrivals(ArrivalSpec(process=process, rate=10, cv=cv, count=100_000, seed=seed))
    gaps = [plan.times_us[0], *(b - a for a, b in zip(plan.times_us, plan.times_us[1:]))]
    mean = statistics.mean(gaps)
    actual_cv = statistics.pstdev(gaps) / mean
    assert abs(mean / 100_000 - 1) <= 0.02
    assert abs(actual_cv / cv - 1) <= 0.05
    assert (
        plan.times_us
        == generate_arrivals(
            ArrivalSpec(process=process, rate=10, cv=cv, count=100_000, seed=seed)
        ).times_us
    )


def test_recorded_ties_and_time_features_oracle():
    cases = {
        c["id"]: c
        for c in json.loads(Path("tests/fixtures/reference_cases.json").read_text())["cases"]
    }
    case = cases["timestamp_ties"]
    result = time_features(case["timestamps"], bin_width_us=3000, resolution_us=3000)
    assert result["interarrival_us"] == case["expected"]["interarrival"]
    assert result["interarrival_mean_us"] == 1500
    assert result["interarrival_cv"] == 1
    assert result["fine_grained_arrival_known"] is False
    plan = generate_arrivals(
        {"process": "recorded", "recorded_us": [6, 3, 3, 0], "alignment": "zero"}
    )
    assert plan.times_us == [0, 3, 3, 6]
    assert plan.source_indices == [3, 1, 2, 0]


def test_piecewise_zero_gap_rate_and_task_mixture():
    plan = generate_arrivals(
        {
            "process": "piecewise",
            "seed": 7701,
            "segments": [
                {
                    "start_us": 0,
                    "end_us": 10_000_000,
                    "rate": 10000,
                    "mixture": {"chat": 0.25, "agent": 0.75},
                },
                {"start_us": 10_000_000, "end_us": 20_000_000, "rate": 0},
                {"start_us": 20_000_000, "end_us": 30_000_000, "rate": 20000},
            ],
        }
    )
    counts = plan.metadata["segment_counts"]
    assert abs(counts[0] - 100000) <= 6 * math.sqrt(100000)
    assert counts[1] == 0
    assert abs(counts[2] - 200000) <= 6 * math.sqrt(200000)
    chat = plan.labels[: counts[0]].count("chat")
    assert abs(chat / counts[0] - 0.25) < 0.01
    assert not any(10_000_000 <= t < 20_000_000 for t in plan.times_us)


def test_zero_invalid_and_deterministic_gamma():
    assert generate_arrivals({"process": "poisson", "rate": 0, "horizon_us": 100}).times_us == []
    assert generate_arrivals({"process": "gamma", "cv": 0, "rate": 2, "count": 3}).times_us == [
        500000,
        1000000,
        1500000,
    ]
    for value in [-1, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            generate_arrivals({"process": "poisson", "rate": value, "count": 1})
    with pytest.raises(ValueError, match="max_events"):
        generate_arrivals({"process": "poisson", "rate": 1, "count": 5, "max_events": 4})


def test_window_sampling_preserves_internal_intervals():
    plan = generate_arrivals(
        {
            "process": "window_bootstrap",
            "windows": [[0, 2, 5], [1, 1, 9]],
            "window_width_us": 10,
            "window_count": 10,
            "jitter_us": 3,
            "seed": 13,
        }
    )
    for occurrence, source in enumerate(plan.metadata["selected_windows"]):
        window = plan.times_us[occurrence * 3 : occurrence * 3 + 3]
        assert [v - window[0] for v in window] == ([0, 2, 5] if source == 0 else [0, 0, 8])
    repeated = generate_arrivals(
        {"process": "repeat_jitter", "windows": [[0, 4]], "window_width_us": 10, "window_count": 3}
    )
    assert repeated.times_us == [0, 4, 10, 14, 20, 24]


@pytest.mark.parametrize(
    "spec",
    [
        {"process": "gamma", "cv": 0, "rate": 1e-15, "count": 1},
        {"process": "gamma", "cv": 0, "rate": 1, "count": 1, "start_us": 2**63 - 1},
    ],
)
def test_arrival_overflow_is_rejected_before_integer_cast(spec):
    with pytest.raises(ValueError, match="integer microsecond range"):
        generate_arrivals(spec)

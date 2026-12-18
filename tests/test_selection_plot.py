"""Numerical and actual-file checks for source/selection comparison figures."""

import json
import struct
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path

import pytest

from agentgen.errors import AgentGenError
from agentgen.selection_plot import ecdf_points, plot_selection_report


def report_fixture():
    return {
        "schema_version": "agentgen-selection-view-1",
        "title": "Selection view regression",
        "layers": [
            {
                "key": "candidate",
                "label": "Candidates",
                "rows": [
                    {"source_request_id": "a", "input_length": 0, "output_length": 1},
                    {"source_request_id": "b", "input_length": 2, "output_length": None},
                    {"source_request_id": "c", "input_length": 4, "output_length": 3},
                ],
            },
            {
                "key": "selected",
                "label": "Selected source",
                "rows": [
                    {"source_request_id": "a", "input_length": 0, "output_length": 1},
                    {"source_request_id": "c", "input_length": 4, "output_length": 3},
                    {"source_request_id": "c", "input_length": 4, "output_length": 3},
                ],
            },
            {
                "key": "final",
                "label": "Final workload",
                "rows": [
                    {"request_id": "a:0", "input_length": 2, "output_length": 1},
                    {"request_id": "c:0", "input_length": 6, "output_length": 3},
                    {"request_id": "c:1", "input_length": 6, "output_length": 3},
                ],
            },
        ],
        "cache_layers": [
            {
                "key": "final",
                "label": "Final workload",
                "status": "available",
                "prefix_lcp": [0, 2, None, 4],
                "reuse_distance": [None, 0, None, 2, 0],
                "capacities": {
                    "0": {"miss_ratio": 1},
                    "1": {"miss_ratio": 0.6},
                    "3": {"miss_ratio": 0.4},
                },
                "order_policy": "scheduled request order; ties by ID",
                "coverage": {"eligible": 4, "known": 3},
            }
        ],
        "targets": [
            {
                "feature": "input_length",
                "estimator": "ecdf",
                "target": [0.2, 0.8],
                "options": {"knots": [2, 6]},
                "absolute_tolerance": 0.05,
            },
            {
                "feature": "output_length",
                "estimator": "mean",
                "target": 2.3,
                "absolute_tolerance": 0.2,
            },
            {"feature": "output_length", "estimator": "quantile", "target": 3, "p": 0.9},
        ],
        "notes": ["Fixture: finite request occurrences; source token units are retained."],
        "counts": {"selected_unique_source_requests": 2, "final_requests": 3},
    }


def test_ecdf_counts_ties_missing_zero_and_duplicate_occurrences():
    result = ecdf_points([None, 0, 2, 2, 4])
    assert result["x"] == [0, 2, 4]
    assert result["counts"] == [1, 2, 1]
    assert result["cdf"] == [1 / 4, 3 / 4, 1]
    assert (result["eligible"], result["valid"], result["missing"]) == (5, 4, 1)


@pytest.mark.parametrize("values", [[], [None], [None, None]])
def test_unavailable_ecdf_does_not_invent_zero(values):
    result = ecdf_points(values)
    assert result["x"] == result["cdf"] == result["counts"] == []
    assert result["valid"] == 0 and result["missing"] == len(values)


def test_ecdf_preserves_distinct_large_integer_token_counts():
    result = ecdf_points([2**53, 2**53 + 1, 2**53 + 1])
    assert result["x"] == [2**53, 2**53 + 1]
    assert result["counts"] == [1, 2]
    assert result["cdf"] == [1 / 3, 1]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), True, "3"])
def test_invalid_ecdf_values_are_rejected(bad):
    with pytest.raises(AgentGenError, match="finite real"):
        ecdf_points([1, bad])


@pytest.mark.parametrize("suffix", [".svg", ".png", ".pdf"])
def test_rendered_files_and_finite_cache_oracle(tmp_path, suffix):
    report = report_fixture()
    original = deepcopy(report)
    path = tmp_path / ("comparison" + suffix)
    result = plot_selection_report(report, path)
    assert path.stat().st_size > 5000
    if suffix == ".svg":
        assert ET.parse(path).getroot().tag.endswith("svg")
    elif suffix == ".png":
        content = path.read_bytes()
        assert content.startswith(b"\x89PNG\r\n\x1a\n")
        width, height = struct.unpack(">II", content[16:24])
        assert width >= 2000 and height >= 1200
    else:
        assert path.read_bytes().startswith(b"%PDF")
    sidecar = json.loads(Path(result["report_path"]).read_text())
    assert sidecar["report"] == original == report
    assert sidecar["rendering"] == result
    selected = result["length_ecdf"]["selected"]["input_length"]
    assert selected["x"] == [0, 4] and selected["cdf"] == [1 / 3, 1]
    assert result["length_ecdf"]["final"]["input_length"]["x"] == [2, 6]
    cache = result["cache_ecdf"]["final"]
    assert cache["prefix_lcp"]["cdf"] == [1 / 3, 2 / 3, 1]
    assert cache["reuse_distance"]["x"] == [0, 2]
    assert cache["reuse_distance"]["cdf"] == [2 / 3, 1]
    assert cache["cold_fraction"] == 2 / 5
    assert len(result["targets"]) == 3 and all(x["displayed"] for x in result["targets"])


def test_selected_points_survive_background_rendering_cap(tmp_path):
    report = report_fixture()
    candidates = [
        {"source_request_id": str(i), "input_length": i, "output_length": 2 * i}
        for i in range(10003)
    ]
    selected = candidates[-12:]
    report["layers"][0]["rows"] = candidates
    report["layers"][1]["rows"] = selected
    report["layers"][2]["rows"] = list(reversed(selected))
    result = plot_selection_report(report, tmp_path / "large.svg")
    assert result["length_ecdf"]["candidate"]["input_length"]["valid"] == 10003
    assert result["scatter"]["candidate"]["stride"] == 2
    assert result["scatter"]["candidate"]["rendered_pairs"] == 5002
    assert result["scatter"]["selected"]["row_indices"] == list(range(12))
    assert result["scatter"]["final"]["same_pairs_as_selected"] is True
    assert result["scatter"]["final"]["rendered_pairs"] == 0


def test_unavailable_prefix_and_all_cold_cache_render(tmp_path):
    report = report_fixture()
    report["cache_layers"].append(
        {
            "key": "candidate",
            "label": "Candidates",
            "status": "unavailable",
            "reason": "No prefix identity in length-only source",
        }
    )
    report["cache_layers"][0]["reuse_distance"] = [None, None]
    result = plot_selection_report(report, tmp_path / "all-cold.svg")
    assert result["cache_ecdf"]["final"]["cold_fraction"] == 1
    assert result["cache_ecdf"]["final"]["reuse_distance"]["valid"] == 0
    report["cache_layers"] = report["cache_layers"][1:]
    result = plot_selection_report(report, tmp_path / "unavailable.svg")
    assert result["cache_ecdf"] == {}


def test_conditional_targets_are_not_misrepresented_as_unconditional_cdf(tmp_path):
    report = report_fixture()
    report["targets"][0]["condition"] = {"task": "coding"}
    report["targets"][1]["unit"] = "input_token"
    result = plot_selection_report(report, tmp_path / "conditional.svg")
    assert [target["displayed"] for target in result["targets"]] == [False, False, True]


def test_interval_targets_preserve_bounds_without_inventing_a_point_target(tmp_path):
    report = report_fixture()
    report["targets"] = [
        {
            "feature": "input_length",
            "estimator": "cdf",
            "target": [0.2, 0.7],
            "options": {"threshold": 2},
        },
        {"feature": "output_length", "estimator": "mean", "target": [1, 3]},
        {"feature": "output_length", "estimator": "quantile", "target": [2, 4], "p": 0.9},
    ]
    result = plot_selection_report(report, tmp_path / "intervals.svg")
    assert result["targets"][0]["probability_bounds"] == [[0.2, 0.7]]
    assert result["targets"][1]["bounds"] == [1, 3]
    assert result["targets"][1]["interval_only"] is True
    assert result["targets"][2]["bounds"] == [2, 4]
    assert result["targets"][2]["interval_only"] is True


@pytest.mark.parametrize("suffix", [".html", ".jpg", ""])
def test_bad_output_extension_is_rejected_before_writing(tmp_path, suffix):
    destination = tmp_path / ("bad" + suffix)
    with pytest.raises(AgentGenError, match="svg.*png.*pdf"):
        plot_selection_report(report_fixture(), destination)
    assert not destination.exists()


@pytest.mark.parametrize("key", ["tokens", "text", "messages", "prompt", "completion", "content"])
def test_sidecar_never_exports_accidental_payload(tmp_path, key):
    report = report_fixture()
    report["layers"][0]["rows"][0][key] = [1, 2] if key == "tokens" else "private payload"
    with pytest.raises(AgentGenError, match="metadata only"):
        plot_selection_report(report, tmp_path / "payload.svg")
    assert not (tmp_path / "payload.svg").exists()

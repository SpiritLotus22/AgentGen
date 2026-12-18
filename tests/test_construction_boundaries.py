"""Inputs that used to succeed with a missing schedule or a different population."""

from random import Random

import pytest

from agentgen.artifact import Artifact
from agentgen.construction import construct, family
from agentgen.corpus import Corpus
from agentgen.errors import AgentGenError
from agentgen.exporters import export_canonical
from agentgen.sampling import random_sample, solve, stratified_sample, validate_selection
from agentgen.schema import CorpusData, DatasetRevision, Request, Session, TimeInfo
from agentgen.selection import units_from_data
from agentgen.targets import SamplingUnit, TargetSpec


@pytest.fixture
def flat(tmp_path):
    data = CorpusData(
        datasets=[
            DatasetRevision(
                id="d",
                revision="1",
                adapter="test",
                adapter_version="1",
                source_url="generated:test",
                redistribution_allowed=True,
            )
        ],
        requests=[
            Request(id="a", dataset_id="d", planned_input_length=12, planned_output_length=3),
            Request(
                id="b",
                dataset_id="d",
                input_length=12,
                planned_input_length=8,
                output_length=4,
                model="other",
            ),
        ],
    )
    corpus = Corpus.write(tmp_path / "corpus", data)
    return {"sources": [str(corpus.path)], "target": {"count": 1}, "sampling_method": "random"}


@pytest.mark.parametrize("alignment", ["zero", "preserve"])
def test_recorded_rejects_unrelated_clocks_before_export(tmp_path, flat, alignment):
    data = Corpus(flat["sources"][0]).load()
    for i, r in enumerate(data.requests):
        r.observed_arrival_us = 10 + i
        r.time_info = TimeInfo(clock_domain=f"session-{i}", relative=True)
    source = Corpus.write(tmp_path / "different-clocks", data)
    spec = {
        **flat,
        "sources": [str(source.path)],
        "target": {"count": 2, "with_replacement": False},
        "arrival": {"process": "recorded", "alignment": alignment},
    }
    with pytest.raises(AgentGenError) as exc:
        construct(spec, tmp_path / "out")
    assert exc.value.status == "unavailable"
    assert not (tmp_path / "out").exists()
    # An explicit schedule is already in the caller's common clock.
    spec["arrival"]["recorded_us"] = [30, 40]
    assert construct(spec, tmp_path / "aligned")["status"] == "satisfied"
    expected = [0, 10] if alignment == "zero" else [30, 40]
    assert sorted(Artifact(tmp_path / "aligned").manifest["starts"].values()) == expected


@pytest.mark.parametrize("driver", ["session", "turn"])
def test_no_empty_schedule_for_flat_requests(tmp_path, flat, driver):
    flat["arrival"] = {"process": "poisson", "driver": driver}
    with pytest.raises(AgentGenError) as error:
        construct(flat, tmp_path / "out")
    assert error.value.status == "unavailable"
    assert not (tmp_path / "out").exists()


def test_schedule_covers_every_request_even_with_some_valid_sessions(tmp_path):
    data = CorpusData(
        sessions=[Session(id="s")],
        requests=[
            Request(id="a", session_id="s", input_length=4, output_length=1),
            Request(id="b", input_length=5, output_length=2),
        ],
    )
    with pytest.raises(AgentGenError, match="session"):
        Artifact.write(
            tmp_path / "out",
            data,
            kind="portable",
            starts={"s": 0},
            plan={"arrival": {"driver": "session"}},
        )
    with pytest.raises(AgentGenError, match="session"):
        export_canonical(data, tmp_path / "export", starts={"s": 0}, arrival_driver="session")


@pytest.mark.parametrize(
    ("filters", "identity"),
    [
        ({"input_length": 12}, "a"),
        ({"source": "d", "model": [None, "absent"]}, "a"),
        ({"output_length": [3]}, "a"),
        ({"input_length": [8, None]}, "b"),
    ],
)
def test_full_and_reservoir_choose_same_request(tmp_path, flat, filters, identity):
    for limit in (2, 1):
        path = tmp_path / str(limit)
        result = construct({**flat, "filters": filters, "max_metadata_requests": limit}, path)
        assert result["status"] == "satisfied"
        assert Artifact(path).manifest["selection"][0]["source_request_ids"] == [identity]


@pytest.mark.parametrize("limit", [1, 2])
def test_unknown_null_filter_rejected_on_both_paths(tmp_path, flat, limit):
    with pytest.raises(AgentGenError, match="unknown request filter"):
        construct(
            {**flat, "filters": {"modle": None}, "max_metadata_requests": limit},
            tmp_path / "out",
            dry_run=True,
        )


@pytest.mark.parametrize(
    "bad", [{"with_replacement": "false"}, {"allow_overlap": "false"}, {"seed": True}, {"seed": -1}]
)
def test_invalid_sampling_options_cannot_relax_selection(bad):
    units = [SamplingUnit("a", [{"id": "a"}])]
    assert solve(units, {"count": 2, "with_replacement": True, **bad}).status == "invalid_spec"


def test_family_rejects_empty_experiment(tmp_path, flat):
    with pytest.raises(AgentGenError):
        family(flat, [], tmp_path / "empty")
    assert not (tmp_path / "empty").exists()


def test_bad_family_points_are_isolated(tmp_path, flat):
    points = [{}, {"target.count.bad": 1}, {"target.typo": 1}, {"target.count": 2}]
    result = family(flat, points, tmp_path / "out")
    assert result["status"] == "partial"
    assert [p["result"]["status"] for p in result["points"]] == [
        "satisfied",
        "invalid_spec",
        "invalid_spec",
        "satisfied",
    ]
    assert flat["target"] == {"count": 1}


@pytest.mark.parametrize(
    "point",
    [
        {"transforms": [{}]},
        {"transforms": [{"method": "suffix_resize"}]},
        {"transforms": [{"method": "inject_prefix"}]},
        {"clone_policies.typo": "preserve"},
        {"arrival": {"process": "poisson"}, "arrival.seed": 2},
    ],
)
def test_malformed_overrides_leave_the_baseline_runnable(tmp_path, flat, point):
    result = family(flat, [point, {}], tmp_path / "out")
    assert [p["result"]["status"] for p in result["points"]] == ["invalid_spec", "satisfied"]


@pytest.mark.parametrize("limit", [1, 2])
def test_filter_does_not_coerce_numeric_strings(tmp_path, flat, limit):
    flat.update(filters={"input_length": "12"}, max_metadata_requests=limit)
    with pytest.raises(AgentGenError, match="invalid value type"):
        construct(flat, tmp_path / "out", dry_run=True)


def test_windows_never_pool_unrelated_clocks():
    data = CorpusData(
        requests=[
            Request(id=k, observed_arrival_us=1, time_info=TimeInfo(clock_domain=k), model=k)
            for k in ("a", "b")
        ]
    )
    with pytest.raises(AgentGenError) as exc:
        units_from_data(data, "window", window_us=10)
    assert exc.value.status == "unavailable"
    units = units_from_data(data, "window", window_us=10, filters={"model": "a"})
    assert [u.id for u in units] == ["window:1:11"]


def test_recorded_plan_cannot_disagree_with_its_observations(tmp_path):
    data = CorpusData(requests=[Request(id=str(t), observed_arrival_us=t) for t in (10, 15)])
    spec = {"process": "recorded", "alignment": "zero", "start_us": 3}
    with pytest.raises(AgentGenError, match="recorded"):
        Artifact.write(
            tmp_path / "wrong",
            data,
            starts={"10": 3, "15": 9},
            plan={"spec": {"arrival": spec}, "arrival": spec},
        )
    assert not (tmp_path / "wrong").exists()


def test_sparse_windows_do_not_visit_empty_microseconds(monkeypatch):
    def bounded_range(*args):
        indices = range(*args)
        assert len(indices) < 1000
        return indices

    monkeypatch.setattr("agentgen.selection.range", bounded_range, raising=False)
    data = CorpusData(
        requests=[
            Request(id="a", observed_arrival_us=0),
            Request(id="b", observed_arrival_us=86_400_000_000),
        ]
    )
    units = units_from_data(data, "window", window_us=1)
    assert [u.id for u in units] == ["window:0:1", "window:86400000000:86400000001"]


def test_half_open_windows_match_brute_force():
    rng = Random(422)
    for _ in range(48):
        width, stride = rng.randrange(1, 11), rng.randrange(1, 11)
        times = {str(i): rng.randint(-10, 13) for i in range(15)}
        data = CorpusData(requests=[Request(id=k, observed_arrival_us=v) for k, v in times.items()])
        expected = {}
        for start in range(min(times.values()), max(times.values()) + 1, stride):
            members = {k for k, t in times.items() if start <= t < start + width}
            if members:
                expected[f"window:{start}:{start + width}"] = members
        units = units_from_data(data, "window", window_us=width, stride_us=stride)
        assert {u.id: {r["id"] for r in u.records} for u in units} == expected


def test_bad_stratification_is_isolated_from_other_points(tmp_path, flat):
    points = [
        {"sampling_method": "stratified"},
        {},
        {
            "sampling_method": "stratified",
            "stratification": {"field": "source", "quotas": {"d": True}},
        },
    ]
    result = family(flat, points, tmp_path / "out")
    assert [p["result"]["status"] for p in result["points"]] == [
        "invalid_spec",
        "satisfied",
        "invalid_spec",
    ]


@pytest.mark.parametrize("value", [True, 1.0, -1])
def test_stratified_requires_integer_quotas(value):
    unit = SamplingUnit("a", [{"id": "a", "source": "d"}])
    result = stratified_sample([unit], TargetSpec(1), field="source", quotas={"d": value})
    assert result.status == "invalid_spec"


def test_mutated_spec_cannot_enable_replacement():
    units = [SamplingUnit("a", [{"id": "a"}])]
    spec = TargetSpec(2)
    spec.with_replacement = "false"
    assert validate_selection(units, {"a": 2}, spec).status == "invalid_spec"
    assert random_sample(units, spec).status == "invalid_spec"
    assert solve(units, spec).status == "invalid_spec"

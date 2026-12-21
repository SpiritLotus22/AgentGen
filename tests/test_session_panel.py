"""Independent finite-population and release-clock checks for agentgen panel."""

import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from random import Random

import pytest

from agentgen.api import Behavior, Corpus, CorpusData, compile_sessions, replay
from agentgen.cli import main
from agentgen.errors import AgentGenError
from agentgen.panel_report import panel_report, reference_clock
from agentgen.schema import Edge, Event, Request, Session, Turn
from agentgen.session_panel import select_sessions


def dataset(n=4):
    data = CorpusData()
    for i in range(n):
        s = f"sensitive-{i}"
        a, b, c, d = [s + x for x in "abcd"]
        first, second = s + "first", s + "second"
        data.sessions.append(Session(id=s, turn_ids=[first, second]))
        data.turns.extend(
            [
                Turn(
                    id=first,
                    session_id=s,
                    event_ids=[a],
                    root_ids=[a],
                    sink_ids=[a],
                    think_time_us=7 + i,
                ),
                Turn(id=second, session_id=s, event_ids=[b, c, d], root_ids=[b, c], sink_ids=[d]),
            ]
        )
        for k, t in ((a, first), (d, second)):
            data.requests.append(
                Request(
                    id=k,
                    event_id=k,
                    session_id=s,
                    turn_id=t,
                    input_length=100 * i + 1,
                    output_length=0 if k == a else 3,
                )
            )
            data.events.append(
                Event(
                    id=k,
                    type="llm_request",
                    session_id=s,
                    turn_id=t,
                    request_id=k,
                    observed_duration_us=90909090,
                )
            )
        for k, delay in [(b, i), (c, i + 5)]:
            data.events.append(
                Event(
                    id=k,
                    type="external_tool",
                    session_id=s,
                    turn_id=second,
                    external_duration_us=delay,
                )
            )
            data.edges.append(Edge(src=k, dst=d, delay_us=1))
    return data


def test_selection_and_audit():
    base = compile_sessions(dataset())
    with pytest.raises(AgentGenError) as err:
        select_sessions(base, context_limit=201)
    assert err.value.status == "violated"
    assert err.value.details == {"sessions": 2, "requests": 4}
    ok = select_sessions(base, context_limit=204, on_overflow="exclude_session")
    assert ok.selection()["excluded_requests"] == 2
    assert len(ok.plan.sessions) == 3
    with pytest.raises(AgentGenError) as err:
        select_sessions(base, context_limit=204, on_overflow="exclude_session", count=4)
    assert err.value.status == "infeasible" and err.value.details["available"] == 3
    with pytest.raises(AgentGenError, match="duplicate"):
        select_sessions(replace(base, sessions=base.sessions * 2))
    a = select_sessions(base, count=2, seed=12)
    b = select_sessions(base, count=2, seed=12, offset=2)
    assert a.plan.sessions + b.plan.sessions == select_sessions(base, seed=12).plan.sessions
    assert a.session_key != b.session_key
    assert a == select_sessions(replace(base, sessions=base.sessions[::-1]), count=2, seed=12)
    assert not set(a.plan.sessions).intersection(b.plan.sessions)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seed": -1},
        {"offset": True},
        {"count": 0},
        {"count": 1.5},
        {"on_overflow": "ignore"},
        {"context_limit": False},
    ],
)
def test_selection_rejects_ambiguous_arguments(kwargs):
    with pytest.raises(AgentGenError):
        select_sessions(compile_sessions(dataset(1)), **kwargs)


def test_scale_join_and_unchanged_service():
    data = dataset(1)
    base = compile_sessions(data)
    panel = select_sessions(base)
    case = panel.case(Behavior(tool_lanes=1), tool_scale=0.5, think_scale="1/2")
    a, b, c, d = case.plan.sessions[0].events
    assert (b.wait_us, c.wait_us) == (0, 3)
    assert b.parents == ((0, 4),)
    assert c.parents == ((0, 4), (1, 0))
    assert d.parents == ((1, 1), (2, 1))
    assert a.wait_us == 0
    assert case.report()["changed_tools"] == 1 and case.changed_transitions == 1
    assert case.report()["think_scale"] == "1/2"
    assert case.report()["session_key"] == panel.case().session_key
    assert base.sessions[0].events[2].parents == ((0, 7),)
    # 10us injected + 4us between turns + 3us tool + 1us edge + 10us injected.
    clock = reference_clock(case.plan, [0], 10)
    assert clock["last_finish_us"] == 28 and clock["requests"] == 2
    assert clock["ready_gap_us"]["p50"] == 18
    assert reference_clock(base, [0], 10)["last_finish_us"] == 33
    assert panel.case(tool_scale=0).plan.sessions[0].events[2].wait_us == 0
    assert case.plan.sessions[0].events[2].wait_source == "synthetic"


def test_clock_against_reference_with_nonuniform_starts():
    data = dataset(9)
    panel = select_sessions(compile_sessions(data), seed=77)
    rng = Random(11)
    for _ in range(20):
        num, den = rng.randrange(20), rng.randrange(1, 10)
        service = rng.randrange(1000000)
        starts = [rng.randrange(20_000_000) for _ in data.sessions]
        scaled = panel.case(tool_scale=Fraction(num, den), think_scale=Fraction(num, den))

        # Independent oracle uses exact integer remainder and the existing reference replay.
        def transform(v, n=num, d=den):
            q, r = divmod(v * n, d)
            return q + int(2 * r >= d)

        changed = data.model_copy(deep=True)
        for t in changed.turns:
            if t.think_time_us is not None:
                t.think_time_us = transform(t.think_time_us)
        for e in changed.events:
            if e.type == "external_tool":
                e.external_duration_us = transform(e.external_duration_us)
        anchors = {g.id: t for g, t in zip(panel.plan.sessions, starts, strict=True)}
        ref = replay(changed, anchors, {r.event_id: service for r in data.requests})
        actual = reference_clock(scaled.plan, starts, service)
        ready = sorted(e.start_us for e in ref.events if e.request_id)
        assert actual["last_finish_us"] == max(e.finish_us for e in ref.events)
        assert actual["peak_requests_10s"] == max(
            sum(t - 10000000 < x <= t for x in ready) for t in ready
        )


def test_clock_window_is_left_open():
    base = compile_sessions(dataset(1))
    # 7us think + 5us longest tool + 1us edge.
    assert reference_clock(base, [0], 9999987)["peak_requests_10s"] == 1
    assert reference_clock(base, [0], 9999986)["peak_requests_10s"] == 2
    with pytest.raises(AgentGenError):
        reference_clock(base, [2**63 - 1], 1)


@pytest.mark.parametrize(
    "k", [-1, True, "4/0", "no", "1e999999999", float("nan"), float("inf"), 10**23]
)
def test_malformed_or_overflowing_scale(k):
    with pytest.raises(AgentGenError):
        select_sessions(compile_sessions(dataset())).case(tool_scale=k)


def test_panel_cli_roundtrip_and_privacy(tmp_path, capsys):
    corpus = Corpus.write(tmp_path / "corpus", dataset())
    config = {
        "seed": 12,
        "count": 3,
        "reference": {"sessions_per_second": 2, "service_us": 100, "seed": 4},
        "cases": {"slow": {"tool_scale": 10}, "fixed": {"behavior": {"think_us": 100}}},
    }
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(config))
    fig = tmp_path / "plan.png"
    args = ["panel", str(corpus.path), str(path), "--figure", str(fig)]
    assert main(args + ["--summary"]) == 0
    summary = json.loads(capsys.readouterr().out)
    report = panel_report(corpus, config)
    assert json.loads((tmp_path / "plan.png.json").read_text()) == report
    assert report["semantic_hash"] == summary["semantic_hash"]
    assert fig.read_bytes().startswith(b"\x89PNG")
    assert "sensitive-" not in json.dumps(report)
    assert report["source"]["isl"] == {"count": 8, "p50": 101, "p90": 301, "p99": 301}
    assert len({v["reference"]["session_starts_sha256"] for v in report["cases"].values()}) == 1
    assert report["cases"]["selected"]["repeated_pages"] is None
    assert main(args) == 2
    assert "message" in json.loads(capsys.readouterr().out)
    assert (
        main(["panel", str(corpus.path), str(path), "--figure", str(corpus.path / "plot.png")]) == 2
    )
    assert not (corpus.path / "plot.png").exists()


def test_no_implicit_combination_of_absolute_and_proportional_controls(tmp_path):
    c = Corpus.write(tmp_path / "corpus", dataset(1))
    for cfg in [
        {"cases": {"same": {"tool_scale": 2, "behavior": {"tool_us": 1}}}},
        {"cases": {"selected": {}}},
        {"cases": {"x": {"unknown": 1}}},
        {"cases": {"x": {"think_scale": 2, "behavior": {"think_us": 0}}}},
        {"reference": {"sessions_per_second": 0, "service_us": 100, "seed": 2}},
        {"cases": {"typo": {"tool_scale": True}}},
    ]:
        with pytest.raises(ValueError):
            panel_report(c, cfg)


def test_scaled_view_cannot_be_reused_as_source():
    panel = select_sessions(compile_sessions(dataset()))
    case = panel.case(tool_scale="0.10")
    assert case.plan.summary()["tool_scale"] == "1/10"
    with pytest.raises(AgentGenError, match="before applying"):
        select_sessions(case.plan)
    with pytest.raises(AgentGenError, match="unmodified"):
        case.plan.vary(Behavior(tool_us=1))
    assert panel.case().plan == panel.plan


def test_exact_gap_on_ties_and_support_differences():
    from agentgen.panel_report import _cdf_gap

    assert _cdf_gap([], [1]) is None
    assert _cdf_gap([4, 1, 4, 9], [4, 4]) == {
        "distance": 0.25,
        "at": 1,
        "selected_minus_source": -0.25,
    }
    rng = Random(883)
    for _ in range(100):
        before = [rng.randrange(20) for _ in range(rng.randrange(1, 50))]
        after = [rng.randrange(20) for _ in range(rng.randrange(1, 50))]
        differences = {
            x: Fraction(sum(z <= x for z in after), len(after))
            - Fraction(sum(z <= x for z in before), len(before))
            for x in sorted(set(before + after))
        }
        first = max(differences, key=lambda x, d=differences: abs(d[x]))
        gap = _cdf_gap(before, after)
        assert gap["at"] == first
        assert gap["distance"] == float(abs(differences[first]))
        assert gap["selected_minus_source"] == float(differences[first])


def test_offline_panel_demo(tmp_path):
    import runpy

    demo = Path(__file__).resolve().parents[1] / "examples" / "panel.py"
    runpy.run_path(str(demo))["main"](tmp_path)
    [report_path] = tmp_path.glob("panel-*/panel.png.json")
    report = json.loads(report_path.read_text())
    assert report["source"]["sessions"] == 64
    assert report["cases"]["selected"]["sessions"] == 48
    assert report["cases"]["selected"]["requests"] == 168
    assert report["cases"]["selected"]["reference"]["peak_requests_10s"] == 39
    assert report["cases"]["serial"]["reference"]["peak_requests_10s"] == 38


@pytest.mark.parametrize("fmt", ["svg", "pdf"])
def test_render_formats_and_sidecar_collision(tmp_path, fmt):
    c = Corpus.write(tmp_path / "corpus", dataset(3))
    fig = tmp_path / f"sample.{fmt}"
    block = tmp_path / f"x.{fmt}"
    reserved = Path(str(block) + ".json")
    reserved.write_text("keep")
    with pytest.raises(AgentGenError):
        panel_report(c, {}, figure=block)
    assert not block.exists() and reserved.read_text() == "keep"
    report = panel_report(c, {}, figure=fig)
    assert report["cdf_gaps"]["isl"]["distance"] == 0
    assert json.loads(Path(str(fig) + ".json").read_text()) == report
    assert fig.read_bytes().startswith(b"%PDF" if fmt == "pdf" else b"<?xml")


def test_matching_draw_uses_first_passing_seed_and_reports_exhaustion():
    from agentgen.panel_report import choose_panel

    base = compile_sessions(dataset(4))
    # Draw two of ISL = 1,101,201,301. Enforce exact P99 301 and CDF gap <= 1/4.
    # The companion to 301 must be either 1 or 101.
    seed = 20
    cfg = {
        "seed": seed,
        "count": 2,
        "match": {
            "budget": 256,
            "max_cdf_gap": {"isl": 0.25},
            "max_p99_relative_error": {"isl": 0},
        },
    }
    expected = None
    for k in range(seed, seed + 256):
        drawn = select_sessions(base, count=2, seed=k)
        lengths = sorted(g.events[0].input_length for g in drawn.plan.sessions)
        if lengths in ([1, 301], [101, 301]):
            expected = k
            break
    assert expected is not None
    panel, log = choose_panel(base, cfg)
    assert panel.seed == expected and log["attempts"] == expected - seed + 1
    assert log["last_checks"][0]["observed"] == 0.25
    assert log["last_checks"][1]["observed"] == 0
    cfg["match"]["max_cdf_gap"]["isl"] = 0.24999999999999997
    cfg["match"]["budget"] = 11
    with pytest.raises(AgentGenError) as err:
        choose_panel(base, cfg)
    assert err.value.status == "search_exhausted"
    assert err.value.details["attempts"] == 11
    assert err.value.details["failed_by_check"]["cdf_gap.isl"] == 11


def test_matching_rejects_invalid_targets_and_undefined_denominators():
    from agentgen.panel_report import choose_panel

    data = dataset(3)
    for r in data.requests:
        r.output_length = 0
    base = compile_sessions(data)
    cfg = {"seed": 10, "count": 2, "match": {"budget": 2, "max_p99_relative_error": {"osl": 0.1}}}
    with pytest.raises(AgentGenError) as err:
        choose_panel(base, cfg)
    assert err.value.status == "unavailable"
    for opt in (
        {"budget": 1},
        {"budget": 2, "max_cdf_gap": {"foo": 0.01}},
        {"budget": 1, "max_cdf_gap": {"isl": 1.1}},
        {"budget": 2, "max_p99_relative_error": {"isl": -0.1}},
    ):
        with pytest.raises(ValueError):
            choose_panel(base, {**cfg, "match": opt})
    for change in ({"count": None}, {"offset": 1}, {"seed": None}):
        with pytest.raises(AgentGenError):
            choose_panel(base, {**cfg, **change})


def test_matching_does_not_publish_a_failed_draw(tmp_path, capsys):
    c = Corpus.write(tmp_path / "corpus", dataset(5))
    config = {"seed": 0, "count": 1, "match": {"budget": 2, "max_cdf_gap": {"isl": 0}}}
    path = tmp_path / "match.json"
    path.write_text(json.dumps(config))
    dest = tmp_path / "unused.png"
    assert main(["panel", str(c.path), str(path), "--figure", str(dest)]) != 0
    message = json.loads(capsys.readouterr().out)
    assert message["status"] == "search_exhausted"
    assert not dest.exists() and not Path(str(dest) + ".json").exists()
    config["count"] = 5
    report = panel_report(c, config)
    assert report["selection"]["seed"] == 0
    assert report["search"]["attempts"] == 1 and not report["search"]["failed_by_check"]

"""Build real document forks, then vary only the order on the first layout."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import accumulate
from pathlib import Path

from document_sweep import FORK_METHOD, build_trace, compose, inputs, select_documents
from pydantic import Field, StrictInt, model_validator

from agentgen.api import PrefixControl, control_prefix, read_token_trace
from agentgen.errors import AgentGenError
from agentgen.prefix_control import Interval
from agentgen.schema import Model


class Layout(Model):
    name: str
    depth_tokens: StrictInt = Field(gt=0)
    tolerance_tokens: StrictInt = Field(ge=0)
    branch_counts: list[StrictInt] = Field(min_length=2)

    @property
    def bounds(self):
        return (
            max(0, self.depth_tokens - self.tolerance_tokens),
            self.depth_tokens + self.tolerance_tokens,
        )


class Schedule(Model):
    name: str
    mean_reuse_distance: Interval | None = None
    within_window_fraction: Interval | None = None
    reverse_within_window_fraction: Interval | None = None


class Experiment(Model):
    documents: StrictInt = Field(gt=0)
    anchor_tokens: StrictInt
    prefix_tokens: StrictInt
    within_us: StrictInt
    page_size: StrictInt
    capacity_pages: StrictInt
    candidate_budget: StrictInt
    layouts: list[Layout] = Field(min_length=1)
    schedules: list[Schedule] = Field(default_factory=list)

    @model_validator(mode="after")
    def paired(self):
        names = [item.name for item in self.layouts + self.schedules]
        if len(names) != len(set(names)):
            raise ValueError("duplicate point name")
        for item in self.layouts:
            if min(item.branch_counts) < 1 or sum(item.branch_counts) != sum(
                self.layouts[0].branch_counts
            ):
                raise ValueError("use positive branch counts with identical totals")
            if not self.anchor_tokens <= item.depth_tokens < self.prefix_tokens:
                raise ValueError("depth must fall between anchor and prefix")
        return self


def plan_fork(tok, records, layout):
    """Rank whole paragraph boundaries, then distinguish branches by actual next ID."""
    passages = [r["context"] for r in records]
    approx = list(accumulate(len(tok.encode(s + "\n\n")) for s in passages))
    low, high = layout.bounds
    candidates = range(1, len(passages) - len(layout.branch_counts) + 1)
    for head in sorted(candidates, key=lambda i: abs(approx[i - 1] - layout.depth_tokens)):
        common = "\n\n".join(passages[:head]) + "\n\n"
        prefix = tok.encode(common).ids
        if not low <= len(prefix) <= high:
            continue
        seen, offsets = set(), []
        for offset, paragraph in enumerate(passages[head:]):
            ids = tok.encode(common + paragraph).ids
            if ids[: len(prefix)] != prefix or len(ids) == len(prefix) or ids[len(prefix)] in seen:
                continue
            offsets.extend([offset] * layout.branch_counts[len(seen)])
            seen.add(ids[len(prefix)])
            if len(seen) == len(layout.branch_counts):
                return head, offsets
    raise AgentGenError(
        "no retained head with distinct tail starts",
        status="search_exhausted",
        details={"layout": layout.name, "passages": len(records)},
    )


def controls(spec, layout, seed, schedule=None):
    values = spec.model_dump(exclude={"documents", "layouts", "schedules"})
    if schedule:
        values.update(schedule.model_dump(exclude={"name"}))
    return PrefixControl(
        **values,
        seed=seed,
        branch_depth_tokens=layout.bounds,
        fanout=len(layout.branch_counts),
        hot_counts=sorted(layout.branch_counts * spec.documents, reverse=True),
    )


def check_layout(path, spec, layout):
    """Require one distinct anchor per document and the requested counts in each."""
    _, rows = read_token_trace(path)
    anchors = defaultdict(set)
    keys = defaultdict(Counter)
    for row in rows:
        group = row["group_id"]
        anchors[group].add(tuple(row["input_ids"][: spec.anchor_tokens]))
        keys[group][tuple(row["input_ids"][: spec.prefix_tokens])] += 1
    if (
        None in anchors
        or len(anchors) != spec.documents
        or any(len(group) != 1 for group in anchors.values())
        or len(set().union(*anchors.values())) != spec.documents
        or any(sorted(counts.values()) != sorted(layout.branch_counts) for counts in keys.values())
    ):
        raise AgentGenError(
            "materialized document groups or branch counts differ",
            status="search_exhausted",
            details={"layout": layout.name},
        )


def run(output, config, seed):
    output = Path(output)
    spec = Experiment.model_validate(config)
    first = spec.layouts[0]
    plans = [(layout, None) for layout in spec.layouts] + [(first, s) for s in spec.schedules]
    targets = [controls(spec, layout, seed, s) for layout, s in plans]
    if output.exists():
        raise AgentGenError("output exists, use a new directory")
    raw, source, tok = inputs()
    groups, population = select_documents(raw, seed, spec.documents, sum(first.branch_counts))
    output.mkdir(parents=True)
    report = {
        "method": FORK_METHOD,
        "seed": seed,
        "population": population,
        "config": config,
        "source_sha256": source.checksum,
        "source_revision": source.revision,
        "tokenizer": tok.manifest,
        "points": [],
    }
    baseline = None
    for index, ((layout, schedule), target) in enumerate(zip(plans, targets, strict=True)):
        name = (schedule or layout).name
        folder = output / f"point-{index:02d}"
        data_dir = output / "point-00" if schedule else folder
        try:
            if schedule is None:
                layouts = [plan_fork(tok, records, layout) for records, _ in groups]
                data = compose(source, groups, layouts=layouts)
                trace = build_trace(folder, data, tok, seed, FORK_METHOD)
                check_layout(folder / "tokens", spec, layout)
                if index == 0:
                    baseline = trace
            else:
                if baseline is None:
                    raise AgentGenError("missing baseline trace", status="unavailable")
                trace = baseline
            control = control_prefix(data_dir / "tokens", target, folder / "control")
            paired = (
                baseline is not None
                and trace["paired_fields_hash"] == baseline["paired_fields_hash"]
            )
            status = control["status"]
            if status == "proven_infeasible":
                # Only the fixed trace is ruled out. Other text layouts may work.
                status = "search_exhausted"
            if not paired:
                status = "violated" if baseline is not None else "unavailable"
            result = {"status": status, "paired": paired, "trace": trace, "control": control}
        except AgentGenError as error:
            result = error.as_dict()
        report["points"].append(
            {"name": name, "directory": folder.name, "data": data_dir.name, **result}
        )
        print(name, result["status"], flush=True)
    errors = [p["status"] for p in report["points"] if p["status"] != "satisfied"]
    report["status"] = "violated" if "violated" in errors else next(iter(errors), "satisfied")
    (output / "experiment.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/radix/document-forks.json"))
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args()
    try:
        experiment = run(args.output, json.loads(args.config.read_text()), args.seed)
    except (OSError, ValueError) as error:
        print(
            json.dumps(
                error.as_dict()
                if isinstance(error, AgentGenError)
                else {
                    "status": "invalid_spec" if isinstance(error, ValueError) else "unavailable",
                    "message": str(error),
                }
            )
        )
        raise SystemExit(2) from None
    raise SystemExit(0 if experiment["status"] == "satisfied" else 2)

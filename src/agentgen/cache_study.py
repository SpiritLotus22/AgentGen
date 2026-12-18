"""Paired, cold CPU replays on AgentGen and a pinned external SGLang RadixCache."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field, StrictBool, StrictInt, model_serializer, model_validator

from ._bundle import _digest, _publish, _staging, _write_rows
from ._sglang_cpu import SOURCES, VERSION
from .chat_family import _read_chat
from .errors import AgentGenError
from .prefix_control import read_prefix_order
from .radix import _cold_lru, _independent_trace, _page_paths, read_radix_order
from .schema import Model, canonical_json


class CacheCase(Model):
    name: str = Field(min_length=1)
    trace: str = Field(min_length=1)
    order: Literal[
        "scheduled", "grouped", "round_robin", "shuffled", "controlled", "reverse", "chat"
    ] = "scheduled"
    schedule_dir: str | None = Field(default=None, min_length=1)
    artifact: str | None = Field(default=None, min_length=1)
    arm: str | None = Field(default=None, min_length=1)
    write_replies: StrictBool = False

    @model_validator(mode="after")
    def check_order(self):
        if (self.order == "scheduled") != (self.schedule_dir is None):
            raise ValueError("provide schedule_dir only for non-scheduled orders")
        if self.order == "chat":
            if not self.artifact or not self.arm:
                raise ValueError("chat requires the original artifact and an arm")
        elif self.artifact or self.arm or self.write_replies:
            raise ValueError("artifact, arm and reply writes require chat order")
        return self

    @model_serializer(mode="wrap")
    def serialize_case(self, handler):
        # Preserve the exact config and manifest hashes of independent studies.
        result = handler(self)
        if self.order != "chat":
            for field in ("artifact", "arm", "write_replies"):
                result.pop(field, None)
        return result


class CacheStudy(Model):
    cases: list[CacheCase] = Field(min_length=1)
    page_sizes: list[StrictInt] = Field(min_length=1)
    capacities_tokens: list[StrictInt | None] = Field(min_length=1)

    @model_validator(mode="after")
    def check_axes(self):
        names = [c.name for c in self.cases]
        if any(
            len(set(axis)) != len(axis) for axis in (names, self.page_sizes, self.capacities_tokens)
        ):
            raise ValueError("duplicate case name, page size or capacity")
        if min(self.page_sizes) < 1 or any(
            cap is not None and (cap < 0 or any(cap % size for size in self.page_sizes))
            for cap in self.capacities_tokens
        ):
            raise ValueError("nonnegative token budgets must fit whole pages for every page size")
        return self


def _load_case(case):
    extra = {}
    if case.order == "chat":
        source, binding, rows = _read_chat(case.artifact, case.trace, case.schedule_dir, case.arm)
        extra = {
            "family_hash": binding,
            "artifact_manifest_hash": source["artifact_manifest_hash"],
            "write_replies": case.write_replies,
            "history_spans": [[r["prior_prompt_tokens"], r["prior_reply_tokens"]] for r in rows],
        }
    else:
        source, rows = _independent_trace(case.trace)
        if case.order in ("controlled", "reverse"):
            rows = read_prefix_order(case.trace, case.schedule_dir, reverse=case.order == "reverse")
        elif case.order != "scheduled":
            rows = read_radix_order(case.trace, case.schedule_dir, case.order)
    inputs = []
    for row in rows:
        inputs.append(row["input_ids"])
        if case.write_replies:
            # This completes before any other request starts on the serial schedule.
            inputs.append(row["input_ids"] + row["recorded_output_ids"])
    slots = [(r["request_id"], r["start_us"]) for r in rows]
    return {
        **extra,
        "name": case.name,
        "token_trace_hash": source["manifest_hash"],
        "order_sha256": _digest(slots),
        "mode": source["mode"],
        "requests": len(rows),
        "input_tokens": source["total_input_tokens"],
    }, inputs


def _receive(process):
    line = process.stdout.readline()
    if not line:
        raise AgentGenError("SGLang worker exited without a result", status="unavailable")
    try:
        result = json.loads(line)
    except ValueError as exc:
        raise AgentGenError("invalid SGLang worker response", status="unavailable") from exc
    if result.get("status") in ("unavailable", "violated"):
        raise AgentGenError(
            f"SGLang {VERSION} CPU backend failed", status=result["status"], details=result
        )
    return result


@contextmanager
def _worker(python):
    script = Path(__file__).with_name("_sglang_cpu.py")
    with tempfile.TemporaryDirectory(prefix="agentgen-cpu-") as tmp:
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            HIP_VISIBLE_DEVICES="",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            FLASHINFER_WORKSPACE_BASE=tmp,
            XDG_CACHE_HOME=tmp,
            TRITON_CACHE_DIR=tmp,
        )
        try:
            proc = subprocess.Popen(
                [str(python), "-I", "-B", str(script)],
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
            )
        except OSError as exc:
            raise AgentGenError("cannot start SGLang interpreter", status="unavailable") from exc
        with proc:
            try:
                info = _receive(proc)
                if (
                    info.get("status") != "ready"
                    or info.get("version") != VERSION
                    or info.get("source_sha256") != SOURCES
                    or info.get("device") != "cpu"
                ):
                    raise AgentGenError("unexpected cache backend", status="unavailable")
                yield proc, info
                proc.stdin.close()
                if proc.wait() != 0:
                    raise AgentGenError("SGLang worker failed at shutdown", status="unavailable")
            finally:
                if proc.poll() is None:
                    proc.kill()


def _require(ok):
    if not ok:
        raise AgentGenError("cache slot, prefix or eviction accounting mismatch", status="violated")


def _audit_slots(paths, parents, size, capacity, receipt):
    """Replay allocator frees on whole-page identities, independent of radix nodes."""
    slots, pages, children = {}, {}, Counter()
    cursor = matched = freed = requested = 0
    digest = hashlib.sha256()
    _require(len(paths) == len(receipt["events"]))
    offsets = None
    for path, event in zip(paths, receipt["events"], strict=True):
        admitted = path[:capacity]
        hit = next((j for j, node in enumerate(admitted) if node not in slots), len(admitted))
        _require(event["matched"] == hit * size)
        if hit:
            if offsets is None:
                offsets = np.arange(size, dtype="<i8")
            starts = np.array([slots[node] for node in admitted[:hit]], dtype="<i8")
            digest.update((starts[:, None] + offsets).astype("<i8", copy=False).tobytes())
        matched += hit * size
        need = max(0, len(slots) + len(admitted) - hit - capacity) * size
        _require(event["requested_eviction"] == need)
        requested += need
        pinned = set(admitted[:hit])
        released = 0
        for start, count in event["freed"]:
            _require(released < need and start % size == 0 and count > 0 and count % size == 0)
            for slot in range(start + count - size, start - 1, -size):
                node = pages.pop(slot, None)
                _require(node is not None and not children[node] and node not in pinned)
                del slots[node]
                children[parents[node]] -= 1
            released += count
        _require(released >= need)
        freed += released
        for node in admitted[hit:]:
            _require(node not in slots)
            slots[node] = cursor
            pages[cursor] = node
            children[parents[node]] += 1
            cursor += size
        _require(len(slots) <= capacity and event["resident"] == len(slots) * size)
    _require(digest.hexdigest() == receipt["matched_slots_sha256"])
    return matched, freed, requested


def _history(spans, events):
    """Matching positions in a follow-up, without attributing cache ownership."""
    prompt = reply = matched_prompt = matched_reply = 0
    for (p, r), event in zip(spans, events, strict=True):
        hit = event["matched"]
        prompt += p
        reply += r
        matched_prompt += min(p, hit)
        matched_reply += min(r, max(0, hit - p))
    return {
        "prior_prompt_tokens": prompt,
        "prior_reply_tokens": reply,
        "matched_prior_prompt_tokens": matched_prompt,
        "matched_prior_reply_tokens": matched_reply,
    }


def _point(case, inputs, paths, parents, size, cap, receipt):
    _require((receipt["page_size"], receipt["capacity_tokens"]) == (size, cap))
    capacity = cap // size if cap is not None else sum(map(len, paths))
    total = case["input_tokens"]
    all_matches, freed, requested = _audit_slots(paths, parents, size, capacity, receipt)
    stride = 2 if case.get("write_replies") else 1
    events = receipt["events"][::stride]
    matched = all_matches if stride == 1 else sum(e["matched"] for e in events)
    hits, evictions = _cold_lru(paths, parents, range(len(paths)), capacity, measure_stride=stride)
    extra = {}
    if "history_spans" in case:
        extra["history"] = _history(case["history_spans"], events)
        if stride == 2:
            extra["capacity_clipped_writes"] = sum(len(p) > capacity for p in paths[1::2])
            paths = paths[::2]
            inputs = inputs[::2]
    if cap is None:
        _require(freed == evictions == 0 and matched == hits * size)
        # Each distinct page is admitted exactly once, including unscored writes.
        _require(all_matches == (capacity - len(parents) + 1) * size)
    return {
        **extra,
        "case": case["name"],
        "page_size": size,
        "capacity_tokens": cap,
        "capacity_clipped_requests": sum(len(p) > capacity for p in paths),
        "partial_tail_tokens": sum(len(ids) % size for ids in inputs),
        "admitted_tokens": sum(min(len(p), capacity) for p in paths) * size,
        "reference_matched_tokens": hits * size,
        "reference_evicted_tokens": evictions * size,
        "reference_fraction": hits * size / total,
        "sglang_matched_tokens": matched,
        "sglang_fraction": matched / total,
        "sglang_evicted_tokens": freed,
        "sglang_excess_evicted_tokens": freed - requested,
        "difference_tokens": matched - hits * size,
    }


def study_cache(config, destination, *, python=sys.executable):
    """Compare identical inputs and token budgets. The interpreter is a trusted caller choice."""
    spec = CacheStudy.model_validate(config)
    if Path(destination).exists():
        raise AgentGenError("cache study destination already exists")
    cases, points, receipts = [], [], []
    with ExitStack() as stack:
        for index, case in enumerate(spec.cases):
            metadata, inputs = _load_case(case)
            if index == 0:
                proc, info = stack.enter_context(_worker(python))
            cases.append(metadata)
            job = {
                "inputs": inputs,
                "page_sizes": spec.page_sizes,
                "capacities_tokens": spec.capacities_tokens,
            }
            try:
                proc.stdin.write(canonical_json(job) + "\n")
                proc.stdin.flush()
            except BrokenPipeError as exc:
                raise AgentGenError("SGLang worker disconnected", status="unavailable") from exc
            for size in spec.page_sizes:
                paths, parents = _page_paths(inputs, size)
                for cap in spec.capacities_tokens:
                    receipt = _receive(proc)
                    points.append(_point(metadata, inputs, paths, parents, size, cap, receipt))
                    receipts.append({"case": case.name, **receipt})
    policy = "cold serial input-only, pin matched path, admit leading whole pages up to capacity"
    if any(c.write_replies for c in spec.cases):
        policy = (
            "cold serial, pin matched path, admit leading whole pages up to capacity. "
            "With write_replies each scored prompt is followed by an unscored "
            "prompt + recorded reply access at completion. All evictions count."
        )
    path, staging = _staging(destination)
    return _publish(
        path,
        staging,
        {
            "format": "agentgen-cache-study-1",
            "status": "satisfied",
            "config": spec.model_dump(mode="json"),
            "backend": info,
            "cases": cases,
            "points": points,
            "events": _write_rows(staging, "events", receipts),
            "policy": policy,
            "projection": "order only; no wall clock, last-token holdback, decode, model or physical KV pool",
            "runtime_cache_hit": None,
        },
    )

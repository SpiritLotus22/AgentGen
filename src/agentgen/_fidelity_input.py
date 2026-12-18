"""Read bounded, verified populations without inventing arrival times or Token IDs."""

import json
from dataclasses import dataclass
from pathlib import Path

from . import prefix_control, token_trace
from ._bundle import read_manifest
from .arrival import RequestClock
from .artifact import Artifact, resolve_arrival_driver
from .corpus import Corpus
from .errors import AgentGenError
from .exporters import CANONICAL_FORMAT, open_canonical
from .radix import _independent_trace
from .schema import CorpusData, Request


@dataclass
class Population:
    data: CorpusData
    binding: dict
    starts: dict[str, int]
    tokens: dict[str, list[int]]
    fingerprints: list[dict]


def _known_tokenizer(name):
    return isinstance(name, str) and name.strip().lower() not in ("", "unknown")


def _trace(path, order):
    if order is None:
        manifest, rows = _independent_trace(path)
        order_hash = None
    else:
        manifest = read_manifest(path, token_trace.FORMAT)
        rows = prefix_control.read_prefix_order(path, order)
        order_hash = read_manifest(Path(order), prefix_control.FORMAT)["manifest_hash"]
    tokenizer = manifest.get("tokenizer")
    if (
        manifest["mode"] != "real"
        or not isinstance(tokenizer, dict)
        or not _known_tokenizer(tokenizer.get("revision"))
    ):
        raise AgentGenError("fidelity requires a real, versioned Token Trace", status="unavailable")
    requests = []
    for row in rows:
        if type(row.get("output_length")) is not int or row["output_length"] < 0:
            raise AgentGenError("invalid output budget in Token Trace")
        requests.append(
            Request(
                id=row["request_id"],
                dataset_id=row["dataset_id"],
                tokenizer=tokenizer["revision"],
                planned_input_length=row["input_length"],
                planned_output_length=row["output_length"],
                output_length_semantics=row["output_length_semantics"],
            )
        )
    binding = {
        "format": token_trace.FORMAT,
        "hash": manifest["manifest_hash"],
        "order_hash": order_hash,
        "clock": "planned",
        "driver": "request",
        "order": "prefix_control" if order else "start_us,request_id",
        "mode": manifest["mode"],
        "observed_arrivals": None,
    }
    return Population(
        CorpusData(requests=requests),
        binding,
        {r["request_id"]: r["start_us"] for r in rows},
        {r["request_id"]: r["input_ids"] for r in rows},
        [tokenizer],
    )


def _observed(requests):
    clocks = {RequestClock.from_info(r.time_info) for r in requests}
    if len(clocks) != 1 or not next(iter(clocks)).known:
        return {}
    return {r.id: r.observed_arrival_us for r in requests if r.observed_arrival_us is not None}


def complete_inputs(data):
    """Only full, exact sequences in the declared request tokenizer."""
    sequences = {s.id: s for s in data.sequences}
    tokens = {}
    for r in data.requests:
        seq = sequences.get(r.input_sequence_id)
        if seq is None or seq.tokens is None or seq.unknown_tail_length or not seq.length_exact:
            continue
        length = r.planned_input_length if r.planned_input_length is not None else r.input_length
        if length is None or (r.planned_input_length is None and r.input_length_exact is False):
            continue
        if length != len(seq.tokens) or any(t < 0 for t in seq.tokens):
            raise AgentGenError("invalid or inconsistent full input Token IDs")
        if not _known_tokenizer(r.tokenizer) or not _known_tokenizer(seq.tokenizer):
            continue
        if r.tokenizer != seq.tokenizer:
            raise AgentGenError("request and sequence tokenizers disagree")
        if r.input_length_semantics == "full":
            tokens[r.id] = seq.tokens
    return tokens


def load_population(directory, order=None):
    path = Path(directory)
    header = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(header, dict):
        raise AgentGenError("expected a AgentGen manifest")
    kind = header.get("format")
    if kind == token_trace.FORMAT:
        return _trace(path, order)
    if order is not None:
        raise AgentGenError("an order can only be applied to a Token Trace")
    clock = "planned"
    if kind == "agentgen-artifact-1":
        artifact = Artifact(path)
        data = artifact.load()
        manifest = artifact.manifest
        digest = manifest["manifest_hash"]
        starts = manifest["starts"]
        driver = resolve_arrival_driver(manifest.get("plan"))
    elif kind == CANONICAL_FORMAT:
        bundle = open_canonical(path)
        data, starts, driver = bundle.data, bundle.starts, bundle.driver
        digest = bundle.manifest["manifest_hash"]
    else:
        corpus = Corpus(path)
        data = corpus.load()
        digest = corpus.revision
        clock, driver = "observed_arrival", "request"
        starts = _observed(data.requests)
    ids = {r.id for r in data.requests}
    if not ids or len(ids) != len(data.requests):
        raise AgentGenError("fidelity requires nonempty, unique request IDs")
    observed = sum(r.observed_arrival_us is not None for r in data.requests)
    if driver != "request" or not starts or starts.keys() != ids:
        starts = {}
    else:
        data.requests.sort(key=lambda r: (starts[r.id], r.id))

    tokens = complete_inputs(data)
    binding = {
        "format": kind,
        "hash": digest,
        "clock": clock,
        "driver": driver,
        "order": "start_us,request_id" if starts else None,
        "observed_arrivals": observed,
        "clock_domain": (
            data.requests[0].time_info.clock_domain
            if clock == "observed_arrival" and starts
            else None
        ),
    }
    fingerprints = [
        d.metadata["target_tokenizer"] for d in data.datasets if d.metadata.get("target_tokenizer")
    ]
    return Population(data, binding, starts, tokens, fingerprints)

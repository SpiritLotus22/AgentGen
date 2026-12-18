"""Build a deterministic, complete-session WildChat cohort from the pinned row group."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from wildchat_lengths import tokenizer

from agentgen.api import (
    Artifact,
    Corpus,
    CorpusData,
    export_token_trace,
    generate,
    get_adapter,
    tokenize_data,
)
from agentgen.corpus import file_hash
from agentgen.errors import AgentGenError


def prepare(output, seed, sessions, min_turns):
    if output.exists():
        raise AgentGenError("use a new directory")
    if seed < 0 or sessions < 1 or min_turns < 2:
        raise AgentGenError("invalid seed, session count or minimum turns")
    pin = json.loads(Path("configs/datasets/wildchat_source.json").read_text())
    raw = Path(pin["path"])
    if file_hash(raw) != pin["sha256"]:
        raise AgentGenError("WildChat row group digest mismatch")
    counts = pq.read_table(raw, columns=["turn"]).column("turn").to_pylist()
    eligible = [i for i, n in enumerate(counts) if n >= min_turns]
    if len(eligible) < sessions:
        raise AgentGenError(
            "insufficient complete conversations in row group",
            status="proven_infeasible",
            details={"eligible": len(eligible), "requested": sessions},
        )
    selected = set(
        sorted(eligible, key=lambda i: hashlib.sha256(f"{seed}/{i}".encode()).digest())[:sessions]
    )
    tok = tokenizer()
    adapter = get_adapter("wildchat")
    source = adapter.revision(raw, pin["source_revision"])
    source.metadata["target_tokenizer"] = tok.manifest
    data = CorpusData(datasets=[source])
    for i, batch in enumerate(adapter.batches(raw, source)):
        if len(batch.turns) != counts[i] or len(batch.sessions) != 1:
            raise AgentGenError("source and adapter turn counts differ", status="violated")
        if i in selected:
            for field in (
                "sessions",
                "turns",
                "requests",
                "events",
                "sequences",
                "contexts",
                "edges",
            ):
                getattr(data, field).extend(getattr(batch, field))
    if len(data.sessions) != sessions:
        raise AgentGenError("missing session", status="violated")
    output.mkdir(parents=True)
    tokenized, _ = tokenize_data(data, tok)
    corpus = Corpus.write(output / "corpus", tokenized)
    spec = json.loads(Path("configs/radix/wildchat.json").read_text())
    spec["sources"] = [str(corpus.path)]
    spec["target"].update(seed=seed, count=sessions)
    spec["arrival"]["seed"] = seed
    if (
        spec["execution"]["template"] != tok.template_revision
        or spec["execution"]["tokenizer"] != tok.revision
    ):
        raise AgentGenError("unexpected template or tokenizer")
    generated = generate(spec, output / "artifact")
    if generated["status"] != "satisfied":
        raise AgentGenError("session sampling failed", status=generated["status"])
    artifact = Artifact(output / "artifact")
    trace = export_token_trace(artifact, output / "tokens", tokenizer=tok, mode="real")
    result = {
        "status": "satisfied",
        "seed": seed,
        "sessions": sessions,
        "min_turns": min_turns,
        "eligible": len(eligible),
        "excluded_short": len(counts) - len(eligible),
        "unselected_eligible": len(eligible) - sessions,
        "rank": "sha256(utf8(decimal seed + '/' + zero-based row))",
        "selected_rows": sorted(selected),
        "source_revision": source.revision,
        "source_sha256": source.checksum,
        "corpus": corpus.revision,
        "tokenizer": tok.manifest,
        "artifact_hash": artifact.manifest["manifest_hash"],
        "trace_hash": trace["manifest_hash"],
        "requests": len(data.requests),
        "input_tokens": trace["total_input_tokens"],
        "spec": spec,
    }
    (output / "cohort.json").write_text(json.dumps(result, indent=2) + "\n")
    return {k: result[k] for k in ("status", "seed", "sessions", "requests", "input_tokens")}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=20261216)
    p.add_argument("--sessions", type=int, default=32)
    p.add_argument("--min-turns", type=int, default=3)
    try:
        print(json.dumps(prepare(**vars(p.parse_args()))))
    except AgentGenError as exc:
        print(json.dumps(exc.as_dict()))
        raise SystemExit(2) from None

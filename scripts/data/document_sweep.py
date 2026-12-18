"""Paired long QA requests from SQuAD 1.1, with controlled paragraph rotations.

Use the reviewed validation split. The document is an assembly of unique excerpts
in first-appearance order, not the original Wikipedia article or a serving trace.
"""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from agentgen.adapters import get_adapter
from agentgen.adapters.base import derived, observed
from agentgen.api import (
    Artifact,
    Corpus,
    CorpusData,
    LocalTokenizer,
    export_token_trace,
    generate,
    read_token_trace,
    study_radix,
    tokenize_data,
)
from agentgen.corpus import file_hash
from agentgen.errors import AgentGenError
from agentgen.schema import Request, Sequence, canonical_json

METHOD = "squad-document-rotations-v1"
FORK_METHOD = "squad-document-forks-v1"


def digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def inputs():
    specs = json.loads(Path("configs/datasets/text.json").read_text())
    (spec,) = [s for s in specs if s["corpus"] == "data/processed/squad-validation"]
    raw = Path(spec["raw"])
    if file_hash(raw) != spec["sha256"]:
        raise AgentGenError("SQuAD validation checksum mismatch")
    pin = json.loads(Path("configs/datasets/tokenizer.json").read_text())["tokenizer"]
    directory = Path("data/tokenizers") / pin["repository"].split("/")[-1] / pin["revision"]
    for item in pin["files"]:
        path = directory / Path(item["path"]).name
        if file_hash(path) != item["sha256"]:
            raise AgentGenError("tokenizer checksum mismatch")
    tokenizer = LocalTokenizer(directory, revision=pin["repository"] + "@" + pin["revision"])
    source = get_adapter("squad").revision(raw, spec["revision"])
    source.metadata["target_tokenizer"] = tokenizer.manifest
    source.restrictions.append(
        "Derived from SQuAD 1.1 (Rajpurkar, Zhang, Lopyrev and Liang, 2016) / Wikipedia, "
        "CC BY-SA 4.0. Same-title excerpts concatenated and cyclically reordered."
    )
    return raw, source, tokenizer


def select_documents(raw, seed, documents, queries):
    # The pinned 1.8 MB validation file has 48 titles. Validate every row, then
    # select one question per distinct passage without exposing text in reports.
    articles = defaultdict(dict)
    adapter = get_adapter("squad")
    source_rows = 0
    for batch in pq.ParquetFile(raw).iter_batches(batch_size=256):
        for row in batch.to_pylist():
            adapter.pair(row)
            if not row["title"]:
                raise AgentGenError("missing article title")
            articles[row["title"]].setdefault(row["context"], row)
            source_rows += 1
    eligible = [title for title, contexts in articles.items() if len(contexts) >= queries]
    if documents > len(eligible):
        raise AgentGenError(
            "not enough articles with distinct passages",
            status="proven_infeasible",
            details={"eligible": len(eligible), "requested": documents},
        )
    chosen = sorted(eligible, key=lambda title: digest([seed, title]))[:documents]
    groups = []
    for title in chosen:
        first = list(articles[title].values())
        questions = sorted(first, key=lambda row: digest([seed, row["id"]]))[:queries]
        groups.append((first, questions))
    return groups, {
        "source_rows": source_rows,
        "titles": len(articles),
        "eligible_titles": len(eligible),
        "selected_titles": documents,
        "questions_per_title": queries,
        "selection": "first question per passage; SHA256 of JSON [seed,title] and [seed,id]",
    }


def compose(source, groups, repeats=None, *, layouts=None):
    """Use the legacy rotation sweep or freeze a head and rotate only the tail."""
    if (repeats is None) == (layouts is None):
        raise AgentGenError("specify repeats or document layouts")
    if layouts is not None and len(layouts) != len(groups):
        raise AgentGenError("one layout per document required")
    method = METHOD if layouts is None else FORK_METHOD
    adapter = get_adapter("squad")
    data = CorpusData(datasets=[source])
    for j, (records, questions) in enumerate(groups):
        passages = [row["context"] for row in records]
        article = digest([row["id"] for row in records])
        head, offsets = (
            (0, [0 if i <= repeats else i for i in range(len(questions))])
            if layouts is None
            else layouts[j]
        )
        if (
            not 0 <= head < len(passages)
            or len(offsets) != len(questions)
            or any(not 0 <= i < len(passages) - head for i in offsets)
        ):
            raise AgentGenError("invalid head or tail rotation")
        params = {} if layouts is None else {"head_paragraphs": head}
        for i, row in enumerate(questions):
            offset = offsets[i]
            contexts = passages[:head] + passages[head + offset :] + passages[head : head + offset]
            key = row["id"]
            prompt = "\n\n".join(contexts) + "\n\nQuestion: " + row["question"] + "\nAnswer:"
            answer = row["answers"]["text"][0]
            start = (
                sum(len(s) + 2 for s in contexts[: contexts.index(row["context"])])
                + row["answers"]["answer_start"][0]
            )
            if not prompt.startswith(answer, start):
                raise AgentGenError("derived answer span mismatch")
            # Keep the source question identity fixed across arms. Sequence IDs
            # distinguish different content even for the same question.
            req = adapter.identity(source, "request", key)
            identity = (
                [method, article, offset, key]
                if layouts is None
                else [method, article, head, offset, key]
            )
            inp = adapter.identity(source, "sequence", digest(identity))
            out = adapter.identity(source, "sequence", key + ":reference")
            data.sequences.extend(
                [
                    Sequence(
                        id=inp,
                        dataset_id=source.id,
                        source_id=key,
                        representation="text",
                        text=prompt,
                        provenance={
                            "text": derived(
                                key,
                                method,
                                rotation=offset,
                                passage_ids=[r["id"] for r in records],
                                **params,
                            )
                        },
                    ),
                    Sequence(
                        id=out,
                        dataset_id=source.id,
                        source_id=key,
                        representation="text",
                        text=answer,
                        provenance={"text": observed(key)},
                        metadata={"reference_only": True},
                    ),
                ]
            )
            data.requests.append(
                Request(
                    id=req,
                    dataset_id=source.id,
                    source_id=key,
                    group_id=adapter.identity(source, "group", article),
                    input_sequence_id=inp,
                    output_sequence_id=out,
                    task="reading_comprehension",
                    output_length_semantics="reference_answer_tokens",
                    provenance={"group_id": derived(key, "same_title_excerpts_v1")},
                    metadata={
                        "rotation": offset,
                        "answer_start": start,
                        "reference_only": True,
                        **params,
                    },
                )
            )
    return data


def build_trace(root, documents, tok, seed, method):
    data, _ = tokenize_data(documents, tok)
    corpus = Corpus.write(root / "corpus", data)
    spec = {
        "sources": [str(corpus.path)],
        "name": method,
        "sampling_method": "random",
        "target": {
            "count": len(data.requests),
            "count_unit": "request",
            "with_replacement": False,
            "seed": seed,
        },
        "arrival": {"process": "poisson", "driver": "request", "rate": 5, "seed": seed},
        "execution": {
            "profiles": ["content_replay"],
            "tokenizer": tok.revision,
            "output_policy": "live_generation",
        },
    }
    result = generate(spec, root / "artifact")
    if result["status"] != "satisfied":
        raise AgentGenError("document generation failed", status=result["status"])
    artifact = Artifact(root / "artifact")
    export_token_trace(artifact, root / "tokens", tokenizer=tok, mode="real")
    manifest, rows = read_token_trace(root / "tokens")
    paired = digest([{k: v for k, v in row.items() if k != "input_ids"} for row in rows])
    lengths = [r["input_length"] for r in rows]
    return {
        "paired_fields_hash": paired,
        "corpus_revision": corpus.revision,
        "trace_hash": manifest["manifest_hash"],
        "requests": len(rows),
        "input_tokens": sum(lengths),
        "min_isl": min(lengths),
        "max_isl": max(lengths),
        "reference_tokens": sum(r["output_length"] for r in rows),
    }


def point(root, source, tok, groups, repeats, seed):
    metrics = build_trace(root, compose(source, groups, repeats), tok, seed, METHOD)
    study = study_radix(
        root / "tokens",
        root / "orders",
        seed=seed,
        page_size=16,
        capacities=[0, 256, 512, 1024, 4096],
    )
    return {
        **metrics,
        "order_hash": study["manifest_hash"],
        "reusable_tokens": study["reusable_tokens_unbounded"],
        "actual": study["reusable_fraction_unbounded"],
        "reference": {
            name: [r["matched_tokens"] for r in v["reference"]]
            for name, v in study["orders"].items()
        },
        "capacities_pages": study["capacities_pages"],
        "page_size": study["page_size"],
    }


def run(output, *, seed, documents, queries, targets, tolerance):
    if (
        seed < 0
        or documents < 1
        or queries < 1
        or not targets
        or not 0 <= tolerance <= 1
        or any(not 0 <= v <= 1 for v in targets)
        or len(set(targets)) != len(targets)
    ):
        raise AgentGenError("invalid dimensions, target fractions or tolerance")
    output = Path(output)
    if output.exists():
        raise AgentGenError("output exists, use a new directory")
    raw, source, tok = inputs()
    groups, population = select_documents(raw, seed, documents, queries)
    output.mkdir(parents=True)
    report = {
        "method": METHOD,
        "seed": seed,
        "population": population,
        "tokenizer": tok.manifest,
        "source_sha256": source.checksum,
        "source_revision": source.revision,
        "controls": "same ordered question IDs, lengths, reference budgets, groups and microsecond starts",
        "metric": "sum of adjacent LCP in lexicographic token order / all input tokens",
        "interpretation": "derived prompts and synthetic Poisson arrivals, not runtime cache hits",
        "absolute_tolerance": tolerance,
        "points": [],
    }
    baseline = None
    for index, target in enumerate(targets):
        repeats = min(queries - 1, math.floor(target * queries + 0.5))
        name = f"point-{index:02d}"
        metrics = point(output / name, source, tok, groups, repeats, seed)
        if baseline is None:
            baseline = metrics["paired_fields_hash"]
        paired = metrics["paired_fields_hash"] == baseline
        status = "satisfied" if abs(metrics["actual"] - target) <= tolerance else "search_exhausted"
        if not paired:
            status = "violated"
        result = {
            "directory": name,
            "target": target,
            "repeats_per_document": repeats,
            "status": status,
            "controls_equal": paired,
            **metrics,
        }
        report["points"].append(result)
        print(json.dumps(result), flush=True)
    states = {p["status"] for p in report["points"]}
    report["status"] = (
        "violated"
        if "violated" in states
        else ("search_exhausted" if "search_exhausted" in states else "satisfied")
    )
    (output / "experiment.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--documents", type=int, default=3)
    parser.add_argument("--queries", type=int, default=10)
    parser.add_argument("--targets", nargs="+", type=float, default=[0, 0.3, 0.6, 0.9])
    parser.add_argument("--tolerance", type=float, default=0.01)
    try:
        experiment = run(**vars(parser.parse_args()))
    except (OSError, ValueError) as error:
        print(
            json.dumps(
                error.as_dict()
                if isinstance(error, AgentGenError)
                else {"status": "unavailable", "message": str(error)}
            )
        )
        raise SystemExit(2) from None
    raise SystemExit(0 if experiment["status"] == "satisfied" else 2)

"""Paired prompt permutations over observed SQuAD passages, with synthetic retrieval."""

import hashlib
import math
import tempfile
from collections import Counter, defaultdict
from copy import deepcopy
from heapq import nsmallest
from itertools import pairwise, zip_longest
from pathlib import Path
from typing import Literal

from pydantic import Field, StrictInt, model_validator

from ._bundle import _digest, _publish, read_manifest
from ._rag_tree import measure_tree, tree_name, tree_orders
from .artifact import Artifact, resolve_arrival_driver
from .content import LocalTokenizer, tokenize_data
from .errors import AgentGenError
from .radix import _lcp
from .schema import ExecutionProfile, Model, Provenance, Sequence, request_features
from .token_trace import _real_ids, export_token_trace, read_token_trace

FORMAT = "agentgen-rag-family-1"
ARMS = ("gold_first", "hot_first", "shuffled")


class RagFamily(Model):
    top_k: StrictInt = Field(ge=1)
    shared_documents: StrictInt = Field(default=0, ge=0)
    popularity_exponent: float = Field(default=0, strict=True, ge=0)
    system_prompt: str = ""
    seed: StrictInt = Field(default=0, ge=0)
    locality: Literal["original", "clustered", "interleaved"] = "original"
    max_input_tokens: StrictInt | None = Field(default=None, ge=1)
    prefix_trees: list[list[StrictInt]] = Field(default_factory=list)

    @model_validator(mode="after")
    def room_for_gold(self):
        if self.shared_documents >= self.top_k:
            raise ValueError("reserve one slot for the question's own passage")
        if len({tuple(shape) for shape in self.prefix_trees}) != len(self.prefix_trees):
            raise ValueError("prefix_trees must be distinct")
        for shape in self.prefix_trees:
            if not shape or any(
                not 2 <= width <= self.shared_documents - level for level, width in enumerate(shape)
            ):
                raise ValueError(
                    "each fanout needs at least two distinct remaining shared documents"
                )
        if len({math.prod(shape) for shape in self.prefix_trees}) > 1:
            raise ValueError("paired prefix_trees need the same number of leaves")
        return self


def _require(condition, message, *, status="violated"):
    if not condition:
        raise AgentGenError(message, status=status)


def _doc_id(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _extract(data, tokenizer):
    _require(
        len(data.datasets) == 1
        and data.datasets[0].adapter == "squad"
        and data.datasets[0].redistribution_allowed
        and data.datasets[0].metadata.get("target_tokenizer") == tokenizer.manifest,
        "need one redistributable SQuAD dataset with the same tokenizer fingerprint",
        status="unavailable",
    )
    _require(
        data.requests
        and not any((data.sessions, data.turns, data.events, data.edges, data.contexts)),
        "RAG requires independent QA requests",
        status="unavailable",
    )
    seqs = {s.id: s for s in data.sequences}
    documents, questions = {}, {}
    used = set()
    for r in data.requests:
        source = seqs.get(r.input_sequence_id)
        answer = seqs.get(r.output_sequence_id)
        n = r.metadata.get("context_chars")
        offset = r.metadata.get("answer_start")
        _require(
            source
            and answer
            and source.text
            and answer.text
            and type(n) is int
            and n > 0
            and type(offset) is int
            and offset >= 0
            and source.id not in used
            and source.text[:n].startswith(answer.text, offset)
            and source.text[n:].startswith("\n\nQuestion: ")
            and source.text.endswith("\nAnswer:")
            and source.provenance.get("text")
            and source.provenance["text"].method == "squad_context_question_v1"
            and r.dataset_id == data.datasets[0].id,
            "missing original question, unique prompt, or verified answer span",
        )
        used.add(source.id)
        _real_ids(source, tokenizer)
        _real_ids(answer, tokenizer, output=True)
        doc = source.text[:n]
        key = _doc_id(doc)
        documents[key] = doc
        questions[r.id] = (key, source.text[n:])
    return documents, questions


def _orders(spec, gold):
    """Rank distinct passages once. Sample extra passages by a seeded exponential race."""
    docs = sorted(set(gold.values()), key=lambda d: _digest([spec.seed, "rank", d]))
    if len(docs) < spec.top_k:
        raise AgentGenError(
            "top_k exceeds distinct passages",
            status="proven_infeasible",
            details={"available": len(docs), "top_k": spec.top_k},
        )
    ranks = {doc: i + 1 for i, doc in enumerate(docs)}
    common = set(docs[: spec.shared_documents])
    sets = {}
    for rid, doc in gold.items():
        fixed = common | {doc}

        def priority(d, rid=rid):
            # Independent uniforms in (0,1), 52 bits. Log scale avoids raising ranks to large powers.
            u = (int(_digest([spec.seed, "fill", rid, d])[:13], 16) + 0.5) / 2**52
            return math.log(-math.log(u)) + spec.popularity_exponent * math.log(ranks[d]), d

        extra = nsmallest(
            spec.top_k - len(fixed), (d for d in docs if d not in fixed), key=priority
        )
        sets[rid] = sorted(fixed.union(extra))
    counts = Counter(d for group in sets.values() for d in group)
    orders = {k: {} for k in ARMS}
    for rid, group in sets.items():
        hot = sorted(group, key=lambda d: (-counts[d], ranks[d]))
        orders["hot_first"][rid] = hot
        orders["gold_first"][rid] = [gold[rid]] + [d for d in hot if d != gold[rid]]
        orders["shuffled"][rid] = sorted(
            group, key=lambda d, r=rid: _digest([spec.seed, "shuffle", r, d])
        )
    for shape in spec.prefix_trees:
        orders[tree_name(shape)] = tree_orders(
            shape, spec.seed, docs[: spec.shared_documents], orders["hot_first"]
        )
    return orders


def _timing(spec, plan, starts, gold):
    if spec.locality == "original":
        return starts
    arrival = plan.get("arrival", {})
    declared = plan.get("spec", {}).get("arrival", {})
    _require(
        arrival.get("process") == "poisson"
        and declared.get("process", "poisson") == "poisson"
        and not plan.get("spec", {}).get("composition_field")
        and len(set(starts.values())) == len(starts),
        "changing locality needs distinct unconstrained Poisson request slots",
        status="unavailable",
    )
    groups = defaultdict(list)
    for rid in sorted(starts, key=starts.get):
        groups[gold[rid]].append(rid)
    if spec.locality == "interleaved":
        order = [r for turn in zip_longest(*groups.values()) for r in turn if r is not None]
    else:
        order = [rid for group in groups.values() for rid in group]
    if "realized" in arrival:
        arrival["entity_order"] = order
    return dict(zip(order, sorted(starts.values()), strict=True))


def _header(spec):
    return (spec.system_prompt + "\n\n" if spec.system_prompt else "") + "Document:\n"


def _prompt(spec, documents, order, tail):
    return _header(spec) + "\n\nDocument:\n".join(documents[d] for d in order) + tail


def _compose(data, tokenizer, spec, documents, questions, order):
    derived = data.model_copy(deep=True)
    derived.datasets[0].restrictions.append(
        "Adapted from SQuAD 1.1 (Rajpurkar et al., 2016) / Wikipedia, CC BY-SA 4.0. "
        "Additional passages and order are simulated. Reference answers are unchanged."
    )
    inputs = {}
    for r in derived.requests:
        gold, tail = questions[r.id]
        docs = order[r.id]
        original = r.input_sequence_id
        token_source = Provenance(
            state="derived",
            method=FORMAT,
            inputs=[original, *docs],
            limitations=["synthetic retrieval and prompt layout"],
        )
        prompt = _prompt(spec, documents, docs, tail)
        inputs[original] = Sequence(
            id=_digest([original, prompt]),
            dataset_id=r.dataset_id,
            representation="text",
            text=prompt,
            provenance={"text": token_source},
        )
        r.input_sequence_id = inputs[original].id
        r.metadata["rag"] = {
            "gold": gold,
            "documents": docs,
            "gold_chars": r.metadata.pop("context_chars"),
            "answer_start_in_gold": r.metadata.pop("answer_start"),
            "tail_chars": len(tail),
        }
        r.provenance["rag"] = Provenance(
            state="synthetic", method=FORMAT, seed=spec.seed, inputs=docs
        )
    derived.sequences = [inputs.get(s.id, s) for s in derived.sequences]
    result, _ = tokenize_data(derived, tokenizer)
    return result


def _measure(rows, orders, name, spec):
    order = orders[name]
    baseline = orders["gold_first"]
    measured = {
        "total_input_tokens": sum(r["input_length"] for r in rows),
        "max_input_tokens": max(r["input_length"] for r in rows),
        "permuted_requests": sum(order[k] != baseline[k] for k in order),
        "adjacent_lcp_tokens_mean": sum(
            _lcp(a["input_ids"], b["input_ids"]) for a, b in pairwise(rows)
        )
        / (len(rows) - 1)
        if len(rows) > 1
        else None,
    }
    for shape in spec.prefix_trees:
        if name == tree_name(shape):
            measured["tree"] = measure_tree(rows, shape, spec.seed)
    return measured


def _request_signature(data, questions, starts):
    seqs = {s.id: s for s in data.sequences}
    return _digest(
        {
            r.id: [
                *questions[r.id],
                seqs[r.output_sequence_id].text,
                request_features(r)["output_length"],
                starts[r.id],
            ]
            for r in data.requests
        }
    )


def build_rag_family(artifact, config, destination, *, tokenizer: LocalTokenizer):
    """Publish all paired portable Artifacts and real token traces, or publish none."""
    spec = RagFamily.model_validate(config)
    path = Path(destination).absolute()
    if path.exists() or path.is_symlink():
        raise AgentGenError("RAG output already exists")
    tokenizer.require_unmodified_lengths()
    source = artifact if isinstance(artifact, Artifact) else Artifact(artifact)
    base = source.load()
    m = source.manifest
    plan = deepcopy(m["plan"])
    profile = ExecutionProfile.model_validate(m["profile"])
    _require(
        resolve_arrival_driver(plan) == "request"
        and profile.context_policy == "fixed_input"
        and profile.initial_state is None
        and source.validate_targets(base)["status"] == "satisfied",
        "require a satisfied cold-start fixed-input request Artifact",
        status="unavailable",
    )
    docs, questions = _extract(base, tokenizer)
    gold = {rid: q[0] for rid, q in questions.items()}
    orders = _orders(spec, gold)
    starts = _timing(spec, plan, m["starts"], gold)
    signature = _request_signature(base, questions, starts)
    binding = {
        "format": FORMAT,
        "parent_manifest_hash": m["manifest_hash"],
        "config": spec.model_dump(exclude=set() if spec.prefix_trees else {"prefix_trees"}),
        "request_signature": signature,
        "retrieval": "synthetic",
        "runtime_cache_hit": None,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".rag-", dir=path.parent) as tmp:
        staging = Path(tmp) / "bundle"
        arms = {}
        baseline = {}
        for name, order in orders.items():
            root = staging / name
            data = _compose(base, tokenizer, spec, docs, questions, order)
            _require(
                _request_signature(data, questions, starts) == signature,
                "RAG source answers or budgets changed",
            )
            for r in data.requests:
                length = r.actual_input_length
                expected = baseline.setdefault(r.id, length)
                if length != expected or (spec.max_input_tokens and length > spec.max_input_tokens):
                    raise AgentGenError(
                        "input length differs or exceeds budget after full tokenization",
                        status="violated",
                        details={
                            "request_id": r.id,
                            "arm": name,
                            "actual": length,
                            "gold_first": expected,
                            "max_input_tokens": spec.max_input_tokens,
                        },
                    )
            child = Artifact.write(
                root / "artifact",
                data,
                kind="portable",
                profile=profile,
                starts=starts,
                selection=m["selection"],
                plan={**plan, "rag": {**binding, "arm": name}},
            )
            trace = export_token_trace(child, root / "tokens", tokenizer=tokenizer, mode="real")
            _, rows = read_token_trace(root / "tokens")
            arms[name] = {
                "artifact_hash": child.manifest["manifest_hash"],
                "trace_hash": trace["manifest_hash"],
                **_measure(rows, orders, name, spec),
            }
        summary = _summary(orders["gold_first"], starts)
        return _publish(path, staging, {**binding, **summary, "status": "satisfied", "arms": arms})


def _summary(order, starts):
    sorted_sets = [set(order[r]) for r in sorted(starts, key=lambda r: (starts[r], r))]
    counts = Counter(d for docs in sorted_sets for d in docs)
    return {
        "requests": len(order),
        "distinct_documents": len(counts),
        "most_frequent_document_requests": max(counts.values()),
        "common_to_all": len(set.intersection(*sorted_sets)),
        "adjacent_shared_documents_mean": sum(len(a & b) for a, b in pairwise(sorted_sets))
        / (len(order) - 1)
        if len(order) > 1
        else None,
    }


def _recover(data, spec):
    """Every selected passage occurs as gold, so the first arm contains the full pool."""
    seqs = {s.id: s for s in data.sequences}
    documents, questions = {}, {}
    offset = len(_header(spec))
    for r in data.requests:
        raw = seqs[r.input_sequence_id].text
        info = r.metadata["rag"]
        n, m = info["gold_chars"], info["tail_chars"]
        _require(type(n) is int and type(m) is int and n > 0 and m > 0, "invalid RAG spans")
        passage = raw[offset : offset + n]
        answer = seqs[r.output_sequence_id].text
        pos = info["answer_start_in_gold"]
        _require(
            _doc_id(passage) == info["gold"]
            and type(pos) is int
            and pos >= 0
            and answer
            and passage.startswith(answer, pos),
            "RAG answer outside gold passage",
        )
        documents[info["gold"]] = passage
        questions[r.id] = (info["gold"], raw[-m:])
    return documents, questions


def validate_rag_family(directory) -> dict:
    """Check all published arms, including the retrieval rule and text/trace bindings."""
    path = Path(directory)
    m = read_manifest(path, FORMAT)
    try:
        _verify_arms(path, m)
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise AgentGenError("invalid RAG family metadata or missing request") from exc
    return {
        "status": "satisfied",
        "integrity": {"status": "satisfied", "manifest_hash": m["manifest_hash"]},
        "structure": {
            "status": "satisfied",
            "counts": {"requests": m["requests"], "arms": len(m["arms"])},
        },
        "scope": "stored artifacts, retrieval, paired prompts and trace IDs; no source authentication or live execution",
        "arms": m["arms"],
    }


def _verify_arms(path, m):
    spec = RagFamily.model_validate(m["config"])
    names = [*ARMS, *(tree_name(shape) for shape in spec.prefix_trees)]
    _require(
        m["status"] == "satisfied"
        and set(m["arms"]) == set(names)
        and m["retrieval"] == "synthetic"
        and m["runtime_cache_hit"] is None,
        "invalid RAG experiment",
    )
    binding = {
        key: m[key]
        for key in (
            "format",
            "parent_manifest_hash",
            "config",
            "request_signature",
            "retrieval",
            "runtime_cache_hit",
        )
    }
    lengths = {}
    for arm in names:
        root = path / arm
        child = Artifact(root / "artifact")
        data = child.load()
        meta = child.manifest
        trace, rows = read_token_trace(root / "tokens")
        _require(
            meta["plan"]["rag"] == {**binding, "arm": arm}
            and meta["kind"] == "portable"
            and trace["artifact_manifest_hash"] == meta["manifest_hash"]
            and trace["artifact_semantic_hash"] == meta["semantic_hash"]
            and trace["tokenizer"] == data.datasets[0].metadata["target_tokenizer"]
            and trace["mode"] == "real"
            and trace["driver"] == "request"
            and trace["independent_requests"]
            and meta["validation"]["status"] == "satisfied",
            "RAG artifact and trace binding mismatch",
        )
        if arm == "gold_first":
            docs, questions = _recover(data, spec)
            spans = {r.id: r.metadata["rag"]["answer_start_in_gold"] for r in data.requests}
            orders = _orders(spec, {rid: q[0] for rid, q in questions.items()})
            _require(
                all(m[k] == v for k, v in _summary(orders[arm], meta["starts"]).items()),
                "RAG retrieval totals differ",
            )
        order = orders[arm]
        _require(
            _request_signature(data, questions, meta["starts"]) == m["request_signature"],
            "RAG question, timing or answer changed",
        )
        seqs = {s.id: s for s in data.sequences}
        requests = {r.id: r for r in data.requests}
        _require(
            set(requests) == set(questions)
            and [row["request_id"] for row in rows]
            == sorted(requests, key=lambda rid: (meta["starts"][rid], rid)),
            "RAG trace membership differs",
        )
        for row in rows:
            rid = row["request_id"]
            r = requests[rid]
            s = seqs[r.input_sequence_id]
            gold, tail = questions[rid]
            info = r.metadata["rag"]
            _require(
                info["documents"] == order[rid]
                and info["gold"] == gold
                and info["gold_chars"] == len(docs[gold])
                and info["tail_chars"] == len(tail)
                and info["answer_start_in_gold"] == spans[rid]
                and r.provenance["rag"].state == "synthetic"
                and r.provenance["rag"].inputs == order[rid]
                and s.text == _prompt(spec, docs, order[rid], tail)
                and s.tokens == row["input_ids"]
                and row["start_us"] == meta["starts"][rid]
                and row["output_length"] == request_features(r)["output_length"]
                and row["output_length_semantics"] == r.output_length_semantics
                and row["input_length"]
                == lengths.setdefault(rid, r.actual_input_length)
                == r.actual_input_length
                and (not spec.max_input_tokens or row["input_length"] <= spec.max_input_tokens),
                "RAG prompt, document order or length mismatch",
            )
        expected = {
            "artifact_hash": meta["manifest_hash"],
            "trace_hash": trace["manifest_hash"],
            **_measure(rows, orders, arm, spec),
        }
        _require(_digest(expected) == _digest(m["arms"][arm]), "RAG arm summary mismatch")

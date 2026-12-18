"""Counterfactual retrieval: check actual prompts and IDs, not just manifest claims."""

import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from agentgen.api import Artifact, LocalTokenizer, ingest, read_token_trace
from agentgen.cli import main
from agentgen.errors import AgentGenError
from agentgen.schema import ExecutionProfile, canonical_json


@pytest.fixture
def qa(tmp_path):
    return make_qa(tmp_path, ["blue cat", "red dog", "green fish"])


def make_qa(tmp_path, passages):
    words = ["UNK", "blue", "red", "green", "cat", "dog", "fish", "a", "b", "c", "d", "e", "f"]
    tok = Tokenizer(
        models.WordLevel(dict(zip(words, range(len(words)), strict=True)), unk_token="UNK")
    )
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(tmp_path / "tokenizer.json"))
    tokenizer = LocalTokenizer(tmp_path, revision="test-1")
    rows = []
    for i, word in enumerate(passages):
        for j in range(2):
            rows.append(
                {
                    "id": f"qa{i}{j}",
                    "context": word,
                    "question": chr(97 + i * 2 + j),
                    "answers": {"text": [word.split()[1]], "answer_start": [word.index(" ") + 1]},
                }
            )
    source = tmp_path / "source.parquet"
    pq.write_table(pa.Table.from_pylist(rows), source)
    data = ingest(
        "squad", source, tmp_path / "corpus", source_revision="test", tokenizer=tokenizer
    ).load()
    starts = {r.id: i * 10 for i, r in enumerate(data.requests)}
    a = Artifact.write(
        tmp_path / "qa",
        data,
        kind="portable",
        starts=starts,
        plan={"arrival": {"driver": "request", "process": "poisson"}},
        profile=ExecutionProfile(
            profiles=["content_replay"],
            tokenizer=tokenizer.revision,
            output_policy="live_generation",
        ),
    )
    return a, tokenizer, tmp_path / "family"


@pytest.mark.parametrize("locality", ["original", "clustered", "interleaved"])
def test_permutation_preserves_question_answer_budget_and_clock(qa, locality):
    from agentgen.api import build_rag_family, validate_rag_family

    a, tok, dest = qa
    config = {
        "top_k": 2,
        "shared_documents": 1,
        "locality": locality,
        "seed": 13,
        "system_prompt": "Read",
    }
    result = build_rag_family(a, config, dest, tokenizer=tok)
    assert result["requests"] == 6
    assert result["runtime_cache_hit"] is None
    assert validate_rag_family(dest)["status"] == "satisfied"
    original = a.load()
    base = {r.id: r for r in original.requests}
    texts = {s.id: s.text for s in original.sequences}
    signatures = []
    for arm in ("gold_first", "hot_first", "shuffled"):
        artifact = Artifact(dest / arm / "artifact")
        data = artifact.load()
        trace, rows = read_token_trace(dest / arm / "tokens")
        assert trace["artifact_manifest_hash"] == artifact.manifest["manifest_hash"]
        assert sorted(r["start_us"] for r in rows) == [0, 10, 20, 30, 40, 50]
        if locality == "original":
            assert artifact.manifest["starts"] == a.manifest["starts"]
        seqs = {s.id: s for s in data.sequences}
        rr = {r.id: r for r in data.requests}
        signature = []
        golds = []
        for row in rows:
            rid = row["request_id"]
            request = rr[rid]
            prompt = seqs[request.input_sequence_id].text
            assert prompt.startswith("Read\n\n")
            docs = prompt.split("\n\nQuestion: ")[0].split("Document:\n")[1:]
            docs = [d.strip() for d in docs]
            gold, question = texts[base[rid].input_sequence_id].split("\n\nQuestion: ")
            assert prompt.endswith("\n\nQuestion: " + question)
            assert gold in docs and len(set(docs)) == len(docs) == 2
            if arm == "gold_first":
                assert docs[0] == gold
            assert texts[base[rid].output_sequence_id] == seqs[request.output_sequence_id].text
            assert tok.encode(prompt).ids == row["input_ids"]
            assert row["output_length"] == 1
            signature.append((rid, row["start_us"], row["input_length"], sorted(docs)))
            golds.append(gold)
        if locality == "interleaved":
            assert len(set(golds[:3])) == 3
        if locality == "clustered":
            assert golds[::2] == golds[1::2]
        signatures.append(signature)
    assert signatures[0] == signatures[1] == signatures[2]
    assert len(set.intersection(*(set(t[-1]) for t in signatures[0]))) >= 1


def test_insufficient_pool_and_context_budget_do_not_publish(qa):
    from agentgen.api import build_rag_family

    a, tok, dest = qa
    for spec, status in [
        ({"top_k": 4}, "proven_infeasible"),
        ({"top_k": 2, "max_input_tokens": 2}, "violated"),
    ]:
        with pytest.raises(AgentGenError) as error:
            build_rag_family(a, spec, dest, tokenizer=tok)
        assert error.value.status == status
        assert not dest.exists()


def test_length_drift_rejected_even_when_tokenizer_is_consistent(qa, monkeypatch):
    from agentgen.api import build_rag_family

    a, tok, dest = qa
    original = tok.encode

    def encode(text, **kwargs):
        if "Document:\nblue cat" in text and not text.startswith("Document:\nblue cat"):
            text += " blue"
        return original(text, **kwargs)

    monkeypatch.setattr(tok, "encode", encode)
    with pytest.raises(AgentGenError, match="length") as error:
        build_rag_family(a, {"top_k": 3}, dest, tokenizer=tok)
    assert error.value.status == "violated"
    assert not dest.exists()


def test_cli_and_resealed_order_rejected(qa, tmp_path, capsys):
    a, tok, dest = qa
    config = tmp_path / "rag.json"
    config.write_text('{"top_k": 2}')
    assert (
        main(
            [
                "rag-family",
                str(a.path),
                str(config),
                str(dest),
                "--tokenizer-dir",
                str(tmp_path),
                "--tokenizer-revision",
                tok.revision,
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "satisfied" and result["requests"] == 6
    assert main(["validate", str(dest)]) == 0
    capsys.readouterr()
    path = dest / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["arms"]["hot_first"] = manifest["arms"]["gold_first"]
    del manifest["manifest_hash"]
    manifest["manifest_hash"] = hashlib.sha256(canonical_json(manifest).encode()).hexdigest()
    path.write_text(json.dumps(manifest))
    assert main(["validate", str(dest)]) == 2
    assert json.loads(capsys.readouterr().out)["status"] != "satisfied"


def test_top_one_has_no_order_effect_and_rebuild_is_repeatable(qa, tmp_path):
    from agentgen.api import build_rag_family, validate_rag_family

    a, tok, dest = qa
    first = build_rag_family(a, {"top_k": 1}, dest, tokenizer=tok)
    second = build_rag_family(a, {"top_k": 1}, tmp_path / "again", tokenizer=tok)
    assert first == second
    assert all(metrics["permuted_requests"] == 0 for metrics in first["arms"].values())
    files = [(dest / k / "tokens" / "requests.jsonl").read_bytes() for k in first["arms"]]
    assert len(set(files)) == 1
    dest.rename(tmp_path / "moved")
    a.path.rename(tmp_path / "old")
    assert validate_rag_family(tmp_path / "moved")["status"] == "satisfied"


def test_no_relabeling_recorded_arrivals(qa, tmp_path):
    from agentgen.api import build_rag_family

    a, tok, dest = qa
    recorded = Artifact.write(
        tmp_path / "logged",
        a.load(),
        kind="portable",
        starts=a.manifest["starts"],
        profile=ExecutionProfile.model_validate(a.manifest["profile"]),
        plan={"arrival": {"process": "recorded"}},
    )
    with pytest.raises(AgentGenError, match="Poisson"):
        build_rag_family(recorded, {"top_k": 2, "locality": "clustered"}, dest, tokenizer=tok)
    assert not dest.exists()


def test_new_prompt_cannot_discard_hard_source_target(qa, tmp_path):
    from agentgen.api import build_rag_family, generate

    _, tok, dest = qa
    # The fixture's original prompt has the same length on every row.
    from agentgen.api import Corpus

    lengths = {r.actual_input_length for r in Corpus(tmp_path / "corpus").load().requests}
    assert len(lengths) == 1
    spec = {
        "sources": [str(tmp_path / "corpus")],
        "target": {
            "count": 6,
            "constraints": [
                {"feature": "input_length", "estimator": "mean", "target": lengths.pop()}
            ],
        },
        "arrival": {"process": "poisson", "rate": 1},
    }
    assert generate(spec, tmp_path / "limited")["status"] == "satisfied"
    with pytest.raises(AgentGenError) as exc:
        build_rag_family(tmp_path / "limited", {"top_k": 2}, dest, tokenizer=tok)
    assert exc.value.status == "violated"
    assert not dest.exists()


@pytest.mark.parametrize(
    "invalid",
    [
        {"top_k": 0},
        {"top_k": True},
        {"top_k": 2, "shared_documents": 2},
        {"top_k": 3, "popularity_exponent": -1},
    ],
)
def test_rag_rejects_ambiguous_axes(invalid):
    from agentgen.api import RagFamily

    with pytest.raises(ValueError):
        RagFamily(**invalid)


def test_nested_forks_verified_after_tokenization_and_recovery(tmp_path):
    from agentgen.api import build_rag_family, validate_rag_family

    a, tok, dest = make_qa(tmp_path, ["blue cat", "red dog", "green fish", "cat fish", "dog fish"])
    result = build_rag_family(
        a, {"top_k": 5, "shared_documents": 4, "prefix_trees": [[4], [2, 2]]}, dest, tokenizer=tok
    )
    assert validate_rag_family(dest)["structure"]["counts"] == {"requests": 10, "arms": 5}
    flat = result["arms"]["tree_4"]["tree"]
    nested = result["arms"]["tree_2x2"]["tree"]
    assert flat["leaf_assignment_hash"] == nested["leaf_assignment_hash"]
    assert flat["leaf_requests"] == nested["leaf_requests"] == [3, 3, 2, 2]
    assert flat["levels"] == [{"fanout": 4, "fork_depths_tokens": [2]}]
    assert nested["levels"] == [
        {"fanout": 2, "fork_depths_tokens": [2]},
        {"fanout": 2, "fork_depths_tokens": [6, 6]},
    ]
    signatures = []
    for name in ("tree_4", "tree_2x2"):
        _, rows = read_token_trace(dest / name / "tokens")
        signatures.append(
            [(r["request_id"], r["start_us"], r["input_length"], r["output_length"]) for r in rows]
        )
        first = {tuple(r["input_ids"][:3]) for r in rows}
        second = {tuple(r["input_ids"][:7]) for r in rows}
        assert len(first) == (4 if name == "tree_4" else 2)
        assert len(second) == 4
    assert signatures[0] == signatures[1]
    nested["levels"][1]["fork_depths_tokens"][1] = 42
    result.pop("manifest_hash")
    result["manifest_hash"] = hashlib.sha256(canonical_json(result).encode()).hexdigest()
    (dest / "manifest.json").write_text(json.dumps(result))
    with pytest.raises(AgentGenError, match="arm summary"):
        validate_rag_family(dest)


def test_document_fanout_can_collapse_at_first_token(tmp_path):
    from agentgen.api import build_rag_family

    a, tok, dest = make_qa(tmp_path, ["blue cat", "blue fish", "blue dog", "red cat", "red fish"])
    with pytest.raises(AgentGenError, match="requested tree") as exc:
        build_rag_family(
            a, {"top_k": 5, "shared_documents": 4, "prefix_trees": [[4]]}, dest, tokenizer=tok
        )
    assert exc.value.status == "violated"
    assert exc.value.details["actual"] == 2 and not dest.exists()


def test_too_few_requests_for_all_leaves(tmp_path):
    from agentgen.api import build_rag_family

    a, tok, dest = make_qa(tmp_path, ["blue cat", "red dog", "green fish", "cat dog", "fish dog"])
    with pytest.raises(AgentGenError, match="more requested leaves") as exc:
        build_rag_family(
            a, {"top_k": 5, "shared_documents": 4, "prefix_trees": [[4, 3]]}, dest, tokenizer=tok
        )
    assert exc.value.status == "proven_infeasible" and not dest.exists()


@pytest.mark.parametrize(
    "trees", [[[]], [[1]], [[2], [2]], [[True]], [[5]], [[2, 4]], [[3], [2, 2]]]
)
def test_invalid_tree_shapes(trees):
    from pydantic import ValidationError

    from agentgen.api import RagFamily

    with pytest.raises(ValidationError):
        RagFamily(top_k=5, shared_documents=4, prefix_trees=trees)

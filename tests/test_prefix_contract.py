import json
import random
from collections import OrderedDict
from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from agentgen.prefix import (
    lcp_sequences,
    materialize_many,
    materialize_sequence,
    prefix_metrics,
    reference_cache,
    tokenize_sequence,
    validate_block_relations,
)
from agentgen.schema import Block, Sequence, SequenceSpan

CASES = {
    c["id"]: c for c in json.loads(Path("tests/fixtures/reference_cases.json").read_text())["cases"]
}


def symbolic(sid, identities, namespace="n1", size=4, kind="content", tail=0):
    return Sequence(
        id=sid,
        length=len(identities) * size + tail,
        representation="symbolic",
        blocks=[
            Block(identity=str(k), namespace=namespace, token_count=size, hash_kind=kind)
            for k in identities
        ],
        unknown_tail_length=tail,
    )


def test_nonadjacent_prefix_oracle_and_reference_lru():
    case = CASES["prefix_nonadjacent"]
    items = [symbolic(sid, blocks) for sid, blocks in case["sequences"].items()]
    assert lcp_sequences(items[0], items[1])["matching_blocks"] == 2
    assert lcp_sequences(items[0], items[2])["matching_blocks"] == 4
    assert prefix_metrics(items)["best_previous_lcp_tokens"] == [0, 8, 16]
    cache = CASES["reference_cache"]
    result = reference_cache(cache["sequence"])
    assert result["reuse_distance"] == cache["expected"]["reuse_distance_distinct_intervening"]
    for capacity in (1, 2, 3):
        assert (
            result["capacities"][str(capacity)]["hits"]
            == cache["expected"][f"capacity_{capacity}_hits"]
        )
        assert (
            result["capacities"][str(capacity)]["miss_ratio"]
            == cache["expected"][f"capacity_{capacity}_miss_ratio"]
        )


def test_namespace_and_materialization_explicit_unknowns():
    left = symbolic("a", [1, 2, 3], namespace="A", kind="cumulative_prefix")
    right = symbolic("b", [1, 2, 3], namespace="B", kind="cumulative_prefix")
    assert lcp_sequences(left, right)["precision"] == "cross_namespace_unknown"
    output, report = materialize_many([left, right], seed=9, vocab_size=1000)
    assert output["a"] != output["b"]
    assert all(output["a"][i : i + 4] != output["b"][i : i + 4] for i in (0, 4, 8))
    assert output == materialize_many([left, right], seed=9, vocab_size=1000)[0]
    assert report["fine_grained_ground_truth_recovered"] is False
    tail = symbolic("c", [1], tail=2)
    with pytest.raises(ValueError, match="unknown tail"):
        materialize_sequence(tail)
    assert len(materialize_sequence(tail, allow_unknown_tail=True)) == 6
    with pytest.raises(ValueError, match="explicit synthesis"):
        materialize_sequence(Sequence(id="length", length=5))


def test_materialization_detects_collisions_and_invalid_cumulative_identity():
    with pytest.raises(ValueError, match="collision"):
        materialize_many([symbolic("a", ["A"], size=1), symbolic("b", ["B"], size=1)], vocab_size=1)
    with pytest.raises(ValueError, match="inconsistent cumulative"):
        validate_block_relations(
            [
                symbolic("a", ["A", "B"], kind="cumulative_prefix"),
                symbolic("b", ["C", "B"], kind="cumulative_prefix"),
            ]
        )
    mismatch = lcp_sequences(symbolic("a", [1], size=4), symbolic("b", [1], size=8))
    assert mismatch["precision"] == "incompatible_granularity_or_encoding"


def test_content_block_cache_identity_includes_prior_history():
    result = prefix_metrics([symbolic("a", ["A", "X"]), symbolic("b", ["B", "X"])], capacities=[10])
    assert result["working_set_blocks"] == 4
    assert result["reference_cache"]["capacities"]["10"]["hits"] == 0


def test_composite_materialization_and_actual_tokenizer():
    first = Sequence(
        id="a", length=3, tokens=[1, 2, 3], representation="tokens", tokenizer="test-v1"
    )
    second = Sequence(
        id="b",
        length=5,
        parts=[SequenceSpan(sequence_id="a"), SequenceSpan(sequence_id="a", start=1)],
        representation="composite",
    )
    assert materialize_sequence(second, {"a": first, "b": second}) == [1, 2, 3, 2, 3]
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    converted = tokenize_sequence(
        Sequence(id="text", text="hello world", representation="text"),
        tokenizer,
        tokenizer_revision="local-wordlevel-fixture-v1",
    )
    assert converted.tokens == [1, 2]
    assert converted.length == 2
    assert converted.provenance["tokens"].state == "derived"
    with pytest.raises(ValueError, match="matching target tokenizer"):
        materialize_sequence(first, target_tokenizer="different")


def test_reference_cache_randomized_against_independent_lru():
    rng = random.Random(425)
    accesses = [rng.randrange(20) for _ in range(1000)]
    result = reference_cache(accesses, capacities=range(10))
    for capacity in range(10):
        cache = OrderedDict()
        hits = 0
        for key in accesses:
            if key in cache:
                hits += 1
                cache.move_to_end(key)
            else:
                cache[key] = True
                if len(cache) > capacity:
                    cache.popitem(last=False)
        assert result["capacities"][str(capacity)]["hits"] == hits


def test_composite_prefix_metrics_does_not_expand_symbolic_tokens():
    shared = symbolic("shared", ["G"])
    first = symbolic("first", ["A", "B"])
    second = symbolic("second", ["C", "D"])
    left = Sequence(
        id="left",
        length=12,
        representation="composite",
        parts=[SequenceSpan(sequence_id="shared"), SequenceSpan(sequence_id="first")],
    )
    right = Sequence(
        id="right",
        length=12,
        representation="composite",
        parts=[SequenceSpan(sequence_id="shared"), SequenceSpan(sequence_id="second")],
    )
    resolver = {s.id: s for s in [shared, first, second, left, right]}
    metrics = prefix_metrics([left, right], resolver=resolver)
    assert metrics["best_previous_lcp_tokens"] == [0, 4]


def test_materialization_reports_accidental_fine_grained_prefixes():
    sequences = [symbolic(f"s{i}", [f"private-{i}"], size=8) for i in range(30)]
    outputs, report = materialize_many(sequences, vocab_size=16, seed=301)
    assert report["extra_prefix_pair_count"] > 0
    for pair in report["extra_prefix_pairs"]:
        left, right = outputs[pair["left"]], outputs[pair["right"]]
        first_mismatch = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), 8)
        assert pair["known_block_prefix_tokens"] == 0
        assert pair["materialized_prefix_tokens"] == first_mismatch
    assert report["fine_grained_ground_truth_recovered"] is False


def test_inexact_block_length_does_not_cap_unknown_full_prefix():
    left = symbolic("a", ["same"], size=16)
    right = symbolic("b", ["same"], size=16)
    left.length_exact = right.length_exact = False
    result = lcp_sequences(left, right)
    assert result["known_tokens"] == 16
    assert result["upper_bound_tokens"] is None
    assert result["precision"] == "known_block_lower_bound"
    metrics = prefix_metrics([left, right])
    assert metrics["potential_reuse_ratio"] is None
    assert metrics["denominator_tokens"] is None
    assert metrics["known_represented_prefix_reuse_ratio"] == 0.5

"""Independent conversion and provenance boundaries for actual token payloads."""

import json

from tokenizers import Tokenizer, models, pre_tokenizers

from agentgen.content import LocalTokenizer, materialize_inputs, tokenize_data
from agentgen.schema import Block, CorpusData, Provenance, Request, Sequence
from agentgen.validation import validate_data


def local_tokenizer(tmp_path):
    tokenizer = Tokenizer(
        models.WordLevel(
            {"[UNK]": 0, "user": 1, "hello": 2, "assistant": 3, "world": 4}, unk_token="[UNK]"
        )
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "chat_template": "{% for m in messages %}{{ m.role }} {{ m.content }} {% endfor %}"
                "{% if add_generation_prompt %}assistant{% endif %}"
            }
        )
    )
    return LocalTokenizer(tmp_path, revision="target@1")


def test_retokenization_uses_target_vocabulary_metadata(tmp_path):
    data = CorpusData(
        requests=[
            Request(
                id="r",
                input_sequence_id="i",
                output_sequence_id="o",
                input_length=1,
                output_length=1,
                tokenizer="source@1",
            )
        ],
        sequences=[
            Sequence(
                id="i",
                length=1,
                text="hello",
                tokenizer="source@1",
                vocab_size=2,
                representation="text",
            ),
            Sequence(
                id="o",
                length=1,
                text="world",
                tokenizer="source@1",
                vocab_size=2,
                representation="text",
            ),
        ],
    )
    converted, _ = tokenize_data(data, local_tokenizer(tmp_path))
    assert [s.tokens for s in converted.sequences] == [[2], [4]]
    assert all(s.vocab_size is None or s.vocab_size >= 5 for s in converted.sequences)
    assert validate_data(converted).status == "satisfied"


def test_existing_real_target_tokens_are_not_relabelled_synthetic():
    data = CorpusData(
        requests=[Request(id="r", input_sequence_id="i", input_length=2, tokenizer="target@1")],
        sequences=[
            Sequence(
                id="i",
                length=2,
                tokens=[2, 4],
                tokenizer="target@1",
                vocab_size=5,
                representation="tokens",
                provenance={"tokens": Provenance(state="observed")},
            )
        ],
    )
    converted, _ = materialize_inputs(data, vocab_size=5, tokenizer_revision="target@1")
    assert converted.sequences[0].tokens == [2, 4]
    assert converted.sequences[0].provenance["tokens"].state in {"observed", "derived"}
    assert all(
        converted.requests[0].provenance[field].state in {"observed", "derived"}
        for field in ("planned_input_length", "actual_input_length")
    )
    assert data.sequences[0].provenance["tokens"].state == "observed"


def test_symbolic_materialization_updates_request_tokenizer_consistently():
    data = CorpusData(
        requests=[
            Request(
                id="r", input_sequence_id="i", input_length=4, tokenizer="source@1", output_length=1
            )
        ],
        sequences=[
            Sequence(
                id="i",
                length=4,
                tokenizer="source@1",
                representation="symbolic",
                blocks=[Block(identity="a", namespace="source", token_count=4, scope="global")],
            )
        ],
    )
    converted, _ = materialize_inputs(data, vocab_size=1000, tokenizer_revision="target@1")
    assert converted.requests[0].tokenizer == "target@1"
    assert converted.sequences[0].tokenizer == "target@1"
    assert len(converted.sequences[0].tokens) == 4
    assert validate_data(converted).status == "satisfied"


def test_retokenized_sequence_length_does_not_keep_observed_source_provenance(tmp_path):
    data = CorpusData(
        requests=[
            Request(
                id="r",
                input_sequence_id="i",
                output_sequence_id="o",
                input_length=2,
                output_length=2,
            )
        ],
        sequences=[
            Sequence(
                id=identity,
                length=2,
                text=text,
                representation="text",
                tokenizer="source@1",
                provenance={"length": Provenance(state="observed")},
            )
            for identity, text in [("i", "hello"), ("o", "world")]
        ],
    )
    converted, _ = tokenize_data(data, local_tokenizer(tmp_path))
    assert [sequence.length for sequence in converted.sequences] == [1, 1]
    assert all(sequence.provenance["length"].state == "derived" for sequence in converted.sequences)
    assert [sequence.length for sequence in data.sequences] == [2, 2]

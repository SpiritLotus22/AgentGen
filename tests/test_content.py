import json

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from agentgen.analysis import analyze, corpus_statistics
from agentgen.content import LocalTokenizer, materialize_inputs, tokenize_data
from agentgen.corpus import Corpus
from agentgen.errors import AgentGenError
from agentgen.schema import Block, CorpusData, Provenance, Request, Sequence, SequenceSpan, Session


def test_actual_local_template_conversion_retains_unknown_source_lengths(tmp_path):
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
                "chat_template": "{% for m in messages %}{{ m.role }} {{ m.content }} {% endfor %}{% if add_generation_prompt %}assistant{% endif %}"
            }
        )
    )
    local = LocalTokenizer(tmp_path, revision="fixture@1")
    data = CorpusData(
        requests=[Request(id="r", input_sequence_id="i", output_sequence_id="o")],
        sequences=[
            Sequence(
                id="i", messages=[{"role": "user", "content": "hello"}], representation="messages"
            ),
            Sequence(id="o", text="world", representation="text"),
        ],
    )
    prepared, report = tokenize_data(data, local)
    assert data.requests[0].planned_input_length is None
    request = prepared.requests[0]
    assert request.source_input_length is None and request.input_length is None
    assert (
        request.planned_input_length,
        request.actual_input_length,
        request.planned_output_length,
    ) == (3, 3, 1)
    assert prepared.sequences[0].tokens == [1, 2, 3]
    assert prepared.sequences[1].tokens == [4]
    assert request.provenance["planned_input_length"].state == "derived"
    assert report["tokenizer"]["template_revision"].startswith("sha256:")
    corpus = Corpus.write(tmp_path / "prepared", prepared)
    assert corpus_statistics(corpus)["statistics"]["input_length"]["mean"] == 3
    assert analyze(prepared)["length_semantics"].startswith("planned")


def test_materialize_inputs_preserves_shared_blocks_and_original_data():
    data = CorpusData(
        requests=[
            Request(id=f"r{i}", input_sequence_id=f"i{i}", input_length=4, output_length=1)
            for i in range(2)
        ],
        sequences=[
            Sequence(
                id=f"i{i}",
                length=4,
                representation="symbolic",
                blocks=[
                    Block(
                        identity="shared", namespace="d", token_count=2, scope="global", exact=True
                    ),
                    Block(
                        identity=f"tail{i}",
                        namespace="d",
                        token_count=2,
                        scope="private",
                        exact=True,
                    ),
                ],
            )
            for i in range(2)
        ],
    )
    output, _report = materialize_inputs(
        data, vocab_size=1000, tokenizer_revision="target@1", seed=127
    )
    assert output.sequences[0].tokens[:2] == output.sequences[1].tokens[:2]
    assert all(s.tokens is None for s in data.sequences)
    assert all(len(s.tokens) == 4 for s in output.sequences)
    assert all(s.provenance["tokens"].state == "synthetic" for s in output.sequences)
    again, _ = materialize_inputs(data, vocab_size=1000, tokenizer_revision="target@1", seed=127)
    assert output == again


def test_unknown_messages_template_is_rejected(tmp_path):
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    local = LocalTokenizer(tmp_path, revision="fixture@1")
    with pytest.raises(ValueError, match="chat template"):
        local.apply_chat_template([{"role": "user", "content": "hello"}])


def test_context_growth_and_observed_duration_use_known_pairs():
    data = CorpusData(
        sessions=[Session(id="s", observed_start_us=7, observed_end_us=47), Session(id="unknown")],
        requests=[
            Request(id=f"r{i}", session_id="s", input_length=length, observed_start_us=start)
            for i, (start, length) in enumerate([(10, 10), (20, 15), (30, 12)])
        ],
    )
    report = analyze(data)
    assert report["context_growth"]["statistics"]["mean"] == 1
    duration = report["sessions"]["observed_duration_us"]
    assert duration["mean"] == 40
    assert duration["coverage"] == 0.5
    assert report["sessions"]["turn_count"]["mean"] is None


def completion_tokenizer(tmp_path):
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
                "chat_template": "{% for m in messages %}{{ m.role }} {{ m.content }} {% endfor %}{% if add_generation_prompt %}assistant{% endif %}"
            }
        )
    )
    return LocalTokenizer(tmp_path, revision="target@1")


def test_recorded_output_messages_have_no_generation_prompt(tmp_path):
    data = CorpusData(
        requests=[Request(id="r", input_sequence_id="i", output_sequence_id="o")],
        sequences=[
            Sequence(id="i", messages=[{"role": "user", "content": "hello"}]),
            Sequence(id="o", messages=[{"role": "assistant", "content": "world"}]),
        ],
    )
    output, report = tokenize_data(data, completion_tokenizer(tmp_path))
    assert output.sequences[0].tokens == [1, 2, 3]
    assert output.sequences[1].tokens == [3, 4]
    assert output.requests[0].planned_output_length == 2
    assert report["message_serialization"]["output"] == "chat_template_without_generation_prompt"
    assert (
        output.sequences[1].provenance["tokens"].parameters["serialization"]
        == "chat_template_without_generation_prompt"
    )


def test_messages_sequence_with_both_roles_is_unavailable(tmp_path):
    data = CorpusData(
        requests=[Request(id="r", input_sequence_id="both", output_sequence_id="both")],
        sequences=[Sequence(id="both", messages=[{"role": "assistant", "content": "world"}])],
    )
    with pytest.raises(AgentGenError) as error:
        tokenize_data(data, completion_tokenizer(tmp_path))
    assert error.value.status == "unavailable"
    assert data.sequences[0].tokens is None


def test_text_dual_role_preserves_source_metadata_and_field_provenance(tmp_path):
    source = Provenance(state="observed", source="fixture", method="source-count")
    data = CorpusData(
        requests=[
            Request(
                id="r",
                input_sequence_id="both",
                output_sequence_id="both",
                input_length=2,
                output_length=2,
                tokenizer="source@1",
                metadata={"custom": "request"},
                provenance={"input_length": source, "tokenizer": source},
            )
        ],
        sequences=[
            Sequence(
                id="both",
                length=2,
                text="hello",
                tokenizer="source@1",
                vocab_size=2,
                metadata={"custom": {"keep": True}, "source_length": 99},
                provenance={"length": source, "text": source},
            )
        ],
    )
    before = data.model_dump()
    output, _ = tokenize_data(data, completion_tokenizer(tmp_path))
    sequence, request = output.sequences[0], output.requests[0]
    assert sequence.tokens == [2] and sequence.length == 1 and sequence.vocab_size == 5
    assert (
        sequence.metadata["custom"] == {"keep": True} and sequence.metadata["source_length"] == 99
    )
    previous = sequence.metadata["content_conversion_history"][-1]["source"]
    assert (previous["length"], previous["tokenizer"], previous["vocab_size"]) == (2, "source@1", 2)
    assert previous["provenance"]["length"]["state"] == "observed"
    assert (
        sequence.provenance["text"] == source and sequence.provenance["length"].state == "derived"
    )
    assert request.source_input_length == 2 and request.provenance["source_input_length"] == source
    assert request.metadata["custom"] == "request"
    assert request.metadata["content_conversion_history"][-1]["source"]["tokenizer"] == "source@1"
    assert request.tokenizer == "target@1" and request.planned_input_length == 1
    assert data.model_dump() == before


def test_materializing_real_composite_is_derivation_and_keeps_parent_observation():
    data = CorpusData(
        requests=[Request(id="r", input_sequence_id="assembled", input_length=3)],
        sequences=[
            Sequence(
                id="parent",
                length=2,
                tokens=[1, 2],
                tokenizer="target@1",
                vocab_size=5,
                provenance={"tokens": Provenance(state="observed")},
            ),
            Sequence(
                id="assembled",
                length=3,
                representation="composite",
                parts=[
                    SequenceSpan(sequence_id="parent"),
                    SequenceSpan(sequence_id="parent", start=1),
                ],
            ),
        ],
    )
    output, report = materialize_inputs(data, vocab_size=5, tokenizer_revision="target@1")
    assert output.sequences[1].tokens == [1, 2, 2]
    assert output.sequences[1].provenance["tokens"].state == "derived"
    assert output.sequences[0].provenance["tokens"].state == "observed"
    assert report["provenance"] == "derived"


def test_materialization_rejects_output_tokenizer_conflict_and_synthetic_dual_role():
    data = CorpusData(
        requests=[Request(id="r", input_sequence_id="i", output_sequence_id="o", input_length=2)],
        sequences=[
            Sequence(
                id="i", length=2, blocks=[Block(identity="b", namespace="fixture", token_count=2)]
            ),
            Sequence(id="o", length=1, tokens=[1], tokenizer="source@1"),
        ],
    )
    with pytest.raises(AgentGenError) as error:
        materialize_inputs(data, vocab_size=5, tokenizer_revision="target@1")
    assert error.value.status == "unavailable"
    data.requests[0].output_sequence_id = "i"
    with pytest.raises(AgentGenError) as error:
        materialize_inputs(data, vocab_size=5, tokenizer_revision="target@1")
    assert error.value.status == "unavailable"

"""Text task pairs. No observed service, timeline, generation or conversation implied."""

import hashlib
from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar

import pyarrow.parquet as pq

from agentgen.adapters.base import SourceAdapter, derived, observed
from agentgen.schema import CorpusData, DatasetRevision, Request, Sequence


class _TaskAdapter(SourceAdapter):
    redistribution_allowed = True
    capabilities = ("text", "reference_answer")
    limitations = (
        "Public tasks, not traffic. No arrival times, model outputs or observed token lengths.",
        "The answer is a reference. Its encoded length is not an observed serving OSL.",
    )

    def batches(
        self, path: str | Path, dataset: DatasetRevision, *, limit: int | None = None
    ) -> Iterator[CorpusData]:
        count = 0
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=256, columns=list(self.field_dictionary)
        ):
            data = CorpusData()
            for row in batch.to_pylist():
                if limit is not None and count >= limit:
                    break
                key, prompt, answer, group, metadata = self.pair(row)
                if any(not isinstance(v, str) or not v for v in (key, prompt, answer)):
                    raise ValueError(f"invalid {self.name} pair at row {count}")
                inp = self.identity(dataset, "sequence", key + ":prompt")
                out = self.identity(dataset, "sequence", key + ":reference")
                prov = observed(key) if group is None else derived(key, "squad_context_question_v1")
                data.sequences.extend(
                    [
                        Sequence(
                            id=inp,
                            dataset_id=dataset.id,
                            source_id=key,
                            representation="text",
                            text=prompt,
                            provenance={"text": prov},
                        ),
                        Sequence(
                            id=out,
                            dataset_id=dataset.id,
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
                        id=self.identity(dataset, "request", key),
                        dataset_id=dataset.id,
                        source_id=key,
                        group_id=self.identity(dataset, "group", group) if group else None,
                        input_sequence_id=inp,
                        output_sequence_id=out,
                        task=self.task,
                        output_length_semantics="reference_answer_tokens",
                        provenance={"group_id": derived(key, "exact_context_sha256")}
                        if group
                        else {},
                        metadata={**metadata, "source_row": count, "reference_only": True},
                    )
                )
                count += 1
            if data.requests:
                yield data
            if limit is not None and count >= limit:
                return


class SquadAdapter(_TaskAdapter):
    name = "squad"
    task = "reading_comprehension"
    license = "CC-BY-SA-4.0"
    source_url = "https://huggingface.co/datasets/rajpurkar/squad"
    field_dictionary: ClassVar[dict[str, str]] = {
        "id": "question ID",
        "question": "question text",
        "context": "Wikipedia passage",
        "answers": "first annotated answer used as reference, number of choices retained",
    }
    limitations = (
        *_TaskAdapter.limitations,
        "SQuAD 1.1. Prompt joins context, a question label, the question and an answer label.",
        "Attribution and share-alike apply. Equal passage bytes form a group within the source file.",
    )

    def pair(self, row):
        ctx, q = row["context"], row["question"]
        answers = row["answers"]
        if (
            not isinstance(ctx, str)
            or not ctx
            or not isinstance(q, str)
            or not q
            or not isinstance(answers, dict)
            or not answers.get("text")
            or not answers.get("answer_start")
        ):
            raise ValueError("missing SQuAD 1.1 context, question or reference")
        answer, offset = answers["text"][0], answers["answer_start"][0]
        if (
            not isinstance(answer, str)
            or type(offset) is not int
            or offset < 0
            or len(answers["text"]) != len(answers["answer_start"])
            or not ctx.startswith(answer, offset)
        ):
            raise ValueError("inconsistent SQuAD reference span")
        prompt = ctx + "\n\nQuestion: " + q + "\nAnswer:"
        group = hashlib.sha256(ctx.encode()).hexdigest()
        return (
            row["id"],
            prompt,
            answer,
            group,
            {
                "context_chars": len(ctx),
                "reference_count": len(answers["text"]),
                "answer_start": offset,
            },
        )


class HumanEvalAdapter(_TaskAdapter):
    name = "humaneval"
    task = "code_completion"
    license = "MIT"
    source_url = "https://huggingface.co/datasets/openai/openai_humaneval"
    field_dictionary: ClassVar[dict[str, str]] = {
        "task_id": "problem ID",
        "prompt": "verbatim Python prompt",
        "canonical_solution": "reference completion only, never executed",
    }
    limitations = (
        *_TaskAdapter.limitations,
        "Preserve OpenAI's MIT notice. No test code is loaded or run.",
    )

    def pair(self, row):
        return row["task_id"], row["prompt"], row["canonical_solution"], None, {}

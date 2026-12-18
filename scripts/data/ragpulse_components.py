"""Derived reference counts and dictionary length sums. Never substitute these for ISL."""

import json
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
from agent_cohort import save_once
from complete_sources import EXTRA, RAG, RAGDIR, blob

from agentgen.corpus import Corpus
from agentgen.download import file_sha256

OUT = Path("data/derived/ragpulse-20261216/components.parquet")
FIELDS = {
    "sys_prompt": ("sys_prompt", "sys_prompt_id"),
    "passages": ("passages_ids", "passage_id"),
    "history": ("history", "history_id"),
    "user_input": ("user_input", "user_input_id"),
    "web_search": ("web_search", "web_search_id"),
}


def main():
    entry = json.loads(EXTRA.read_text())["ragpulse"]
    corpus = Corpus(entry["corpus"])
    dataset = next(corpus.rows("datasets"))
    if dataset["checksum"] != entry["sha256"] or dataset["revision"] != RAG["revision"]:
        raise ValueError("unexpected corpus")
    inputs = {}
    for item in RAG["files"]:
        if item["path"].startswith("data/"):
            file = RAGDIR / Path(item["path"]).name
            if blob(file.read_bytes()) != item["blob"]:
                raise ValueError("wrong input file")
            inputs[file.name] = file_sha256(file)
    with duckdb.connect(config={"threads": 1, "memory_limit": "384MB"}) as db:
        db.register("source", corpus.dataset("requests"))
        db.execute("""
            create temp table base as select id as request_id,session_id,
              json_extract(metadata,'$.source_order')::integer as pos,input_length,output_length,
              json_extract(metadata,'$.hash_ids') as refs from source
        """)
        columns = []
        joins = []
        for i, (name, (field, key)) in enumerate(FIELDS.items(), 1):
            # Empty arrays have zero references. Missing dictionary entries
            # invalidate the entire length sum for that field, not the ISL.
            db.execute(
                f"""
                create temp table t{i} as
                select pos, count(*) as n,
                       case when count(token_length)=count(*) then sum(token_length)::bigint end as tokens
                from (select pos,unnest(json_extract(refs,'$.{field}')::bigint[]) as ref from base) r
                left join read_json_auto(?) d on d.{key}=r.ref group by pos
            """,
                [str(RAGDIR / f"{i}_{name}.jsonl")],
            )
            joins.append(f"left join t{i} using(pos)")
            columns.extend(
                [
                    f"coalesce(t{i}.n,0) as {name}_refs",
                    f"if(t{i}.n is null,0,t{i}.tokens) as {name}_ref_tokens",
                ]
            )
        table = db.execute(f"""
            select request_id,session_id,pos as source_order,input_length,output_length,
              {",".join(columns)} from base {" ".join(joins)} order by pos
        """).to_arrow_table()
    if len(table) != entry["requests"]:
        raise ValueError("index size differs")
    table = table.replace_schema_metadata(
        {
            "corpus_revision": corpus.revision,
            "sha256_by_file": json.dumps(inputs, sort_keys=True),
            "method": "sum_referenced_lengths_v1",
        }
    )
    stream = pa.BufferOutputStream()
    pq.write_table(table, stream, compression="zstd")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    save_once(OUT, stream.getvalue().to_pybytes())
    print(
        json.dumps(
            {
                "path": str(OUT),
                "sha256": file_sha256(OUT),
                "corpus_revision": corpus.revision,
                "rows": len(table),
            }
        )
    )


if __name__ == "__main__":
    main()

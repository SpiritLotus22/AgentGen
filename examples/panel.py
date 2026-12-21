"""Run an offline paired Session experiment using synthetic symbolic page histories."""

import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

import yaml

from agentgen.api import CorpusData, CorpusWriter
from agentgen.panel_report import panel_report
from agentgen.prefix_runs import pack
from agentgen.schema import Edge, Event, Request, Sequence, Session, Turn


def synthetic(path):
    data = CorpusData()
    payloads = {}
    blocks = 0
    for number in range(64):
        sid = f"session-{number:02}"
        ids = [f"{sid}-turn-{i}" for i in range(2 + number % 4)]
        data.sessions.append(Session(id=sid, turn_ids=ids))
        common = list(range(32 * (1 + number % 10)))
        start = 100_000 + number * 20_000
        for i, turn in enumerate(ids):
            parent = f"{turn}-call"
            tools = [f"{turn}-tool-{j}" for j in range(1 + (i + number) % 5)]
            ref = {"session_id": sid, "turn_id": turn}
            data.turns.append(
                Turn(
                    id=turn,
                    session_id=sid,
                    index=i,
                    event_ids=[parent, *tools],
                    root_ids=[parent],
                    sink_ids=tools,
                    think_time_us=(number + 1) ** 2 * 30000 if i + 1 < len(ids) else None,
                )
            )
            data.events.append(Event(id=parent, type="llm_request", request_id=parent, **ref))
            # Shared root followed by a growing, session-local symbolic path.
            private = 32 * (i + 1) * (4 + 16 * (number % 6))
            chain = common + list(range(start, start + private))
            blocks += len(chain)
            length = len(chain) * 16 + 1
            data.sequences.append(
                Sequence(
                    id=parent,
                    length=length,
                    representation="symbolic",
                    unknown_tail_length=1,
                    payload_ref=parent,
                )
            )
            payloads[parent] = pack("synthetic-v1", chain)
            data.requests.append(
                Request(
                    id=parent,
                    event_id=parent,
                    input_sequence_id=parent,
                    input_length=length,
                    output_length=8 + (19 * number + 3 * i) % 1000,
                    **ref,
                )
            )
            for j, key in enumerate(tools):
                data.events.append(
                    Event(
                        id=key,
                        type="external_tool",
                        external_duration_us=1000 * (number + j + 1) ** 2,
                        **ref,
                    )
                )
                data.edges.append(Edge(src=parent, dst=key))
    writer = CorpusWriter(
        path, packed_prefix=True, metadata={"prefix_blocks": blocks, "synthetic": True}
    )
    for table in ("sessions", "turns", "events", "requests", "edges"):
        writer.write(table, getattr(data, table))
    writer.write_prefix_runs(data.sequences, payloads)
    return writer.finish()


def main(folder):
    folder.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="panel-", dir=folder))
    corpus = synthetic(run / "corpus")
    settings = yaml.safe_load(Path(__file__).with_suffix(".yaml").read_text())
    out = panel_report(corpus, settings, figure=run / "panel.png")
    cases = out["cases"]
    assert len({r["session_key"] for r in cases.values()}) == 1
    assert len({r["requests"] for r in cases.values()}) == 1
    assert cases["serial"]["max_sibling_tools"] == 1
    assert cases["limited"]["known_pages"] == cases["selected"]["known_pages"]
    assert cases["limited"]["repeated_pages"] < cases["selected"]["repeated_pages"]
    print(
        json.dumps(
            {
                "synthetic": True,
                "output": str(run),
                "selection": out["selection"],
                "requests": cases["selected"]["requests"],
                "cdf_gaps": out["cdf_gaps"],
                "peak_requests_10s": {
                    k: r["reference"]["peak_requests_10s"] for k, r in cases.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    main(parser.parse_args().output)

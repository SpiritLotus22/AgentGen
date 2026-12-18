"""Fetch the reviewed text inputs and tokenizer files, or import them locally."""

import argparse
import json
from pathlib import Path

from agentgen.adapters import ingest
from agentgen.content import LocalTokenizer
from agentgen.download import download, file_sha256

SPECS = Path("configs/datasets/text.json")
SOURCES = {
    "squad": ("rajpurkar/squad", "CC-BY-SA-4.0"),
    "humaneval": ("openai/openai_humaneval", "MIT"),
}


def main(action):
    specs = json.loads(SPECS.read_text())
    pin = json.loads(Path("configs/datasets/tokenizer.json").read_text())["tokenizer"]
    if sum(s["bytes"] for s in specs + pin["files"]) > 32 * 1024**2:
        raise ValueError("download budget exceeded")
    directory = Path("data/tokenizers") / pin["repository"].split("/")[-1] / pin["revision"]
    for item in pin["files"]:
        path = Path(item["path"])
        if path.parent != directory or path.name not in {
            "tokenizer.json",
            "tokenizer_config.json",
            "config.json",
            "README.md",
            "LICENSE",
        }:
            raise ValueError("unexpected tokenizer file")
        if action == "fetch":
            download(item["url"], path, expected_sha256=item["sha256"], max_bytes=item["bytes"])
        if path.stat().st_size != item["bytes"] or file_sha256(path) != item["sha256"]:
            raise ValueError("invalid tokenizer file")
    if action == "build":
        tok = LocalTokenizer(directory, revision=pin["repository"] + "@" + pin["revision"])
    for s in reversed(specs):
        path = Path(s["raw"])
        if (s["repo"], s["license"]) != SOURCES[s["source"]]:
            raise ValueError("unreviewed source")
        if action == "fetch":
            download(
                f"https://huggingface.co/datasets/{s['repo']}/resolve/{s['revision']}/{s['path']}",
                path,
                expected_sha256=s["sha256"],
                max_bytes=s["bytes"],
                timeout=90,
            )
        if path.stat().st_size != s["bytes"] or file_sha256(path) != s["sha256"]:
            raise ValueError("invalid source")
        print(path.name, s["bytes"], s["sha256"], flush=True)
        if action == "build":
            c = ingest(s["source"], path, s["corpus"], source_revision=s["revision"], tokenizer=tok)
            print(c.path, c.revision, c.verify()["counts"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["fetch", "build"])
    main(parser.parse_args().action)

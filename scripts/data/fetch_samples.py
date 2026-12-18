"""Fetch bounded, version-pinned real subsets; never print user payloads."""

from __future__ import annotations

import concurrent.futures
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from agentgen.download import download, file_sha256  # noqa: E402 - standalone source checkout


def metadata(name: str, hf: bool = False) -> dict:
    return json.loads(
        (
            ROOT / "data/source_metadata" / name / ("hf_metadata.json" if hf else "metadata.json")
        ).read_text()
    )


def count_requests(row: dict) -> int:
    return sum(count_requests(r) if r.get("type") == "subagent" else 1 for r in row["requests"])


def agentx_subset() -> dict:
    meta = metadata("agentx")
    url = f"https://huggingface.co/datasets/{meta['repo']}/resolve/{meta['revision']}/traces.jsonl"
    output = ROOT / "data/raw/agentx" / meta["revision"] / "first-complete-sessions.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    evidence = output.with_suffix(".selection.json")
    if output.exists() and evidence.exists():
        previous = json.loads(evidence.read_text())
        if file_sha256(output) != previous["sha256"]:
            raise ValueError("existing AgentX subset checksum mismatch")
        return previous
    requests = sessions = total = 0
    partial = output.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as target:
        while requests < 1500:
            line = response.readline(128 * 1024 * 1024)
            if not line:
                break
            if not line.endswith(b"\n"):
                raise ValueError("oversized or incomplete JSONL record")
            row = json.loads(line)
            total += len(line)
            if total > 256 * 1024 * 1024:
                raise ValueError("AgentX sample byte budget exceeded")
            target.write(line)
            sessions += 1
            requests += count_requests(row)
        etag = response.headers.get("ETag")
    partial.rename(output)
    result = {
        "source": "agentx",
        "source_url": url,
        "revision": meta["revision"],
        "path": str(output.relative_to(ROOT)),
        "sha256": file_sha256(output),
        "bytes": total,
        "source_byte_range": [0, total],
        "complete_sessions": sessions,
        "requests": requests,
        "selection": "first complete JSONL sessions until at least 1500 requests",
        "etag": etag,
        "license": "Apache-2.0",
    }
    evidence.write_text(json.dumps(result, indent=2))
    return result


def regular(
    name: str,
    relative: str,
    *,
    hf: bool = False,
    media: bool = False,
    max_bytes: int = 300 * 1024 * 1024,
) -> dict:
    meta = metadata(name, hf=name == "freeinference")
    if hf:
        url = (
            f"https://huggingface.co/datasets/{meta['repo']}/resolve/{meta['revision']}/{relative}"
        )
    elif media:
        url = f"https://media.githubusercontent.com/media/{meta['repo']}/{meta['revision']}/{relative}"
    else:
        url = f"https://raw.githubusercontent.com/{meta['repo']}/{meta['revision']}/{relative}"
    output = ROOT / "data/raw" / name / meta["revision"] / Path(relative).name
    old = output.with_name(output.name + ".download.json")
    if output.exists() and old.exists():
        result = json.loads(old.read_text())
        if file_sha256(output) != result["sha256"]:
            raise ValueError("existing source checksum mismatch")
    else:
        from dataclasses import asdict

        result = asdict(download(url, output, max_bytes=max_bytes, timeout=180))
    return {"source": name, "revision": meta["revision"], **result}


def wildchat_subset() -> dict:
    from fetch_wildchat_subset import fetch_subset

    return fetch_subset()


if __name__ == "__main__":
    tasks = [
        (regular, ("azure", "data/AzureLLMInferenceTrace_conv.csv"), {}),
        (regular, ("mooncake", "FAST25-release/traces/conversation_trace.jsonl"), {}),
        (regular, ("bailian", "qwen_traceA_blksz_16.jsonl"), {"media": True}),
        (wildchat_subset, (), {}),
        (
            regular,
            ("freeinference", "release/2026-05-17_2026-05-23/traces/2026-05-19.jsonl.zst"),
            {"hf": True},
        ),
        (agentx_subset, (), {}),
    ]
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(fn, *args, **kwargs) for fn, args, kwargs in tasks]
        for future in concurrent.futures.as_completed(futures):
            if (error := future.exception()) is not None:
                result = {"error": type(error).__name__, "detail": str(error)}
            else:
                result = future.result()
            results.append(result)
            print(json.dumps(result), flush=True)
    # Keep the pinned download checksums separate from each local run.
    from tempfile import mkdtemp

    (ROOT / "outputs").mkdir(exist_ok=True)
    directory = Path(mkdtemp(prefix="samples-", dir=ROOT / "outputs"))
    (directory / "downloads.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({"report": str(directory / "downloads.json")}))
    raise SystemExit(int(any("error" in item for item in results)))

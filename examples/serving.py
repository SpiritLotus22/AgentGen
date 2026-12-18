"""Exercise one or both timed request bundles against an in-memory HTTP transport."""

import argparse
import asyncio
import json
from pathlib import Path
from tempfile import mkdtemp

import httpx

from agentgen.api import compare_results, run_serving


class SyntheticStream(httpx.AsyncByteStream):
    def __init__(self, body):
        self.body = body

    async def __aiter__(self):
        body = self.body
        native = "rid" in body
        budget = body["sampling_params"]["max_new_tokens"] if native else body["max_tokens"]
        inputs = len(body["input_ids"] if native else body["prompt"])
        total = min(3, budget)
        for count in range(1, total + 1):
            await asyncio.sleep(0.001)
            usage = {"prompt_tokens": inputs, "completion_tokens": count}
            reason = "stop" if count == total else None
            if native:
                event = {
                    "meta_info": {
                        "id": body["rid"],
                        **usage,
                        "finish_reason": {"type": reason} if reason else None,
                    }
                }
            else:
                event = {
                    "id": "cmpl-" + body["request_id"],
                    "usage": usage,
                    "choices": [{"index": 0, "finish_reason": reason}],
                }
            yield f"data: {json.dumps(event)}\n\n".encode()
        if not native:
            event["choices"] = []
            yield f"data: {json.dumps(event)}\n\n".encode()
        yield b"data: [DONE]\n\n"


def echo(request):
    """Synthetic counters only. No prompt or response text is written to the results."""
    body = json.loads(request.content)
    if body["stream"]:
        return httpx.Response(
            200, headers={"Content-Type": "text/event-stream"}, stream=SyntheticStream(body)
        )
    if request.url.path == "/generate":
        return httpx.Response(
            200,
            json={
                "meta_info": {
                    "id": body["rid"],
                    "finish_reason": {"type": "stop"},
                    "prompt_tokens": len(body["input_ids"]),
                    "completion_tokens": 1,
                }
            },
        )
    if request.url.path == "/v1/completions":
        return httpx.Response(
            200,
            json={
                "id": "cmpl-" + body["request_id"],
                "choices": [{"finish_reason": "stop"}],
                "usage": {"prompt_tokens": len(body["prompt"]), "completion_tokens": 1},
            },
        )
    raise ValueError("unexpected endpoint")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("other", type=Path, nargs="?")
    args = parser.parse_args()
    Path("outputs").mkdir(exist_ok=True)
    root = Path(mkdtemp(prefix="serving-synthetic-", dir="outputs"))
    paths = [args.bundle] if args.other is None else [args.bundle, args.other]
    async with httpx.AsyncClient(
        base_url="https://offline.invalid", trust_env=False, transport=httpx.MockTransport(echo)
    ) as client:
        reports = await asyncio.gather(
            *(
                run_serving(path, root / str(i), client=client, run_id=str(i), kind="synthetic")
                for i, path in enumerate(paths)
            )
        )
    result = {
        "directory": str(root),
        "kind": "synthetic",
        "completed": [r["summary"]["measured_completed"] for r in reports],
    }
    if args.other:
        comparison = compare_results(root / "0", root / "1")
        result["paired"] = comparison["paired_completed"]
        result["input_delta"] = comparison["delta"]["input_tokens"]["mean"]
        result["ttft_pairs"] = comparison["delta"]["ttft_us"]["valid_count"]
        result["tpot_pairs"] = comparison["delta"]["tpot_us"]["valid_count"]
    print(json.dumps(result))


if __name__ == "__main__":
    asyncio.run(main())

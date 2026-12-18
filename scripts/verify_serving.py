"""Offline consumer checks in a separate framework environment. No model or service."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def consumer(name, vocab_size, stack):
    if name == "sglang":
        require(version(name) == "0.5.6", "expected SGLang 0.5.6")
        from sglang.srt.managers.io_struct import GenerateReqInput
        from sglang.srt.sampling.sampling_params import SamplingParams

        def parse(body):
            request = GenerateReqInput(**body)
            request.normalize_batch_and_arguments()
            require(request.is_single and request.stream is body["stream"], "unexpected input")
            params = SamplingParams(**request.sampling_params)
            params.normalize(None)
            params.verify(vocab_size)
            return request.rid, request.input_ids, params.max_new_tokens

    elif name == "vllm":
        require(version(name) == "0.11.0", "expected vLLM 0.11.0")
        from vllm.entrypoints.openai.protocol import CompletionRequest

        def parse(body):
            request = CompletionRequest.model_validate(body)
            require(
                not request.add_special_tokens and request.stream is body["stream"],
                "unexpected vLLM flags",
            )
            if request.stream:
                require(
                    request.stream_options.include_usage
                    and request.stream_options.continuous_usage_stats,
                    "missing usage",
                )
            return request.request_id, request.prompt, request.max_tokens

    else:
        import httpx
        from openai import OpenAI

        # Capture the actual SDK serialization in memory, with no network fallback.
        captured = []

        def capture(request):
            require(
                request.method == "POST" and request.url.path == "/v1/completions",
                "unexpected route",
            )
            captured.append(json.loads(request.content))
            if captured[-1]["stream"]:
                return httpx.Response(
                    200, headers={"Content-Type": "text/event-stream"}, content=b"data: [DONE]\n\n"
                )
            return httpx.Response(
                200,
                json={
                    "id": "offline",
                    "choices": [],
                    "object": "text_completion",
                    "created": 0,
                    "model": "offline",
                },
            )

        http = stack.enter_context(
            httpx.Client(transport=httpx.MockTransport(capture), trust_env=False)
        )
        client = OpenAI(
            api_key="offline",
            base_url="https://offline.invalid/v1",
            http_client=http,
            max_retries=0,
        )

        def parse(body):
            args = dict(body)
            extra = {key: args.pop(key) for key in ("add_special_tokens", "request_id")}
            response = client.completions.create(**args, extra_body=extra)
            if body["stream"]:
                response.close()
            sent = captured.pop()
            require(sent == body, "OpenAI serialization changed the body")
            return sent["request_id"], sent["prompt"], sent["max_tokens"]

    return parse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--consumer", choices=["sglang", "vllm", "openai"], required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    args = parser.parse_args()
    from tokenizers import Tokenizer

    tok = args.tokenizer_dir / "tokenizer.json"
    source = json.loads((args.trace / "manifest.json").read_text())
    manifest = json.loads((args.bundle / "manifest.json").read_text())
    backend = "vllm" if args.consumer == "openai" else args.consumer
    require(
        manifest["trace"] == source and manifest["backend"] == backend, "wrong trace or backend"
    )
    require(
        hashlib.sha256(tok.read_bytes()).hexdigest() == source["tokenizer"]["tokenizer_sha256"],
        "wrong tokenizer",
    )
    vocab = set(Tokenizer.from_file(str(tok)).get_vocab().values())
    tokens = 0
    seen = set()
    with ExitStack() as stack:
        parse = consumer(args.consumer, len(vocab), stack)
        original = stack.enter_context((args.trace / "requests.jsonl").open())
        submitted = stack.enter_context((args.bundle / "requests.jsonl").open())
        for raw, wire in zip(original, submitted, strict=True):
            row, sent = json.loads(raw), json.loads(wire)
            require(
                row["request_id"] == sent["request_id"] and row["start_us"] == sent["start_us"],
                "ID or arrival mismatch",
            )
            body = sent["body"]
            require(body["stream"] is manifest.get("stream", False), "wrong stream mode")
            if backend == "vllm" and body["stream"]:
                require(
                    body["stream_options"]
                    == {"include_usage": True, "continuous_usage_stats": True},
                    "wrong stream options",
                )
            rid, ids, budget = parse(body)
            require(rid and rid not in seen, "duplicate or missing transport ID")
            seen.add(rid)
            require(
                ids == row["input_ids"] and vocab.issuperset(ids), "different or invalid token IDs"
            )
            require(budget == row["output_length"], "output budget mismatch")
            tokens += len(ids)
    require(
        tokens == source["total_input_tokens"] and len(seen) == source["requests"]["rows"],
        "missing requests",
    )
    print(
        json.dumps(
            {
                "consumer": args.consumer,
                "version": version(args.consumer),
                "backend": backend,
                "stream": manifest.get("stream", False),
                "native_parser": args.consumer != "openai",
                "requests": len(seen),
                "input_tokens": tokens,
                "manifest_hash": manifest["manifest_hash"],
                "inference": False,
            }
        )
    )


if __name__ == "__main__":
    main()

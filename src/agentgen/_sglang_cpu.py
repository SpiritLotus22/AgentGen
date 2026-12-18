"""Isolated CPU worker for the pinned SGLang Python RadixCache. No AgentGen imports."""

import hashlib
import importlib.metadata
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

VERSION = "0.5.6"
SOURCES = {
    "radix_cache": "7b6aa9c4e9736f3cf94df0eb37e17c48500151e7e7dbc54f389d56f8c99c2fa9",
    "evict_policy": "8eaa1fe3e130b87d609244ad26c7a3258f65f63d31d2a473843a67ce92c9ffd8",
    "base_prefix_cache": "f09808d0ad143e68c3b91e0be77deb75f884558590038fa73d1b5b0e206a2fdf",
    "cache_init_params": "8422207c2699107d0bef3e3f42cae7bc48f94e061c2e9d949e1d064c945630ac",
}


def load_backend():
    if importlib.metadata.version("sglang") != VERSION:
        raise RuntimeError("wrong version")
    import torch
    from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey

    for name, digest in SOURCES.items():
        path = Path(sys.modules["sglang.srt.mem_cache." + name].__file__)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError("wrong source")
    if torch.cuda.is_available():
        raise RuntimeError("worker requires hidden GPUs")
    torch.set_num_threads(1)
    return torch, RadixCache, RadixKey


class SlotLedger:
    """Only receives frees. Values are monotonically numbered logical KV slots."""

    def __init__(self, torch):
        self.torch = torch
        self.device = torch.device("cpu")
        self.freed = []

    def free(self, values):
        start, count = int(values[0]), len(values)
        # Every inserted suffix is a fresh contiguous run. Splits retain this property.
        if not self.torch.equal(
            values, self.torch.arange(start, start + count, device=self.device)
        ):
            raise ValueError("noncontiguous release")
        self.freed.append((start, count))


def replay(backend, inputs, size, budget):
    torch, cache_type, key_type = backend
    ledger = SlotLedger(torch)
    tree = cache_type.create_simulated(mock_allocator=ledger, page_size=size)
    cursor = 0
    events = []
    digest = hashlib.sha256()
    for ids in inputs:
        full = len(ids) // size * size
        admitted = full if budget is None else min(full, budget)
        before = tree.total_size()
        match = tree.match_prefix(key_type(token_ids=ids, extra_key=None))
        values = match.device_indices
        hit = len(values)
        if hit > admitted or hit % size or values.device.type != "cpu":
            raise ValueError("invalid CPU match")
        digest.update(values.numpy().astype("<i8", copy=False).tobytes())
        missing = admitted - hit
        need = max(0, before + missing - budget) if budget is not None else 0
        ledger.freed = []
        node = match.last_device_node
        tree.inc_lock_ref(node)
        try:
            if tree.protected_size() != hit:
                raise ValueError("incorrect pinned size")
            if need:
                tree.evict(need)
            new = torch.arange(cursor, cursor + missing, dtype=torch.int64, device="cpu")
            cursor += missing
            inserted = tree.insert(
                key_type(token_ids=ids[:admitted], extra_key=None), value=torch.cat((values, new))
            )
        finally:
            tree.dec_lock_ref(node)
        after = tree.total_size()
        freed = sum(count for _, count in ledger.freed)
        if (
            inserted != hit
            or freed < need
            or before + missing - freed != after
            or tree.protected_size() != 0
            or tree.evictable_size() != after
            or (budget is not None and after > budget)
        ):
            raise ValueError("cache accounting mismatch")
        events.append(
            {"matched": hit, "requested_eviction": need, "freed": ledger.freed, "resident": after}
        )
    return {
        "page_size": size,
        "capacity_tokens": budget,
        "events": events,
        "matched_slots_sha256": digest.hexdigest(),
    }


def main():
    # Keep third-party diagnostics off the JSON channel. Never echo prompts or keys.
    channel = sys.stdout

    def send(value):
        print(json.dumps(value, allow_nan=False), file=channel, flush=True)

    with redirect_stdout(sys.stderr):
        try:
            backend = load_backend()
        except (
            ImportError,
            importlib.metadata.PackageNotFoundError,
            OSError,
            RuntimeError,
            ValueError,
        ) as exc:
            send(
                {
                    "status": "unavailable",
                    "reason": type(exc).__name__,
                    "missing_module": getattr(exc, "name", None),
                }
            )
            return 2
        send(
            {
                "status": "ready",
                "version": VERSION,
                "source_sha256": SOURCES,
                "python": sys.version.split()[0],
                "torch": str(backend[0].__version__),
                "device": "cpu",
            }
        )
        for line in sys.stdin:
            try:
                job = json.loads(line)
                for size in job["page_sizes"]:
                    for cap in job["capacities_tokens"]:
                        send(replay(backend, job["inputs"], size, cap))
            except (
                ArithmeticError,
                AssertionError,
                LookupError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as exc:
                send({"status": "violated", "reason": type(exc).__name__})
                return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

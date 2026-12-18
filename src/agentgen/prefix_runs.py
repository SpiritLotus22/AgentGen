"""Lossless storage of consecutive, cumulative 16-token block identities.

A distinct format tag prevents old readers interpreting encoded payloads as
ordinary JSON block lists. The public Sequence representation is unchanged.
"""

from __future__ import annotations

import json
from itertools import pairwise

import numpy as np

FORMAT = "agentgen-corpus-1-prefix-runs-v1"
WIDTH = 16
MAX_BLOCKS = 1_200_000


def pack(namespace: str, ids: list[int]) -> dict:
    if not ids:
        return {"namespace": namespace, "runs": []}
    if len(ids) > MAX_BLOCKS or any(type(i) is not int for i in ids):
        raise ValueError("expected bounded integer block IDs")
    a = np.asarray(ids)
    if a.dtype.kind != "i" or a.min() < 0:
        raise ValueError("expected nonnegative signed block IDs")
    starts = np.r_[0, np.flatnonzero(np.diff(a) != 1) + 1, len(ids)].tolist()
    return {"namespace": namespace, "runs": [[ids[i], j - i] for i, j in pairwise(starts)]}


def unpack_header(row, encoded):
    value = json.loads(encoded)
    if not isinstance(value, dict) or value.keys() != {"namespace", "runs"}:
        raise ValueError("invalid prefix run object")
    ns, runs = value["namespace"], value["runs"]
    if not isinstance(ns, str) or not ns or not isinstance(runs, list):
        raise ValueError("invalid prefix run header")
    if (
        row["representation"] != "symbolic"
        or row["length"] is None
        or not row["length_exact"]
        or row["payload_ref"] != row["id"]
        or any(row[k] is not None for k in ("blocks", "tokens", "text", "messages", "parts"))
    ):
        raise ValueError("unexpected sequence for prefix runs")
    size = run_length(runs)
    length = row["length"]
    if (
        size * WIDTH >= length + WIDTH
        or max(0, length - size * WIDTH) != row["unknown_tail_length"]
    ):
        raise ValueError("prefix runs disagree with sequence length")
    return ns, runs, size


def run_length(runs: list) -> int:
    """Validate maximal consecutive intervals without expanding the IDs."""
    if not isinstance(runs, list):
        raise ValueError("invalid prefix runs")  # noqa: TRY004 - preserve the serialized input validation contract
    size = 0
    stop = None
    for pair in runs:
        if not isinstance(pair, list) or len(pair) != 2 or any(type(i) is not int for i in pair):
            raise ValueError("invalid prefix run")
        start, n = pair
        if start < 0 or n <= 0 or start + n > 2**63 or start == stop:
            raise ValueError("invalid or non-maximal prefix run")
        stop = start + n
        size += n
    if size > MAX_BLOCKS:
        raise ValueError("too many blocks in sequence")
    return size


def expand(row, encoded):
    ns, runs, _ = unpack_header(row, encoded)
    remaining = row["length"]
    blocks = []
    for start, count in runs:
        for identity in range(start, start + count):
            blocks.append(
                {
                    "namespace": ns,
                    "identity": str(identity),
                    "token_count": min(WIDTH, remaining),
                    "hash_kind": "cumulative_prefix",
                    "scope": "global",
                    "exact": False,
                }
            )
            remaining -= WIDTH
    return blocks


class RunIndex:
    """Check cumulative history without walking every repeated full block.

    Within a maximal run, predecessor(x) = x - 1 except at its start.
    Thus two full-block runs sharing an ID must have the same start. For
    equal starts, matching position and predecessor imply identical history
    by induction. A partial final block has its own (ID, width) identity.
    """

    def __init__(self):
        self.starts = {}
        self.partial = {}
        self.blocks = 0

    def add(self, row, encoded):
        ns, runs, count = unpack_header(row, encoded)
        self.blocks += count
        last = row["length"] % WIDTH if count * WIDTH > row["length"] else 0
        pos = 0
        parent = None
        for i, (start, n) in enumerate(runs):
            partial = last and i == len(runs) - 1
            full = n - int(partial)
            if full:
                key = (ns, start)
                old = self.starts.get(key)
                if old and (old[0] != pos or old[1] != parent):
                    raise ValueError("inconsistent cumulative block history")
                self.starts[key] = (pos, parent, max(start + full, old[2] if old else 0))
                pos += full
                parent = start + full - 1
            if partial:
                key = (ns, start + full, last)
                if self.partial.setdefault(key, (pos, parent)) != (pos, parent):
                    raise ValueError("inconsistent partial block history")

    def finish(self):
        previous = None
        end = 0
        for ns, start in sorted(self.starts):
            if previous == ns and start < end:
                raise ValueError("conflicting cumulative prefix runs")
            previous = ns
            end = self.starts[ns, start][2]


def validate_runs(corpus):
    if corpus.manifest["counts"].get("contexts", 0):
        raise ValueError("prefix runs do not encode contexts")
    index = RunIndex()
    payloads = (p for batch in corpus.scan("payloads", batch_size=2048) for p in batch.to_pylist())
    for seq, payload in zip(corpus.rows("sequences"), payloads, strict=True):
        if seq["id"] != payload["id"]:
            raise ValueError("prefix payload order mismatch")
        index.add(seq, payload["content"])
    index.finish()
    if index.blocks != corpus.manifest["metadata"].get("prefix_blocks"):
        raise ValueError("prefix block count mismatch")

"""Integration-group tests for the pinned data preparation commands."""

import hashlib
import io
import json
import random

import pytest
from grow_sessions import compact_array, compress_line
from verify_growth import restored_sha256
from wildchat_lengths import common, expected_prompt


@pytest.mark.parametrize("newline", [b"", b"\n"])
def test_streaming_boundaries(newline):
    rng = random.Random(20261216)
    for width in range(1, 140):
        ids = [0, 1, 3, 7, 8, 9, 1000000000, *[rng.randrange(1000) for _ in range(28)]]
        row = {
            "other": 'quoted "block_ids":[1,2,3]',
            "requests": [
                {"block_ids": ids, "child": {"block_ids": []}},
                {"block_ids": [2, 3, 4, 5]},
            ],
        }
        src = json.dumps(row, separators=(",", ":")).encode() + newline
        stream = io.BytesIO(src)
        encoded, meta = compress_line(stream, stream.readline(width), chunk_size=width)
        assert restored_sha256(encoded) == hashlib.sha256(src).hexdigest() == meta["sha256"]
        assert (
            meta["bytes"] == len(src) and meta["blocks"] == len(ids) + 4 and meta["requests"] == 3
        )
        actual = json.loads(encoded)
        records = actual["requests"]
        assert actual["other"] == row["other"]
        assert records[1]["block_ids"] == {"runs": [[2, 4]]}
        assert records[0]["child"]["block_ids"] == {"runs": []}
        assert [x for a, n in records[0]["block_ids"]["runs"] for x in range(a, a + n)] == ids


@pytest.mark.parametrize("invalid", [b"-1", b"00", b"1, 2", b"1,", b"9223372036854775808"])
def test_cannot_silently_change_ids(invalid):
    with pytest.raises(ValueError):
        compact_array(invalid)


def test_truncated_array():
    with pytest.raises(ValueError):
        compress_line(io.BytesIO(), b'{"block_ids":[1,2\n')


def test_chat_lcp_and_serialization():
    assert common([1, 2, 3], [1, 2]) == 2
    assert common([9, 2, 3], [1, 2, 3]) == 0
    assert expected_prompt(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    ) == (
        "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    )
    with pytest.raises(ValueError):
        expected_prompt([{"role": "other", "content": "x"}])

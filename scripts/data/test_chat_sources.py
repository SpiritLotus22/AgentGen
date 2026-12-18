"""Exercise pinned WildChat restoration without making any network calls."""

import hashlib
import io
import json

import fetch_wildchat_subset as source
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


@pytest.fixture
def sample(tmp_path, monkeypatch):
    path = tmp_path / "data/raw/wildchat" / source.REVISION / "row-group-00000.parquet"
    content = io.BytesIO()
    pq.write_table(pa.table({"turn": [2, 3]}), content, compression="zstd")
    raw = content.getvalue()
    pin = tmp_path / "configs/datasets/wildchat_source.json"
    pin.parent.mkdir(parents=True)
    info = {
        "source_url": source.URL,
        "source_revision": source.REVISION,
        "source_etag": "pinned",
        "source_bytes": len(raw),
        "selected_columns": ["turn"],
        "selected_row_groups": [0],
        "sha256": hashlib.sha256(raw).hexdigest(),
        "path": str(path.relative_to(tmp_path)),
    }
    pin.write_text(json.dumps(info))

    def reader(url):
        assert url == source.URL
        stream = io.BytesIO(raw)
        stream.etag = "pinned"
        stream.size = stream.transferred = len(raw)
        stream.ranges = []
        return stream

    monkeypatch.setattr(source, "ROOT", tmp_path)
    monkeypatch.setattr(source, "RangeReader", reader)
    return path, pin, info, raw


def test_restore_keeps_source_report_and_validates_without_sidecar(sample, monkeypatch):
    path, pin, info, raw = sample
    assert source.fetch_subset()["selected_rows"] == 2
    assert path.read_bytes() == raw and pin.read_text() == json.dumps(info)
    sidecar = path.with_suffix(".selection.json")
    assert json.loads(sidecar.read_text())["sha256"] == info["sha256"]
    sidecar.unlink()
    monkeypatch.setattr(source, "RangeReader", lambda _: pytest.fail("unexpected download"))
    assert source.fetch_subset() == info and not sidecar.exists()
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        source.fetch_subset()


@pytest.mark.parametrize("field", ["sha256", "source_etag", "source_bytes"])
def test_pin_mismatch_cannot_replace_report_or_publish(sample, field):
    path, pin, info, _ = sample
    info[field] = "incorrect"
    pin.write_text(json.dumps(info))
    with pytest.raises(ValueError):
        source.fetch_subset()
    assert not path.exists() and pin.read_text() == json.dumps(info)

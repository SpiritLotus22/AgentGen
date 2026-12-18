"""Offline HTTP responses exercise corruption, recovery and validator binding."""

import hashlib
import io
import json

import pytest

from agentgen.download import download


class Response(io.BytesIO):
    def __init__(self, content, status=200, headers=None):
        super().__init__(content)
        self.status = status
        self.headers = headers or {}


def test_download_atomic_failure_and_validated_resume(tmp_path, monkeypatch):
    url = "https://example.org/public-pinned/data"
    dest = tmp_path / "raw"
    responses = iter(
        [
            Response(b"abc", headers={"Content-Length": "6", "ETag": '"one"'}),
            Response(
                b"def",
                206,
                {"Content-Length": "3", "Content-Range": "bytes 3-5/6", "ETag": '"one"'},
            ),
        ]
    )
    requests = []

    def fake(request, timeout):
        requests.append(dict(request.header_items()))
        return next(responses)

    monkeypatch.setattr("urllib.request.urlopen", fake)
    with pytest.raises(OSError, match="truncated"):
        download(url, dest, max_bytes=6)
    assert not dest.exists() and dest.with_name("raw.part").read_bytes() == b"abc"
    result = download(url, dest, max_bytes=6)
    assert result.resumed and dest.read_bytes() == b"abcdef"
    assert requests[-1]["Range"] == "bytes=3-"
    assert requests[-1]["If-range"] == '"one"'
    assert result.sha256 == hashlib.sha256(b"abcdef").hexdigest()


def test_download_does_not_mix_versions(tmp_path, monkeypatch):
    url = "https://example.org/versioned"
    target = tmp_path / "raw"
    (tmp_path / "raw.part").write_bytes(b"old")
    (tmp_path / "raw.part.json").write_text(json.dumps({"source_url": url, "etag": '"old"'}))
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *a, **k: Response(b"new", 206, {"Content-Range": "bytes 3-5/6", "ETag": '"new"'}),
    )
    with pytest.raises(ValueError, match="ETag changed"):
        download(url, target, max_bytes=8)
    assert not target.exists() and (tmp_path / "raw.part").read_bytes() == b"old"


def test_unbound_partial_restarts_and_checksum_failure_never_publishes(tmp_path, monkeypatch):
    (tmp_path / "raw.part").write_bytes(b"old")
    requests = []

    def fake(request, timeout):
        requests.append(dict(request.header_items()))
        return Response(b"new", headers={"Content-Length": "3"})

    monkeypatch.setattr("urllib.request.urlopen", fake)
    assert download("https://example.org/pinned", tmp_path / "raw", max_bytes=8).resumed is False
    assert "Range" not in requests[0] and (tmp_path / "raw").read_bytes() == b"new"
    with pytest.raises(ValueError, match="SHA256"):
        download(
            "https://example.org/other", tmp_path / "other", expected_sha256="0" * 64, max_bytes=8
        )
    assert not (tmp_path / "other").exists()


def test_download_budget_and_existing_file_immutability(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *a, **k: Response(b"12345", headers={"Content-Length": "5"}),
    )
    with pytest.raises(ValueError, match="max_bytes"):
        download("https://example.org/large", tmp_path / "raw", max_bytes=4)
    assert not (tmp_path / "raw").exists()
    (tmp_path / "raw").write_bytes(b"kept")
    with pytest.raises(FileExistsError):
        download("https://example.org/large", tmp_path / "raw")
    assert (tmp_path / "raw").read_bytes() == b"kept"

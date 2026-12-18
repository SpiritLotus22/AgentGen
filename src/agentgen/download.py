"""Bounded, resumable public downloads with immutable local evidence."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class DownloadResult:
    path: str
    source_url: str
    bytes: int
    sha256: str
    etag: str | None
    resumed: bool


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(
    url: str,
    destination: str | Path,
    *,
    max_bytes: int = 256 * 1024 * 1024,
    expected_sha256: str | None = None,
    timeout: float = 60,
    resume: bool = True,
) -> DownloadResult:
    """Download a public HTTPS file atomically; never overwrite a completed file.

    A failed transfer retains ``.part`` and its source validator. Resumption is
    accepted only for the same validator (or an expected whole-file checksum),
    and the server must honor the exact range. Mismatches never publish a file.
    A URL must be pinned by the source catalog; this function records its bytes.
    """
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.username or parsed.password:
        raise ValueError("download requires a public HTTPS URL without credentials")
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        checksum = file_sha256(target)
        if expected_sha256 is None or checksum != expected_sha256:
            raise FileExistsError("existing target requires a matching expected_sha256")
        if target.stat().st_size > max_bytes:
            raise ValueError("existing file exceeds max_bytes")
        return DownloadResult(str(target), url, target.stat().st_size, checksum, None, False)
    if shutil.disk_usage(target.parent).free < min(max_bytes, 64 * 1024 * 1024):
        raise OSError("insufficient free disk space for bounded download")
    partial = target.with_name(target.name + ".part")
    partial_evidence = partial.with_name(partial.name + ".json")
    offset = partial.stat().st_size if resume and partial.exists() else 0
    if offset > max_bytes:
        raise ValueError("partial file exceeds max_bytes")
    headers = {"User-Agent": "agentgen/1.0 public-source-downloader"}
    validator = None
    if offset and partial_evidence.exists():
        evidence = json.loads(partial_evidence.read_text(encoding="utf-8"))
        if evidence.get("source_url") == url:
            validator = evidence.get("etag")
    # A bare partial from an older run has no immutable source binding.
    if offset and validator is None and expected_sha256 is None:
        offset = 0
    if offset:
        headers["Range"] = f"bytes={offset}-"
        if validator:
            headers["If-Range"] = validator
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        resumed = offset > 0 and response.status == 206
        if resumed:
            match = re.fullmatch(
                r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
            )
            if not match or int(match[1]) != offset or int(match[2]) + 1 != int(match[3]):
                raise ValueError("server returned the wrong resume range")
            if validator and response.headers.get("ETag") != validator:
                raise ValueError("source ETag changed during resume")
            if int(match[3]) > max_bytes:
                raise ValueError("remote file exceeds max_bytes")
        else:
            if response.status != 200:
                raise ValueError("unexpected response status for full download")
            offset = 0
        remaining = response.headers.get("Content-Length")
        if remaining is not None and offset + int(remaining) > max_bytes:
            raise ValueError("remote file exceeds max_bytes")
        total = offset
        partial_evidence.write_text(
            json.dumps({"source_url": url, "etag": response.headers.get("ETag")}), encoding="utf-8"
        )
        with partial.open("ab" if resumed else "wb") as stream:
            while block := response.read(min(1024 * 1024, max_bytes - total + 1)):
                total += len(block)
                if total > max_bytes:
                    raise ValueError("download exceeded max_bytes")
                stream.write(block)
        if remaining is not None and total - offset != int(remaining):
            raise OSError("truncated response")
        if resumed and total != int(match[3]):
            raise OSError("truncated resumed response")
        etag = response.headers.get("ETag")
    checksum = file_sha256(partial)
    if expected_sha256 is not None and checksum != expected_sha256:
        raise ValueError("download SHA256 mismatch")
    partial.rename(target)
    result = DownloadResult(str(target), url, total, checksum, etag, resumed)
    target.with_name(target.name + ".download.json").write_text(
        json.dumps(asdict(result), indent=2) + "\n", encoding="utf-8"
    )
    return result

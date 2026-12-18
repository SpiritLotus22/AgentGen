"""Fetch compatible, hash-locked wheels via curl when the uv HTTP client stalls.

Only URLs and SHA256 values from uv.lock are accepted; installs remain a separate
offline uv operation. This changes neither dependency versions nor lock contents.
"""

import concurrent.futures
import hashlib
import os
import subprocess
import tomllib
from pathlib import Path
from urllib.parse import unquote, urlparse

try:
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename
except ImportError:
    from pip._vendor.packaging.tags import sys_tags
    from pip._vendor.packaging.utils import parse_wheel_filename

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache" / "wheels"
CACHE.mkdir(parents=True, exist_ok=True)
RANK = {tag: i for i, tag in enumerate(sys_tags())}
MIRROR = os.environ.get("AGENTGEN_WHEEL_MIRROR")
if MIRROR not in {None, "https://pypi.tuna.tsinghua.edu.cn", "https://mirrors.aliyun.com/pypi"}:
    raise ValueError("unsupported mirror")


def fetch(package):
    wheels = []
    for wheel in package.get("wheels", []):
        name = unquote(Path(urlparse(wheel["url"]).path).name)
        tags = parse_wheel_filename(name)[-1]
        rank = min((RANK[t] for t in tags if t in RANK), default=None)
        if rank is not None:
            wheels.append((rank, name, wheel))
    if not wheels:
        if package.get("source", {}).get("editable") == ".":
            return "local project: no wheel needed"
        raise RuntimeError(f"no compatible locked wheel: {package['name']}")
    _, name, wheel = min(wheels, key=lambda item: item[0])
    destination = CACHE / name
    expected = wheel["hash"].removeprefix("sha256:")
    if not destination.exists() or hashlib.sha256(destination.read_bytes()).hexdigest() != expected:
        temporary = destination.with_suffix(".partial")
        url = MIRROR + urlparse(wheel["url"]).path if MIRROR else wheel["url"]
        subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--silent",
                "--show-error",
                "--retry",
                "2",
                "--max-time",
                "600",
                "--output",
                str(temporary),
                url,
            ],
            check=True,
        )
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"locked checksum mismatch: {name}")
        temporary.rename(destination)
    return f"verified {name}"


if __name__ == "__main__":
    packages = tomllib.loads((ROOT / "uv.lock").read_text())["package"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(fetch, packages):
            print(result, flush=True)

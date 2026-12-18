"""Install a non-editable AgentGen snapshot from the lock, with optional offline wheels."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run(["uv", *args], check=True, cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="a new virtual environment directory")
    parser.add_argument("--wheelhouse", type=Path, help="use only local wheels, without network")
    parser.add_argument("--report", action="store_true", help="include plotting dependencies")
    args = parser.parse_args()
    if not (3, 11) <= sys.version_info[:2] < (3, 14):
        parser.error("run with Python 3.11, 3.12 or 3.13")
    destination = args.destination.absolute()
    if destination.exists() or destination.is_symlink():
        parser.error("destination already exists, choose a new directory")
    index = []
    if args.wheelhouse is not None:
        if not args.wheelhouse.is_dir():
            parser.error("--wheelhouse must be an existing directory")
        index = ["--offline", "--no-index", "--find-links", args.wheelhouse.resolve()]

    with tempfile.TemporaryDirectory(prefix="agentgen-lock-") as tmp:
        requirements = Path(tmp) / "requirements.txt"
        extras = ["--extra", "report"] if args.report else []
        run(
            "export",
            "--offline",
            "--frozen",
            "--no-emit-project",
            "--no-header",
            *extras,
            "--output-file",
            requirements,
            "--quiet",
        )
        # Reserve the directory before invoking uv. Never clear a partially built environment.
        destination.mkdir(parents=True)
        run("venv", "--offline", "--python", sys.executable, destination)
        python = destination / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        install = ["pip", "install", "--python", python, "--no-deps"]
        run(*install, "--require-hashes", "--only-binary", ":all:", *index, "-r", requirements)
        # The locked dev group includes hatchling. Editable installs can need extra build tools.
        run(*install, "--offline", "--no-build-isolation", ".")
        run("pip", "check", "--offline", "--python", python)
    print(f"Installed AgentGen snapshot using {python}")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
    except OSError as exc:
        sys.exit(str(exc))

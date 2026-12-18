"""Build from the sdist and smoke-test a wheel with only locked runtime dependencies."""

import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def check(wheelhouse):
    env = {**os.environ, "VIRTUAL_ENV": sys.prefix}
    env.pop("PYTHONPATH", None)
    if wheelhouse is not None:
        env["UV_OFFLINE"] = "1"

    def run(*args, cwd=ROOT, capture=False):
        proc = subprocess.run(
            args,
            env=env,
            cwd=cwd,
            check=True,
            text=True,
            stdout=subprocess.PIPE if capture else None,
        )
        return proc.stdout

    with tempfile.TemporaryDirectory(prefix="agentgen-install-") as tmp:
        root = Path(tmp)
        dist = root / "dist"
        build = ["uv", "build", "--offline", "--no-build-isolation", "--out-dir", dist]
        run(*build, "--sdist")
        (archive,) = dist.glob("*.tar.gz")
        run(*build, "--wheel", archive)
        (wheel,) = dist.glob("*.whl")
        blocked = {
            "reports",
            "audit",
            "data",
            "aiperf",
            "outputs",
            ".local-archive",
            ".cache",
            ".venv",
            "__pycache__",
        }
        with tarfile.open(archive) as source, zipfile.ZipFile(wheel) as target:
            for name in source.getnames() + target.namelist():
                require(
                    not blocked.intersection(Path(name).parts),
                    f"unexpected file in package: {name}",
                )
            for path in (ROOT / "src/agentgen").rglob("*.py"):
                require(
                    target.read(path.relative_to(ROOT / "src").as_posix()) == path.read_bytes(),
                    f"wheel differs: {path}",
                )
            # Run the example shipped inside the sdist, outside the checkout.
            (example,) = [
                p for p in source.getmembers() if p.name.endswith("/examples/quickstart.py")
            ]
            (root / "example.py").write_bytes(source.extractfile(example).read())
            for name in (
                "examples/requests.csv",
                "examples/requests.jsonl",
                "configs/workloads/local.yaml",
                "configs/radix/fidelity.yaml",
                "configs/workloads/azure-refine.yaml",
                "configs/workloads/agent-refine.yaml",
                "configs/workloads/retime-azure.yaml",
                "configs/workloads/retime-prefix.yaml",
            ):
                (member,) = [m for m in source.getmembers() if m.name.endswith("/" + name)]
                (root / Path(name).name).write_bytes(source.extractfile(member).read())
        runtime = root / "runtime.txt"
        run(
            "uv",
            "export",
            "--offline",
            "--frozen",
            "--no-dev",
            "--no-emit-project",
            "--output-file",
            runtime,
            capture=True,
        )
        venv = root / "venv"
        python = venv / "bin/python"
        cli = venv / "bin/agentgen"
        run("uv", "venv", "--offline", "--python", sys.executable, venv)
        install = ["uv", "pip", "install", "--python", python, "--no-deps"]
        if wheelhouse is not None:
            install.extend(["--no-index", "--find-links", wheelhouse.resolve()])
        run(*install, "--require-hashes", "-r", runtime)
        run(*install, wheel)
        run("uv", "pip", "check", "--python", python)
        run(
            python,
            "-I",
            "-c",
            "import pathlib,sys,agentgen; sys.exit(0 if pathlib.Path(agentgen.__file__).is_relative_to(sys.prefix) else 1)",
            cwd=root,
        )
        run(cli, "--version", cwd=root)
        result = json.loads(run(python, "-I", "example.py", cwd=root, capture=True))
        require(
            (result["requests"], result["mean_input_tokens"]) == (8, 512),
            "wrong offline example result",
        )
        example_root = Path(result["directory"])
        drift = json.loads(
            run(
                cli,
                "fidelity",
                example_root / "artifact",
                example_root / "canonical",
                "--full",
                cwd=root,
                capture=True,
            )
        )
        require(
            drift["status"] == "descriptive"
            and all(
                drift["metrics"][key]["delta"] == 0
                for key in ("input_length.ks", "paired.request_ids", "arrival.slots")
            ),
            "artifact and canonical export differ",
        )
        (root / "rate.json").write_text(json.dumps({"method": "scale", "rate": 2}))
        timing = json.loads(
            run(
                cli,
                "retime",
                example_root / "artifact",
                "rate.json",
                "retimed",
                "--summary",
                cwd=root,
                capture=True,
            )
        )
        require(timing["actual"]["span_us"] == 3_500_000, "unexpected retimed span")
        run(cli, "validate", "retimed", cwd=root, capture=True)
        # AIPerf is optional. Bound export and native JSONL import must work without it.
        projection = example_root / "aiperf"
        run(
            cli,
            "export",
            example_root / "artifact",
            projection,
            "--format",
            "aiperf",
            "--bind-results",
            "--allow-lossy",
            cwd=root,
            capture=True,
        )
        records = root / "profile_export.jsonl"
        with records.open("x") as stream:
            for i, line in enumerate((projection / "requests.jsonl").read_text().splitlines()):
                print(
                    json.dumps(
                        {
                            "metadata": {
                                "session_num": i,
                                "conversation_id": json.loads(line)["session_id"],
                                "turn_index": 0,
                                "benchmark_phase": "profiling",
                                "request_start_ns": i * 1000,
                                "request_end_ns": i * 1000 + 10000,
                                "worker_id": "test",
                                "record_processor_id": "test",
                            },
                            "metrics": {"request_latency": {"value": 0.01, "unit": "ms"}},
                        }
                    ),
                    file=stream,
                )
        imported = json.loads(
            run(
                cli,
                "aiperf-results",
                projection,
                records,
                example_root / "results",
                "--backend",
                "test",
                "--run-id",
                "1",
                "--kind",
                "synthetic",
                "--summary",
                cwd=root,
                capture=True,
            )
        )
        require(
            imported["measured_completed"] == 8 and imported["means"]["latency_us"] == 10,
            "native record import failed",
        )
        catalog = json.loads(
            run(
                cli,
                "catalog",
                "--data-dir",
                example_root,
                "--min-context",
                "768",
                cwd=root,
                capture=True,
            )
        )
        require(catalog["matching_requests"] == 10, "catalog threshold failure")
        config = {
            "requests": 8,
            "sources": [str(example_root / "corpus")],
            "input_length": {"mean": 512},
        }
        (root / "design.json").write_text(json.dumps(config))
        for command in [
            ("explain", "design.json"),
            ("generate", "design.json", "artifact"),
            ("validate", "artifact"),
        ]:
            result = json.loads(run(cli, *command, cwd=root, capture=True))
            expected = "planned" if command[0] == "explain" else "satisfied"
            require(result["status"] == expected, f"{command[0]} returned {result['status']}")
        config["refine"] = {"metrics": ["input_length.ks"], "budget": 16}
        (root / "refine.json").write_text(json.dumps(config))
        refined = json.loads(
            run(cli, "generate", "refine.json", "refined", "--summary", cwd=root, capture=True)
        )
        require(
            refined["attempts"][0]["refinement"]["materialized_check"] == "passed",
            "wheel did not recheck the refinement objective",
        )
        for ext in ("csv", "jsonl"):
            directory = root / ext
            directory.mkdir()
            for command in [
                (
                    "import",
                    "local",
                    root / f"requests.{ext}",
                    "data/processed/local-demo",
                    "--revision",
                    "demo-v1",
                ),
                ("generate", root / "local.yaml", "sample", "--report", "result.json"),
                ("validate", "sample"),
                ("replay", "sample", "--service-us", "1000"),
            ]:
                result = json.loads(run(cli, *command, "--summary", cwd=directory, capture=True))
                require(result["status"] == "satisfied", f"{ext} {command[0]} failed")
            require(result["events_total"] == 4, "wrong local replay size")
            raw = json.loads((directory / "result.json").read_text())
            actual = raw["attempts"][-1]["actual"]
            require(actual["features"]["input_length"]["mean"] == 512, "local goal missed")
        print(
            json.dumps(
                {
                    "status": "passed",
                    "python": sys.version.split()[0],
                    "wheel": wheel.name,
                    "aiperf_records": imported["measured_completed"],
                    "wheel_bytes": wheel.stat().st_size,
                    "sdist_bytes": archive.stat().st_size,
                    "local_formats": ["csv", "jsonl"],
                }
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheelhouse", type=Path, help="install offline from local wheels")
    check(parser.parse_args().wheelhouse)

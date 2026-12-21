"""User-facing CLI. JSON reports go to stdout; failures always return nonzero."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, datetime, time
from decimal import Decimal
from pathlib import Path

import yaml
from pydantic import ValidationError

from . import __version__
from ._cli_output import preflight, summarize
from .analysis import analyze, compare, corpus_statistics, write_report
from .artifact import Artifact, resolve_arrival_driver
from .construction import family
from .corpus import Corpus
from .errors import AgentGenError
from .exporters import CANONICAL_FORMAT, open_canonical
from .schema import CorpusData, ExecutionProfile, canonical_json, request_features
from .validation import validate_data


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise AgentGenError(message)


def _config(path: str) -> dict:
    try:
        with Path(path).open(encoding="utf-8") as stream:
            value = yaml.safe_load(stream)
    except FileNotFoundError as exc:
        raise AgentGenError(
            f"configuration file not found: {path}. Check the path from {Path.cwd()}",
            status="unavailable",
        ) from exc
    except yaml.YAMLError as exc:
        # Report the location without echoing potentially private config values.
        mark = getattr(exc, "problem_mark", None)
        where = f" line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        raise AgentGenError(f"invalid YAML or JSON in {path}{where}") from exc
    if not isinstance(value, dict):
        raise AgentGenError("configuration must be a mapping")
    return value


def _kind(path: str | Path) -> str:
    value = json.loads((Path(path) / "manifest.json").read_text())
    if not isinstance(value, dict):
        raise AgentGenError("expected a AgentGen manifest object")
    return value.get("format", "unknown")


def _data(path: str) -> CorpusData:
    kind = _kind(path)
    if kind == CANONICAL_FORMAT:
        return open_canonical(path).data
    if kind == "agentgen-artifact-1":
        return Artifact(path).load()
    return Corpus(path).load()


def _query_json(value):
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else str(value)
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, dict):
        return {key: _query_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_query_json(item) for item in value]
    return value


def parser() -> Parser:
    root = Parser(prog="agentgen", description="Versioned, structure-aware workload construction")
    root.add_argument("--version", action="version", version=__version__)
    commands = root.add_subparsers(
        dest="command", required=True, parser_class=Parser, metavar="COMMAND"
    )
    listing = commands.add_parser("list", help="list source adapters and local Corpus revisions")
    listing.add_argument(
        "--data-dir", default=os.environ.get("AGENTGEN_DATA_DIR", "data/processed")
    )
    listing.add_argument(
        "--summary", action="store_true", help="sum stored rows by source without loading data"
    )
    listing.add_argument("--source", help="show only corpora imported by this adapter")
    listing.add_argument("--report", help="also write JSON or Markdown")
    from .catalog import CAPABILITIES, SCENARIOS

    catalog = commands.add_parser("catalog", help="find corpora by measured request coverage")
    catalog.add_argument(
        "--data-dir", default=os.environ.get("AGENTGEN_DATA_DIR", "data/processed")
    )
    catalog.add_argument("--source", help="limit to one adapter before scanning")
    catalog.add_argument(
        "--has",
        choices=CAPABILITIES,
        action="append",
        default=[],
        help="repeat to require all on one request",
    )
    catalog.add_argument("--min-context", type=int, help="minimum known input length in tokens")
    catalog.add_argument("--scenario", choices=SCENARIOS, help="filter by task or workflow labels")
    catalog.add_argument(
        "--details", action="store_true", help="include paths and Corpus revisions"
    )
    catalog.add_argument("--index", help="build or reuse an immutable metadata index directory")
    catalog.add_argument("--report")
    explain = commands.add_parser(
        "explain", help="check candidate support without solving or exporting"
    )
    explain.add_argument("config")
    explain.add_argument("--seed", type=int, help="override selection and arrival seeds")
    explain.add_argument("--report")
    for name, description in {
        "inspect": "show the full Corpus, Artifact or Canonical manifest",
        "audit": "show dataset provenance, license and coverage",
        "stats": "compute statistics on a Corpus, Artifact or Canonical bundle",
        "validate": "verify integrity, structure and finite workload targets",
        "explore": "inspect session structure without printing payloads",
    }.items():
        command = commands.add_parser(name, help=description, description=description)
        if name == "validate":
            _output_options(command)
        command.add_argument("path")
        command.add_argument("--report")
        if name == "explore":
            command.add_argument("--session", required=True)
        if name == "stats":
            command.add_argument(
                "--figure", help="SVG/PNG/PDF statistical figure; requires agentgen[report]"
            )
    query = commands.add_parser("query", help="read-only SQL with column projection")
    query.add_argument("path")
    query.add_argument("sql")
    query.add_argument("--memory-limit", default="2GB")
    query.add_argument("--threads", type=int, default=4)
    query.add_argument("--report")
    visualize = commands.add_parser(
        "visualize", help="compare source candidates, selected rows and final workload"
    )
    visualize.add_argument("path", help="constructed AgentGen Artifact")
    visualize.add_argument("output", help="PNG/SVG/PDF figure; requires agentgen[report]")
    visualize.add_argument(
        "--source",
        action="append",
        default=[],
        help="relocated original Corpus; matched by frozen revision",
    )
    visualize.add_argument("--max-rows", type=int, default=100000)
    visualize.add_argument("--max-prefix-blocks", type=int, default=500000)
    visualize.add_argument(
        "--capacities",
        type=int,
        nargs="+",
        default=[0, 1, 4, 16, 64, 256, 1024, 4096, 16384, 65536],
    )
    visualize.add_argument("--no-prefix", action="store_true")
    visualize.add_argument("--report")
    download = commands.add_parser(
        "download", help="bounded immutable download of a pinned public source"
    )
    download.add_argument("source")
    download.add_argument("url")
    download.add_argument("output")
    download.add_argument("--revision", required=True)
    download.add_argument("--sha256")
    download.add_argument("--max-bytes", type=int, default=256 * 1024 * 1024)
    download.add_argument("--report")
    ingest = commands.add_parser(
        "import", aliases=["ingest"], help="audit and normalize a real source"
    )
    ingest.add_argument(
        "source", help="adapter name from agentgen list, or local for CSV/JSONL lengths"
    )
    ingest.add_argument("input")
    ingest.add_argument("output")
    ingest.add_argument("--revision", required=True)
    ingest.add_argument("--limit", type=int)
    ingest.add_argument("--report")
    trace = commands.add_parser(
        "token-trace", help="export checked input IDs for a finite Artifact"
    )
    trace.add_argument("path")
    trace.add_argument("output")
    trace.add_argument("--mode", choices=["real", "symbolic", "length"], required=True)
    trace.add_argument("--seed", type=int, default=0)
    trace.add_argument("--allow-unknown-tail", action="store_true")
    trace.add_argument("--report")
    serving = commands.add_parser(
        "serving", help="prepare timed HTTP request bodies from a real Token Trace, offline"
    )
    serving.add_argument("artifact")
    serving.add_argument("trace")
    serving.add_argument("output")
    serving.add_argument("--backend", choices=["sglang", "vllm"], required=True)
    serving.add_argument("--model", required=True, help="served model name")
    serving.add_argument("--context-limit", required=True, type=int, help="full context in tokens")
    serving.add_argument("--stream", action="store_true", help="request SSE with token counts")
    serving.add_argument("--report")
    rag = commands.add_parser(
        "rag-family", help="compare document orders for independent SQuAD questions"
    )
    rag.add_argument("artifact", help="tokenized SQuAD Artifact")
    rag.add_argument("config", help="JSON or YAML RagFamily")
    rag.add_argument("output", help="new directory for paired Artifacts and token traces")
    rag.add_argument("--report")
    for item in (ingest, trace, rag):
        item.add_argument("--tokenizer-dir", required=item is not ingest)
        item.add_argument("--tokenizer-revision", required=item is not ingest)
    radix = commands.add_parser("radix", help="compare orders on one cold token trace")
    radix.add_argument("path")
    radix.add_argument("output")
    radix.add_argument("--prefix-tokens", type=int, default=64)
    radix.add_argument("--page-size", type=int, default=16)
    radix.add_argument("--capacities", nargs="+", type=int, default=[0, 16, 64, 256])
    radix.add_argument("--seed", type=int, default=0)
    radix.add_argument("--report")
    control = commands.add_parser("prefix-control", help="constrain locality on fixed token inputs")
    control.add_argument("path", help="independent token trace")
    control.add_argument("config", help="JSON or YAML PrefixControl")
    control.add_argument("output", help="new schedule directory")
    control.add_argument("--report")
    timing = commands.add_parser(
        "retime", help="resample external starts without changing workload content"
    )
    timing.add_argument("artifact", help="verified parent Artifact")
    timing.add_argument("config", help="YAML or JSON Retime settings")
    timing.add_argument("output", help="new Artifact directory")
    timing.add_argument("--reference", help="bounded Corpus with observed request arrivals")
    timing.add_argument("--report")
    chat = commands.add_parser("chat-family", help="schedule verified frozen chat histories")
    chat.add_argument("artifact", help="session-driven artifact")
    chat.add_argument("trace", help="real token trace from the same artifact")
    chat.add_argument("config", help="JSON or YAML ChatFamily")
    chat.add_argument("output", help="new schedule directory")
    chat.add_argument("--report")
    cache = commands.add_parser(
        "cache-study", help="compare offline SGLang CPU and AgentGen cache replays"
    )
    cache.add_argument("config", help="JSON or YAML CacheStudy")
    cache.add_argument("output", help="new study directory")
    cache.add_argument(
        "--python", required=True, help="trusted interpreter with pinned SGLang dependencies"
    )
    cache.add_argument("--report")
    prepare = commands.add_parser("prepare", help="validate canonical JSON and store a Corpus")
    prepare.add_argument("input")
    prepare.add_argument("output")
    prepare.add_argument("--report")
    generate = commands.add_parser(
        "generate", help="build an Artifact from a WorkloadSpec or Design"
    )
    generate.add_argument(
        "config", help="JSON or YAML specification, paths relative to current directory"
    )
    generate.add_argument("output", help="new Artifact directory")
    generate.add_argument("--seed", type=int, help="override both selection and arrival seeds")
    generate.add_argument(
        "--dry-run", action="store_true", help="inspect candidate scope without writing an Artifact"
    )
    generate.add_argument(
        "--figure", help="plot candidates/selection/final workload after construction"
    )
    generate.add_argument("--report")
    design = commands.add_parser("calibrate", help="compile and fit finite workload goals")
    design.add_argument("config")
    design.add_argument("output")
    design.add_argument("--dry-run", action="store_true")
    design.add_argument("--report")
    panel = commands.add_parser(
        "panel", help="compare whole-session samples and paired behavior changes"
    )
    panel.add_argument("path", help="source Corpus directory")
    panel.add_argument("config")
    panel.add_argument("--figure", help="new .png, .svg or .pdf with a JSON sidecar")
    panel.add_argument("--report")
    _output_options(panel)
    sweep = commands.add_parser(
        "sweep", help="scan a controlled design grid and compare validated Artifacts"
    )
    sweep.add_argument("config")
    sweep.add_argument("output")
    sweep.add_argument("--figure")
    sweep.add_argument("--report")
    fam = commands.add_parser("family", help="construct a base workload and specified variants")
    fam.add_argument("config", help="YAML with base WorkloadSpec and explicit points")
    fam.add_argument("output")
    fam.add_argument("--report")
    comparison = commands.add_parser(
        "compare", help="compare workload sizes and length distributions"
    )
    comparison.add_argument("left")
    comparison.add_argument("right")
    comparison.add_argument("--report")
    fidelity = commands.add_parser(
        "fidelity", help="measure workload drift and check explicit preservation limits"
    )
    fidelity.add_argument("left", metavar="REFERENCE")
    fidelity.add_argument("right", metavar="CANDIDATE")
    fidelity.add_argument("--config", help="YAML or JSON FidelitySpec")
    fidelity.add_argument("--left-order", help="prefix-control schedule for reference Token Trace")
    fidelity.add_argument("--right-order", help="prefix-control schedule for candidate Token Trace")
    fidelity.add_argument("--report")
    export = commands.add_parser("export", help="write a canonical, portable or AIPerf bundle")
    export.add_argument("path")
    export.add_argument("output")
    export.add_argument("--format", choices=["canonical", "aiperf", "portable"], required=True)
    export.add_argument("--mode", choices=["length", "prefix"], default="length")
    export.add_argument("--allow-lossy", action="store_true")
    export.add_argument(
        "--bind-results", action="store_true", help="scope AIPerf session IDs for aiperf-results"
    )
    export.add_argument(
        "--output-policy", choices=["live_generation", "approximate"], default="live_generation"
    )
    export.add_argument("--report")
    replay = commands.add_parser(
        "replay", help="CPU contract replay with injected service durations"
    )
    replay.add_argument("path", help="executable Artifact or Canonical bundle")
    service = replay.add_mutually_exclusive_group(required=True)
    service.add_argument(
        "durations", nargs="?", help="JSON/YAML event or request ID -> integer microseconds"
    )
    service.add_argument(
        "--service-us", type=int, help="inject this constant duration per LLM request"
    )
    replay.add_argument("--policy", choices=["request", "session", "turn", "fixed_active"])
    replay.add_argument("--population", type=int)
    replay.add_argument(
        "--results", dest="output", help="new results directory for this CPU replay"
    )
    replay.add_argument("--report")
    header = commands.add_parser(
        "results-header", help="create a JSONL run header bound to an Artifact or Canonical"
    )
    header.add_argument("path")
    header.add_argument("--backend", required=True)
    header.add_argument("--run-id", required=True)
    header.add_argument("--kind", required=True, choices=["measured", "synthetic"])
    header.add_argument("--tokenizer", help="runtime tokenizer revision, if known")
    header.add_argument("--measurement-start-us", type=int)
    header.add_argument("--measurement-end-us", type=int)
    header.add_argument("--report", help="write a new JSONL file containing only the header")
    results = commands.add_parser(
        "results", help="align downstream JSONL by request ID and compare budgets"
    )
    results.add_argument("path", help="original Artifact or Canonical")
    results.add_argument("input", help="results-header followed by one JSON object per request")
    results.add_argument("output", help="new results directory")
    results.add_argument("--report")
    native = commands.add_parser(
        "aiperf-results", help="import AIPerf profile_export.jsonl for a bound export"
    )
    native.add_argument("path", help="AIPerf directory created with export --bind-results")
    native.add_argument("input", help="profile_export.jsonl from one run")
    native.add_argument("output", help="new results directory")
    native.add_argument("--backend", required=True)
    native.add_argument("--run-id", required=True)
    native.add_argument("--kind", choices=["measured", "synthetic"], required=True)
    native.add_argument("--tokenizer")
    native.add_argument("--token-source", choices=["usage", "sequence"], default="usage")
    native.add_argument("--report")
    pair = commands.add_parser(
        "compare-runs", help="compare two runs of the same immutable workload"
    )
    pair.add_argument("left")
    pair.add_argument("right")
    pair.add_argument("--report")
    hits = commands.add_parser(
        "cache-results", help="align a scheduled SGLang CPU cache-study point"
    )
    hits.add_argument("artifact")
    hits.add_argument("trace")
    hits.add_argument("input", help="cache-study directory")
    hits.add_argument("output")
    hits.add_argument("--case", required=True)
    hits.add_argument("--page-size", type=int, required=True)
    hits.add_argument("--capacity-tokens", required=True, help="integer or unbounded")
    hits.add_argument("--report")
    for item in (
        generate,
        design,
        explain,
        replay,
        export,
        ingest,
        results,
        native,
        pair,
        fidelity,
        timing,
        hits,
        serving,
    ):
        _output_options(item)
    return root


def _output_options(command):
    group = command.add_mutually_exclusive_group()
    group.add_argument(
        "--summary",
        dest="view",
        action="store_const",
        const="summary",
        help="short JSON on stdout (default in a terminal), --report stays complete",
    )
    group.add_argument(
        "--full",
        dest="view",
        action="store_const",
        const="full",
        help="complete JSON on stdout (default for pipes and files)",
    )


def dispatch(args: argparse.Namespace) -> dict:
    command = args.command
    if command == "serving":
        from .serving import export_serving

        saved = export_serving(
            args.artifact,
            args.trace,
            args.output,
            backend=args.backend,
            model=args.model,
            context_limit=args.context_limit,
            stream=args.stream,
        )
        return {"status": "satisfied", "path": args.output, **saved}
    if command == "aiperf-results":
        from .aiperf_results import import_aiperf_results

        result = import_aiperf_results(
            args.path,
            args.input,
            args.output,
            backend=args.backend,
            run_id=args.run_id,
            kind=args.kind,
            tokenizer=args.tokenizer,
            token_source=args.token_source,
        )
        return {**result, "path": args.output}
    if command == "cache-results":
        from .cache_results import import_cache_results

        cap = None if args.capacity_tokens == "unbounded" else int(args.capacity_tokens)
        result = import_cache_results(
            args.artifact,
            args.trace,
            args.input,
            args.output,
            case=args.case,
            page_size=args.page_size,
            capacity_tokens=cap,
        )
        return {**result, "path": args.output}
    if command == "results-header":
        from .results import results_header

        return results_header(
            args.path,
            backend=args.backend,
            run_id=args.run_id,
            kind=args.kind,
            tokenizer=args.tokenizer,
            measurement_start_us=args.measurement_start_us,
            measurement_end_us=args.measurement_end_us,
        )
    if command == "results":
        from .results import import_results

        return {**import_results(args.path, args.input, args.output), "path": args.output}
    if command == "compare-runs":
        from .results import compare_results

        return compare_results(args.left, args.right)
    if command == "chat-family":
        from .chat_family import build_chat_family

        return build_chat_family(args.artifact, args.trace, _config(args.config), args.output)
    if command == "cache-study":
        from .cache_study import study_cache

        result = study_cache(_config(args.config), args.output, python=args.python)
        return {
            "status": result["status"],
            "path": args.output,
            "backend": result["backend"],
            "cases": len(result["cases"]),
            "points": len(result["points"]),
            "manifest_hash": result["manifest_hash"],
        }
    if command == "retime":
        from .retiming import retime

        return retime(args.artifact, _config(args.config), args.output, reference=args.reference)
    if command == "prefix-control":
        from .prefix_control import control_prefix

        return control_prefix(args.path, _config(args.config), args.output)
    if command == "radix":
        from .radix import study_radix

        result = study_radix(
            args.path,
            args.output,
            prefix_tokens=args.prefix_tokens,
            page_size=args.page_size,
            capacities=args.capacities,
            seed=args.seed,
        )
        return {"status": "satisfied", "path": args.output, "study": result}
    if command in {"import", "ingest", "token-trace", "rag-family"}:
        from .content import LocalTokenizer

        if (args.tokenizer_dir is None) != (
            args.tokenizer_revision is None
        ) or args.tokenizer_dir == "":
            raise AgentGenError("supply both --tokenizer-dir and --tokenizer-revision")
        tokenizer = (
            LocalTokenizer(args.tokenizer_dir, revision=args.tokenizer_revision)
            if args.tokenizer_dir
            else None
        )
    if command == "rag-family":
        from .rag import build_rag_family

        family_report = build_rag_family(
            args.artifact, _config(args.config), args.output, tokenizer=tokenizer
        )
        return {k: v for k, v in family_report.items() if k != "config"} | {"path": args.output}
    if command == "token-trace":
        from .token_trace import export_token_trace

        result = export_token_trace(
            args.path,
            args.output,
            tokenizer=tokenizer,
            mode=args.mode,
            seed=args.seed,
            allow_unknown_tail=args.allow_unknown_tail,
        )
        return {"status": "satisfied", "path": args.output, "trace": result}
    if command == "visualize":
        from .exploration import visualize_selection

        figure = visualize_selection(
            args.path,
            args.output,
            sources=args.source,
            max_rows=args.max_rows,
            prefix=not args.no_prefix,
            max_prefix_blocks=args.max_prefix_blocks,
            capacities=args.capacities,
        )
        return {"status": "satisfied", "figure": figure}
    if command == "catalog":
        from .catalog import catalog

        return catalog(
            args.data_dir,
            source=args.source,
            has=args.has,
            scenario=args.scenario,
            min_context=args.min_context,
            details=args.details,
            index=args.index,
        )
    if command == "explain":
        from .planning import explain

        return explain(_config(args.config), seed=args.seed)
    if command == "list":
        from .adapters import list_sources
        from .catalog import list_corpora, summarize_corpora

        entries = list_corpora(args.data_dir, source=args.source)
        if args.summary:
            return {"status": "satisfied", **summarize_corpora(entries)}
        adapters = [a for a in list_sources() if args.source is None or a["name"] == args.source]
        # Preserve the original list response for existing JSON consumers.
        revisions = [{k: row[k] for k in ("path", "revision", "counts")} for row in entries]
        return {"status": "satisfied", "adapters": adapters, "corpora": revisions}
    if command == "download":
        from dataclasses import asdict

        from .adapters import get_adapter
        from .download import download

        adapter = get_adapter(args.source)
        result = download(
            args.url, args.output, max_bytes=args.max_bytes, expected_sha256=args.sha256
        )
        return {
            "status": "satisfied",
            "download": asdict(result),
            "source": args.source,
            "revision": args.revision,
            "license": adapter.license,
            "redistribution_allowed": adapter.redistribution_allowed,
        }
    if command in {"import", "ingest"}:
        from .adapters import ingest

        corpus = ingest(
            args.source,
            args.input,
            args.output,
            source_revision=args.revision,
            limit=args.limit,
            tokenizer=tokenizer,
        )
        return {
            "status": "satisfied",
            "path": str(corpus.path),
            "revision": corpus.revision,
            "counts": corpus.manifest["counts"],
            "audit": corpus.manifest["metadata"].get("audit"),
        }
    if command == "prepare":
        data = CorpusData.model_validate_json(Path(args.input).read_text())
        corpus = Corpus.write(args.output, data)
        return {
            "status": "satisfied",
            "path": str(corpus.path),
            "revision": corpus.revision,
            "counts": corpus.manifest["counts"],
        }
    if command == "generate":
        from .planning import generate

        result = generate(_config(args.config), args.output, seed=args.seed, dry_run=args.dry_run)
        if args.figure and result.get("artifact"):
            from .exploration import visualize_selection

            result["figure"] = visualize_selection(result["artifact"], args.figure)
        return result
    if command == "panel":
        from .panel_report import panel_report

        return panel_report(Corpus(args.path), _config(args.config), figure=args.figure)
    if command == "sweep":
        from .sweep import sweep

        return sweep(_config(args.config), args.output, figure=args.figure)
    if command == "calibrate":
        from .calibration import calibrate

        return calibrate(_config(args.config), args.output, dry_run=args.dry_run)
    if command == "family":
        config = _config(args.config)
        if set(config) != {"base", "points"}:
            raise AgentGenError("family config requires exactly base and points")
        return family(config["base"], config["points"], args.output)
    if command == "query":
        if args.threads < 1:
            raise AgentGenError("threads must be positive")
        corpus = Corpus(args.path, memory_limit=args.memory_limit, threads=args.threads)
        table = corpus.query(args.sql)
        rows = _query_json(table.to_pylist())
        return {
            "status": "satisfied",
            "rows": rows,
            "row_count": len(rows),
            "revision": corpus.revision,
            "columns": [
                {"name": field.name, "arrow_type": str(field.type)} for field in table.schema
            ],
            "scalar_encoding": "integral decimals as integers, fractional decimals as exact strings, dates as ISO8601, bytes as hex",
        }
    if command == "fidelity":
        from .fidelity import fidelity_report

        return fidelity_report(
            args.left,
            args.right,
            _config(args.config) if args.config else None,
            left_order=args.left_order,
            right_order=args.right_order,
        )
    if command == "compare":
        return {"status": "satisfied", "comparison": compare(_data(args.left), _data(args.right))}
    kind = _kind(args.path)
    if kind == "agentgen-serving-1":
        from .serving import read_serving

        manifest, _ = read_serving(args.path)
        if command == "inspect":
            return {"status": "satisfied", "manifest": manifest}
        if command == "validate":
            return {
                "status": "satisfied",
                "integrity": {"status": "satisfied", "manifest_hash": manifest["manifest_hash"]},
                "structure": {"status": "satisfied", "counts": manifest["counts"]},
            }
        raise AgentGenError("use inspect or validate on a serving directory")
    if kind == "agentgen-results-1":
        from .results import read_results

        report, rows = read_results(args.path)
        if command == "validate":
            return {
                "status": report["status"],
                "integrity": {"status": "satisfied", "manifest_hash": report["manifest_hash"]},
                "structure": {"status": "satisfied", "counts": {"requests": len(rows)}},
                "summary": report["summary"],
                "kind": report["header"]["kind"],
                "source": report["source"],
            }
        if command == "inspect":
            return {"status": "satisfied", "manifest": report}
        raise AgentGenError("use inspect, validate or compare-runs on a results directory")
    if kind == "agentgen-rag-family-1":
        if command == "validate":
            from .rag import validate_rag_family

            return validate_rag_family(args.path)
        raise AgentGenError(f"{command} requires an individual arm such as gold_first/artifact")
    artifact = Artifact(args.path) if kind == "agentgen-artifact-1" else None
    bundle = open_canonical(args.path) if kind == CANONICAL_FORMAT else None
    if command == "inspect":
        obj = artifact or bundle or Corpus(args.path)
        return {"status": "satisfied", "manifest": obj.manifest}
    if command == "audit":
        if bundle:
            datasets = bundle.data.datasets
        elif artifact:
            datasets = artifact.load().datasets
        else:
            from .schema import DatasetRevision

            datasets = [
                DatasetRevision.model_validate(row) for row in Corpus(args.path).rows("datasets")
            ]
        return {"status": "satisfied", "datasets": [d.model_dump(mode="json") for d in datasets]}
    if command == "validate":
        if bundle:
            return bundle.validation
        if artifact:
            data = artifact.load()
            target_validation = artifact.validate_targets(data)
            return {
                "status": target_validation["status"],
                "integrity": artifact.verify(),
                "structure": validate_data(
                    data, ExecutionProfile.model_validate(artifact.manifest["profile"])
                ).model_dump(),
                "target_validation": target_validation,
            }
        corpus = Corpus(args.path)
        return {
            "status": "satisfied",
            "integrity": corpus.verify(),
            "structure": corpus.validate_structure(),
        }
    if command in ("stats", "replay") and (bundle or artifact):
        if bundle:
            data, starts, driver = bundle.data, bundle.starts, bundle.driver
        else:
            data, starts = artifact.load(), artifact.manifest["starts"]
            driver = resolve_arrival_driver(artifact.manifest.get("plan"))
        if command == "replay":
            if bundle and not bundle.validation["profile_checked"]:
                raise AgentGenError(
                    "canonical bundle has no verified execution profile", status="unavailable"
                )
            if args.output:
                validation = bundle.validation if bundle else artifact.validate_targets(data)
                if validation["status"] != "satisfied":
                    raise AgentGenError(
                        "saving results requires a validated workload", status="unavailable"
                    )
            profile = (
                bundle.profile
                if bundle
                else ExecutionProfile.model_validate(artifact.manifest["profile"])
            )
            return _replay(
                args, data, starts, driver, profile, (bundle or artifact).manifest["manifest_hash"]
            )
    if command == "stats":
        rows = None
        if bundle or artifact:
            report = analyze(data, starts=starts, arrival_driver=driver)
            if args.figure:
                rows = [request_features(request) for request in data.requests]
                population = {"kind": "complete finite workload", "requests": len(rows)}
        else:
            corpus = Corpus(args.path)
            report = corpus_statistics(corpus)
            if args.figure:
                rows = corpus.query(
                    "SELECT COALESCE(planned_input_length,input_length) AS input_length, COALESCE(planned_output_length,output_length) AS output_length, dataset_id FROM requests USING SAMPLE reservoir(100000 ROWS) REPEATABLE(0)"
                ).to_pylist()
                population = {
                    "kind": "bounded metadata reservoir for figure; statistics use full Corpus",
                    "population_requests": corpus.manifest["counts"].get("requests", 0),
                    "sample_requests": len(rows),
                    "seed": 0,
                    "payload_read": False,
                }
        if rows is not None:
            from .plotting import plot_statistics

            report["figure"] = plot_statistics(
                rows, args.figure, prefix=report.get("prefix"), population=population
            )
        return {"status": "satisfied", "statistics": report}
    if command == "explore":
        from .selection import load_selected

        if bundle or artifact:
            data = bundle.data if bundle else artifact.load()
        else:
            corpus = Corpus(args.path)
            ids = [
                r["id"]
                for r in corpus.query(
                    "SELECT id FROM requests WHERE session_id = ?", [args.session]
                ).to_pylist()
            ]
            data = load_selected(corpus, ids)
        sessions = [s for s in data.sessions if s.id == args.session]
        if not sessions:
            raise AgentGenError("session not found", status="unavailable")
        events = [e for e in data.events if e.session_id == args.session]
        ids = {e.id for e in events}
        return {
            "status": "satisfied",
            "session": sessions[0].model_dump(mode="json"),
            "turns": [
                t.model_dump(mode="json") for t in data.turns if t.session_id == args.session
            ],
            "events": [e.model_dump(mode="json") for e in events],
            "edges": [
                e.model_dump(mode="json") for e in data.edges if e.src in ids or e.dst in ids
            ],
            "payload": "omitted; explicit Python API access is available",
        }
    if not artifact:
        raise AgentGenError(f"{command} requires an executable Artifact")
    if command == "export":
        if args.bind_results and args.format != "aiperf":
            raise AgentGenError("--bind-results requires --format aiperf")
        status = artifact.validate_targets()["status"]
        if args.format == "portable":
            portable = artifact.portable(args.output)
            return {
                "status": status,
                "path": str(portable.path),
                "semantic_hash": portable.manifest["semantic_hash"],
            }
        from .exporters import export_aiperf, export_canonical

        if args.format == "canonical":
            result = export_canonical(artifact, args.output)
        else:
            result = export_aiperf(
                artifact,
                args.output,
                mode=args.mode,
                allow_lossy=args.allow_lossy,
                output_policy=args.output_policy,
                bind_results=args.bind_results,
            )
        return {"status": status, "export": result, "path": args.output}
    raise AgentGenError("unknown command")


def _replay(args, data, starts, driver, profile, identity):
    from .replay import replay

    if args.service_us is not None and args.service_us < 0:
        raise AgentGenError("--service-us must be nonnegative")
    policy = args.policy or driver
    if policy != driver and not (policy == "fixed_active" and driver == "session"):
        raise AgentGenError("replay policy conflicts with saved arrival driver")
    result = replay(
        data,
        starts,
        _config(args.durations) if args.durations else lambda event: args.service_us,
        policy=policy,
        population=args.population,
        initial_state=profile.initial_state,
    )
    if args.service_us is not None:
        result.metadata["constant_service_us"] = args.service_us
    if args.output:
        from .results import save_replay_results

        saved = save_replay_results(identity, data, profile, result, args.output)
        return {
            "status": saved["status"],
            "path": args.output,
            "runtime": result.model_dump(mode="json"),
        }
    return {"status": "satisfied", "runtime": result.model_dump(mode="json")}


def main(argv: list[str] | None = None) -> int:
    args = None
    report_path = None
    try:
        args = parser().parse_args(argv)
        preflight(args)
        report_path = args.report
        report = dispatch(args)
        canonical_json(report)
    except AgentGenError as exc:
        report = exc.as_dict()
    except ValidationError as exc:
        report = {
            "status": "invalid_spec",
            "errors": exc.errors(include_input=False, include_url=False, include_context=False),
        }
    except (ValueError, OSError, KeyError, TypeError) as exc:
        report = {
            "status": "unavailable" if isinstance(exc, OSError) else "invalid_spec",
            "message": str(exc),
        }
    if args is not None and args.command in {"generate", "calibrate"}:
        if report["status"] in {"proven_infeasible", "search_exhausted", "violated", "partial"}:
            report["hint"] = (
                "Run agentgen explain CONFIG with the same seed to inspect count limits, candidate support and target intervals."
            )
        elif "errors" in report:
            report["hint"] = (
                "Check the reported field paths. Use sources + requests for Design or sources + target.count for WorkloadSpec."
            )
    if report_path:
        try:
            write_report(report, report_path, exclusive=True)
        except (ValueError, OSError, TypeError) as exc:
            report = {"status": "unavailable", "message": f"cannot write report: {exc}"}
    if hasattr(args, "view") and (
        args.view == "summary" or (args.view is None and sys.stdout.isatty())
    ):
        report = summarize(args.command, report)
    print(canonical_json(report))
    if report.get("format") == "agentgen-run-1":
        return 0
    if report.get("format") == "agentgen-fidelity-1" and report["status"] == "descriptive":
        return 0
    return 0 if report.get("status") in {"satisfied", "planned", "passed"} else 2


if __name__ == "__main__":
    sys.exit(main())

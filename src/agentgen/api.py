"""Supported v1 Python entry points; numerical and structural modules remain public."""

from .adapters import get_adapter, ingest, list_sources, register
from .aiperf_results import import_aiperf_results
from .analysis import analyze, compare, corpus_statistics
from .artifact import Artifact
from .behavior import Behavior, SessionPlan, compile_sessions
from .behavior_plot import plot_behavior
from .cache_results import import_cache_results
from .cache_study import CacheCase, CacheStudy, study_cache
from .calibration import Design, calibrate, compile_design
from .catalog import catalog, list_corpora, summarize_corpora
from .chat_family import ChatFamily, build_chat_family, read_chat_order
from .construction import WorkloadSpec, construct, family
from .content import LocalTokenizer, materialize_inputs, tokenize_data
from .corpus import Corpus, CorpusWriter
from .download import download
from .exploration import selection_report, visualize_selection
from .exporters import (
    export_aiperf,
    export_canonical,
    load_canonical,
    open_canonical,
    read_canonical_requests,
    read_canonical_table,
    validate_canonical,
)
from .fidelity import FidelitySpec, fidelity_report
from .planning import explain, generate
from .plotting import plot_statistics
from .prefix_control import PrefixControl, control_prefix, read_prefix_order
from .radix import read_radix_order, study_radix
from .rag import RagFamily, build_rag_family, validate_rag_family
from .refinement import Refine
from .replay import replay
from .results import (
    RequestResult,
    RunHeader,
    compare_results,
    import_results,
    read_results,
    results_header,
)
from .retiming import Retime, retime
from .sampling import solve, validate_selection
from .schema import CorpusData, ExecutionProfile, InitialStateRecipe
from .selection_plot import plot_selection_report
from .serving import export_serving, read_serving
from .serving_client import run_serving
from .session_driver import SessionDriver
from .sweep import Sweep, plot_sweep, sweep
from .targets import Constraint, SamplingUnit, TargetSpec
from .token_trace import export_token_trace, read_token_trace
from .validation import validate_data

__all__ = [
    "Artifact",
    "Behavior",
    "CacheCase",
    "CacheStudy",
    "ChatFamily",
    "Constraint",
    "Corpus",
    "CorpusData",
    "CorpusWriter",
    "Design",
    "ExecutionProfile",
    "FidelitySpec",
    "InitialStateRecipe",
    "LocalTokenizer",
    "PrefixControl",
    "RagFamily",
    "Refine",
    "RequestResult",
    "Retime",
    "RunHeader",
    "SamplingUnit",
    "SessionDriver",
    "SessionPlan",
    "Sweep",
    "TargetSpec",
    "WorkloadSpec",
    "analyze",
    "build_chat_family",
    "build_rag_family",
    "calibrate",
    "catalog",
    "compare",
    "compare_results",
    "compile_design",
    "compile_sessions",
    "construct",
    "control_prefix",
    "corpus_statistics",
    "download",
    "explain",
    "export_aiperf",
    "export_canonical",
    "export_serving",
    "export_token_trace",
    "family",
    "fidelity_report",
    "generate",
    "get_adapter",
    "import_aiperf_results",
    "import_cache_results",
    "import_results",
    "ingest",
    "list_corpora",
    "list_sources",
    "load_canonical",
    "materialize_inputs",
    "open_canonical",
    "plot_behavior",
    "plot_selection_report",
    "plot_statistics",
    "plot_sweep",
    "read_canonical_requests",
    "read_canonical_table",
    "read_chat_order",
    "read_prefix_order",
    "read_radix_order",
    "read_results",
    "read_serving",
    "read_token_trace",
    "register",
    "replay",
    "results_header",
    "retime",
    "run_serving",
    "selection_report",
    "solve",
    "study_cache",
    "study_radix",
    "summarize_corpora",
    "sweep",
    "tokenize_data",
    "validate_canonical",
    "validate_data",
    "validate_rag_family",
    "validate_selection",
    "visualize_selection",
]

"""agent-check: golden-set acceptance testing for LLM/Agent outputs."""

from .compare import compare_to_baseline, load_baseline
from .config import ConfigError, load_config
from .core import (
    Pricing,
    aggregate_repeats,
    check_tool_calls,
    evaluate_case,
    load_jsonl,
    normalize_tool_calls,
    run_with_answers,
    run_with_command,
    summarize,
    text_similarity,
)
from .history import (
    append_history,
    build_history_record,
    dataset_hash,
    format_history,
    load_history,
)
from .http_runner import (
    ApiError,
    ChatClient,
    calibrate_judge,
    make_embedder,
    make_llm_judge,
    run_with_http,
)
from .matrix import (
    compare_models,
    format_matrix,
    matrix_to_json,
    matrix_to_markdown,
    parse_price_specs,
)
from .plugins import PluginError, load_plugins
from .redact import redact_results, redact_text
from .report import to_html, to_json, to_junit, to_markdown

__version__ = "0.5.0"
__all__ = [
    "ApiError",
    "ChatClient",
    "ConfigError",
    "PluginError",
    "Pricing",
    "__version__",
    "aggregate_repeats",
    "append_history",
    "build_history_record",
    "calibrate_judge",
    "check_tool_calls",
    "compare_models",
    "compare_to_baseline",
    "dataset_hash",
    "evaluate_case",
    "format_history",
    "format_matrix",
    "load_baseline",
    "load_config",
    "load_history",
    "load_jsonl",
    "load_plugins",
    "make_embedder",
    "make_llm_judge",
    "matrix_to_json",
    "matrix_to_markdown",
    "normalize_tool_calls",
    "parse_price_specs",
    "redact_results",
    "redact_text",
    "run_with_answers",
    "run_with_command",
    "run_with_http",
    "summarize",
    "text_similarity",
    "to_html",
    "to_json",
    "to_junit",
    "to_markdown",
]

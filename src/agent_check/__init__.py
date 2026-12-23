"""agent-check: golden-set acceptance testing for LLM/Agent outputs."""

from .compare import compare_to_baseline, load_baseline
from .core import (
    Pricing,
    evaluate_case,
    load_jsonl,
    run_with_answers,
    run_with_command,
    summarize,
    text_similarity,
)
from .http_runner import (
    ApiError,
    ChatClient,
    calibrate_judge,
    make_embedder,
    make_llm_judge,
    run_with_http,
)

__version__ = "0.3.0"
__all__ = [
    "ApiError",
    "ChatClient",
    "Pricing",
    "__version__",
    "calibrate_judge",
    "compare_to_baseline",
    "evaluate_case",
    "load_baseline",
    "load_jsonl",
    "make_embedder",
    "make_llm_judge",
    "run_with_answers",
    "run_with_command",
    "run_with_http",
    "summarize",
    "text_similarity",
]

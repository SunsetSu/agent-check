"""agent-check: golden-set acceptance testing for LLM/Agent outputs."""

from .core import evaluate_case, load_jsonl, run_with_answers, run_with_command, summarize

__version__ = "0.1.0"
__all__ = [
    "evaluate_case",
    "load_jsonl",
    "run_with_answers",
    "run_with_command",
    "summarize",
    "__version__",
]

"""Command line interface for agent-check."""
from __future__ import annotations

import argparse
import sys
from typing import Any

from .compare import compare_to_baseline, format_comparison, load_baseline
from .config import ConfigError, find_config, load_config
from .core import (
    Pricing,
    aggregate_repeats,
    load_jsonl,
    run_with_answers,
    run_with_command,
    summarize,
)
from .history import (
    append_history,
    build_history_record,
    format_history,
    load_history,
    split_dataset_meta,
)
from .http_runner import ChatClient, calibrate_judge, make_embedder, make_llm_judge, run_with_http
from .matrix import (
    compare_models,
    format_matrix,
    matrix_to_json,
    matrix_to_markdown,
    parse_price_specs,
    redact_matrix,
)
from .plugins import PluginError, load_plugins
from .report import to_html, to_json, to_junit, to_markdown

# Built-in defaults; config file overrides these, CLI flags override both.
DEFAULTS: dict[str, Any] = {
    "answers": None,
    "cmd": None,
    "model": None,
    "base_url": "https://api.openai.com/v1",
    "api_key_env": "OPENAI_API_KEY",
    "system_prompt": None,
    "judge_model": None,
    "embedding_model": None,
    "workers": 1,
    "retries": 2,
    "price_input_per_1k": 0.0,
    "price_output_per_1k": 0.0,
    "baseline": None,
    "timeout": 120.0,
    "min_pass_rate": 1.0,
    "json_path": None,
    "md_path": None,
    "html_path": None,
    "junit_path": None,
    "history_path": None,
    "plugin": [],
    "stream": False,
    "redact": False,
    "repeat": 1,
    "max_flaky_rate": None,
}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-check",
        description="Acceptance-test LLM/Agent outputs against a golden set.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run golden cases and check the outputs")
    run.add_argument("cases", help="golden cases file (JSONL)")
    run.add_argument("--config", help="config file (default: ./agent-check.toml if present)")
    run.add_argument("--no-config", action="store_true",
                     help="do not auto-discover ./agent-check.toml")
    source = run.add_mutually_exclusive_group()
    source.add_argument("--answers", help="answers file (JSONL with id/output/latency_ms)")
    source.add_argument(
        "--cmd",
        help="shell command to run per case; case input is passed on stdin, stdout is the output",
    )
    source.add_argument(
        "--model",
        help="call an OpenAI-compatible chat API with this model name",
    )
    run.add_argument("--base-url", help="OpenAI-compatible API base URL (default: OpenAI)")
    run.add_argument("--api-key-env", help="environment variable holding the API key")
    run.add_argument("--system-prompt", help="system prompt for the HTTP runner")
    run.add_argument("--stream", action="store_true", default=None,
                     help="stream HTTP responses and record TTFT (time to first token)")
    run.add_argument("--judge-model",
                     help="model(s) for llm_judge checks, comma-separated for "
                          "majority voting (same base URL / key env)")
    run.add_argument("--embedding-model", help="model for embedding_similarity checks")
    run.add_argument("--workers", type=int, help="concurrent HTTP cases (default 1)")
    run.add_argument("--retries", type=int,
                     help="retries on rate-limit/server/network errors")
    run.add_argument("--price-input-per-1k", type=float,
                     help="input token price per 1K tokens, for cost tracking")
    run.add_argument("--price-output-per-1k", type=float,
                     help="output token price per 1K tokens, for cost tracking")
    run.add_argument("--baseline",
                     help="previous JSON report to compare against; "
                          "exit non-zero if any case regressed")
    run.add_argument("--timeout", type=float, help="per-case timeout in seconds")
    run.add_argument("--min-pass-rate", type=float,
                     help="exit non-zero if pass rate is below this (default 1.0)")
    run.add_argument("--json", dest="json_path", help="write JSON report to this path")
    run.add_argument("--md", dest="md_path", help="write Markdown report to this path")
    run.add_argument("--html", dest="html_path", help="write HTML report to this path")
    run.add_argument("--junit", dest="junit_path",
                     help="write JUnit XML report to this path (CI test reporting)")
    run.add_argument("--history", dest="history_path",
                     help="append this run to a history JSONL file for trend tracking")
    run.add_argument("--plugin", action="append", default=None, metavar="PATH",
                     help="load custom checks from a local Python file (repeatable)")
    run.add_argument("--redact", action="store_true", default=None,
                     help="mask PII (email/phone/ID/bank card) in reports")
    run.add_argument("--repeat", type=int,
                     help="run each case N times to detect flaky cases (default 1)")
    run.add_argument("--max-flaky-rate", type=float,
                     help="exit non-zero if the flaky-case rate exceeds this "
                          "(CI gate for --repeat)")

    cmp_models = sub.add_parser(
        "compare-models",
        help="run the same golden set against several models side by side",
    )
    cmp_models.add_argument("cases", help="golden cases file (JSONL)")
    cmp_models.add_argument(
        "--models", required=True,
        help="comma-separated model names, e.g. gpt-4o-mini,deepseek-chat,qwen-plus",
    )
    cmp_models.add_argument("--base-url", default="https://api.openai.com/v1",
                            help="OpenAI-compatible API base URL (default: OpenAI)")
    cmp_models.add_argument("--api-key-env", default="OPENAI_API_KEY",
                            help="environment variable holding the API key")
    cmp_models.add_argument("--system-prompt", help="system prompt for all models")
    cmp_models.add_argument("--stream", action="store_true",
                            help="stream responses and record TTFT per model")
    cmp_models.add_argument("--judge-model",
                            help="model(s) for llm_judge checks, comma-separated")
    cmp_models.add_argument("--embedding-model",
                            help="model for embedding_similarity checks")
    cmp_models.add_argument("--workers", type=int, default=1,
                            help="concurrent cases within each model (default 1)")
    cmp_models.add_argument("--retries", type=int, default=2,
                            help="retries on rate-limit/server/network errors")
    cmp_models.add_argument("--timeout", type=float, default=120.0,
                            help="per-case timeout in seconds")
    cmp_models.add_argument("--price-input-per-1k", type=float, default=0.0,
                            help="unified input price per 1K tokens for all models")
    cmp_models.add_argument("--price-output-per-1k", type=float, default=0.0,
                            help="unified output price per 1K tokens for all models")
    cmp_models.add_argument(
        "--price", action="append", default=None, metavar="MODEL=IN/OUT",
        help="per-model price per 1K tokens, e.g. --price gpt-4o=0.0025/0.01 "
             "(repeatable; overrides the unified prices for that model)",
    )
    cmp_models.add_argument("--plugin", action="append", default=None, metavar="PATH",
                            help="load custom checks from a local Python file")
    cmp_models.add_argument("--redact", action="store_true",
                            help="mask PII in the JSON/Markdown reports")
    cmp_models.add_argument("--json", dest="json_path",
                            help="write JSON comparison report to this path")
    cmp_models.add_argument("--md", dest="md_path",
                            help="write Markdown comparison report to this path")
    cmp_models.add_argument("--min-pass-rate", type=float,
                            help="exit non-zero if even the best model is below "
                                 "this pass rate")

    cal = sub.add_parser("calibrate", help="measure judge agreement with human labels")
    cal.add_argument("calibration", help="JSONL with input/output/rubric/expected_passed")
    cal.add_argument("--judge-model", required=True,
                     help="judge model(s), comma-separated for majority voting")
    cal.add_argument("--base-url", default="https://api.openai.com/v1")
    cal.add_argument("--api-key-env", default="OPENAI_API_KEY")
    cal.add_argument("--min-agreement", type=float, default=0.8,
                     help="exit non-zero below this agreement rate (default 0.8)")

    hist = sub.add_parser("history", help="show pass-rate trend from a history file")
    hist.add_argument("history_file", nargs="?", default="history.jsonl",
                      help="history JSONL written by run --history (default history.jsonl)")
    hist.add_argument("--limit", type=int, help="show only the most recent N runs")
    return parser


def _resolve_run_args(args: argparse.Namespace) -> dict[str, Any]:
    """Merge defaults < config file < CLI flags for the run command."""
    values = dict(DEFAULTS)
    config_path = find_config(args.config, disabled=args.no_config)
    if config_path:
        values.update(load_config(config_path))
    for key in DEFAULTS:
        cli_value = getattr(args, key, None)
        if cli_value is not None:
            values[key] = cli_value
    # Numeric config values may arrive as int where float is expected.
    for key in ("price_input_per_1k", "price_output_per_1k", "timeout", "min_pass_rate"):
        values[key] = float(values[key])
    for key in ("workers", "retries", "repeat"):
        values[key] = int(values[key])
    if values["max_flaky_rate"] is not None:
        values["max_flaky_rate"] = float(values["max_flaky_rate"])
    if isinstance(values["plugin"], str):
        values["plugin"] = [values["plugin"]]
    return values


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    def build_judge(models: str, base_url: str, key_env: str, timeout: float = 120.0):
        clients = [
            ChatClient(base_url, m.strip(), key_env, timeout)
            for m in models.split(",") if m.strip()
        ]
        return make_llm_judge(clients[0] if len(clients) == 1 else clients)

    if args.command == "calibrate":
        judge = build_judge(args.judge_model, args.base_url, args.api_key_env)
        result = calibrate_judge(judge, load_jsonl(args.calibration))
        print(f"Judge agreement: {result['agreed']}/{result['total']} "
              f"({result['agreement_rate']:.1%})")
        for d in result["disagreements"]:
            print(f"DISAGREE expected={d['expected_passed']} judge={d['judge_passed']} "
                  f"input={d['input']!r} {d['detail']}")
        return 0 if result["agreement_rate"] >= args.min_agreement else 1

    if args.command == "history":
        print(format_history(load_history(args.history_file), limit=args.limit))
        return 0

    if args.command == "compare-models":
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        if len(models) < 2:
            parser.error("compare-models needs at least two models in --models")
        if len(set(models)) != len(models):
            parser.error("compare-models --models contains duplicates")
        try:
            pricing_by_model = parse_price_specs(args.price)
            plugins = load_plugins(list(args.plugin or []))
        except (ValueError, PluginError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        cases, _meta = split_dataset_meta(load_jsonl(args.cases))
        judge = None
        if args.judge_model:
            judge = build_judge(
                args.judge_model, args.base_url, args.api_key_env, args.timeout
            )
        embedder = None
        if args.embedding_model:
            embedder = make_embedder(
                ChatClient(args.base_url, args.embedding_model,
                           args.api_key_env, args.timeout)
            )
        clients = [
            ChatClient(
                args.base_url, model, args.api_key_env, args.timeout,
                system_prompt=args.system_prompt, retries=args.retries,
                stream=bool(args.stream),
            )
            for model in models
        ]
        matrix = compare_models(
            cases, clients, judge=judge, embedder=embedder,
            workers=args.workers, plugins=plugins,
            pricing_by_model=pricing_by_model,
            default_pricing=Pricing(
                args.price_input_per_1k, args.price_output_per_1k
            ),
        )
        report_matrix = redact_matrix(matrix) if args.redact else matrix
        if args.json_path:
            with open(args.json_path, "w", encoding="utf-8") as fh:
                fh.write(matrix_to_json(report_matrix))
        if args.md_path:
            with open(args.md_path, "w", encoding="utf-8") as fh:
                fh.write(matrix_to_markdown(report_matrix))
        print(format_matrix(matrix))
        if args.min_pass_rate is not None:
            best_rate = max(
                entry["summary"]["pass_rate"] for entry in matrix["models"]
            )
            return 0 if best_rate >= args.min_pass_rate else 1
        return 0

    try:
        opts = _resolve_run_args(args)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    sources = [name for name in ("answers", "cmd", "model") if opts[name]]
    if len(sources) != 1:
        parser.error(
            "run needs exactly one source: --answers, --cmd, or --model "
            "(on the command line or in agent-check.toml)"
        )

    try:
        plugins = load_plugins(list(opts["plugin"]))
    except PluginError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    cases, dataset_meta = split_dataset_meta(load_jsonl(args.cases))
    pricing = Pricing(opts["price_input_per_1k"], opts["price_output_per_1k"])
    judge = None
    if opts["judge_model"]:
        judge = build_judge(
            opts["judge_model"], opts["base_url"], opts["api_key_env"], opts["timeout"]
        )
    embedder = None
    if opts["embedding_model"]:
        embedder = make_embedder(
            ChatClient(opts["base_url"], opts["embedding_model"],
                       opts["api_key_env"], opts["timeout"])
        )

    if opts["repeat"] < 1:
        parser.error("--repeat must be at least 1")

    def run_once():
        if opts["answers"]:
            return run_with_answers(
                cases, load_jsonl(opts["answers"]), judge=judge, pricing=pricing,
                embedder=embedder, plugins=plugins,
            )
        if opts["cmd"]:
            return run_with_command(
                cases, opts["cmd"], timeout=opts["timeout"], judge=judge,
                embedder=embedder, plugins=plugins,
            )
        client = ChatClient(
            opts["base_url"], opts["model"], opts["api_key_env"], opts["timeout"],
            system_prompt=opts["system_prompt"], retries=opts["retries"],
            stream=bool(opts["stream"]),
        )
        return run_with_http(
            cases, client, judge=judge, pricing=pricing, embedder=embedder,
            workers=opts["workers"], plugins=plugins,
        )

    if opts["repeat"] == 1:
        results = run_once()
    else:
        results = aggregate_repeats([run_once() for _ in range(opts["repeat"])])

    comparison = None
    if opts["baseline"]:
        comparison = compare_to_baseline(results, load_baseline(opts["baseline"]))

    redact = bool(opts["redact"])
    for path, content in (
        (opts["json_path"], to_json(results, comparison, redact=redact)),
        (opts["md_path"], to_markdown(results, comparison, redact=redact)),
        (opts["html_path"], to_html(results, comparison, redact=redact)),
        (opts["junit_path"], to_junit(results, comparison, redact=redact)),
    ):
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(content)

    if opts["history_path"]:
        append_history(
            opts["history_path"],
            build_history_record(
                results, cases, dataset_meta,
                cases_path=args.cases, model=opts["model"] or "",
            ),
        )

    s = summarize(results)
    for r in results:
        mark = "PASS" if r.passed else "FAIL"
        detail = r.error or "; ".join(
            c.detail for c in r.checks
            if not c.passed or c.type in ("similarity", "embedding_similarity", "llm_judge")
        )
        if r.runs > 1:
            detail = (
                f"passed {r.effective_pass_count}/{r.runs} runs"
                + (" (flaky)" if r.flaky else "")
                + (f"; {detail}" if detail else "")
            )
        print(f"[{mark}] {r.case_id}" + (f" - {detail}" if detail else ""))
    print(
        f"\n{s['passed']}/{s['total']} passed ({s['pass_rate']:.1%}), "
        f"avg latency {s['avg_latency_ms']} ms, "
        + (f"avg TTFT {s['avg_ttft_ms']} ms, " if s["avg_ttft_ms"] is not None else "")
        + f"tokens {s['total_tokens']}, total cost {s['total_cost']}"
    )
    if s["repeat"] > 1:
        print(
            f"Flaky: {s['flaky_count']}/{s['total']} cases "
            f"({s['flaky_rate']:.1%}), avg stability {s['avg_stability']:.1%}"
            + (f" — {', '.join(s['flaky_cases'])}" if s["flaky_cases"] else "")
        )
    if comparison:
        print("\n" + format_comparison(comparison))
        if comparison["regressed"]:
            return 1
    if (
        opts["max_flaky_rate"] is not None
        and s["flaky_rate"] > opts["max_flaky_rate"]
    ):
        print(
            f"Flaky rate {s['flaky_rate']:.1%} exceeds "
            f"--max-flaky-rate {opts['max_flaky_rate']:.1%}",
            file=sys.stderr,
        )
        return 1
    return 0 if s["pass_rate"] >= opts["min_pass_rate"] else 1


if __name__ == "__main__":
    sys.exit(main())

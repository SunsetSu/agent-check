"""Command line interface for agent-check."""
from __future__ import annotations

import argparse
import sys

from .compare import compare_to_baseline, format_comparison, load_baseline
from .core import Pricing, load_jsonl, run_with_answers, run_with_command, summarize
from .http_runner import ChatClient, calibrate_judge, make_embedder, make_llm_judge, run_with_http
from .report import to_html, to_json, to_markdown


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agent-check",
        description="Acceptance-test LLM/Agent outputs against a golden set.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run golden cases and check the outputs")
    run.add_argument("cases", help="golden cases file (JSONL)")
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--answers", help="answers file (JSONL with id/output/latency_ms)")
    source.add_argument(
        "--cmd",
        help="shell command to run per case; case input is passed on stdin, stdout is the output",
    )
    source.add_argument(
        "--model",
        help="call an OpenAI-compatible chat API with this model name",
    )
    run.add_argument("--base-url", default="https://api.openai.com/v1",
                     help="OpenAI-compatible API base URL (default: OpenAI)")
    run.add_argument("--api-key-env", default="OPENAI_API_KEY",
                     help="environment variable holding the API key")
    run.add_argument("--system-prompt", help="system prompt for the HTTP runner")
    run.add_argument("--judge-model",
                     help="model(s) for llm_judge checks, comma-separated for "
                          "majority voting (same base URL / key env)")
    run.add_argument("--embedding-model",
                     help="model for embedding_similarity checks")
    run.add_argument("--workers", type=int, default=1,
                     help="concurrent HTTP cases (default 1)")
    run.add_argument("--retries", type=int, default=2,
                     help="retries on rate-limit/server/network errors")
    run.add_argument("--price-input-per-1k", type=float, default=0.0,
                     help="input token price per 1K tokens, for cost tracking")
    run.add_argument("--price-output-per-1k", type=float, default=0.0,
                     help="output token price per 1K tokens, for cost tracking")
    run.add_argument("--baseline",
                     help="previous JSON report to compare against; "
                          "exit non-zero if any case regressed")
    run.add_argument("--timeout", type=float, default=120.0,
                     help="per-case timeout in seconds")
    run.add_argument("--min-pass-rate", type=float, default=1.0,
                     help="exit non-zero if pass rate is below this (default 1.0)")
    run.add_argument("--json", dest="json_path", help="write JSON report to this path")
    run.add_argument("--md", dest="md_path", help="write Markdown report to this path")
    run.add_argument("--html", dest="html_path", help="write HTML report to this path")

    cal = sub.add_parser("calibrate", help="measure judge agreement with human labels")
    cal.add_argument("calibration", help="JSONL with input/output/rubric/expected_passed")
    cal.add_argument("--judge-model", required=True,
                     help="judge model(s), comma-separated for majority voting")
    cal.add_argument("--base-url", default="https://api.openai.com/v1")
    cal.add_argument("--api-key-env", default="OPENAI_API_KEY")
    cal.add_argument("--min-agreement", type=float, default=0.8,
                     help="exit non-zero below this agreement rate (default 0.8)")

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

    cases = load_jsonl(args.cases)
    pricing = Pricing(args.price_input_per_1k, args.price_output_per_1k)
    judge = None
    if args.judge_model:
        judge = build_judge(args.judge_model, args.base_url, args.api_key_env, args.timeout)
    embedder = None
    if args.embedding_model:
        embedder = make_embedder(
            ChatClient(args.base_url, args.embedding_model, args.api_key_env, args.timeout)
        )

    if args.answers:
        results = run_with_answers(cases, load_jsonl(args.answers), judge=judge, pricing=pricing, embedder=embedder)
    elif args.cmd:
        results = run_with_command(cases, args.cmd, timeout=args.timeout, judge=judge, embedder=embedder)
    else:
        client = ChatClient(
            args.base_url, args.model, args.api_key_env, args.timeout,
            system_prompt=args.system_prompt, retries=args.retries,
        )
        results = run_with_http(cases, client, judge=judge, pricing=pricing,
                                embedder=embedder, workers=args.workers)

    comparison = None
    if args.baseline:
        comparison = compare_to_baseline(results, load_baseline(args.baseline))

    for path, content in (
        (args.json_path, to_json(results, comparison)),
        (args.md_path, to_markdown(results, comparison)),
        (args.html_path, to_html(results, comparison)),
    ):
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(content)

    s = summarize(results)
    for r in results:
        mark = "PASS" if r.passed else "FAIL"
        detail = r.error or "; ".join(
            c.detail for c in r.checks if not c.passed or c.type in ("similarity", "embedding_similarity", "llm_judge")
        )
        print(f"[{mark}] {r.case_id}" + (f" - {detail}" if detail else ""))
    print(
        f"\n{s['passed']}/{s['total']} passed ({s['pass_rate']:.1%}), "
        f"avg latency {s['avg_latency_ms']} ms, "
        f"tokens {s['total_tokens']}, total cost {s['total_cost']}"
    )
    if comparison:
        print("\n" + format_comparison(comparison))
        if comparison["regressed"]:
            return 1
    return 0 if s["pass_rate"] >= args.min_pass_rate else 1


if __name__ == "__main__":
    sys.exit(main())

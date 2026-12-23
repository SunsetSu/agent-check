import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import ClassVar

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_check.cli import main
from agent_check.core import aggregate_repeats, evaluate_case, summarize
from agent_check.http_runner import ChatClient
from agent_check.matrix import (
    compare_models,
    format_matrix,
    matrix_to_json,
    matrix_to_markdown,
    parse_price_specs,
)
from agent_check.report import to_html, to_json, to_junit, to_markdown

CASES = [
    {"id": "total", "input": "单价 320 数量 4 总价", "checks": [
        {"type": "contains", "value": "1280"}]},
    {"id": "city", "input": "上海天气", "checks": [
        {"type": "contains", "value": "上海"}]},
]


class _MockHandler(BaseHTTPRequestHandler):
    """Model-dependent mock: good passes, bad fails, flaky alternates."""

    counters: ClassVar[dict[str, int]] = {}

    def log_message(self, *args):  # silence
        pass

    def _answer(self, model: str, prompt: str) -> str:
        if model == "bad-model":
            return "不知道"
        if model == "flaky-model":
            key = prompt
            seen = self.counters.get(key, 0)
            self.counters[key] = seen + 1
            if seen % 2 == 1:
                return "不知道"
        return "总价 1280 元，上海晴天"

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        model = payload.get("model", "")
        prompt = payload["messages"][-1]["content"]
        text = self._answer(model, prompt)
        if payload.get("stream"):
            events = [
                {"choices": [{"delta": {"content": text}}]},
                {"choices": [], "usage": {"prompt_tokens": 10,
                                           "completion_tokens": 5}},
            ]
            body = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
            body += "data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(body.encode("utf-8"))
        else:
            body = json.dumps({
                "choices": [{"message": {"content": text}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            })
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body.encode("utf-8"))


@pytest.fixture()
def mock_server():
    _MockHandler.counters = {}
    server = HTTPServer(("127.0.0.1", 0), _MockHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()


# ---------- multi-model matrix ----------

def test_parse_price_specs():
    prices = parse_price_specs(["gpt-4o=0.0025/0.01", "mini = 0.1 / 0.2"])
    assert prices["gpt-4o"].input_per_1k == 0.0025
    assert prices["mini"].output_per_1k == 0.2
    assert parse_price_specs(None) == {}
    with pytest.raises(ValueError, match="invalid --price"):
        parse_price_specs(["gpt-4o"])
    with pytest.raises(ValueError, match="invalid --price"):
        parse_price_specs(["gpt-4o=abc/def"])


def test_compare_models_matrix(mock_server):
    clients = [
        ChatClient(mock_server, "good-model", "NOPE_KEY", timeout=10),
        ChatClient(mock_server, "bad-model", "NOPE_KEY", timeout=10),
    ]
    matrix = compare_models(
        CASES, clients,
        pricing_by_model=parse_price_specs(["good-model=1/2"]),
    )
    assert matrix["total_cases"] == 2
    assert matrix["best_model"] == "good-model"
    good, bad = matrix["models"]
    assert good["summary"]["pass_rate"] == 1.0
    assert good["failed_cases"] == []
    # 2 cases x (10 prompt @1/1k + 5 completion @2/1k) = 2 x 0.02
    assert good["summary"]["total_cost"] == pytest.approx(0.04)
    assert good["summary"]["total_tokens"] == 30
    assert bad["summary"]["pass_rate"] == 0.0
    assert bad["failed_cases"] == ["total", "city"]
    assert bad["summary"]["total_cost"] is None  # no pricing given

    table = format_matrix(matrix)
    assert "good-model" in table and "100.0%" in table
    assert "Best model: good-model" in table
    md = matrix_to_markdown(matrix)
    assert "| bad-model | 0/2 | 0.0% |" in md
    payload = json.loads(matrix_to_json(matrix))
    assert payload["models"][0]["cases"][0]["output"].startswith("总价")


def test_compare_models_streaming_ttft(mock_server):
    clients = [
        ChatClient(mock_server, "good-model", "NOPE_KEY", timeout=10, stream=True),
        ChatClient(mock_server, "bad-model", "NOPE_KEY", timeout=10, stream=True),
    ]
    matrix = compare_models(CASES, clients, workers=2)
    for entry in matrix["models"]:
        assert entry["summary"]["avg_ttft_ms"] is not None
        assert entry["summary"]["avg_ttft_ms"] >= 0


def test_cli_compare_models(mock_server, tmp_path, capsys):
    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in CASES),
        encoding="utf-8",
    )
    out_json = tmp_path / "matrix.json"
    out_md = tmp_path / "matrix.md"
    code = main([
        "compare-models", str(cases),
        "--models", "good-model,bad-model",
        "--base-url", mock_server,
        "--api-key-env", "NOPE_KEY",
        "--price", "good-model=1/2",
        "--json", str(out_json), "--md", str(out_md),
    ])
    assert code == 0
    printed = capsys.readouterr().out
    assert "Best model: good-model" in printed
    assert json.loads(out_json.read_text(encoding="utf-8"))["best_model"] == "good-model"
    assert "model comparison" in out_md.read_text(encoding="utf-8")

    # CI gate: best model is perfect, so 0.5 passes and 1.1 fails.
    base = ["compare-models", str(cases), "--models", "good-model,bad-model",
            "--base-url", mock_server, "--api-key-env", "NOPE_KEY"]
    assert main(base + ["--min-pass-rate", "0.5"]) == 0
    assert main(base + ["--min-pass-rate", "1.1"]) == 1
    with pytest.raises(SystemExit):
        main(["compare-models", str(cases), "--models", "only-one"])


# ---------- flaky detection ----------

def _result(case_id, passed, latency=100.0):
    case = {"id": case_id, "checks": [{"type": "contains", "value": "ok"}]}
    return evaluate_case(case, "ok" if passed else "no", latency_ms=latency)


def test_aggregate_repeats_and_summary():
    runs = [
        [_result("a", True), _result("b", True), _result("c", False)],
        [_result("a", False), _result("b", True), _result("c", False)],
        [_result("a", True), _result("b", True), _result("c", False)],
    ]
    results = aggregate_repeats(runs)
    a, b, c = results
    assert a.flaky and a.pass_count == 2 and a.runs == 3
    assert not a.passed  # strict: flaky fails the gate
    assert a.stability == pytest.approx(2 / 3)
    assert b.passed and not b.flaky and b.stability == 1.0
    assert not c.passed and not c.flaky  # always fails: broken, not flaky

    s = summarize(results)
    assert s["repeat"] == 3
    assert s["flaky_cases"] == ["a"]
    assert s["flaky_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert s["avg_stability"] == pytest.approx((2 / 3 + 1 + 1) / 3, abs=1e-4)
    assert s["passed"] == 1  # only b passes every run


def test_repeat_one_behaves_as_before():
    single = [_result("a", True), _result("b", False)]
    assert aggregate_repeats([single]) == single
    s = summarize(single)
    assert s["repeat"] == 1 and s["flaky_count"] == 0
    assert "Flaky" not in to_markdown(single)
    payload = json.loads(to_json(single))
    assert payload["cases"][0]["runs"] == 1
    assert payload["cases"][0]["flaky"] is False


def test_flaky_in_all_reports():
    runs = [[_result("a", True)], [_result("a", False)]]
    results = aggregate_repeats(runs)
    payload = json.loads(to_json(results))
    assert payload["summary"]["flaky_cases"] == ["a"]
    assert payload["cases"][0]["pass_rate"] == 0.5
    md = to_markdown(results)
    assert "Flaky cases: 1" in md and "## Flaky cases" in md
    assert "FLAKY 1/2 runs" in to_html(results)
    assert "flaky: passed 1/2 runs" in to_junit(results)


def test_cli_repeat_flaky_gate(mock_server, tmp_path, capsys):
    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in CASES),
        encoding="utf-8",
    )
    base = ["run", str(cases), "--model", "flaky-model",
            "--base-url", mock_server, "--api-key-env", "NOPE_KEY",
            "--no-config", "--repeat", "4", "--min-pass-rate", "0"]
    # Both cases alternate pass/fail -> flaky rate 100%.
    assert main(base + ["--max-flaky-rate", "0.1"]) == 1
    printed = capsys.readouterr().out
    assert "Flaky: 2/2 cases (100.0%)" in printed
    assert "(flaky)" in printed
    _MockHandler.counters = {}
    assert main(base + ["--max-flaky-rate", "1.0"]) == 0


def test_cli_repeat_with_answers_is_deterministic(tmp_path, capsys):
    cases = tmp_path / "cases.jsonl"
    answers = tmp_path / "answers.jsonl"
    cases.write_text(json.dumps(CASES[0], ensure_ascii=False), encoding="utf-8")
    answers.write_text(
        json.dumps({"id": "total", "output": "1280", "latency_ms": 50}),
        encoding="utf-8",
    )
    code = main([
        "run", str(cases), "--answers", str(answers), "--no-config",
        "--repeat", "3", "--max-flaky-rate", "0",
    ])
    assert code == 0
    assert "passed 3/3 runs" in capsys.readouterr().out


# ---------- docs ----------

def test_docs_site_and_comparison_exist():
    root = Path(__file__).resolve().parents[1]
    index = (root / "docs" / "index.html").read_text(encoding="utf-8")
    for needle in ("demo.gif", "compare-models", "--repeat", "tool_calls",
                   "prefers-color-scheme", "jokerlei-agent-check"):
        assert needle in index
    comparison = (root / "docs" / "comparison.md").read_text(encoding="utf-8")
    for name in ("Promptfoo", "DeepEval", "Ragas", "agent-check"):
        assert name in comparison

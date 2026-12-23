import json
import sys
import threading
import xml.etree.ElementTree as ET
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_check.cli import main
from agent_check.config import _parse_toml_subset, load_config
from agent_check.core import check_tool_calls, evaluate_case, run_with_answers
from agent_check.history import (
    append_history,
    build_history_record,
    dataset_hash,
    format_history,
    load_history,
    split_dataset_meta,
)
from agent_check.http_runner import ChatClient, run_with_http
from agent_check.plugins import PluginError, load_plugins
from agent_check.redact import redact_text
from agent_check.report import to_html, to_json, to_junit, to_markdown

# ---------- tool-call trajectory ----------

ACTUAL = [
    {"name": "search", "arguments": {"q": "上海", "page": 1}},
    {"name": "book", "arguments": {"id": 7}},
]


def test_tool_calls_exact_with_argument_subset():
    ok, _ = check_tool_calls(
        [{"name": "search", "arguments": {"q": "上海"}}, {"name": "book"}], ACTUAL, "exact"
    )
    assert ok
    ok, detail = check_tool_calls([{"name": "book"}, {"name": "search"}], ACTUAL, "exact")
    assert not ok and "mismatch" in detail
    ok, _ = check_tool_calls(
        [{"name": "search", "arguments": {"q": "北京"}}, {"name": "book"}], ACTUAL, "exact"
    )
    assert not ok


def test_tool_calls_subsequence_and_set():
    assert check_tool_calls([{"name": "book"}], ACTUAL, "subsequence")[0]
    assert not check_tool_calls(
        [{"name": "book"}, {"name": "search"}], ACTUAL, "subsequence"
    )[0]
    assert check_tool_calls(
        [{"name": "book"}, {"name": "search", "arguments": {"q": "上海"}}], ACTUAL, "set"
    )[0]
    assert not check_tool_calls([{"name": "book"}], ACTUAL, "set")[0]
    assert not check_tool_calls([], ACTUAL, "bogus")[0]


def test_tool_calls_from_answers_openai_format():
    cases = [{"id": "a", "checks": [
        {"type": "tool_calls", "expected": [{"name": "get_weather",
                                            "arguments": {"city": "上海"}}]},
    ]}]
    answers = [{"id": "a", "output": "晴", "tool_calls": [
        {"id": "call_1", "type": "function",
         "function": {"name": "get_weather", "arguments": '{"city": "上海", "unit": "c"}'}},
    ]}]
    results = run_with_answers(cases, answers)
    assert results[0].passed
    assert results[0].tool_calls[0]["name"] == "get_weather"


# ---------- JUnit XML ----------

def test_junit_xml_structure_and_escaping():
    cases = [
        {"id": "ok", "checks": [{"type": "contains", "value": "x"}]},
        {"id": 'bad<&"', "checks": [{"type": "contains", "value": "y"}]},
    ]
    results = run_with_answers(cases, [
        {"id": "ok", "output": "x", "latency_ms": 100},
        {"id": 'bad<&"', "output": "nope <tag>", "latency_ms": 200},
    ])
    root = ET.fromstring(to_junit(results))
    suite = root.find("testsuite")
    assert suite is not None
    assert suite.get("tests") == "2" and suite.get("failures") == "1"
    failures = root.findall(".//failure")
    assert len(failures) == 1 and "contains" in (failures[0].get("message") or "")


# ---------- config file ----------

def test_config_load_and_normalize(tmp_path):
    cfg = tmp_path / "agent-check.toml"
    cfg.write_text(
        'model = "gpt-4o-mini"\nmin-pass-rate = 0.9\nworkers = 4\n'
        'json = "r.json"\nplugin = "checks.py"\nstream = true\n',
        encoding="utf-8",
    )
    values = load_config(str(cfg))
    assert values["model"] == "gpt-4o-mini"
    assert values["min_pass_rate"] == 0.9
    assert values["json_path"] == "r.json"
    assert values["plugin"] == ["checks.py"]
    assert values["stream"] is True


def test_config_toml_subset_parser_py310_fallback():
    data = _parse_toml_subset(
        '# comment\nmodel = "m"\nworkers = 2\nratio = 0.5\nflag = false\n'
        'plugin = ["a.py", "b.py"]\n[agent-check]\nredact = true\n'
    )
    assert data["model"] == "m" and data["workers"] == 2
    assert data["plugin"] == ["a.py", "b.py"]
    assert data["agent-check"]["redact"] is True


def test_cli_config_precedence(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "cases.jsonl").write_text(
        '{"id": "a", "input": "hi", "checks": [{"type": "contains", "value": "x"}]}\n',
        encoding="utf-8",
    )
    (tmp_path / "answers.jsonl").write_text(
        '{"id": "a", "output": "nope"}\n', encoding="utf-8"
    )
    # Config sets min_pass_rate 0 (pass), CLI overrides back to 1.0 (fail).
    (tmp_path / "agent-check.toml").write_text(
        'answers = "answers.jsonl"\nmin_pass_rate = 0.0\n', encoding="utf-8"
    )
    assert main(["run", "cases.jsonl"]) == 0
    assert main(["run", "cases.jsonl", "--min-pass-rate", "1.0"]) == 1


# ---------- history / dataset version ----------

def test_dataset_meta_and_hash():
    rows = [
        {"_meta": {"dataset_version": "v3"}},
        {"id": "a", "checks": []},
    ]
    cases, meta = split_dataset_meta(rows)
    assert len(cases) == 1 and meta["dataset_version"] == "v3"
    assert dataset_hash(cases) == dataset_hash([{"id": "a", "checks": []}])
    assert dataset_hash(cases) != dataset_hash([{"id": "b", "checks": []}])


def test_history_append_and_trend(tmp_path):
    path = str(tmp_path / "history.jsonl")
    cases = [{"id": "a", "checks": [{"type": "contains", "value": "x"}]}]
    bad = run_with_answers(cases, [{"id": "a", "output": "no", "latency_ms": 100}])
    good = run_with_answers(cases, [{"id": "a", "output": "x", "latency_ms": 80}])
    append_history(path, build_history_record(bad, cases, {"dataset_version": "v1"}))
    append_history(path, build_history_record(good, cases, {"dataset_version": "v1"}))
    records = load_history(path)
    assert len(records) == 2
    assert records[0]["pass_rate"] == 0.0 and records[1]["pass_rate"] == 1.0
    text = format_history(records)
    assert "v1" in text and "+100.0%" in text and "2 runs" in text
    assert main(["history", path]) == 0
    assert "No history" in format_history([])


# ---------- plugins ----------

def test_plugin_loading_and_check(tmp_path):
    plugin = tmp_path / "my_checks.py"
    plugin.write_text(
        "def check_no_hedging(case, output, context):\n"
        "    return ('可能' not in output), 'hedging' \n"
        "CHECKS = {'always_ok': lambda case, output, context: True}\n",
        encoding="utf-8",
    )
    plugins = load_plugins([str(plugin)])
    assert set(plugins) == {"no_hedging", "always_ok"}
    case = {"id": "p", "checks": [{"type": "no_hedging"}, {"type": "always_ok"}]}
    assert evaluate_case(case, "总价 1280 元", plugins=plugins).passed
    assert not evaluate_case(case, "可能 1280 元", plugins=plugins).passed


def test_plugin_errors_are_clear(tmp_path):
    with pytest.raises(PluginError, match="not found"):
        load_plugins([str(tmp_path / "missing.py")])
    empty = tmp_path / "empty.py"
    empty.write_text("X = 1\n", encoding="utf-8")
    with pytest.raises(PluginError, match="defines no checks"):
        load_plugins([str(empty)])
    broken = tmp_path / "broken.py"
    broken.write_text("raise RuntimeError('boom')\n", encoding="utf-8")
    with pytest.raises(PluginError, match="failed to load"):
        load_plugins([str(broken)])


# ---------- PII redaction ----------

def test_redact_text_patterns():
    text = (
        "联系 zhang.san@example.com，手机 13812345678，"
        "身份证 310101199001011234，银行卡 6222021234567890123"
    )
    redacted = redact_text(text)
    assert "zhang.san@" not in redacted and "z***@example.com" in redacted
    assert "13812345678" not in redacted and "138****5678" in redacted
    assert "310101199001011234" not in redacted and "310101********1234" in redacted
    assert "6222021234567890123" not in redacted and "6222" in redacted


def test_redact_applies_to_all_reports():
    cases = [{"id": "a", "checks": [{"type": "contains", "value": "手机"}]}]
    results = run_with_answers(
        cases, [{"id": "a", "output": "手机 13900001111", "latency_ms": 10}]
    )
    for rendered in (
        to_json(results, redact=True),
        to_markdown(results, redact=True),
        to_html(results, redact=True),
        to_junit(results, redact=True),
    ):
        assert "13900001111" not in rendered
    assert "13900001111" in to_json(results)  # default off


# ---------- streaming TTFT + HTTP tool calls (mock server) ----------

class _MockHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # silence
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        if payload.get("stream"):
            events = [
                {"choices": [{"delta": {"content": "总价"}}]},
                {"choices": [{"delta": {"content": " 1280 元"}}]},
                {"choices": [{"delta": {"tool_calls": [
                    {"index": 0, "function": {"name": "save_report",
                                              "arguments": '{"total":'}}]}}]},
                {"choices": [{"delta": {"tool_calls": [
                    {"index": 0, "function": {"arguments": " 1280}"}}]}}]},
                {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5}},
            ]
            body = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
            body += "data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(body.encode("utf-8"))
        else:
            body = json.dumps({
                "choices": [{"message": {
                    "content": None,
                    "tool_calls": [{"id": "c1", "type": "function", "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "上海"}'}}],
                }}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 3},
            })
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body.encode("utf-8"))


@pytest.fixture()
def mock_server():
    server = HTTPServer(("127.0.0.1", 0), _MockHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()


def test_streaming_ttft_and_tool_calls(mock_server):
    client = ChatClient(mock_server, "mock", "NOPE_KEY", timeout=10, stream=True)
    cases = [{"id": "s", "input": "算总价", "checks": [
        {"type": "contains", "value": "1280"},
        {"type": "max_ttft_ms", "value": 5000},
        {"type": "tool_calls", "expected": [
            {"name": "save_report", "arguments": {"total": 1280}}]},
    ]}]
    results = run_with_http(cases, client)
    assert results[0].passed, [c.detail for c in results[0].checks]
    assert results[0].ttft_ms is not None and results[0].ttft_ms >= 0
    assert results[0].output == "总价 1280 元"
    assert results[0].prompt_tokens == 10


def test_http_tool_calls_non_streaming(mock_server):
    client = ChatClient(mock_server, "mock", "NOPE_KEY", timeout=10)
    cases = [{"id": "t", "input": "上海天气", "checks": [
        {"type": "tool_calls", "expected": [
            {"name": "get_weather", "arguments": {"city": "上海"}}]},
    ]}]
    results = run_with_http(cases, client)
    assert results[0].passed
    assert results[0].tool_calls[0]["arguments"] == {"city": "上海"}


def test_max_ttft_without_stream_fails_loudly():
    case = {"id": "a", "checks": [{"type": "max_ttft_ms", "value": 100}]}
    assert not evaluate_case(case, "ok").passed
    assert evaluate_case(case, "ok", ttft_ms=50).passed

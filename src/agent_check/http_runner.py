"""OpenAI-compatible HTTP runner, embeddings, and LLM-as-judge.

Works with any endpoint that speaks the OpenAI chat-completions API
(OpenAI, DeepSeek, Qwen/DashScope compatible mode, local vLLM/Ollama
gateways, ...). Uses only the standard library. Supports retries with
backoff, concurrent execution, multi-turn cases, multi-judge voting,
and judge calibration.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .core import (
    CaseResult,
    Embedder,
    Judge,
    PluginCheck,
    Pricing,
    case_messages,
    evaluate_case,
    normalize_tool_calls,
)


class ApiError(Exception):
    """Classified API failure: kind is auth / rate_limit / server / network / bad_response."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


class ChatClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str = "OPENAI_API_KEY",
        timeout: float = 120.0,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        retries: int = 2,
        stream: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = os.environ.get(api_key_env, "")
        self.timeout = timeout
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.retries = retries
        self.stream = stream

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        last_error: ApiError | None = None
        for attempt in range(self.retries + 1):
            request = urllib.request.Request(
                f"{self.base_url}{path}",
                data=data,
                headers={
                    "Content-Type": "application/json",
                    **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}),
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    result: dict[str, Any] = json.loads(response.read().decode("utf-8"))
                    return result
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", "replace")[:300]
                if exc.code in (401, 403):
                    raise ApiError("auth", f"HTTP {exc.code} authentication failed: {body}") from exc
                kind = "rate_limit" if exc.code == 429 else "server"
                last_error = ApiError(kind, f"HTTP {exc.code}: {body}")
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = ApiError("network", f"network error: {exc}")
            except json.JSONDecodeError as exc:
                raise ApiError("bad_response", f"response is not JSON: {exc}") from exc
            if attempt < self.retries:
                time.sleep(min(2**attempt, 8))  # 1s, 2s, 4s... backoff
        assert last_error is not None
        raise last_error

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}),
        }

    def _chat_stream(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        """Stream a chat completion (SSE), recording TTFT and tool calls.

        Retries apply only until the first byte arrives; once tokens are
        flowing a failure is reported rather than silently restarted.
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        data = json.dumps(payload).encode("utf-8")
        last_error: ApiError | None = None
        for attempt in range(self.retries + 1):
            request = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=data, headers=self._headers(), method="POST",
            )
            start = time.perf_counter()
            try:
                response = urllib.request.urlopen(request, timeout=self.timeout)
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", "replace")[:300]
                if exc.code in (401, 403):
                    raise ApiError(
                        "auth", f"HTTP {exc.code} authentication failed: {body}"
                    ) from exc
                kind = "rate_limit" if exc.code == 429 else "server"
                last_error = ApiError(kind, f"HTTP {exc.code}: {body}")
                if attempt < self.retries:
                    time.sleep(min(2**attempt, 8))
                    continue
                raise last_error from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = ApiError("network", f"network error: {exc}")
                if attempt < self.retries:
                    time.sleep(min(2**attempt, 8))
                    continue
                raise last_error from exc

            ttft_ms: float | None = None
            chunks: list[str] = []
            tool_parts: dict[int, dict[str, Any]] = {}
            usage: dict[str, Any] = {}
            with response:
                for raw_line in response:
                    line = raw_line.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_text = line[len("data:"):].strip()
                    if data_text == "[DONE]":
                        break
                    try:
                        event = json.loads(data_text)
                    except json.JSONDecodeError:
                        continue
                    if event.get("usage"):
                        usage = event["usage"]
                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content")
                    if content:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - start) * 1000
                        chunks.append(str(content))
                    for part in delta.get("tool_calls") or []:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - start) * 1000
                        index = int(part.get("index", len(tool_parts)))
                        slot = tool_parts.setdefault(
                            index, {"name": "", "arguments": ""}
                        )
                        fn = part.get("function") or {}
                        if fn.get("name"):
                            slot["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            slot["arguments"] += str(fn["arguments"])
            latency_ms = (time.perf_counter() - start) * 1000
            return {
                "output": "".join(chunks),
                "latency_ms": latency_ms,
                "ttft_ms": ttft_ms,
                "tool_calls": normalize_tool_calls(
                    [tool_parts[i] for i in sorted(tool_parts)]
                ),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
            }
        assert last_error is not None
        raise last_error


    def chat(self, user_input: str) -> dict[str, Any]:
        return self.chat_messages(
            case_messages({"input": user_input}, self.system_prompt)
        )

    def chat_messages(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        """Return output/latency/ttft/tool_calls/token usage for one case."""
        if self.stream:
            return self._chat_stream(messages)
        start = time.perf_counter()
        data = self._post(
            "/chat/completions",
            {"model": self.model, "messages": messages, "temperature": self.temperature},
        )
        latency_ms = (time.perf_counter() - start) * 1000
        try:
            message = data["choices"][0]["message"]
            output = message.get("content") or ""
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ApiError("bad_response", f"unexpected response shape: {str(data)[:300]}") from exc
        usage = data.get("usage") or {}
        return {
            "output": output,
            "latency_ms": latency_ms,
            "ttft_ms": None,
            "tool_calls": normalize_tool_calls(message.get("tool_calls") or []),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
        }

    def embed(self, text: str) -> list[float]:
        data = self._post("/embeddings", {"model": self.model, "input": text})
        try:
            return [float(x) for x in data["data"][0]["embedding"]]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ApiError("bad_response", f"unexpected embedding response: {str(data)[:300]}") from exc


def make_embedder(client: ChatClient) -> Embedder:
    cache: dict[str, list[float]] = {}

    def embedder(text: str) -> list[float]:
        if text not in cache:
            cache[text] = client.embed(text)
        return cache[text]

    return embedder


def run_with_http(
    cases: list[dict[str, Any]],
    client: ChatClient,
    judge: Judge | None = None,
    pricing: Pricing | None = None,
    embedder: Embedder | None = None,
    workers: int = 1,
    plugins: dict[str, PluginCheck] | None = None,
) -> list[CaseResult]:
    def run_one(case: dict[str, Any]) -> CaseResult:
        case_id = str(case.get("id", ""))
        try:
            answer = client.chat_messages(case_messages(case, client.system_prompt))
        except ApiError as exc:
            return CaseResult(case_id, False, error=f"[{exc.kind}] {exc}")
        return evaluate_case(
            case,
            answer["output"],
            answer["latency_ms"],
            judge=judge,
            embedder=embedder,
            prompt_tokens=answer["prompt_tokens"],
            completion_tokens=answer["completion_tokens"],
            pricing=pricing,
            ttft_ms=answer.get("ttft_ms"),
            tool_calls=answer.get("tool_calls") or [],
            plugins=plugins,
        )

    if workers <= 1:
        return [run_one(case) for case in cases]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run_one, cases))  # preserves case order


_JUDGE_PROMPT = """You are a strict evaluator. Judge whether the assistant's answer satisfies the rubric.

User input:
{input}

Assistant answer:
{output}

Rubric:
{rubric}

Reply with JSON only, no other text:
{{"passed": true or false, "reason": "one short sentence"}}"""


def _single_judge(client: ChatClient) -> Judge:
    def judge(
        case: dict[str, Any], output: str, check: dict[str, Any]
    ) -> tuple[bool, str]:
        rubric = str(
            check.get("rubric")
            or check.get("value")
            or "The answer is correct, complete, and does not hallucinate."
        )
        prompt = _JUDGE_PROMPT.format(
            input=case.get("input", ""), output=output, rubric=rubric
        )
        try:
            reply = client.chat(prompt)["output"]
            verdict = json.loads(reply[reply.index("{") : reply.rindex("}") + 1])
            return bool(verdict.get("passed")), f"judge: {verdict.get('reason', '')}"
        except Exception as exc:  # noqa: BLE001 - judge failures must not crash the run
            return False, f"judge error: {exc}"

    return judge


def make_llm_judge(clients: ChatClient | list[ChatClient]) -> Judge:
    """Build a judge; with several clients, majority vote decides."""
    if isinstance(clients, ChatClient):
        return _single_judge(clients)
    judges = [_single_judge(c) for c in clients]

    def ensemble(
        case: dict[str, Any], output: str, check: dict[str, Any]
    ) -> tuple[bool, str]:
        votes = [j(case, output, check) for j in judges]
        passed_votes = sum(1 for passed, _ in votes if passed)
        passed = passed_votes * 2 > len(votes)
        detail = f"judges {passed_votes}/{len(votes)} pass; " + " | ".join(
            d for _, d in votes
        )
        return passed, detail

    return ensemble


def calibrate_judge(
    judge: Judge, calibration_cases: list[dict[str, Any]]
) -> dict[str, Any]:
    """Measure judge agreement with human labels before trusting it.

    Each calibration case: {input, output, rubric, expected_passed}.
    Returns agreement rate and the disagreements, so a miscalibrated
    judge is caught instead of silently grading your golden set.
    """
    disagreements: list[dict[str, Any]] = []
    agreed = 0
    for item in calibration_cases:
        case = {"input": item.get("input", "")}
        check = {"type": "llm_judge", "rubric": item.get("rubric", "")}
        passed, detail = judge(case, str(item.get("output", "")), check)
        expected = bool(item.get("expected_passed"))
        if passed == expected:
            agreed += 1
        else:
            disagreements.append(
                {"input": item.get("input", ""), "expected_passed": expected,
                 "judge_passed": passed, "detail": detail}
            )
    total = len(calibration_cases)
    return {
        "total": total,
        "agreed": agreed,
        "agreement_rate": round(agreed / total, 4) if total else 0.0,
        "disagreements": disagreements,
    }

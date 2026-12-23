"""OpenAI-compatible HTTP runner and LLM-as-judge.

Works with any endpoint that speaks the OpenAI chat-completions API
(OpenAI, DeepSeek, Qwen/DashScope compatible mode, local vLLM/Ollama
gateways, ...). Uses only the standard library.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from .core import CaseResult, Judge, Pricing, evaluate_case


class ChatClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str = "OPENAI_API_KEY",
        timeout: float = 120.0,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = os.environ.get(api_key_env, "")
        self.timeout = timeout
        self.system_prompt = system_prompt
        self.temperature = temperature

    def chat(self, user_input: str) -> dict[str, Any]:
        """Return {output, latency_ms, prompt_tokens, completion_tokens}."""
        messages: list[dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": user_input})
        payload = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}),
            },
            method="POST",
        )
        start = time.perf_counter()
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
        latency_ms = (time.perf_counter() - start) * 1000
        usage = data.get("usage") or {}
        return {
            "output": data["choices"][0]["message"]["content"],
            "latency_ms": latency_ms,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
        }


def run_with_http(
    cases: list[dict[str, Any]],
    client: ChatClient,
    judge: Judge | None = None,
    pricing: Pricing | None = None,
) -> list[CaseResult]:
    results: list[CaseResult] = []
    for case in cases:
        case_id = str(case.get("id", ""))
        try:
            answer = client.chat(str(case.get("input", "")))
        except (urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError) as exc:
            results.append(CaseResult(case_id, False, error=f"HTTP runner error: {exc}"))
            continue
        results.append(
            evaluate_case(
                case,
                answer["output"],
                answer["latency_ms"],
                judge=judge,
                prompt_tokens=answer["prompt_tokens"],
                completion_tokens=answer["completion_tokens"],
                pricing=pricing,
            )
        )
    return results


_JUDGE_PROMPT = """You are a strict evaluator. Judge whether the assistant's answer satisfies the rubric.

User input:
{input}

Assistant answer:
{output}

Rubric:
{rubric}

Reply with JSON only, no other text:
{{"passed": true or false, "reason": "one short sentence"}}"""


def make_llm_judge(client: ChatClient) -> Judge:
    """Build a judge callable backed by a chat model."""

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
        except Exception as exc:
            return False, f"judge error: {exc}"

    return judge

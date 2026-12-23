"""Configuration file support (agent-check.toml).

Precedence: command-line flags > config file > built-in defaults. The file
is auto-discovered as ./agent-check.toml when present, or pointed at with
--config; --no-config disables discovery. Keys mirror the CLI flags with
underscores or dashes, at top level or under [agent-check] / [run]:

    model = "gpt-4o-mini"
    min_pass_rate = 0.95
    json = "report.json"
    plugin = ["checks_plugin.py"]

Uses tomllib on Python 3.11+; on 3.10 a small built-in parser covers the
flat key/value subset config files actually use here.
"""
from __future__ import annotations

import os
import re
from typing import Any

DEFAULT_CONFIG_NAME = "agent-check.toml"

# Config key -> CLI dest. Keys are normalized (dash -> underscore) first.
CONFIG_KEYS = {
    "answers": "answers",
    "cmd": "cmd",
    "model": "model",
    "base_url": "base_url",
    "api_key_env": "api_key_env",
    "system_prompt": "system_prompt",
    "judge_model": "judge_model",
    "embedding_model": "embedding_model",
    "workers": "workers",
    "retries": "retries",
    "price_input_per_1k": "price_input_per_1k",
    "price_output_per_1k": "price_output_per_1k",
    "baseline": "baseline",
    "timeout": "timeout",
    "min_pass_rate": "min_pass_rate",
    "json": "json_path",
    "json_path": "json_path",
    "md": "md_path",
    "md_path": "md_path",
    "html": "html_path",
    "html_path": "html_path",
    "junit": "junit_path",
    "junit_path": "junit_path",
    "history": "history_path",
    "history_path": "history_path",
    "plugin": "plugin",
    "plugins": "plugin",
    "stream": "stream",
    "redact": "redact",
    "repeat": "repeat",
    "max_flaky_rate": "max_flaky_rate",
}


class ConfigError(ValueError):
    """Raised when a config file cannot be parsed."""


def find_config(explicit: str | None, disabled: bool = False) -> str | None:
    if explicit:
        return explicit
    if disabled:
        return None
    return DEFAULT_CONFIG_NAME if os.path.isfile(DEFAULT_CONFIG_NAME) else None


def load_config(path: str) -> dict[str, Any]:
    """Load and normalize a config file into {cli_dest: value}."""
    if not os.path.isfile(path):
        raise ConfigError(f"config file not found: {path}")
    with open(path, "rb") as fh:
        raw = fh.read()
    try:
        import tomllib  # type: ignore[import-not-found]  # 3.11+ only

        data = tomllib.loads(raw.decode("utf-8"))
    except ModuleNotFoundError:
        data = _parse_toml_subset(raw.decode("utf-8"))
    except Exception as exc:
        raise ConfigError(f"invalid config {path}: {exc}") from exc

    flat: dict[str, Any] = {}
    for key, value in data.items():
        if isinstance(value, dict):
            if key.replace("-", "_") in ("agent_check", "run", "tool"):
                nested = value.get("agent-check", value) if key == "tool" else value
                if isinstance(nested, dict):
                    flat.update(nested)
            continue
        flat[key] = value

    normalized: dict[str, Any] = {}
    for key, value in flat.items():
        dest = CONFIG_KEYS.get(str(key).replace("-", "_"))
        if dest is not None:
            normalized[dest] = value
    if "plugin" in normalized and isinstance(normalized["plugin"], str):
        normalized["plugin"] = [normalized["plugin"]]
    return normalized


def _parse_toml_subset(text: str) -> dict[str, Any]:
    """Minimal TOML parser for flat configs (Python 3.10 fallback).

    Supports [section] headers, strings, ints, floats, booleans, and
    arrays of those. Enough for agent-check.toml; use 3.11+ for full TOML.
    """
    data: dict[str, Any] = {}
    section: dict[str, Any] = data
    for lineno, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            name = line[1:-1].strip().strip('"').strip("'")
            section = data.setdefault(name, {})
            if not isinstance(section, dict):
                raise ConfigError(f"config line {lineno}: bad section")
            continue
        match = re.match(r"^([A-Za-z0-9_-]+)\s*=\s*(.+)$", line)
        if not match:
            raise ConfigError(f"config line {lineno}: cannot parse {raw_line!r}")
        key, value_text = match.group(1), match.group(2).strip()
        # Strip a trailing comment outside quotes.
        if " #" in value_text and not value_text.startswith(('"', "'")):
            value_text = value_text.split(" #", 1)[0].strip()
        section[key] = _parse_value(value_text, lineno)
    return data


def _parse_value(text: str, lineno: int) -> Any:
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_parse_value(part.strip(), lineno) for part in inner.split(",") if part.strip()]
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        return text[1:-1]
    if text in ("true", "false"):
        return text == "true"
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        raise ConfigError(f"config line {lineno}: unsupported value {text!r}") from None

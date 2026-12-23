"""Custom check plugins (--plugin path.py).

A plugin is a local Python file the user explicitly points at; nothing is
loaded implicitly. It may define any of:

- ``CHECKS = {"my_check": fn, ...}``
- functions named ``check_<name>(case, output, context)``
- a single ``check(case, output, context)`` function, registered under the
  file's stem name.

Each function returns ``(passed, message)`` or a plain bool. ``context``
carries the check dict plus latency_ms / ttft_ms / tool_calls. Cases then
reference the check by name: ``{"type": "my_check", ...}``.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from typing import Any

from .core import PluginCheck


class PluginError(ValueError):
    """Raised when a plugin file cannot be loaded or defines no checks."""


def load_plugin_file(path: str) -> dict[str, PluginCheck]:
    if not os.path.isfile(path):
        raise PluginError(f"plugin file not found: {path}")
    module_name = f"agent_check_plugin_{abs(hash(os.path.abspath(path)))}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise PluginError(f"cannot load plugin file: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise PluginError(f"plugin {path} failed to load: {exc}") from exc

    checks: dict[str, PluginCheck] = {}
    declared: Any = getattr(module, "CHECKS", None)
    if isinstance(declared, dict):
        for name, fn in declared.items():
            if callable(fn):
                checks[str(name)] = fn
    for attr in dir(module):
        if attr.startswith("check_"):
            fn = getattr(module, attr)
            if callable(fn):
                checks.setdefault(attr[len("check_"):], fn)
    single = getattr(module, "check", None)
    if callable(single) and not checks:
        stem = os.path.splitext(os.path.basename(path))[0]
        checks[stem] = single
    if not checks:
        raise PluginError(
            f"plugin {path} defines no checks "
            "(expected CHECKS dict, check_<name> functions, or a check function)"
        )
    return checks


def load_plugins(paths: list[str]) -> dict[str, PluginCheck]:
    """Load all plugin files; later files may override earlier check names."""
    merged: dict[str, PluginCheck] = {}
    for path in paths:
        merged.update(load_plugin_file(path))
    return merged

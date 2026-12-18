"""Run settings that change between jobs without a restart or a code change.

Each is read when it is used, from (first match wins):

1. the environment, ``OPENTRAIN_<NAME>`` (``OPENTRAIN_EVAL_AGENT_SECONDS=1800``),
2. the project's ``opentrain.json`` (the folder in ``OPENTRAIN_PROJECT_ROOT``, set for the evaluator),
3. the global ``opentrain.json`` (``~/.config/opentrain``),
4. the default below.

So the agent or the person sets one by editing a file, and the next job uses it. What OpenTrain enforces
(sealed tasks, approvals) is not a setting.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

KNOWN: dict[str, tuple[type, Any, str]] = {
    "eval_agent_seconds": (float, None, "time each attempt gets before it is stopped and graded on what it left; "
                                        "default: the task's own (900 s). Keep it the same for Before and After."),
    "eval_workers": (int, 6, "sealed tasks scored at once, each in its own container"),
    "serve_vllm": (str, None, "vLLM version the model server runs (default: OpenTrain's tested pin)"),
    "serve_transformers": (str, None, "transformers version next to it (default: the one tested with the pin)"),
    "serve_max_model_len": (int, None, "context length the server allows (default: the catalog's, else 32768 or the "
                                          "model's own maximum when shorter)"),
    "serve_tool_parser": (str, None, "vLLM tool-call parser for a served model (default: from its chat template or "
                                     "family; `none` serves without one)"),
    "serve_reasoning_parser": (str, None, "vLLM reasoning parser for a served model (default: from its chat template "
                                          "or family; `none` serves without one)"),
    "serve_extra_args": (list, [], "extra `vllm serve` flags, e.g. [\"--gpu-memory-utilization\", \"0.85\"]"),
    "serve_scaledown_seconds": (int, 180, "idle seconds before the server scales to zero"),
    "serve_wait_seconds": (float, 1500.0, "how long a job waits for the server to answer before giving up"),
}


def _file(path: Path) -> dict[str, Any]:
    from opentrain.kernel.config import NAMES, read

    out: dict[str, Any] = {}
    for name in NAMES:
        try:
            out.update(read(path / name) or {})
        except Exception:  # noqa: BLE001 - an unreadable file is skipped, not fatal
            pass
    return out


def _sources() -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    root = os.environ.get("OPENTRAIN_PROJECT_ROOT")
    if root:
        for base in (Path(root), Path(root) / ".opentrain"):
            out.append((str(base / "opentrain.json"), _file(base)))
    try:
        from opentrain.kernel.config import global_dir

        out.append((str(global_dir() / "opentrain.json"), _file(global_dir())))
    except Exception:  # noqa: BLE001
        pass
    return out


def _cast(kind: type, value: Any) -> Any:
    if kind is list:
        return list(json.loads(value) if isinstance(value, str) else value)
    return kind(value)


def get(name: str) -> Any:
    """The setting's value now (see the module doc for where it is read)."""
    return where(name)[0]


def where(name: str) -> tuple[Any, str]:
    """The setting's value and where it came from, for the log line that says what a job ran with."""
    kind, default, _ = KNOWN[name]
    env = os.environ.get(f"OPENTRAIN_{name.upper()}")
    if env not in (None, ""):
        try:
            return _cast(kind, env), f"OPENTRAIN_{name.upper()}"
        except (TypeError, ValueError):
            pass
    for source, doc in _sources():
        if doc.get(name) not in (None, ""):
            try:
                return _cast(kind, doc[name]), source
            except (TypeError, ValueError):
                continue
    return default, "default"


def project_root(state: Path) -> str | None:
    """The project folder a state directory belongs to (its ``project.json``), for ``OPENTRAIN_PROJECT_ROOT``."""
    try:
        return json.loads((Path(state) / "project.json").read_text()).get("root")
    except (OSError, ValueError):
        return None

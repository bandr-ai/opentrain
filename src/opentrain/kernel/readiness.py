"""What a plan's steps need, checked when the plan is made, set up after it is approved.

There is no fixed checklist. Each step says what it needs: the agent may name anything in ``needs`` (``docker``,
``modal``, ``a GPU box over ssh``), and OpenTrain adds what it can infer from the step and the Trainfile (a
train step needs its trainer; scoring and sampling need somewhere to run task containers and the model they
score). Each need is checked by the part of OpenTrain that owns it: a trainer by its backend's own
``available()``, Docker by asking the daemon, this machine's room by ``machine``. A need nothing here knows
how to check is left for the agent to check before its step.

Checking only reads; nothing is installed or started here. A need ends in one of:

* ``ready``: there now.
* ``later``: missing, and something the agent can set up itself after the person approves (start Docker
  Desktop, install the trainer's SDK). The person is not asked.
* ``you``: missing, and only the person can provide it (an API key, a sign-in, installing Docker the first time).
* ``unknown``: nothing here can check it; the agent does, before its step.
"""

from __future__ import annotations

import re
import shutil
import time
from pathlib import Path
from typing import Any

YOU = re.compile(r"\b(key|token|login|log in|sign in|signed in|credential|account|password)\b", re.I)
"""A reason that only the person can fix: something of theirs is missing."""

TASKS = ("eval", "sample_base", "sample_version")
"""Step kinds that run tasks in containers and serve the model they score."""


def _need(name: str, state: str, detail: str, **extra: Any) -> dict[str, Any]:
    return {"name": name, "state": state, "detail": detail[:240], **extra}


def _docker() -> dict[str, Any]:
    from opentrain.evals.harbor import docker_problem

    if not (problem := docker_problem()):
        return _need("docker", "ready", "Docker is running")
    installed = bool(shutil.which("docker"))
    return _need("docker", "later" if installed else "you", problem,
                 fix="start Docker Desktop" if installed else "install Docker Desktop")


def _uv() -> dict[str, Any]:
    if shutil.which("uvx"):
        return _need("uv", "ready", "uv is installed")
    return _need("uv", "later", "uv is not installed; Harbor runs through uvx",
                 fix="curl -LsSf https://astral.sh/uv/install.sh | sh")


def _trainer(name: str, state: Path) -> dict[str, Any]:
    from opentrain.recipes.backends import get_backend

    try:
        ok, why = get_backend(name, state).available()
    except KeyError as exc:
        return _need(name, "unknown", str(exc).strip("'\""))
    except Exception as exc:  # noqa: BLE001 - a backend that cannot even say is a need to look at, not a crash
        return _need(name, "unknown", f"could not check: {exc}")
    if ok:
        return _need(name, "ready", why)
    return _need(name, "you" if YOU.search(why) else "later", why)


def _claude() -> dict[str, Any]:
    if shutil.which("claude") or shutil.which("codex"):
        return _need("claude", "ready", "Claude Code or Codex is installed (runs on your own login)")
    return _need("claude", "you", "neither Claude Code nor Codex is installed here",
                 fix="install Claude Code and sign in")


def _room() -> dict[str, Any]:
    """Not a pass or fail: how many task containers fit on this machine now, for the plan's time estimate."""
    from opentrain.evals.machine import fit, read

    try:
        n, why = fit(64, read())
    except Exception as exc:  # noqa: BLE001 - reading the machine never blocks a plan
        return _need("room", "unknown", f"could not read this machine: {exc}")
    return _need("room", "ready", why, containers=n)


def _check(name: str, state: Path) -> dict[str, Any]:
    from opentrain.recipes.backends import BACKENDS

    key = name.strip().lower()
    if key == "docker":
        return _docker()
    if key in ("uv", "uvx", "harbor"):
        return _uv()
    if key in ("claude", "codex", "frontier"):
        return _claude()
    if key in ("room", "machine", "capacity"):
        return _room()
    if key in BACKENDS:
        return _trainer(key, state)
    return _need(name.strip()[:60], "unknown", "nothing in OpenTrain checks this; the agent checks it before the step")


def inferred(kind: str, trainer: str | None) -> list[str]:
    """What a step of this kind needs, from the step and the Trainfile alone. Where tasks run is the agent's
    choice (Docker here, or Modal and the other Harbor environments), so it names that itself."""
    if kind in ("train", "ladder") and trainer:
        return [trainer]
    if kind in TASKS:
        return ["uv", "room", *([trainer] if trainer else [])]
    if kind in ("sample_frontier", "rewrite"):
        return ["claude"]
    if kind == "serve":
        return ["modal"]
    return []


def assess(project: Any, steps: list[dict[str, Any]], sid: str | None = None) -> dict[str, Any]:
    """Each step's needs, checked now (each distinct need once). ``sid``: the chat the plan is for, whose own trainer
    (``trainer_set``) is the one checked. Never raises: a check that fails says so."""
    try:
        from opentrain.kernel.trainfile import for_chat

        trainer = for_chat(project, sid).trainer
    except Exception:  # noqa: BLE001 - no Trainfile yet: only what the steps name
        trainer = None
    seen: dict[str, dict[str, Any]] = {}
    out = []
    for s in steps:
        names: list[str] = []
        for n in [*(s.get("needs") or []), *inferred(s.get("kind", ""), trainer)]:
            n = str(n).strip()
            if n and n.lower() not in (x.lower() for x in names):
                names.append(n)
        checked = []
        for n in names:
            if n.lower() not in seen:
                seen[n.lower()] = _check(n, project.state)
            checked.append(seen[n.lower()])
        out.append({"step": s.get("id"), "needs": checked})
    missing = [n for n in seen.values() if n["state"] in ("later", "you")]
    return {"checked_at": time.time(), "steps": out,
            "set_up_later": [n for n in missing if n["state"] == "later"],
            "needs_you": [n for n in missing if n["state"] == "you"],
            "unknown": [n for n in seen.values() if n["state"] == "unknown"],
            "room": seen.get("room")}

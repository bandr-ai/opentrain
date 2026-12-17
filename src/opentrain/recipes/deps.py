"""Whether a set of pinned packages installs together on a GPU image, checked for free before anything is built.

An image that cannot resolve fails its build minutes in, after the person has paid for nothing and waited for
it; a resolver answers in seconds, on this machine, for Linux and the image's Python. ``resolve`` runs uv's
resolver (``uv pip compile``) for the target platform and returns every version it picked, or the resolver's
own explanation of the conflict (which package caps which). Used before a researched framework is filed, before
a run with extra packages launches, and by the agent itself (``recipe deps``) while it works out a stack.

A check that cannot run (no uv here, no network) says so and refuses nothing: only a conflict the resolver
proved is a certain failure.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

PLATFORM = "x86_64-unknown-linux-gnu"
PYTHON = "3.12"
TIMEOUT_S = 300


def _uv() -> list[str] | None:
    if found := shutil.which("uv"):
        return [found]
    try:  # uv installed as a Python package
        import uv  # type: ignore[import-not-found]

        return [uv.find_uv_bin()]
    except Exception:  # noqa: BLE001 - not installed either way
        return None


def _cache() -> Path:
    from opentrain.kernel.home import home

    return Path(home()) / "deps-cache.json"


def resolve(pins: list[str], python: str = PYTHON, platform: str = PLATFORM) -> dict[str, Any]:
    """``{"ok": True, "resolved": {name: version}}``, ``{"ok": False, "conflict": the resolver's words}``, or
    ``{"ok": None, "why": ...}`` when it could not check. Answers for the same pins are kept (they do not
    change: every pin is exact)."""
    pins = [p.strip() for p in pins if p and p.strip()]
    key = hashlib.sha256(json.dumps([sorted(pins), python, platform]).encode()).hexdigest()[:24]
    try:
        seen = json.loads(_cache().read_text())
    except (OSError, ValueError, ImportError):
        seen = {}
    if key in seen:
        return seen[key]
    uv = _uv()
    if not uv:
        return {"ok": None, "why": "uv is not installed here, so the packages were not checked before the build "
                                   "(pip install uv)"}
    with tempfile.TemporaryDirectory() as d:
        req = Path(d) / "requirements.in"
        req.write_text("\n".join(pins) + "\n")
        try:
            p = subprocess.run([*uv, "pip", "compile", "--quiet", "--no-header", "--python-platform", platform,
                                "--python-version", python, str(req)], capture_output=True, text=True,
                               timeout=TIMEOUT_S, env={**os.environ, "UV_NO_PROGRESS": "1"})
        except (OSError, subprocess.SubprocessError) as e:
            return {"ok": None, "why": f"the resolver did not run ({type(e).__name__}: {e})"}
    if p.returncode != 0:
        err = (p.stderr or p.stdout).strip()
        if re.search(r"(?i)network|dns|connection|timed out|failed to fetch", err) and "No solution" not in err:
            return {"ok": None, "why": f"the resolver could not reach the package index: {err[-300:]}"}
        out: dict[str, Any] = {"ok": False, "conflict": _conflict(err)}
    else:
        out = {"ok": True, "resolved": dict(_pinned(p.stdout))}
    seen[key] = out
    try:
        _cache().parent.mkdir(parents=True, exist_ok=True)
        _cache().write_text(json.dumps(dict(list(seen.items())[-200:])))
    except (OSError, ImportError):
        pass
    return out


def _pinned(text: str):
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if m := re.match(r"^([A-Za-z0-9_.\-]+)(?:\[[^\]]*\])?==([^\s;]+)", line):
            yield m.group(1).lower(), m.group(2)
        elif m := re.match(r"^([A-Za-z0-9_.\-]+) @ (\S+)", line):
            yield m.group(1).lower(), m.group(2)


def _conflict(err: str) -> str:
    """The resolver's explanation, without its hints and noise: what caps what."""
    lines = [ln.strip() for ln in err.splitlines() if ln.strip() and not ln.strip().startswith("hint:")]
    text = " ".join(lines)
    text = re.sub(r"\s+", " ", text)
    return text[:1500]


def name(pin: str) -> str:
    """The package a pin names, normalized (``Flash_Attn[x]==1`` -> ``flash-attn``)."""
    return re.split(r"[\[=<>!~ @;]", pin.strip(), maxsplit=1)[0].lower().replace("_", "-")


def exact(pin: str) -> bool:
    """Pinned to one build: ``name==1.2.3`` or ``name @ <url>`` naming a commit or a file."""
    pin = pin.strip()
    if re.match(r"^[A-Za-z0-9_.\-]+(\[[^\]]*\])?==[A-Za-z0-9_.+!\-]+$", pin):
        return True
    return bool(re.match(r"^[A-Za-z0-9_.\-]+(\[[^\]]*\])? @ (git\+https://\S+@[0-9a-f]{40}|https://\S+"
                         r"(\.tar\.gz|\.zip|\.whl))$", pin))


def with_packages(pins, extra) -> tuple[str, ...]:
    """``pins`` with ``extra`` in place of the same packages, new ones after (as ``opentrain_modal`` builds)."""
    mine = {name(p): p for p in extra}
    return tuple([mine.pop(name(p), p) for p in pins] + list(mine.values()))


def said(result: dict[str, Any], picked: tuple[str, ...] = ()) -> str:
    """One line for a log or an answer."""
    if result.get("ok") is None:
        return f"not checked: {result.get('why')}"
    if not result["ok"]:
        return f"these packages cannot install together: {result['conflict']}"
    got = result["resolved"]
    show = [f"{n} {got[n]}" for n in picked if n in got] or [f"{len(got)} packages"]
    return "they install together: " + ", ".join(show)

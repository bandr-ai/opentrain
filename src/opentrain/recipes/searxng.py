"""A local SearXNG for web search, started by OpenTrain when Docker is here.

SearXNG is an open-source metasearch engine: it asks Google, Bing, Brave, DuckDuckGo, Startpage and others at once
and returns one merged list as JSON. Those engines block plain scripts; SearXNG is maintained to get through. It runs
on this machine only (127.0.0.1), needs no key and costs nothing.

``address()`` never waits: the first call starts the container in the background (the first pull is ~380 MB) and
returns None, so that search uses the other sources; later calls return the address once it answers.

- ``OPENTRAIN_SEARXNG=http://host:port`` uses that instance and starts nothing;
- ``OPENTRAIN_SEARXNG=off`` never starts one;
- no Docker, or Docker not running: None, and search goes on without it.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

from ..kernel.home import home

IMAGE = "docker.io/searxng/searxng:2026.10.24-ef0ec03da"
NAME = "opentrain-searxng"
PORT = int(os.environ.get("OPENTRAIN_SEARXNG_PORT") or 8899)
LOCAL = f"http://127.0.0.1:{PORT}"
RETRY = 600.0  # after a failed start, wait this long before trying Docker again

_lock = threading.Lock()
_state: dict[str, object] = {"ready": False, "starting": False, "failed_at": 0.0, "why": None}


def _settings() -> Path:
    d = home() / "searxng"
    d.mkdir(parents=True, exist_ok=True)
    f = d / "settings.yml"
    if not f.exists():
        # json on (the API this module reads), the bot limiter off (only this machine can reach it)
        f.write_text("use_default_settings: true\n"
                     f"server:\n  secret_key: \"{secrets.token_urlsafe(32)}\"\n  limiter: false\n"
                     "search:\n  formats: [html, json]\n")
    return d


def _answers(base: str, timeout: float = 3) -> bool:
    try:
        with urllib.request.urlopen(f"{base}/healthz", timeout=timeout) as r:  # noqa: S310 - our own local address
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def _docker(*args: str, timeout: float = 30) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout, check=False)


def _start() -> None:
    try:
        if not shutil.which("docker"):
            raise RuntimeError("Docker is not installed")
        if _docker("info", "--format", "{{json .ServerVersion}}", timeout=15).returncode != 0:
            raise RuntimeError("Docker is installed but not running")
        found = _docker("ps", "-a", "--filter", f"name=^{NAME}$", "--format", "{{json .State}}")
        state = json.loads(found.stdout.strip() or '""')
        if state == "running":
            pass
        elif state:
            r = _docker("start", NAME)
            if r.returncode != 0:
                raise RuntimeError(r.stderr.strip()[:200])
        else:
            r = _docker("run", "-d", "--name", NAME, "--restart", "unless-stopped",
                        "-p", f"127.0.0.1:{PORT}:8080", "-v", f"{_settings()}:/etc/searxng",
                        "--label", "opentrain=searxng", IMAGE, timeout=900)
            if r.returncode != 0:
                raise RuntimeError(r.stderr.strip()[:200])
        for _ in range(60):
            if _answers(LOCAL):
                _state.update(ready=True, why=None)
                return
            time.sleep(1)
        raise RuntimeError("SearXNG started but did not answer within a minute")
    except Exception as exc:  # noqa: BLE001 - search goes on without it
        _state.update(failed_at=time.monotonic(), why=str(exc))
    finally:
        _state["starting"] = False


def address(spawn: bool = True) -> str | None:
    """The SearXNG to ask, or None for now. Never blocks on Docker."""
    env = (os.environ.get("OPENTRAIN_SEARXNG") or "").strip()
    if env.lower() in ("off", "0", "false", "no"):
        return None
    if env:
        return env.rstrip("/")
    if _state["ready"]:
        return LOCAL
    with _lock:
        failed = float(_state["failed_at"] or 0)
        if _state["starting"] or (failed and time.monotonic() - failed < RETRY):
            return None
        if _answers(LOCAL, timeout=1):  # started by an earlier OpenTrain process
            _state["ready"] = True
            return LOCAL
        if not spawn:
            return None
        _state["starting"] = True
    threading.Thread(target=_start, name="opentrain-searxng", daemon=True).start()
    return None


def status() -> str:
    """One line for a search result: why the web came only from DuckDuckGo."""
    if (os.environ.get("OPENTRAIN_SEARXNG") or "").strip().lower() in ("off", "0", "false", "no"):
        return "SearXNG is off (OPENTRAIN_SEARXNG=off)"
    if _state["starting"]:
        return "local SearXNG is starting (the first start downloads ~380 MB); the next search uses it"
    if _state["why"]:
        return f"no local SearXNG: {_state['why']}"
    return "no local SearXNG"

"""Which Modal account a call goes to.

Modal's SDK reads ~/.modal.toml once, when it is first imported, and keeps one client for the life of the process.
Its CLI, run as a new process, reads the file again. So after `modal profile activate` a running server started jobs
in the new account and looked for what they saved in the old one: on 2026-12-24 a job that had exited 0 was marked
failed because its output folder was "not found".

A job keeps the profile it was launched on (``modal_profile`` on its record), and all that is asked of Modal for it
(``using``) goes there, whichever profile is active by then. Anything else goes to the profile active now."""

from __future__ import annotations

import os
import threading
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

_pinned: ContextVar[str | None] = ContextVar("modal_profile", default=None)
_clients: dict[tuple[str, str], Any] = {}
_lock = threading.Lock()


def _profiles() -> dict[str, dict[str, Any]]:
    path = Path(os.environ.get("MODAL_CONFIG_PATH") or Path.home() / ".modal.toml")
    try:
        return {k: v for k, v in tomllib.loads(path.read_text()).items() if isinstance(v, dict)}
    except (OSError, ValueError):
        return {}


def active() -> str | None:
    """The profile a Modal command started now would use; None when a token in the environment decides (Modal puts it
    before any profile) or no profile is active."""
    if os.environ.get("MODAL_TOKEN_ID"):
        return None
    return os.environ.get("MODAL_PROFILE") or next((k for k, v in _profiles().items() if v.get("active") is True), None)


@contextmanager
def using(profile: str | None) -> Iterator[None]:
    """Modal calls made here, by this thread, go to ``profile`` (None: the one active now)."""
    token = _pinned.set(profile)
    try:
        yield
    finally:
        _pinned.reset(token)


def _pin() -> str | None:
    """The profile in ``using``, while it can still be used: not one removed since, nor one a token overrides."""
    name = _pinned.get()
    return name if name and not os.environ.get("MODAL_TOKEN_ID") and name in _profiles() else None


def reachable(profile: str | None) -> bool:
    """Whether calls made ``using(profile)`` go to it. False: it was removed, or a token in the environment decides, so
    what Modal answers is about another account."""
    with using(profile):
        return not profile or _pin() == profile


def cli_env(env: dict[str, str] | None = None) -> dict[str, str] | None:
    """``env`` (None: this process's) for a ``modal`` command, naming the profile in ``using``."""
    name = _pin()
    return {**(os.environ if env is None else env), "MODAL_PROFILE": name} if name else env


def sdk() -> dict[str, Any]:
    """``client=...`` for a Modal SDK lookup, when the account wanted is not the one the SDK read when it was imported;
    else nothing, and the SDK's own client serves."""
    import modal

    want = _profiles().get(_pin() or active() or "") or {}
    tid, secret = want.get("token_id"), want.get("token_secret")
    try:
        if not tid or not secret or modal.config.config.get("token_id") == tid:
            return {}
    except AttributeError:
        return {}
    with _lock:
        if (tid, secret) not in _clients:
            _clients[tid, secret] = modal.Client.from_credentials(tid, secret)
        return {"client": _clients[tid, secret]}

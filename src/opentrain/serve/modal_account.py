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
    before any profile) or there is no profile."""
    if os.environ.get("MODAL_TOKEN_ID"):
        return None
    known = _profiles()
    return os.environ.get("MODAL_PROFILE") or next((k for k, v in known.items() if v.get("active") is True),
                                                   "default" if "default" in known else None)


@contextmanager
def using(profile: str | None) -> Iterator[None]:
    """Modal calls made here, by this thread, go to ``profile`` (None: the one active now)."""
    token = _pinned.set(profile)
    try:
        yield
    finally:
        _pinned.reset(token)


def pinned() -> str | None:
    """The profile in ``using``, None outside it."""
    return _pinned.get()


def current() -> str | None:
    """The profile a call made here goes to: the one in ``using``, else the active one."""
    return _pinned.get() or active()


class AccountGone(OSError):
    """The profile in ``using`` is no longer on this machine. Modal is not asked at all: another account answers "no such
    app", which would read as stopped, released or free. An ``OSError``, as when Modal cannot be reached."""


def _pin() -> str | None:
    """The profile in ``using``; a token put in the environment later does not replace it."""
    name = _pinned.get()
    if name and name not in _profiles():
        raise AccountGone(f"the Modal profile {name}, which this ran on, is not in ~/.modal.toml any more")
    return name


def cli_env(env: dict[str, str] | None = None) -> dict[str, str] | None:
    """``env`` (None: this process's) for a ``modal`` command, naming the profile in ``using``."""
    name = _pin()
    if not name:
        return env
    kept = {k: v for k, v in (os.environ if env is None else env).items()
            if k not in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")}  # Modal puts them before the profile
    return {**kept, "MODAL_PROFILE": name}


def shell_env() -> dict[str, str] | None:
    """``cli_env`` for a command of the agent's, which may call ``modal`` or another provider: it still runs when the
    profile is gone."""
    try:
        return cli_env()
    except AccountGone:
        return None


def sdk() -> dict[str, Any]:
    """``client=...`` for a Modal SDK call, signed in to the account it is for. Named each time: the SDK's own client
    keeps the account of its first call. Nothing when no token is found here, and the SDK says so itself."""
    import modal

    name = _pin()
    if not name and os.environ.get("MODAL_TOKEN_ID"):
        tid, secret = os.environ["MODAL_TOKEN_ID"], os.environ.get("MODAL_TOKEN_SECRET")
    else:
        found = _profiles().get(name or active() or "") or {}
        tid, secret = found.get("token_id"), found.get("token_secret")
    if not tid or not secret or not hasattr(modal, "Client"):
        return {}
    with _lock:
        if (tid, secret) not in _clients:
            _clients[tid, secret] = modal.Client.from_credentials(tid, secret)
        return {"client": _clients[tid, secret]}

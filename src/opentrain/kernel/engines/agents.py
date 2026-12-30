"""The agent providers (the user's own coding-agent CLI, under their own login), as a table.

Adding one is one ``AgentSpec`` here plus its provider class: ``providers()``, ``default_model()``
and ``get()`` all read this table. Each spec can also ask the CLI which models the signed-in account
can run (``list_models``); the answer is cached briefly and the static list is the fallback, so a CLI
that cannot be queried never breaks the model picker.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from typing import Any

from opentrain.kernel.llm import Model

LIVE_TTL = 600.0  # seconds a successful listing is reused
FAILED_TTL = 60.0  # seconds before a CLI that failed to list is asked again
LIST_TIMEOUT = 8.0


@dataclass
class AgentSpec:
    id: str
    name: str
    binary: Callable[[], str | None]
    make: Callable[[str], Any]  # model id -> provider instance
    static: Callable[[], list[Model]]  # the fallback list, always shown when the CLI cannot be queried
    signed_in: Callable[[], str | None] | None = None  # how it is signed in; None: not checked
    install: str = ""  # said when the binary is missing
    login: str = ""  # said when it is installed but not signed in
    list_models: Callable[[str], list[Model]] | None = None  # given the binary path
    default_rank: int = 0  # order in default_model() (lower first)
    url: str = ""  # where it is from

    def connected(self) -> tuple[bool, str]:
        exe = self.binary()
        if not exe:
            return False, self.install
        mode = self.signed_in() if self.signed_in else "ok"
        if not mode:
            return False, self.login
        return True, exe if mode == "ok" else f"{exe} · signed in with {mode}"

    def missing(self) -> str | None:
        """What to do when this agent cannot run, or None when it can."""
        if not self.binary():
            return self.install
        if self.signed_in and not self.signed_in():
            return self.login
        return None


_live: dict[str, tuple[float, list[Model]]] = {}


def models_for(spec: AgentSpec, *, refresh: bool = False) -> list[Model]:
    """The static models first, then any the CLI reports that the static list lacks."""
    static = spec.static()
    exe = spec.binary()
    if not spec.list_models or not exe:
        return static
    now = time.monotonic()
    hit = _live.get(spec.id)
    if hit and not refresh and now < hit[0]:
        live = hit[1]
    else:
        try:
            live = spec.list_models(exe)
            _live[spec.id] = (now + (LIVE_TTL if live else FAILED_TTL), live)
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError):  # no listing is not an error: the static list stands
            live = hit[1] if hit else []  # and the last listing that worked is kept, with what it said of each model
            _live[spec.id] = (now + FAILED_TTL, live)
    have = {m.id for m in static}
    return static + [m for m in live if m.id not in have]


def cached_model(provider: str, model_id: str) -> Model | None:
    """A live-listed model, from the cache only (never starts a CLI)."""
    hit = _live.get(provider)
    return next((m for m in hit[1] if m.id == model_id), None) if hit else None


def run_json(argv: list[str], timeout: float = LIST_TIMEOUT) -> Any:
    out = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip()[-300:] or f"{argv[0]} exited {out.returncode}")
    return json.loads(out.stdout)


# ---------------------------------------------------------------- Codex


def parse_codex_catalog(data: Any, provider: str = "codex") -> list[Model]:
    """Models in ``codex debug models`` output the CLI itself lists (hidden ones are not offered)."""
    rows = data.get("models") if isinstance(data, dict) else data
    out: list[Model] = []
    for m in rows or []:
        slug = m.get("slug")
        if not slug or m.get("visibility", "list") != "list":
            continue
        levels = m.get("supported_reasoning_levels")
        levels = [x.get("effort") if isinstance(x, dict) else x for x in levels] if isinstance(levels, list) else []
        default = m.get("default_reasoning_level")
        out.append(Model(provider, slug, f"Codex · {m.get('display_name') or slug} (your login)",
                         int(m.get("context_window") or 272_000), 128_000,
                         efforts=tuple(x for x in levels if isinstance(x, str)),
                         effort_default=default if isinstance(default, str) else ""))
    return out


def codex_models(exe: str) -> list[Model]:
    return parse_codex_catalog(run_json([exe, "debug", "models"]))


# ---------------------------------------------------------------- the table


def _static(provider: str) -> Callable[[], list[Model]]:
    def get() -> list[Model]:
        from opentrain.kernel.engines import CATALOGUE

        return [m for m in CATALOGUE if m.provider == provider]

    return get


def _claude_binary() -> str | None:
    return shutil.which("claude")


def _of(engine: str, name: str) -> Callable[..., Any]:
    """``name`` in an engine's module, which is imported when it is first called."""
    return lambda *args: getattr(import_module(f"opentrain.kernel.engines.{engine}"), name)(*args)


AGENTS: dict[str, AgentSpec] = {s.id: s for s in [
    AgentSpec("claude-code", "Claude Code (your own login)", _claude_binary, _of("claude_code", "ClaudeCodeProvider"),
              _static("claude-code"), default_rank=1, url="https://claude.com/claude-code",
              install="Claude Code is not installed: https://claude.com/claude-code, then run `claude` once to sign in"),
    AgentSpec("codex", "Codex (your own ChatGPT login)", _of("codex", "codex_path"), _of("codex", "CodexProvider"),
              _static("codex"), signed_in=_of("codex", "signed_in"),
              install="Codex is not installed: npm i -g @openai/codex, then codex login",
              login="Codex is not signed in: run `codex login` (ChatGPT or an API key)",
              list_models=codex_models, default_rank=2, url="https://developers.openai.com/codex"),
    AgentSpec("cursor", "Cursor (your own login)", _of("cursor", "cursor_path"), _of("cursor", "CursorProvider"),
              _static("cursor"), signed_in=_of("cursor", "signed_in"),
              install="Cursor is not installed: curl https://cursor.com/install -fsS | bash, then cursor-agent login",
              login="Cursor is not signed in: run `cursor-agent login` (or set CURSOR_API_KEY)",
              list_models=_of("cursor", "cursor_models"), default_rank=3, url="https://cursor.com/cli"),
    AgentSpec("antigravity", "Antigravity (your own Google login)", _of("antigravity", "agy_path"),
              _of("antigravity", "AntigravityProvider"), _static("antigravity"),
              signed_in=_of("antigravity", "signed_in"),
              install="Antigravity is not installed: curl -fsSL https://antigravity.google/cli/install.sh | bash, "
                      "then agy login",
              login="Antigravity is not signed in: run `agy login`",
              list_models=_of("antigravity", "antigravity_models"), default_rank=4,
              url="https://antigravity.google"),
]}

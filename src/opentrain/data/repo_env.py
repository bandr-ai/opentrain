"""How each repo runs its tests on this machine: learned from the person's own sessions, or set by the agent.

A commit carries no test command of its own, so the miner has to choose one. Guessing from the repo's
files (``python3 -m pytest``) is often wrong: the person's tests run through ``uv run``, a venv, poetry or
``pnpm vitest``, and a wrong guess turns a good commit into "the reference fails". But the person's
coding agent ran those tests many times, and the logs say exactly how. So the test runner each repo (or
monorepo folder) actually uses is read from the sessions' passing test runs and reused for its commits.

When the sessions never ran tests, or what they ran does not work here, the agent can set the runner
(``repo_env`` tool) after fixing the repo's environment; certification still decides every task.

Stored at ``<state>/repos.json``, keyed by repo identity (its first commit), so every clone and worktree of
a project shares one entry::

    {"git:ab12...": {"name": "api", "runners": {"": {"python": "uv run pytest", "source": "sessions"}}}}
"""

from __future__ import annotations

import functools
import re
import shlex
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from opentrain.kernel.state import read_json, write_json

FILE = "repos.json"

_PY = re.compile(r"^(.*?(?<![\w-])(?:pytest|py\.test))(?=\s|$)")
_PY_ARG = {"--with", "--extra", "-p", "--group", "--only-group", "--package"}
"""Options whose value may be ``pytest`` without that being the program (``uv run --with pytest pytest``)."""


def _python_head(cmd: str) -> str | None:
    """The command up to the pytest that actually runs: the last ``pytest`` (or ``-m pytest``) that is not
    the value of an option like ``--with``. None when there is none."""
    words = cmd.split()
    for i in range(len(words) - 1, -1, -1):
        w = words[i]
        if (w in ("pytest", "py.test") or w.endswith("/pytest")) and not (i and words[i - 1] in _PY_ARG):
            return " ".join(words[: i + 1])
    return None
_JS = re.compile(r"^((?:npx\s+|pnpm\s+(?:exec\s+)?|yarn\s+|bunx?\s+)?(?:jest|vitest(?:\s+run)?)"
                 r"|(?:npm|pnpm|yarn|bun)(?:\s+run)?\s+test)(?=\s|$)")
_GO = re.compile(r"^(go test)(?=\s|$)")
_RUST = re.compile(r"^(cargo (?:nextest run|test))(?=\s|$)")
KINDS = {"python": _PY, "js": _JS, "go": _GO, "rust": _RUST}
_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_LAUNCHER = re.compile(r"^(uv|uvx|poetry|pdm|hatch|pipenv|rye|tox|nox|python[\d.]*|pytest|py\.test"
                       r"|\.?venv/bin/[\w.-]+|npx|pnpm|yarn|bunx?|npm|jest|vitest|go|cargo)$")
"""Programs a portable test run starts with. Absolute paths (``/tmp/x-venv/bin/pytest``) belong to one
machine, or one moment, and are never reused."""


def _path(state: Path) -> Path:
    return Path(state) / FILE


def load(state: Path) -> dict[str, Any]:
    """The stored settings (a fresh copy; read from disk only when the file changed: the miner asks for
    them several times per commit)."""
    import copy

    p = _path(state)
    try:
        stamp = p.stat().st_mtime_ns
    except OSError:
        return {}
    return copy.deepcopy(_read(str(p), stamp))


@functools.lru_cache(maxsize=32)
def _read(path: str, stamp: int) -> dict[str, Any]:
    return read_json(Path(path), {}) or {}


def _save(state: Path, data: dict[str, Any]) -> None:
    write_json(_path(state), data)


def split_cd(command: str) -> tuple[str, str]:
    """``cd api && uv run pytest -q`` -> ("api", "uv run pytest -q")."""
    m = re.match(r"^cd (\S+) && (.*)$", command.strip())
    if not m:
        return "", command.strip()
    sub = shlex.split(m.group(1))[0]
    return ("" if sub in (".", "./") else sub.rstrip("/")), m.group(2)


def runner_of(command: str) -> tuple[str, str, str] | None:
    """(folder, kind, runner) of a cleaned test command: the part that starts the tests, without the
    test selection (``uv run pytest -q tests/x.py`` -> ``uv run pytest``). None when it is no known runner."""
    sub, cmd = split_cd(command)
    for kind, rx in KINDS.items():
        m = rx.match(cmd)
        if m:
            head = _python_head(cmd) if kind == "python" else m.group(1).strip()
            if not head:
                return None
            words = head.split()
            while words and _ASSIGN.match(words[0]):
                words.pop(0)  # PATH=... and other settings in front of the program
            if not words or not _LAUNCHER.match(words[0]):
                return None  # not a test run (`pgrep -fl pytest`), or a path only one machine has
            return sub, kind, head
    return None


def learn(state: Path, sessions: list[Any]) -> dict[str, dict[str, str]]:
    """Read each repo's test runners from the sessions' passing test runs and store them; returns what was
    learned, by repo name. A runner the agent set (``source`` "agent") is never overwritten."""
    from opentrain.data.bench.gitstate import repo_root
    from opentrain.data.mine import normalize_command
    from opentrain.data.tasks import repo_identity

    seen: dict[tuple[str, str, str], Counter] = defaultdict(Counter)
    names: dict[str, str] = {}
    for s in sessions:
        for r in getattr(s, "test_runs", None) or []:
            if r.outcome != "pass":
                continue
            here = r.cwd or s.cwd
            root = repo_root(here) if here else None
            if not root:
                continue
            cmd = normalize_command(r.command, here, list(dict.fromkeys([root, str(Path(root).resolve())])))
            got = runner_of(cmd) if cmd else None
            if not got:
                continue
            ident = repo_identity(root)
            names.setdefault(ident, Path(root).name)
            seen[(ident, got[0], got[1])][got[2]] += 1
    if not seen:
        return {}
    data = load(state)
    learned: dict[str, dict[str, str]] = {}
    for (ident, sub, kind), counts in seen.items():
        entry = data.setdefault(ident, {"name": names.get(ident, ident), "runners": {}})
        slot = entry["runners"].setdefault(sub, {})
        if (slot.get("source") or {}).get(kind) == "agent":
            continue
        head = counts.most_common(1)[0][0]
        slot[kind] = head
        slot.setdefault("source", {})[kind] = "sessions"
        learned.setdefault(entry["name"], {})[f"{sub or '.'}:{kind}"] = head
    _save(state, data)
    return learned


def runner(state: Path | None, repo: str, sub: str, kind: str, source: str | None = None) -> str | None:
    """The runner for ``kind`` in folder ``sub`` of ``repo`` (only one set by ``source`` "agent" or
    "sessions", when given), or None when none is known."""
    if state is None:
        return None
    from opentrain.data.tasks import repo_identity

    entry = load(state).get(repo_identity(repo)) or {}
    slot = (entry.get("runners") or {}).get(sub) or {}
    if source and (slot.get("source") or {}).get(kind) != source:
        return None
    return slot.get(kind)


def command_override(state: Path | None, repo: str) -> str | None:
    """A whole test command the agent set for the repo (every task from it runs this)."""
    if state is None:
        return None
    from opentrain.data.tasks import repo_identity

    return (load(state).get(repo_identity(repo)) or {}).get("test_command")


def set_runner(state: Path, repo: str, *, kind: str | None = None, runner: str | None = None, sub: str = "",
               test_command: str | None = None, note: str | None = None) -> dict[str, Any]:
    """The agent's choice for a repo: a runner for one kind of test (``kind`` python/js/go/rust) in one
    folder, and/or a whole test command. An empty string clears it."""
    from opentrain.data.tasks import repo_identity

    data = load(state)
    ident = repo_identity(repo)
    entry = data.setdefault(ident, {"name": Path(repo).name, "runners": {}})
    if kind is not None:
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}")
        slot = entry["runners"].setdefault(sub.strip("/"), {})
        src = slot.setdefault("source", {})
        if runner:
            slot[kind], src[kind] = runner.strip(), "agent"
        else:
            slot.pop(kind, None)
            src.pop(kind, None)
    if test_command is not None:
        if test_command.strip():
            entry["test_command"] = test_command.strip()
        else:
            entry.pop("test_command", None)
    if note is not None:
        entry["note"] = note
    _save(state, data)
    return entry


def describe(state: Path, repo: str) -> dict[str, Any]:
    from opentrain.data.tasks import repo_identity

    return load(state).get(repo_identity(repo)) or {}

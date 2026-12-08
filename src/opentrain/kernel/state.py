"""A project's state folder: ``~/.opentrain/projects/<name>-<hash>/`` (home.py, docs/STORAGE.md).

    <state>/
      opentrain.db           chats, messages, jobs, plans: the event log (core/store.py)
      tasks/                 the training tasks
      heldout/               the sealed tasks (0700). Only the evaluator process reads them.
      attempts/              every sampled attempt, verified
      data/                  training sets, frozen per job
      traces/                imported coding-agent logs, scrubbed
      artifacts/             the pages the agent makes
      jobs/ runs/ models/    trainer jobs, the run record (append-only), the model registry

The held-out folder is private to the owner. Against the agent's own shell the wall is the sandbox
(core/sandbox.py), which denies every path under heldout/ and opentrain.db.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

LAYOUT = ("tasks", "heldout", "runs", "models")


def state_dir(root: str | Path | None = None) -> Path:
    """The state folder of the project ``root`` (default: here) belongs to, in the OpenTrain home. A path
    that already names a state folder (``.../.opentrain``, or one under the home) is used as it is."""
    from opentrain.kernel.home import project_state, projects_dir

    base = Path(root) if root else Path.cwd()
    if base.name == ".opentrain" or base.resolve().parent == projects_dir().resolve():
        return base
    return project_state(base)


def ensure(root: str | Path | None = None) -> Path:
    d = state_dir(root)
    for name in LAYOUT:
        (d / name).mkdir(parents=True, exist_ok=True)
    os.chmod(d / "heldout", 0o700)
    gi = d / ".gitignore"
    if not gi.exists():
        gi.write_text("# Session-derived data stays local until you approve an upload.\n*\n")
    return d


def stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def read_json(path: Path, default: Any = None) -> Any:
    """A JSON file's contents, or ``default`` when it is missing or unreadable."""
    try:
        return json.loads(path.read_text()) if path.exists() else default
    except (OSError, ValueError):
        return default


def read_jsonl(path: Path, *, tolerant: bool = False) -> list[dict[str, Any]]:
    """Physical JSONL records. Only ``\n`` ends a record: Unicode line separators inside JSON strings (in
    command output, say) are data. A bad line raises, or with ``tolerant`` is skipped."""
    if not path.exists():
        return []
    rows = []
    for number, line in enumerate(path.read_text().split("\n"), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            if tolerant:
                continue
            raise ValueError(f"invalid JSONL in {path.name} at line {number}: {exc.msg}") from exc
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows))
    tmp.replace(path)


def write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n")
    tmp.replace(path)
    return path

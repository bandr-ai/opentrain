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
    from .home import project_state, projects_dir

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


def write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n")
    tmp.replace(path)
    return path

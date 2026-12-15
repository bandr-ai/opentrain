"""Each chat is a run: what belongs to one experiment, and what the whole project shares.

Shared by every chat in a project, read-only to a run: the person's imported history, the tasks and the
sealed set, the attempts on tasks, the spend ledger, the registry of versions. Owned by one run (one chat):
its training-set drafts (here), its pages and their decisions (``artifacts``, by ``session_id``) and its
run record (``record``). Two chats can therefore prepare two experiments at once without overwriting
each other's training set, and a "Run it" given in one chat never approves another. Deleting a chat
deletes what it owned; what the project shares stays.
"""

from __future__ import annotations

import shutil
from pathlib import Path


def drafts(state: Path, run_id: str | None) -> Path:
    """Where a run builds its training set (``train.jsonl`` + ``manifest.json``). Without a run (the
    command line), the project's own ``data/`` as before."""
    return state / "data" / "drafts" / run_id if run_id else state / "data"


def training_set(state: Path, run_id: str | None) -> tuple[Path, Path]:
    d = drafts(state, run_id)
    return d / "train.jsonl", d / "manifest.json"


def manifests(state: Path) -> list[Path]:
    """Every training-set manifest in the project: the shared one, each run's drafts, each frozen copy."""
    base = state / "data"
    found = [base / "manifest.json", *sorted(base.glob("drafts/*/manifest.json")),
             *sorted(base.glob("runs/*/manifest.json"))]
    return [p for p in found if p.is_file()]


def forget_run(state: Path, run_id: str | None, session_id: str | None) -> dict[str, int]:
    """What a deleted chat owned: its training-set drafts and its pages. Frozen copies of data a version
    was trained on stay (the version still points at them), as do tasks, attempts and history."""
    from opentrain.app import artifacts

    gone = {"pages": 0, "drafts": 0}
    if run_id and drafts(state, run_id).is_dir():
        shutil.rmtree(drafts(state, run_id), ignore_errors=True)
        gone["drafts"] = 1
    if session_id:
        gone["pages"] = artifacts.delete_for_session(state, session_id)
    return gone

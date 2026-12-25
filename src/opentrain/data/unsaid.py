"""Does a task's description say everything its hidden tests check?

A task made from a commit is described by words written for reviewers, who saw the change. Its controls can hold (the
reference passes, doing nothing fails) while no solver could pass: the tests want a value, a message or one of several
sensible behaviours that nobody told it. Scoring on such a task measures guessing, and RL on it teaches guessing.

``recipes.data.interfaces`` adds what can be read off the code without a model: new names, and exact text that stands
in the answer. The rest takes reading, so :func:`missing` asks a model: it sees the description, the code before the
change, the change and the tests, and lists what the tests check that neither the description nor the code before says.
:func:`check_tasks` runs that over tasks and, when asked, adds the missing facts to the description, as requirements
and never as code. Nothing here drops a task: the count and the facts go to the agent, which decides.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

__all__ = ["ASK", "add", "check_tasks", "missing", "unchecked"]

ASK = """A coding agent gets the description below and the code as it was before the change. Hidden tests then decide \
whether its work is right. List what the tests check that the agent could not know: not said in the description, and \
not something it would find in the code before the change.

Count a thing as missing only when a careful developer who solved the described problem well could still fail the \
tests over it: an exact value, name, key or message; a format; or one choice among several sensible behaviours. Do \
not list what follows from the description, what the code before already does, or test inputs.

Write each missing thing as one short requirement, the way the person asking would have said it. State what must \
hold, never how to write it, and quote no code of the change except an exact value, name or message the tests compare.

Answer with JSON only: {"missing": ["...", "..."]}. An empty list when the description is enough."""

HEAD = "\n\nAlso required:\n"
_CONTRACT = re.compile(r"\n\nThe tests (?:will call|check for)")
PART = 24_000
"""Characters of each part shown to the model; a longer part is cut, and the model is told."""


def _git(repo: str, *args: str, absent_ok: bool = False) -> str:
    r = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, errors="replace")
    if r.returncode and not absent_ok:
        raise ValueError(f"its repo could not be read: {r.stderr.strip()[:160]}")
    return r.stdout


def _part(name: str, text: str) -> str:
    cut = f"\n[cut: {len(text) - PART} more characters]" if len(text) > PART else ""
    return f"## {name}\n{text[:PART]}{cut}"


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def missing(task: Any, model: str) -> list[str]:
    """What ``task``'s tests check that its description and the code before the change do not say, by ``model``."""
    from opentrain.kernel.complete import complete

    changed = _git(task.repo, "diff", "--name-only", "--no-renames", task.base_commit, task.reference_commit).split("\n")
    code = [f for f in changed if f and f not in task.test_files]
    before = "\n\n".join(f"### {f}\n{body}" for f in code if (body := _git(task.repo, "show", f"{task.base_commit}:{f}", absent_ok=True)))
    diff = ("diff", "--no-renames", "--no-color", task.base_commit, task.reference_commit, "--")
    tests = _git(task.repo, *diff, *task.test_files) if task.test_files else ""
    if not tests.strip():  # nothing to read against is never "says enough"
        raise ValueError("its commit changes no test that can be read")
    body = "\n\n".join([
        _part("Description", task.instruction), _part("Hidden tests, as changed", tests),
        _part("The change (the agent never sees it)", _git(task.repo, *diff, *code) if code else ""),
        _part("Those files before the change", before)])
    out = complete(model, [{"role": "system", "content": ASK}, {"role": "user", "content": body}], max_tokens=1500,
                   timeout=300).text
    found = re.search(r"\{.*\}", out, re.S)
    if not found:
        raise ValueError(f"no JSON in the answer: {out.strip()[:120]!r}")
    items = json.loads(found.group(0)).get("missing")
    if not isinstance(items, list):
        raise ValueError("the answer has no `missing` list")
    return [re.sub(r"\s+", " ", str(x)).strip() for x in items if str(x).strip()]


def add(instruction: str, facts: list[str]) -> str:
    """``instruction`` with ``facts`` as requirements, before the names and texts its tests need."""
    if not facts:
        return instruction
    m = _CONTRACT.search(instruction)
    head, tail = (instruction[:m.start()], instruction[m.start():]) if m else (instruction, "")
    return head.rstrip() + HEAD + "\n".join(f"- {f}" for f in facts) + tail


def _stores(state: Path) -> list[tuple[Any, bool]]:
    from opentrain.data.tasks import HeldoutStore, Store

    return [(Store(state), False), (HeldoutStore(state), True)]


def _meta(folder: Path) -> dict[str, Any]:
    try:
        return json.loads((folder / "meta.json").read_text())
    except (OSError, ValueError):
        return {}


def _from_commit(task: Any) -> bool:
    return (task.source_session or "").startswith("commit-")


def unchecked(state: Path) -> int:
    """How many tasks made from commits nobody has read against their tests, in the words they have now."""
    n = 0
    for store, _ in _stores(state):
        for t in store:
            if _from_commit(t) and (_meta(store.folder(t.task_id)).get("description_check") or {}).get("text") \
                    != _digest(t.instruction):
                n += 1
    return n


def check_tasks(state: Path, task_ids: list[str] | None = None, *, fix: bool = False,
                model: str = "claude-code/sonnet", workers: int = 4, say=None) -> dict[str, Any]:
    """Read each commit task (or ``task_ids``) against its tests, training and sealed alike; ``fix`` adds what is
    missing to its description and keeps the old one beside it. For a sealed task only the count is returned or
    kept: its text goes to the reading call alone."""
    from concurrent.futures import ThreadPoolExecutor

    from opentrain.data.tasks import store_lock

    def home(task_id: str) -> tuple[Any, bool] | None:
        """Where the task is now: it may have been sealed, or dropped, while the model read it."""
        return next(((s, sealed) for s, sealed in reversed(_stores(state)) if task_id in s), None)

    todo = [(store, sealed, t) for store, sealed in _stores(state) for t in store
            if (t.task_id in task_ids if task_ids is not None else _from_commit(t))]

    def one(row: tuple[Any, bool, Any]) -> tuple[bool, str, list[str] | None, str]:
        store, sealed, t = row
        try:
            facts = missing(t, model)
        except Exception as exc:  # noqa: BLE001 - one unread task is reported, the rest are read
            why = type(exc).__name__ if sealed else f"{type(exc).__name__}: {str(exc)[:160]}"
            return sealed, t.task_id, None, why
        with store_lock(state):
            now = home(t.task_id)
            if now is None:
                return sealed, t.task_id, None, "it left the store while it was read"
            store, sealed = now
            if store.get(t.task_id).instruction != t.instruction:
                return sealed, t.task_id, None, "its description changed while it was read"
            folder = store.folder(t.task_id)
            path, text = folder / "instruction.md", t.instruction
            if fix and facts:
                old = path.read_text()
                if not (folder / "instruction.original.md").exists():
                    (folder / "instruction.original.md").write_text(old)
                text = add(old, facts)
                path.write_text(text)
                text = store.get(t.task_id).instruction  # as it is read from now on
            (folder / "meta.json").write_text(json.dumps({**_meta(folder), "description_check": {
                "by": model, "missing": len(facts), "added": bool(fix and facts), "text": _digest(text),
                **({} if sealed else {"facts": facts})}}, indent=2))
        if say:
            name = "a sealed task" if sealed else t.task_id
            say(f"{name}: " + (f"{len(facts)} things its tests check are not said" if facts else "says enough"))
        return sealed, t.task_id, facts, ""

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        rows = list(pool.map(one, todo))
    shut = {t.task_id for store, sealed in _stores(state) if sealed for t in store}  # sealed by the time it is told
    rows = [(sealed or tid in shut, tid, facts, why.split(":")[0] if tid in shut else why) for sealed, tid, facts, why in rows]
    read = [r for r in rows if r[2] is not None]
    lacking = [r for r in read if r[2]]
    return {"checked": len(read), "lacking": len(lacking), "fixed": len(lacking) if fix else 0,
            "missing": {tid: facts for sealed, tid, facts, _ in lacking if not sealed},
            "sealed_checked": sum(r[0] for r in read), "sealed_lacking": sum(r[0] for r in lacking),
            "failed": [{"task_id": "a sealed task" if sealed else tid, "error": why} for sealed, tid, facts, why in rows
                       if facts is None]}

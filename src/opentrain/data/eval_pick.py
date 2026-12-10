"""Choose the sealed eval from mined tasks, after training data is built from every trace.

Hack Hour trains on all of the person's sessions at once, so the eval cannot be protected by holding sessions
back. It is protected on the other side instead: a task whose answer the training data already contains is
never an eval task. A task counts as seen when

- the session it came from, or a session linked to its commit, is in a training file, or
- most of the distinctive lines its answer adds appear in a training file (an agent wrote that change in a
  session we trained on, even if the link was missed).

Seen tasks stay in the training pool (RFT and RL may use them; scoring on them would measure memory). From the
rest, the eval takes up to ``n`` tasks at the tier mix (``tier.MIX``), newest first within a tier.

Medium and hard are always real work (the person's commits). Easy is real work first, then generated bugs
(``data/synth.py``: one edit to a function their tests cover, kept only when those tests catch it): real
commits small enough to be easy are rare. A generated bug's answer restores code that already exists, so a
session may have written it: its fix gets the same check as a mined answer. A tier still
short is reported and filled from the other tiers of real work; judged tasks never enter the eval.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

MIN_LINE = 24
"""Shorter added lines (``return x``, ``}``) are too common to show where a change came from."""
SEEN_SHARE = 0.5


def training_files(state: Path) -> list[Path]:
    base = state / "data"
    return [p for p in [base / "train.jsonl", *sorted(base.glob("drafts/*/train.jsonl")),
                        *sorted(base.glob("runs/*/train.jsonl"))] if p.is_file()]


def training_index(state: Path) -> tuple[set[str], str]:
    """The sessions in any training file, and the text of every assistant tool call in them."""
    sessions: set[str] = set()
    calls: list[str] = []
    for f in training_files(state):
        for line in f.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            meta = row.get("meta") or {}
            for k in ("trace", "session", "source_session"):
                if isinstance(meta.get(k), str):
                    sessions.add(meta[k])
            for m in row.get("messages") or []:
                for c in m.get("tool_calls") or []:
                    calls.append(str((c.get("function") or {}).get("arguments") or ""))
    return sessions, "\n".join(calls)


def _added_lines(task: Any) -> list[str]:
    """The distinctive lines the task's answer adds. A generated bug starts and ends at one commit: its answer
    is the bug's patch reversed, so it adds the clean lines the bug removed."""
    if task.start_patch:
        diff, sign = task.start_patch, "-"
    else:
        diff, sign = subprocess.run(["git", "-C", task.repo, "diff", "--no-color", "-U0", task.base_commit,
                                     task.reference_commit, "--", ".", *[f":(exclude){f}" for f in task.test_files]],
                                    capture_output=True, text=True).stdout, "+"
    return [ln[1:].strip() for ln in diff.splitlines()
            if ln.startswith(sign) and not ln.startswith(sign * 3) and len(ln[1:].strip()) >= MIN_LINE]


def seen(task: Any, sessions: set[str], text: str) -> str | None:
    """Why the training data already holds this task's answer, or None."""
    ids = {task.source_session, *((task.meta or {}).get("linked_sessions") or [])} - {None, ""}
    hit = ids & sessions
    if hit:
        return f"its session {sorted(hit)[0]} is in the training data"
    lines = _added_lines(task)
    if not lines:
        return None
    # tool-call arguments are JSON: compare without the escaping
    flat = re.sub(r"\\[nt\"]", " ", text)
    found = sum(1 for ln in lines if ln in text or re.sub(r'["\\]', " ", ln) in flat)
    if found / len(lines) >= SEEN_SHARE:
        return f"{found} of {len(lines)} of its added lines are in the training data"
    return None


def pick(state: Path, n: int = 30, dry_run: bool = False) -> dict[str, Any]:
    """Seal up to ``n`` unseen tasks at the tier mix; return what was picked, what was seen, and the mix."""
    from opentrain.data.tasks import HeldoutStore, Store, is_judged_task
    from opentrain.data.tier import MIX, TIERS, tier_of

    train, held = Store(state), HeldoutStore(state)
    sessions, text = training_index(state)
    attempted = {p.parent.name for p in (state / "attempts").glob("*/*.json")} if (state / "attempts").is_dir() else set()
    by_tier: dict[str, list[Any]] = {k: [] for k in TIERS}
    generated: list[Any] = []
    seen_rows: list[dict[str, str]] = []
    for t in train:
        if is_judged_task(t) or t.task_id in attempted:
            continue
        why = seen(t, sessions, text)
        if why:
            seen_rows.append({"task_id": t.task_id, "why": why})
            continue
        if t.start_patch:
            generated.append(t)
            continue
        k = tier_of(t)
        if k:
            by_tier[k].append(t)
    for k in by_tier:
        by_tier[k].sort(key=lambda t: t.created_at or "", reverse=True)
    already = len(held.ids())
    room = max(0, n - already)
    want = {k: round(MIX[k] * room) for k in TIERS}
    # A merged PR and a commit inside it are two tasks with one answer: the eval keeps the first it meets.
    taken: list[set[str]] = [set(_added_lines(t)) for t in held]
    duplicates: list[dict[str, str]] = []

    def take(pool: list[Any], count: int, skip: set[str]) -> list[Any]:
        out: list[Any] = []
        for t in pool:
            if len(out) >= count:
                break
            if t.task_id in skip:
                continue
            lines = set(_added_lines(t))
            twin = next((i for i, other in enumerate(taken) if lines and other
                         and len(lines & other) >= SEEN_SHARE * min(len(lines), len(other))), None)
            if twin is not None:
                duplicates.append({"task_id": t.task_id, "why": "its answer is mostly another eval task's"})
                skip.add(t.task_id)
                continue
            taken.append(lines)
            out.append(t)
        return out

    passed: set[str] = set()
    chosen = {k: take(by_tier[k], want[k], passed) for k in TIERS}
    # newest code first; one bug per function, so the easy slice is not five bugs in one place
    generated.sort(key=lambda t: t.created_at or "", reverse=True)
    spots: set[tuple[str, str]] = set()
    for t in generated:
        if len(chosen["easy"]) >= want["easy"]:
            break
        spot = ((t.meta or {}).get("file", ""), (t.meta or {}).get("function", t.task_id))
        if spot not in spots:
            spots.add(spot)
            chosen["easy"].append(t)
    short = {k: want[k] - len(chosen[k]) for k in TIERS if len(chosen[k]) < want[k]}
    left = room - sum(len(v) for v in chosen.values())
    for k in ("medium", "easy", "hard"):  # fill a short tier from the others, real work only
        inside = {t.task_id for t in chosen[k]} | passed
        extra = take([t for t in by_tier[k] if t.task_id not in inside], left, passed)
        chosen[k] += extra
        left -= len(extra)
    if not dry_run:
        for k in TIERS:
            for t in chosen[k]:
                train.move_to(t.task_id, held)
    return {"sealed": {k: [t.task_id for t in chosen[k]] for k in TIERS},
            "counts": {k: len(chosen[k]) for k in TIERS}, "target": want, "short": short,
            "already_sealed": already, "seen_in_training": seen_rows, "duplicates": duplicates,
            "eligible": {k: len(v) for k, v in by_tier.items()}, "generated_eligible": len(generated),
            "easy_generated": sum(1 for t in chosen["easy"] if t.start_patch), "dry_run": dry_run}

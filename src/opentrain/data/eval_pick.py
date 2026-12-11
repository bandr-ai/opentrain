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

``pick_levels`` is the other way, for the coding model built in an hour: the eval comes from level 1 (generated
bugs) and level 2 (small real commits undone at HEAD), about half each, because mined commits (level 3) are too
big for a 4B model to show a difference. Same seen-in-training check; one task per function, spread across files;
never chosen by how any model scored. Once picked, the split is file-disjoint: every training task that targets a
file a sealed task targets is set aside (``WithheldStore``), and generation after the pick leaves those files
alone (``sealed_files``).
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


def _unfit(store: Any, t: Any) -> str | None:
    """Why a task may never be sealed whatever its level: its tests fail only by collection or import
    (``Controls.weak``), or no teacher could solve it (``unsolvable`` in its meta)."""
    if getattr(store.controls(t.task_id), "weak", False):
        return "its tests fail only at collection or import"
    proof = container_proof(store, t)
    if proof is not None and not proof.get("ok"):
        return "its controls fail in its container"
    if (t.meta or {}).get("unsolvable") is True:
        return "no teacher solved it"
    return None


def container_proof(store: Any, t: Any) -> dict[str, Any] | None:
    """The task's container controls from ``tasks_generate`` / ``tasks_prove`` (``container.json``), when they ran
    on this very task in a container (same digest, not the local box); else None."""
    import json

    try:
        p = json.loads((store.folder(t.task_id) / "container.json").read_text())
    except (OSError, ValueError):
        return None
    if p.get("where") in (None, "local") or (p.get("digest") and p["digest"] != t.digest()):
        return None
    if p.get("ok") is not True and p.get("reference") is None:  # never ran (a timeout): says nothing yet
        return None
    return p


def seed_proofs(state: Path, tasks: list[Any], store: Any) -> int:
    """Hand the eval's check the container passes sealed tasks already have, by digest, so scoring does not build
    and run them again (``Evaluator.check_tasks`` skips a digest it knows). Returns how many were handed over."""
    import json

    from opentrain.data.tasks import HeldoutStore

    by_where: dict[str, dict[str, Any]] = {}
    for t in tasks:
        p = container_proof(store, t)
        if p and p.get("ok") and p.get("digest") == t.digest():
            by_where.setdefault(p["where"], {})[t.digest()] = {"task": t.task_id, "ok": True, "why": "",
                                                              "fail_before": p.get("fail_before")}
    root = HeldoutStore(state).root
    n = 0
    for where, new in by_where.items():
        path = root / f"proofs-{where}.json"
        try:
            known = json.loads(path.read_text())
        except (OSError, ValueError):
            known = {}
        known.update(new)
        path.write_text(json.dumps(known, indent=1))
        path.chmod(0o600)
        n += len(new)
    return n


def level_of(t: Any) -> int:
    """1 a generated bug, 2 a small commit undone at HEAD, 3 a mined commit (tasks made before levels existed
    are read from their source)."""
    lv = (t.meta or {}).get("level")
    if lv in (1, 2, 3):
        return lv
    return 1 if t.start_patch else 3


def target_files(t: Any) -> set[str]:
    """The code files a task asks the agent to change (tests left out)."""
    meta = t.meta or {}
    if meta.get("files") or meta.get("file"):
        return set(meta.get("files") or [meta["file"]])
    from opentrain.data.bench.gitstate import TEST_FILE

    out = subprocess.run(["git", "-C", t.repo, "diff", "--name-only", "--no-renames", t.base_commit,
                          t.reference_commit], capture_output=True, text=True).stdout.split()
    return {f for f in out if not TEST_FILE.search(f) and f not in t.test_files}


def sealed_files(state: Path, repo: str | None = None) -> set[str]:
    """The files sealed tasks target (in ``repo`` when given): no training task may target them."""
    from opentrain.data.tasks import HeldoutStore, repo_identity

    want = repo_identity(repo) if repo else None
    return {f for t in HeldoutStore(state) if want is None or repo_identity(t.repo) == want for f in target_files(t)}


def withhold(state: Path) -> list[str]:
    """Set aside every training task (any level) that targets a file a sealed task targets, so nothing the model
    trains on was written against the sealed tasks' code. Returns their ids."""
    from opentrain.data.tasks import HeldoutStore, Store, WithheldStore, repo_identity

    sealed = {(repo_identity(t.repo), f) for t in HeldoutStore(state) for f in target_files(t)}
    train, aside = Store(state), WithheldStore(state)
    moved = []
    for t in list(train):
        if {(repo_identity(t.repo), f) for f in target_files(t)} & sealed:
            train.move_to(t.task_id, aside)
            moved.append(t.task_id)
    return moved


LEVEL_TWO_SHARE = 0.47
"""Of an eval of 15: 7 level 2 tasks, 8 level 1."""


def pick_levels(state: Path, n: int = 15, levels: tuple[int, ...] = (1, 2), dry_run: bool = False) -> dict[str, Any]:
    """Seal up to ``n`` unseen tasks from ``levels`` (about 7 level 2 and 8 level 1 of 15; a short level is filled
    from the other), then set aside the training tasks that share a file with them. The order inside a level is
    fixed by the tasks themselves (newest commit first, then by id), one task per function and files taken in turn,
    never by any model's score."""
    from opentrain.data.tasks import HeldoutStore, Store, is_judged_task

    train, held = Store(state), HeldoutStore(state)
    sessions, text = training_index(state)
    attempted = {p.parent.name for p in (state / "attempts").glob("*/*.json")} if (state / "attempts").is_dir() else set()
    pools: dict[int, list[Any]] = {lv: [] for lv in levels}
    seen_rows: list[dict[str, str]] = []
    left_out: list[dict[str, str]] = []
    for t in train:
        lv = level_of(t)
        if lv not in pools or is_judged_task(t) or t.task_id in attempted:
            continue
        why = seen(t, sessions, text)
        if why:
            seen_rows.append({"task_id": t.task_id, "why": why})
            continue
        why = _unfit(train, t)
        if why:
            left_out.append({"task_id": t.task_id, "why": why})
            continue
        pools[lv].append(t)
    for lv in pools:  # the task generation marked first for its function, then newest, then by id
        pools[lv].sort(key=lambda t: t.task_id)
        pools[lv].sort(key=lambda t: t.created_at or "", reverse=True)
        pools[lv].sort(key=lambda t: not (t.meta or {}).get("eval_ok", True))
        pools[lv].sort(key=lambda t: container_proof(train, t) is None)  # proved in a container first
    already = len(held.ids())
    room = max(0, n - already)
    if 1 in levels and 2 in levels:
        two = round(LEVEL_TWO_SHARE * room)
        want = {lv: two if lv == 2 else room - two if lv == 1 else 0 for lv in levels}
    else:  # one level (or an odd mix): the first takes the room, the rest fill
        want = {lv: room if i == 0 else 0 for i, lv in enumerate(levels)}
    taken_lines: list[set[str]] = [set(_added_lines(t)) for t in held]
    spots = {(t.repo, f, fn) for t in held for f in target_files(t) for fn in (t.meta or {}).get("functions") or [""]}
    files_used = {(t.repo, f) for t in held for f in target_files(t)}
    duplicates: list[dict[str, str]] = []
    chosen: dict[int, list[Any]] = {lv: [] for lv in levels}

    def take(lv: int, count: int) -> None:
        # files in turn: a file already holding a sealed task is used again only when no new file is left
        added = 0
        for allow_repeat in (False, True):
            for t in pools[lv]:
                if added >= count:
                    return
                if any(t is c for c in chosen[lv]):
                    continue
                files = target_files(t)
                here = {(t.repo, f, fn) for f in files for fn in (t.meta or {}).get("functions") or [""]}
                if here & spots or (not allow_repeat and {(t.repo, f) for f in files} & files_used):
                    continue
                lines = set(_added_lines(t))
                if lines and any(o and len(lines & o) >= SEEN_SHARE * min(len(lines), len(o)) for o in taken_lines):
                    if not any(d["task_id"] == t.task_id for d in duplicates):
                        duplicates.append({"task_id": t.task_id, "why": "its answer is mostly another eval task's"})
                    continue
                taken_lines.append(lines)
                spots.update(here)
                files_used.update((t.repo, f) for f in files)
                chosen[lv].append(t)
                added += 1

    for lv in levels:
        take(lv, want[lv])
    short = {lv: want[lv] - len(chosen[lv]) for lv in levels if len(chosen[lv]) < want[lv]}
    for lv in sorted(levels, reverse=True):  # fill a short level from the other
        take(lv, room - sum(len(v) for v in chosen.values()))
    set_aside: list[str] = []
    seeded = 0
    if not dry_run:
        everyone = [t for lv in levels for t in chosen[lv]]
        seeded = seed_proofs(state, everyone, train)  # before the move: container.json travels with the folder
        for t in everyone:
            train.move_to(t.task_id, held)
        set_aside = withhold(state)
    return {"sealed": {str(lv): [t.task_id for t in chosen[lv]] for lv in levels},
            "counts": {str(lv): len(chosen[lv]) for lv in levels}, "target": {str(k): v for k, v in want.items()},
            "short": {str(k): v for k, v in short.items()}, "already_sealed": already,
            "eligible": {str(lv): len(v) for lv, v in pools.items()}, "seen_in_training": seen_rows,
            "left_out": left_out, "duplicates": duplicates, "set_aside_for_shared_files": set_aside,
            "proved_in_container": sum(container_proof(train if dry_run else held, t) is not None
                                       for lv in levels for t in chosen[lv]),
            "controls_handed_to_eval": seeded, "dry_run": dry_run}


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
        if _unfit(train, t):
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

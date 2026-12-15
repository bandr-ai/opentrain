"""The task store: the part of OpenTrain that compounds.

A task is a Harbor-format folder. For a coding task mined from a session:

    <id>/task.toml        Harbor metadata, plus an [opentrain] table (repo, commits, source session)
    <id>/instruction.md   what the person asked, in their words
    <id>/environment/     Dockerfile for Harbor; locally the environment is the repo at base_commit
    <id>/tests/test.sh    the verifier: overlay the reference's test files, run the test command
    <id>/tests/files/     those test files, as they stood at the reference commit
    <id>/solution/solve.sh + solution.patch   the reference answer (non-test changes only)
    <id>/controls.json    the verifier controls: reference passes, doing nothing fails; for pytest, the
                          fail-to-pass and pass-to-pass tests (also in tests/expected.json, for test.sh)

Training tasks live in ``.opentrain/tasks``; held-out tasks in ``.opentrain/heldout``, which only
the evaluator reads. ``Store.add`` refuses a task whose controls have not passed: a verifier that
passes an empty answer, or fails the reference, would teach the wrong thing and grade wrong.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import math
import shutil
import threading
import tomllib
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from datetime import UTC
from pathlib import Path
from typing import Any


class TaskRejected(ValueError):
    pass


def repo_identity(path: str) -> str:
    """Which project a repo is, whatever folder it sits in: its first commit, so a clone, a worktree or a
    renamed folder is the same project, and two unrelated repos called ``api`` are not. A folder that is
    gone or is not a repo falls back to its name."""
    return _identity(str(path)) or Path(path).name


def repo_names(paths: Iterable[str]) -> dict[str, str]:
    """Repo identity -> a name to show: the folder's name, with the end of the identity added when two
    different repos share it ("sdk (ab12cd)"). Tally by identity, show these names."""
    names: dict[str, str] = {}
    for p in paths:
        names.setdefault(repo_identity(p), Path(p).name)
    taken = list(names.values())
    return {k: (n if taken.count(n) == 1 else f"{n} ({k[-6:]})") for k, n in names.items()}


@functools.cache  # keyed by a path string; a miss forks git
def _identity(path: str) -> str | None:
    import subprocess

    if not Path(path).is_dir():
        return None
    r = subprocess.run(["git", "-C", path, "rev-list", "--max-parents=0", "HEAD"], capture_output=True, text=True)
    roots = r.stdout.split() if r.returncode == 0 else []
    return f"git:{min(roots)[:16]}" if roots else None


@contextlib.contextmanager
def store_lock(state: Path) -> Iterator[None]:
    """One writer at a time for the task stores and the split, across threads and processes (two
    mining jobs, the evaluator), so a task is never half-added or moved while the split runs."""
    import fcntl

    key = str(state.resolve())
    held = getattr(_held, "states", None)
    if held is None:
        held = _held.states = {}
    if held.get(key):  # already held by this thread (a split that adds): no second lock
        held[key] += 1
        try:
            yield
        finally:
            held[key] -= 1
        return
    state.mkdir(parents=True, exist_ok=True)
    # flock is per open file, so it also keeps two threads of this process apart; one lock per project
    with open(state / ".tasks.lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        held[key] = 1
        try:
            yield
        finally:
            held[key] = 0
            fcntl.flock(fh, fcntl.LOCK_UN)


_held = threading.local()


@dataclass(frozen=True)
class Controls:
    """The verifier checked against answers whose outcome is known in advance."""

    reference: bool
    """The reference answer passes."""
    noop: bool | None
    """Doing nothing passes. Must be False. None: not run, or inconclusive (the environment broke,
    so the failure proves nothing about the verifier)."""
    wrong: bool | None = None
    """A known-wrong answer passes. Must be False when checked; None when there was none to try."""
    seconds: float | None = None
    detail: str = ""
    fail_to_pass: list[str] | None = None
    """pytest tasks: the tests that fail with no change and pass with the reference. None: not recorded
    (not pytest, no per-test outcomes, or controls from before they were recorded); grading then uses the
    exit code."""
    pass_to_pass: list[str] | None = None
    """pytest tasks: the tests that pass both with no change and with the reference (must not break)."""
    weak: str = ""
    """Why the verifier is weak, or "": no fail-to-pass test fails on behaviour with no change (the noop
    fails only because a name the tests import does not exist yet). Weak tasks may train; they are never
    sealed for the eval."""
    flaky: str = ""
    """Why the reference is flaky, or "": its repeated runs disagreed. A flaky task is rejected."""

    @property
    def valid(self) -> bool:
        return self.reference and self.noop is False and self.wrong is not True and not self.flaky

    def reason(self) -> str:
        if not self.reference:
            return "the reference answer fails its own verifier"
        if self.flaky:
            return "flaky: " + self.flaky
        if self.noop is None:
            return "doing nothing was inconclusive: " + (self.detail or "not run")
        if self.noop:
            return "doing nothing passes the verifier"
        if self.wrong:
            return "a known-wrong answer passes the verifier"
        return "controls passed"


def write_controls(folder: Path, controls: Controls) -> None:
    """Store a task's controls: ``controls.json``, and for the container's test.sh the tests it grades on
    (``tests/expected.json``, removed when none are recorded)."""
    (folder / "controls.json").write_text(json.dumps(asdict(controls), indent=2))
    expected = folder / "tests" / "expected.json"
    if controls.fail_to_pass:
        expected.parent.mkdir(parents=True, exist_ok=True)
        expected.write_text(json.dumps({"fail_to_pass": controls.fail_to_pass,
                                        "pass_to_pass": controls.pass_to_pass or []}, indent=2))
    elif expected.exists():
        expected.unlink()


def read_controls(folder: Path) -> Controls | None:
    p = folder / "controls.json"
    if not p.exists():
        return None
    data = json.loads(p.read_text())
    known = Controls.__dataclass_fields__
    return Controls(**{k: v for k, v in data.items() if k in known})


@dataclass(frozen=True)
class Task:
    task_id: str
    instruction: str
    repo: str
    base_commit: str
    reference_commit: str
    test_command: str
    test_files: tuple[str, ...] = ()
    kind: str = "coding"
    family: str | None = None
    """Kind of work (for the capability map), e.g. the top-level folder touched."""
    source_session: str | None = None
    created_at: str | None = None
    """When the work happened: the split by date uses this, not when the task was mined."""
    meta: dict[str, Any] = field(default_factory=dict)
    timeout: float = 900.0
    """Seconds the verifier (and an attempt) may take, from task.toml."""
    start_patch: str = ""
    """A change applied on top of ``base_commit`` to make the starting state (a generated bug); empty for
    tasks from real work. Kept as ``environment/start.patch``; the answer reverses it."""
    fail_to_pass: tuple[str, ...] = ()
    """From the task's controls (pytest): the tests an answer must make pass. Empty: graded by exit code."""
    pass_to_pass: tuple[str, ...] = ()
    """From the task's controls (pytest): the tests an answer must not break."""
    instruction_source: str = ""
    """Whose words the instruction is: "session" (the person's own request in the session that made the change)
    or "commit" (the commit message or pull request); empty for generated tasks and tasks mined before it was kept."""

    def digest(self) -> str:
        skip = ("meta", "timeout", "fail_to_pass", "pass_to_pass", "instruction_source")  # grading tests come from the controls
        body = json.dumps({k: v for k, v in asdict(self).items() if k not in skip}, sort_keys=True)
        return hashlib.sha256(body.encode()).hexdigest()[:16]


def _toml_str(v: str) -> str:
    return json.dumps(v)  # a JSON string is a valid TOML basic string


def task_toml(t: Task, timeout: float | None = None) -> str:
    timeout = t.timeout if timeout is None else timeout
    lines = [
        'version = "1.0"',
        "",
        "[metadata]",
        f"difficulty = {_toml_str((t.meta or {}).get('tier') or 'unknown')}",
        f"category = {_toml_str(t.kind)}",
        f"tags = [{', '.join(_toml_str(x) for x in ['opentrain', t.kind] + ([t.family] if t.family else []))}]",
        "",
        "[verifier]",
        f"timeout_sec = {float(timeout)}",
        "",
        "[agent]",
        f"timeout_sec = {float(timeout)}",
        "",
    ]
    return "\n".join(lines) + "\n" + opentrain_section(t)


def opentrain_section(t: Task, **extra: str) -> str:
    """The ``[opentrain]`` part of a task.toml: who the task is to OpenTrain (Harbor ignores it)."""
    lines = [
        "[opentrain]",
        f"task_id = {_toml_str(t.task_id)}",
        f"repo = {_toml_str(t.repo)}",
        f"base_commit = {_toml_str(t.base_commit)}",
        f"reference_commit = {_toml_str(t.reference_commit)}",
        f"test_command = {_toml_str(t.test_command)}",
        f"test_files = [{', '.join(_toml_str(x) for x in t.test_files)}]",
        f"family = {_toml_str(t.family or '')}",
        f"source_session = {_toml_str(t.source_session or '')}",
        f"created_at = {_toml_str(t.created_at or '')}",
        f"digest = {_toml_str(t.digest())}",
    ]
    for k, v in extra.items():
        lines.append(f"{k} = {_toml_str(v)}")
    if t.start_patch:
        lines.append(f"start_patch = {_toml_str('environment/start.patch')}")
    if t.instruction_source:
        lines.append(f"instruction_source = {_toml_str(t.instruction_source)}")
    meta = t.meta or {}
    if meta.get("level"):  # 1 generated bug, 2 a small commit undone at HEAD, 3 a mined commit
        lines.append(f"level = {int(meta['level'])}")
        knobs = {k: v for k, v in (meta.get("knobs") or {}).items() if isinstance(v, (bool, int, str))}
        if knobs:
            vals = {k: str(v).lower() if isinstance(v, bool) else str(v) if isinstance(v, int) else _toml_str(v)
                    for k, v in knobs.items()}
            lines.append("knobs = { " + ", ".join(f"{k} = {v}" for k, v in vals.items()) + " }")
    return "\n".join(lines) + "\n"


def read_task(folder: Path) -> Task:
    doc = tomllib.loads((folder / "task.toml").read_text())
    data = doc["opentrain"]
    meta_path = folder / "meta.json"
    try:  # only the grading tests are read here; the controls themselves are Store.controls
        ctl = json.loads((folder / "controls.json").read_text()) if (folder / "controls.json").exists() else {}
    except ValueError:
        ctl = {}
    return Task(
        task_id=data["task_id"],
        instruction=(folder / "instruction.md").read_text(),
        repo=data["repo"],
        base_commit=data["base_commit"],
        reference_commit=data["reference_commit"],
        test_command=data["test_command"],
        test_files=tuple(data.get("test_files", [])),
        kind=doc.get("metadata", {}).get("category", "coding"),
        timeout=float(doc.get("verifier", {}).get("timeout_sec", 900.0)),
        family=data.get("family") or None,
        source_session=data.get("source_session") or None,
        created_at=data.get("created_at") or None,
        meta=json.loads(meta_path.read_text()) if meta_path.exists() else {},
        start_patch=(folder / data["start_patch"]).read_text() if data.get("start_patch") else "",
        fail_to_pass=tuple(ctl.get("fail_to_pass") or ()),
        pass_to_pass=tuple(ctl.get("pass_to_pass") or ()),
        instruction_source=data.get("instruction_source") or "",
    )


class Store:
    """Training tasks. Held-out tasks are in :class:`HeldoutStore`, which the trainer never gets."""

    subdir = "tasks"

    def __init__(self, state: Path):
        self.root = state / self.subdir
        self.root.mkdir(parents=True, exist_ok=True)

    def folder(self, task_id: str) -> Path:
        if "/" in task_id or task_id.startswith("."):
            raise ValueError(f"bad task id {task_id!r}")
        return self.root / task_id

    def ids(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir() if (p / "task.toml").is_file())

    def __iter__(self) -> Iterator[Task]:
        for i in self.ids():
            yield self.get(i)

    def __contains__(self, task_id: str) -> bool:
        return (self.folder(task_id) / "task.toml").is_file()

    def get(self, task_id: str) -> Task:
        return read_task(self.folder(task_id))

    def controls(self, task_id: str) -> Controls | None:
        return read_controls(self.folder(task_id))

    def add(self, folder: Path, controls: Controls) -> Task:
        """Accept a built task folder, only if its verifier passed its controls."""
        if not controls.valid:
            raise TaskRejected(controls.reason())
        task = read_task(folder)
        with store_lock(self.root.parent):
            if self.subdir == "tasks" and task.task_id in HeldoutStore(self.root.parent):
                raise TaskRejected(f"{task.task_id} is held out; it can never become a training task")
            dest = self.folder(task.task_id)
            tmp = self.root / f".{task.task_id}.adding"  # appears whole or not at all
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.copytree(folder, tmp)
            write_controls(tmp, controls)
            if dest.exists():
                shutil.rmtree(dest)
            tmp.rename(dest)
        return task

    def move_to(self, task_id: str, other: Store) -> None:
        src = self.folder(task_id)
        dest = other.folder(task_id)
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(src), str(dest))


class HeldoutStore(Store):
    subdir = "heldout"

    def __init__(self, state: Path):
        super().__init__(state)
        self.root.chmod(0o700)


class WithheldStore(Store):
    """Training tasks set aside because they target a file a sealed task targets (``eval_pick.withhold``): the
    trainer never gets them, and the evaluator does not score them."""

    subdir = "withheld"


def is_judged_task(t: Task) -> bool:
    from opentrain.evals.judge import is_judged

    return is_judged(t.test_command)


def is_weak(store: Store, task_id: str) -> bool:
    """The task's verifier is weak (``Controls.weak``): it may train, never be sealed."""
    c = store.controls(task_id)
    return bool(c and c.weak)


def rl_ready(state: Path) -> list[str]:
    """Training tasks RL may attempt: verified by their controls (not weak), graded by tests, never sealed."""
    store, held = Store(state), HeldoutStore(state)
    out = []
    for task_id in store.ids():
        c = store.controls(task_id)
        if task_id not in held and c and c.valid and not c.weak and not is_judged_task(store.get(task_id)):
            out.append(task_id)
    return out


PUBLIC = "hub:"
"""The ``repo`` of a task imported from a public task dataset (``data/hub.py``): ``hub:<dataset>``."""


def is_public_task(t: Task) -> bool:
    """Imported from a public task dataset: its own environment, never the person's work, never sealed."""
    return t.repo.startswith(PUBLIC)


def task_source(t: Task) -> str:
    """Where a task came from: "public" (a public task dataset), "generated" (a planted bug), "replay" (a small
    commit undone at HEAD), "commit" (a repo's history) or "session"."""
    if is_public_task(t):
        return "public"
    if (t.meta or {}).get("source") == "replay":
        return "replay"
    if t.start_patch:
        return "generated"
    return "commit" if (t.source_session or "").startswith("commit-") else "session"


def store_mix(state: Path) -> dict[str, Any]:
    """What the stores hold now: training and sealed tasks by source and by repo. Counts only."""
    from collections import Counter

    out: dict[str, Any] = {"by_source": {}}
    by_repo: dict[str, dict[str, int]] = {}  # by repo identity: two repos with one folder name stay apart
    paths: list[str] = []
    for side, store in (("training", Store(state)), ("sealed", HeldoutStore(state))):
        tasks = list(store)
        out[side] = len(tasks)
        out["by_source"][side] = dict(Counter(task_source(t) for t in tasks).most_common())
        for t in tasks:
            paths.append(t.repo)
            row = by_repo.setdefault(repo_identity(t.repo), {"sealed": 0, "training": 0})
            row[side] += 1
    names = repo_names(paths)
    out["by_repo"] = {names[k]: v for k, v in sorted(by_repo.items(), key=lambda kv: -kv[1]["sealed"] - kv[1]["training"])}
    return out


def split_store(state: Path, fraction: float, cutoff: str | None = None) -> dict[str, Any]:
    """Seal the newest ``fraction`` of each repo's test-checked tasks (by when the work happened).

    The split is per repo, so the sealed tasks come from the same codebases the model trains on (one
    global cut by date would put whole repos on one side). Judged tasks are never sealed: a score that
    counts is decided by tests; nor are tasks with a weak verifier (``Controls.weak``). Tasks already sealed stay sealed: a task the evaluator has seen is never
    handed to the trainer, even if the split moves. A task a model has already attempted or trained on
    stays a training task for good.

    With the person's focus set to ``balance: equal`` (opentrain.evals.personal), no repo seals more than
    its equal share of the sealed set (``fraction`` of all tasks, split evenly over the repos): a repo with
    many tasks cannot dominate the score. Its newest tasks are sealed first; tasks already sealed above the
    share stay sealed.
    """
    with store_lock(state):
        return _split(state, fraction, cutoff)


def _split(state: Path, fraction: float, cutoff: str | None) -> dict[str, Any]:
    from collections import defaultdict
    from datetime import datetime

    from opentrain.data.bench.split import split_by_date

    train, held = Store(state), HeldoutStore(state)
    by_repo: dict[str, list[tuple[str, datetime]]] = defaultdict(list)
    for t in list(train) + list(held):
        if (is_judged_task(t) or t.start_patch or is_public_task(t) or is_weak(train, t.task_id)) and t.task_id in train:
            continue  # judged, generated, public and weak tasks train only: the sealed set is their work, by tests
        when = datetime.fromisoformat(t.created_at) if t.created_at else datetime.min
        when = when if when.tzinfo else when.replace(tzinfo=UTC)
        by_repo[repo_identity(t.repo)].append((t.task_id, when))
    used = used_for_training(state)
    moved = frozen = 0
    cutoffs: dict[str, str] = {}
    names = repo_names(t.repo for t in list(train) + list(held))
    # One seal for every track of the personal eval (opentrain.evals.personal): each repo's cutoff is set
    # once and shared, so a task, a trace and a row from the same work always land on the same side.
    from opentrain.evals.personal import ensure_cutoffs

    eligible = {r: items for r, items in by_repo.items() if len(items) >= 2 or len(by_repo) == 1}
    given = datetime.fromisoformat(cutoff) if cutoff else None
    seal = {} if given else ensure_cutoffs(state, {r: [w for _, w in items] for r, items in eligible.items()},
                                           fraction, names)
    from opentrain.evals.personal import spec

    share = None
    if spec(state).get("balance") == "equal" and eligible:
        share = max(1, math.ceil(fraction * sum(len(v) for v in eligible.values()) / len(eligible)))
    held_back: dict[str, int] = {}
    for repo, items in sorted(eligible.items()):
        fixed = given or seal.get(repo)
        sp = split_by_date(items, fraction, fixed)
        cutoffs[names.get(repo, repo)] = str(sp.cutoff)
        fresh = []
        for tid in sp.heldout:  # oldest first
            if tid in train:
                if tid in used:
                    frozen += 1  # a model has already seen it: it can never test anything again
                    continue
                fresh.append(tid)
        if share is not None:
            room = max(0, share - sum(1 for tid, _ in items if tid in held))
            if len(fresh) > room:
                held_back[names.get(repo, repo)] = len(fresh) - room
                fresh = fresh[len(fresh) - room:]  # the newest
        for tid in fresh:
            train.move_to(tid, held)
            moved += 1
    # "cutoff" stays a single date (the earliest) as before; "cutoffs" has one per repo
    out = {"train": len(train.ids()), "heldout": len(held.ids()), "moved": moved,
           "cutoff": min(cutoffs.values()) if cutoffs else None, "cutoffs": cutoffs}
    if frozen:
        out["kept_in_training"] = frozen
    if share is not None:
        out["balance"] = {"share_per_repo": share, **({"held_back": held_back} if held_back else {})}
    return out


def used_for_training(state: Path) -> set[str]:
    """Task ids a model has attempted or been trained on: they stay training tasks for good."""
    used: set[str] = set()
    attempts = state / "attempts"
    if attempts.is_dir():
        used |= {p.name for p in attempts.iterdir() if p.is_dir()}
    from opentrain.kernel.runspace import manifests

    for manifest in manifests(state):  # the shared set, every chat's drafts, every frozen copy
        try:
            used |= {t["task_id"] for t in json.loads(manifest.read_text()).get("tasks", [])}
        except (OSError, ValueError):
            continue
    # SFT can precede task mining. Historical tasks overlapping the imported training sessions
    # must not become future evaluation tasks merely because no task id existed at build time.
    sources = []
    for manifest in manifests(state):
        if manifest.exists():
            sources.extend(json.loads(manifest.read_text()).get("trace_sources", []))
    if sources:
        from datetime import datetime

        by_repo = {}
        sessions = {s["trace"] for s in sources}
        for source in sources:
            if not source.get("repo"):
                continue
            repo = repo_identity(source["repo"])
            value = source.get("latest_at")
            at = datetime.fromisoformat(value) if value else None
            if at and not at.tzinfo:
                at = at.replace(tzinfo=UTC)
            if repo not in by_repo:
                by_repo[repo] = at
            elif at is None or by_repo[repo] is None:
                by_repo[repo] = None
            else:
                by_repo[repo] = max(by_repo[repo], at)
        for task in Store(state):
            links = {task.source_session, *(task.meta.get("linked_sessions") or [])}
            if links & sessions:
                used.add(task.task_id)
                continue
            repo = repo_identity(task.repo)
            if repo not in by_repo:
                continue
            at = datetime.fromisoformat(task.created_at) if task.created_at else None
            if at and not at.tzinfo:
                at = at.replace(tzinfo=UTC)
            if at is None or by_repo[repo] is None or at <= by_repo[repo]:
                used.add(task.task_id)
    return used


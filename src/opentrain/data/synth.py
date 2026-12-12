"""Tasks generated from your own repos: break code your tests cover, keep the bugs the tests catch.

The procedure follows SWE-smith (MIT, https://github.com/SWE-bench/SWE-smith): procedural modifications of
real functions, each kept only when the repo's own tests fail with it and pass without it, so the tests are
the verifier and no model or person writes an answer. Python first; each modifier makes one small edit at an
exact source position, so the diff is the bug and nothing else.

A generated task starts from the repo at a commit with the bug applied (``Task.start_patch``); its answer is
the reverse patch; its tests are the repo's tests that caught the bug. This is level 1 of the coding tasks
(``generate`` also makes level 2, a small real commit undone at the same commit: ``data/replay.py``; level 3 is
a mined commit, ``data/mine.py``). Levels 1 and 2 share one environment per repo and are sized for a few
minutes of a 4B model's work. Level 1 knobs, fixed by the seed: about half the instructions show the failure
output (the rest name the failing tests only), and about a quarter hold two bugs in one file, each caught on
its own, so fixing one is not enough. A bug that fails more than ``MAX_FAILS`` tests, or only at collection or
import, is dropped: it crashes the module instead of changing one behaviour.
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import queue
import random
import re
import shlex
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from opentrain.data.tasks import Task

SKIP_DIRS = re.compile(r"(^|/)(\.?venv|node_modules|site-packages|build|dist|\.git|__pycache__|migrations)(/|$)")
TEST_PATH = re.compile(r"(^|/)(tests?/|test_[^/]+\.py$|[^/]+_test\.py$|conftest\.py$)")


@dataclass
class Bug:
    file: str           # repo-relative
    function: str
    modifier: str
    patch: str          # unified diff: clean -> buggy

    @property
    def id(self) -> str:
        return hashlib.sha256(self.patch.encode()).hexdigest()[:8]


# ---------------------------------------------------------------- modifiers: one exact edit each


def _offsets(src: str) -> list[int]:
    starts, n = [0], 0
    for line in src.splitlines(keepends=True):
        n += len(line)
        starts.append(n)
    return starts


def _pos(starts: list[int], line: int, col: int) -> int:
    return starts[line - 1] + col


def _between(src: str, starts: list[int], a: ast.AST, b: ast.AST) -> tuple[int, int]:
    return _pos(starts, a.end_lineno, a.end_col_offset), _pos(starts, b.lineno, b.col_offset)


_CMP = {ast.Eq: ("==", "!="), ast.NotEq: ("!=", "=="), ast.Lt: ("<", ">="), ast.GtE: (">=", "<"),
        ast.Gt: (">", "<="), ast.LtE: ("<=", ">"), ast.Is: ("is not", "is"), ast.IsNot: ("is not", "is")}


def _swap_token(src: str, lo: int, hi: int, old: str, new: str) -> str | None:
    seg = src[lo:hi]
    m = re.search(r"(?<![=!<>])" + re.escape(old) + r"(?![=])", seg) if old in ("<", ">") else seg.find(old)
    i = (m.start() if m else -1) if not isinstance(m, int) else m
    if i < 0:
        return None
    return src[:lo + i] + new + src[lo + i + len(old):]


def flip_compare(src: str, fn: ast.AST, starts: list[int], rng: random.Random) -> str | None:
    nodes = [n for n in ast.walk(fn) if isinstance(n, ast.Compare) and type(n.ops[0]) in _CMP]
    if not nodes:
        return None
    n = rng.choice(nodes)
    old, new = _CMP[type(n.ops[0])]
    if isinstance(n.ops[0], ast.Is):
        old, new = "is", "is not"
    lo, hi = _between(src, starts, n.left, n.comparators[0])
    return _swap_token(src, lo, hi, old, new)


def flip_bool(src: str, fn: ast.AST, starts: list[int], rng: random.Random) -> str | None:
    nodes = [n for n in ast.walk(fn) if isinstance(n, ast.BoolOp) and len(n.values) >= 2]
    if not nodes:
        return None
    n = rng.choice(nodes)
    old, new = ("and", "or") if isinstance(n.op, ast.And) else ("or", "and")
    lo, hi = _between(src, starts, n.values[0], n.values[1])
    return _swap_token(src, lo, hi, old, new)


def swap_arith(src: str, fn: ast.AST, starts: list[int], rng: random.Random) -> str | None:
    pairs = {ast.Add: ("+", "-"), ast.Sub: ("-", "+"), ast.Mult: ("*", "/"), ast.FloorDiv: ("//", "*")}
    nodes = [n for n in ast.walk(fn) if isinstance(n, ast.BinOp) and type(n.op) in pairs
             and not (isinstance(n.left, ast.Constant) and isinstance(n.left.value, str))]
    if not nodes:
        return None
    n = rng.choice(nodes)
    old, new = pairs[type(n.op)]
    lo, hi = _between(src, starts, n.left, n.right)
    return _swap_token(src, lo, hi, old, new)


def off_by_one(src: str, fn: ast.AST, starts: list[int], rng: random.Random) -> str | None:
    nodes = [n for n in ast.walk(fn) if isinstance(n, ast.Constant) and type(n.value) is int
             and getattr(n, "end_col_offset", None) is not None and n.lineno == n.end_lineno]
    if not nodes:
        return None
    n = rng.choice(nodes)
    lo, hi = _pos(starts, n.lineno, n.col_offset), _pos(starts, n.end_lineno, n.end_col_offset)
    if not src[lo:hi].lstrip("-").isdigit():
        return None
    return src[:lo] + str(n.value + 1) + src[hi:]


def invert_if(src: str, fn: ast.AST, starts: list[int], rng: random.Random) -> str | None:
    nodes = [n for n in ast.walk(fn) if isinstance(n, ast.If)]
    if not nodes:
        return None
    t = rng.choice(nodes).test
    lo, hi = _pos(starts, t.lineno, t.col_offset), _pos(starts, t.end_lineno, t.end_col_offset)
    return src[:lo] + "not (" + src[lo:hi] + ")" + src[hi:]


def drop_statement(src: str, fn: ast.AST, starts: list[int], rng: random.Random) -> str | None:
    body = [s for s in getattr(fn, "body", []) if isinstance(s, (ast.Assign, ast.AugAssign, ast.Expr))
            and not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]  # not the docstring
    if len(getattr(fn, "body", [])) < 2 or not body:
        return None
    s = rng.choice(body)
    if s.lineno != s.end_lineno:
        return None
    line_lo, line_hi = starts[s.lineno - 1], starts[s.lineno]
    indent = src[line_lo:_pos(starts, s.lineno, s.col_offset)]
    return src[:line_lo] + indent + "pass\n" + src[line_hi:]


def return_none(src: str, fn: ast.AST, starts: list[int], rng: random.Random) -> str | None:
    nodes = [n for n in ast.walk(fn) if isinstance(n, ast.Return) and n.value is not None
             and not (isinstance(n.value, ast.Constant) and n.value.value is None)]
    if not nodes:
        return None
    v = rng.choice(nodes).value
    lo, hi = _pos(starts, v.lineno, v.col_offset), _pos(starts, v.end_lineno, v.end_col_offset)
    return src[:lo] + "None" + src[hi:]


MODIFIERS: dict[str, Callable[..., str | None]] = {
    "flip_compare": flip_compare, "flip_bool": flip_bool, "swap_arith": swap_arith, "off_by_one": off_by_one,
    "invert_if": invert_if, "drop_statement": drop_statement, "return_none": return_none,
}


# ---------------------------------------------------------------- candidates: functions the tests touch


def _git(repo: str | Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout


def _files(repo: str | Path, commit: str) -> list[str]:
    return _git(repo, "ls-tree", "-r", "--name-only", commit).splitlines()


def _show(repo: str | Path, commit: str, path: str) -> str:
    return _git(repo, "show", f"{commit}:{path}")


def candidates(repo: str | Path, commit: str) -> Iterator[tuple[str, str, ast.AST, list[str]]]:
    """(file, function name, its node, the test files that mention it) for every source function a test names."""
    files = _files(repo, commit)
    tests = {f: _show(repo, commit, f) for f in files if f.endswith(".py") and TEST_PATH.search(f)
             and not SKIP_DIRS.search(f)}
    if not tests:
        return
    for f in files:
        if not f.endswith(".py") or TEST_PATH.search(f) or SKIP_DIRS.search(f):
            continue
        try:
            src = _show(repo, commit, f)
            tree = ast.parse(src)
        except (SyntaxError, subprocess.CalledProcessError, ValueError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.name.startswith("__"):
                continue
            if len(node.body) < 2 and not isinstance(node.body[0], ast.Return):
                continue
            used = sorted(t for t, body in tests.items() if re.search(rf"\b{re.escape(node.name)}\b", body))
            if used:
                yield f, node.name, node, used


def bugs(repo: str | Path, commit: str, *, per_function: int = 2, seed: int = 0,
         exclude_files: set[str] | frozenset[str] = frozenset()) -> Iterator[tuple[Bug, list[str]]]:
    """Bugs (with the test files to run) for functions the tests mention, a few modifiers per function.
    ``exclude_files``: files left alone (the sealed eval's)."""
    rng = random.Random(seed)
    names = list(MODIFIERS)
    pool = [c for c in candidates(repo, commit) if c[0] not in exclude_files]
    rng.shuffle(pool)  # spread across files and modules, not the first few files only
    for f, name, node, tests in pool:
        src = _show(repo, commit, f)
        starts = _offsets(src)
        seen: set[str] = set()
        for mod in rng.sample(names, len(names)):
            if len(seen) >= per_function:
                break
            new = MODIFIERS[mod](src, node, starts, rng)
            if not new or new == src:
                continue
            try:
                ast.parse(new)
            except SyntaxError:
                continue
            patch = "".join(difflib.unified_diff(src.splitlines(True), new.splitlines(True), f"a/{f}", f"b/{f}"))
            if patch in seen:
                continue
            seen.add(patch)
            yield Bug(f, name, mod, patch), tests


# ---------------------------------------------------------------- checking: the tests must catch the bug

FAILED = re.compile(r"^FAILED (\S+)", re.M)
_FAIL_MSG = re.compile(r"^FAILED \S+ - (.*)$", re.M)
_IMPORTISH = re.compile(r"^(ImportError|ModuleNotFoundError|NameError|AttributeError: module)")
_ASSERTION = re.compile(r"\bassert|AssertionError|Failed: |DID NOT RAISE")

MAX_FAILS = 10
"""A bug that fails more tests than this crashes the module, it does not change one behaviour."""
WORKERS = 4
"""Copies of the workspace checking candidates at once."""
MINUTES = 10.0
"""Wall-clock cap on checking candidates."""
TASK_TIMEOUT = 300.0
"""Seconds an agent (and the verifier) gets on a level 1 or 2 task: a few minutes of a 4B model's work."""
ERROR_SHARE = 0.5
"""Level 1 tasks whose instruction shows the failure output; the rest name the failing tests only."""
PAIR_SHARE = 0.25
"""Level 1 tasks with two bugs in one file (each caught by the tests on its own)."""


def _project(files: list[str], path: str) -> str:
    """The folder holding the Python project a file belongs to (nearest pyproject/setup), "" for the root."""
    parts = Path(path).parts[:-1]
    for i in range(len(parts), 0, -1):
        d = "/".join(parts[:i])
        if any(f"{d}/{m}" in files for m in ("pyproject.toml", "setup.py", "setup.cfg")):
            return d
    return ""


def test_command(project: str, tests: list[str]) -> str:
    rel = [t[len(project) + 1:] if project and t.startswith(project + "/") else t for t in tests]
    cmd = f"python -m pytest -q -p no:cacheprovider {' '.join(shlex.quote(t) for t in rel)}"
    cmd = f"if [ -x .venv/bin/python ]; then .venv/{'bin/' + cmd}; else {cmd}; fi"
    return f"cd {shlex.quote(project)} && {cmd}" if project else cmd


def _run(ws: Path, cmd: str, timeout: float) -> tuple[int, str]:
    from opentrain.kernel.sandbox import wrap

    try:
        # no bytecode: a bug of the same size written and undone within a second would leave a stale .pyc
        p = subprocess.run(wrap(["bash", "-c", f"export PYTHONDONTWRITEBYTECODE=1; {cmd}"]), cwd=ws, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr)[-6000:]
    except subprocess.TimeoutExpired:
        return 124, "timed out"


def _apply(ws: Path, patch: str, reverse: bool = False) -> bool:
    args = ["git", "-C", str(ws), "apply", "--whitespace=nowarn"] + (["-R"] if reverse else []) + ["-"]
    return subprocess.run(args, input=patch, capture_output=True, text=True).returncode == 0


def verdict(code: int, out: str, level: int = 1) -> tuple[str | None, list[str]]:
    """Why a starting state makes a bad task (None: a good one), and the tests that fail in it.

    It must fail tests at run time (not only at collection or import), at most ``MAX_FAILS`` of them; a level 2
    revert must fail at least one on an assertion (a removed name alone tests nothing about behaviour)."""
    fails = list(dict.fromkeys(FAILED.findall(out)))
    if code == 0:
        return "tests do not catch it", fails
    if code in (124, 126, 127):
        return "environment error or timeout", fails
    if not fails:
        return "fails only at collection or import", fails
    if len(fails) > MAX_FAILS:
        return f"more than {MAX_FAILS} tests fail (a crash, not one behaviour)", fails
    # the error lines (the summary's own messages are cut to the terminal's width)
    errs = [m.strip() for m in re.findall(r"^E\s+(\S.*)$", out, re.M)] + _FAIL_MSG.findall(out)
    raised = [m for m in errs if re.match(r"[\w.]*(Error|Exception|Failed)\b|assert\b", m)]
    if raised and all(_IMPORTISH.match(m) for m in raised):
        return "fails only at collection or import", fails
    if level == 2 and not any(_ASSERTION.search(m) for m in errs):
        return "no test fails on an assertion", fails
    return None, fails


INSTRUCTION_HEAD = "These tests fail and should pass. Find the bug in the code and fix it; do not change the tests."


def instruction(fails: list[str], output: str, show_error: bool = True) -> str:
    """What a person would write after seeing the failure: which tests fail and (``show_error``) how. No hint
    at the fix."""
    err = [ln.strip() for ln in output.splitlines() if re.match(r"\s*E\s+", ln)][:6] if show_error else []
    lines = [INSTRUCTION_HEAD, ""]
    lines += [f"- {f}" for f in fails[:8]]
    if err:
        lines += ["", "The failure:", "```", *[re.sub(r"^E\s+", "", e) for e in err], "```"]
    return "\n".join(lines) + "\n"


@dataclass
class _Checked:
    level: int
    item: Any                 # a Bug, a pair of Bugs, or a replay.Replay
    cmd: str
    reason: str | None = None
    fails: list[str] = field(default_factory=list)
    out: str = ""
    patch: str = ""           # clean -> starting state
    answer: str = ""          # starting state -> clean
    tests: list[str] = field(default_factory=list)
    parts: tuple[_Checked, ...] = ()   # a pair: the two bugs as each was checked alone


class _Boxes:
    """Copies of the repo at one commit, each with its own environment, checked out one job at a time."""

    def __init__(self, boxes: list[Path], timeout: float):
        self.free: queue.Queue[Path] = queue.Queue()
        for b in boxes:
            self.free.put(b)
        self.timeout = timeout
        self.clean: dict[str, bool] = {}
        self.locks: dict[str, threading.Lock] = {}
        self.lock = threading.Lock()

    def clean_ok(self, ws: Path, cmd: str) -> bool:
        """The tests pass on clean code three times in a row (once per command; flaky tests make no task)."""
        with self.lock:
            lk = self.locks.setdefault(cmd, threading.Lock())
        with lk:
            if cmd not in self.clean:
                self.clean[cmd] = all(_run(ws, cmd, self.timeout)[0] == 0 for _ in range(3))
            return self.clean[cmd]

    def check(self, level: int, item: Any, cmd: str) -> _Checked:
        ws = self.free.get()
        try:
            return self._check(ws, level, item, cmd)
        finally:
            subprocess.run(["git", "-C", str(ws), "reset", "-q", "--hard"], capture_output=True)
            self.free.put(ws)

    def _check(self, ws: Path, level: int, item: Any, cmd: str) -> _Checked:
        c = _Checked(level, item, cmd)
        if not self.clean_ok(ws, cmd):
            c.reason = "tests fail on clean code (or are flaky)"
            return c
        if level == 2:
            if not _apply(ws, item.diff, reverse=True):
                c.reason = "does not undo cleanly at HEAD"
                return c
        else:
            for bug in item if isinstance(item, tuple) else (item,):
                if not _apply(ws, bug.patch):
                    c.reason = "did not apply"
                    return c
        c.patch, c.answer = _git(ws, "diff", "--no-color"), _git(ws, "diff", "--no-color", "-R")
        code, c.out = _run(ws, cmd, self.timeout)
        c.reason, c.fails = verdict(code, c.out, level)
        return c


def _boxes(repo: str, commit: str, root: Path, n: int) -> list[Path]:
    """``n`` copies of the repo at ``commit``, each with its own environment (an editable install points at
    the folder it was made in, so a copied environment would test the first copy's code)."""
    from opentrain.data.workspace import export, prepare_env

    def one(i: int) -> Path:
        ws = root / f"repo{i}"
        export(repo, commit, ws)
        prepare_env(Path(repo), ws, python=True)
        return ws

    first = one(0)  # fills the dependency caches the others reuse
    with ThreadPoolExecutor(max(1, n - 1)) as pool:
        return [first, *pool.map(one, range(1, n))]


def generate(repo: str | Path, out_dir: Path, *, commit: str = "HEAD", limit: int = 100, per_function: int = 2,
             timeout: float = 120, seed: int = 0, levels: tuple[int, ...] = (1, 2), workers: int = WORKERS,
             minutes: float = MINUTES, history: int = 300, exclude_files: set[str] | frozenset[str] = frozenset(),
             state: Path | None = None, say: Callable[[str], None] = lambda _: None,
             cancelled: Callable[[], bool] = lambda: False, store: Any = None,
             progress: Callable[[dict[str, Any]], None] = lambda _: None) -> dict[str, Any]:
    """Write up to ``limit`` checked tasks of each level under ``out_dir`` (and add each to ``store`` when
    given); return counts and why candidates were dropped. Level 1: generated bugs; level 2: small real
    commits undone at ``commit`` (``data/replay.py``). Both share one environment, copied ``workers`` times
    to check candidates at once, for at most ``minutes``. ``exclude_files``: files no new task may target
    (the sealed eval's). ``state``: where the person's imported sessions are, to link a commit's request.
    ``progress`` gets the running counts after every candidate checked."""
    from opentrain.data import replay
    from opentrain.data.mine import write_task
    from opentrain.data.tasks import Controls

    repo = str(Path(repo).expanduser().resolve())
    try:
        commit = _git(repo, "rev-parse", "--verify", f"{commit}^{{commit}}").strip()
    except subprocess.CalledProcessError:
        raise ValueError(f"{Path(repo).name} has no commit {commit!r} (a repo with no commits yet has no "
                         "tests to catch bugs)") from None
    when = _git(repo, "show", "-s", "--format=%cI", commit).strip() or datetime.now(UTC).isoformat()
    files = _files(repo, commit)
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(repo).name).strip("-") or "repo"
    kept: dict[int, list[str]] = {lv: [] for lv in levels}
    dropped: dict[str, int] = {}
    passed_over: dict[str, int] = {}
    spots: set[tuple[str, str]] = set()   # (file, function) of tasks the eval may take: one per function
    tried = 0
    started = time.monotonic()

    def counts() -> dict[str, Any]:
        return {"kept": sum(len(v) for v in kept.values()), "tried": tried, "dropped": dict(dropped), "limit": limit,
                "by_level": {str(lv): len(v) for lv, v in kept.items()}}

    def drop(level: int, why: str) -> None:
        key = f"level {level}: {why}"
        dropped[key] = dropped.get(key, 0) + 1

    def knob(what: str, bug: Bug) -> float:
        return random.Random(f"{seed}:{what}:{bug.id}").random()

    def eval_ok(f: str, fns: list[str]) -> bool:
        here = {(f, fn) for fn in fns}
        ok = not here & spots
        spots.update(here)
        return ok

    def add(task: Task, answer: str) -> None:
        folder = write_task(task, out_dir, answer)
        if store is not None:
            store.add(folder, Controls(reference=True, noop=False, detail=f"caught by {', '.join(task.meta['caught_by'][:3])}"))
        kept[task.meta["level"]].append(task.task_id)

    def keep_bugs(c: _Checked) -> None:
        bs = c.item if isinstance(c.item, tuple) else (c.item,)
        show = knob("error", bs[0]) < ERROR_SHARE
        fns = list(dict.fromkeys(b.function for b in bs))
        task = Task(
            task_id=f"{name}-gen-{hashlib.sha256(c.patch.encode()).hexdigest()[:8]}",
            instruction=instruction(c.fails, c.out, show), repo=repo, base_commit=commit, reference_commit=commit,
            test_command=c.cmd, family=bs[0].file.split("/", 1)[0] if "/" in bs[0].file else "root",
            source_session=f"generated:{'+'.join(b.modifier for b in bs)}", created_at=when, start_patch=c.patch,
            timeout=TASK_TIMEOUT,
            meta={"source": "generated", "level": 1, "tier": "easy", "modifier": bs[0].modifier, "file": bs[0].file,
                  "files": [bs[0].file], "function": bs[0].function, "functions": fns, "verifier": "tests",
                  "caught_by": c.fails[:8], "eval_ok": eval_ok(bs[0].file, fns),
                  "knobs": {"error_shown": show, "bugs": len(bs)}},
        )
        add(task, c.answer)
        say(f"kept {task.task_id} (level 1): {'+'.join(b.modifier for b in bs)} in {bs[0].file}:"
            f"{','.join(fns)}, caught by {len(c.fails)} test(s)")

    def keep_replay(c: _Checked) -> None:
        from opentrain.data.instruction_check import check
        from opentrain.data.tier import features, tier

        r = c.item
        words, source = replay.request(r, repo, state)
        text, problems = check(replay.instruction(words, c.fails), repo, r.parent, r.commit, r.tests)
        if problems:
            drop(2, "instruction: " + problems[0].split(":")[0])
            return
        try:
            level_tier = tier(features(repo, r.parent, r.commit, tuple(r.tests) if r.touched_tests else ()))
        except subprocess.CalledProcessError:
            level_tier = "easy"
        task = Task(
            task_id=f"{name}-replay-{r.id}", instruction=text, repo=repo, base_commit=commit, reference_commit=commit,
            test_command=c.cmd, family=r.files[0].split("/", 1)[0] if "/" in r.files[0] else "root",
            source_session=f"replay:{r.commit[:12]}", created_at=r.at, start_patch=c.patch, timeout=TASK_TIMEOUT,
            instruction_source=source["instruction_source"],
            meta={"source": "replay", "level": 2, "tier": level_tier, "commit": r.commit, "file": r.files[0],
                  "files": r.files, "function": (r.functions or [""])[0], "functions": r.functions,
                  "verifier": "tests", "caught_by": c.fails[:8],
                  "eval_ok": all(eval_ok(f, r.functions or [f]) for f in r.files),
                  "knobs": {"error_shown": False, "added_lines": r.added, "files": len(r.files),
                            "tests_from": "commit" if r.touched_tests else "names"}, **source},
        )
        add(task, c.answer)
        say(f"kept {task.task_id} (level 2): {r.message.splitlines()[0][:70] if r.message else r.id}, "
            f"{len(c.fails)} test(s) fail without it")

    def jobs() -> Iterator[tuple[int, Any, list[str]]]:
        """Candidates of the levels asked for, taken in turn so each level gets its share of the time."""
        l1 = ((1, b, t) for b, t in bugs(repo, commit, per_function=per_function, seed=seed, exclude_files=exclude_files))
        l2 = ((2, r, r.tests) for r in replay.candidates(repo, commit, history=history, exclude_files=exclude_files,
                                                         dropped=passed_over))
        streams = [s for lv, s in ((2, l2), (1, l1)) if lv in levels]
        while streams:
            for s in list(streams):
                job = next(s, None)
                if job is None:
                    streams.remove(s)
                elif len(kept[job[0]]) < limit:
                    yield job
            if all(len(kept[lv]) >= limit for lv in levels):
                return

    def check(level: int, item: Any, tests: list[str], parts: tuple[_Checked, ...] = ()) -> _Checked:
        first = item[0] if isinstance(item, tuple) else item
        c = boxes.check(level, item, test_command(_project(files, first.files[0] if level == 2 else first.file), tests))
        c.tests, c.parts = tests, parts
        return c

    def keep_single(c: _Checked) -> None:
        if len(kept[1]) < limit:
            keep_bugs(c)

    waiting: dict[str, list[_Checked]] = {}   # caught bugs holding out for a second one in the same file
    capped = False
    with tempfile.TemporaryDirectory(prefix="ot-synth-") as tmp:
        n = max(1, int(workers))
        say(f"copying {Path(repo).name} at {commit[:10]} to {n} scratch folder(s) and setting up their environment")
        boxes = _Boxes(_boxes(repo, commit, Path(tmp), n), timeout)
        started = time.monotonic()
        say(f"checking candidates {n} at a time for up to {minutes:g} min: the tests must pass on clean code, "
            "then fail with the change")
        progress(counts())
        source = jobs()
        stopping = False
        with ThreadPoolExecutor(n) as pool:
            inflight: set[Future[_Checked]] = set()
            while True:
                while not stopping and len(inflight) < 2 * n:
                    job = next(source, None)
                    if job is None:
                        stopping = True
                        break
                    inflight.add(pool.submit(check, *job))
                if not inflight:
                    break
                done, inflight = wait(inflight, timeout=1, return_when=FIRST_COMPLETED)
                if not stopping and (cancelled() or time.monotonic() - started > minutes * 60):
                    capped = not cancelled()
                    stopping = True
                    for f in inflight:
                        f.cancel()
                    inflight = {f for f in inflight if not f.cancelled()}
                for f in done:
                    if f.cancelled():
                        continue
                    c = f.result()
                    tried += 1
                    if c.parts:  # two bugs together: a task when they fail together, else each on its own
                        if c.reason:
                            drop(1, f"two bugs together: {c.reason}")
                            for p in c.parts:
                                keep_single(p)
                        elif len(kept[1]) < limit:
                            keep_bugs(c)
                    elif c.reason:
                        drop(c.level, c.reason)
                    elif len(kept[c.level]) >= limit:
                        pass
                    elif c.level == 2:
                        keep_replay(c)
                    elif knob("pair", c.item) < PAIR_SHARE:
                        mate = next((w for w in waiting.get(c.item.file, []) if w.item.function != c.item.function),
                                    None)
                        if mate is None or stopping:
                            waiting.setdefault(c.item.file, []).append(c)
                        else:
                            waiting[c.item.file].remove(mate)
                            tests = sorted(set(mate.tests) | set(c.tests))
                            inflight.add(pool.submit(check, 1, (mate.item, c.item), tests, (mate, c)))
                    else:
                        keep_bugs(c)
                    progress(counts())
        for w in [w for ws in waiting.values() for w in ws]:  # no second bug came: each is a task on its own
            keep_single(w)
    if capped:
        say(f"stopped checking after {minutes:g} min (the cap); the tasks kept so far are written")
    progress(counts())
    return {"kept": [i for v in kept.values() for i in v], "by_level": {lv: list(v) for lv, v in kept.items()},
            "tried": tried, "dropped": dropped, "passed_over": passed_over, "commit": commit, "capped": capped,
            "seconds": round(time.monotonic() - started)}

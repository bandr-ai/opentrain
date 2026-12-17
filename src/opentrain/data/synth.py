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

Other languages come through their adapters (``data/lang``): the same candidates, bugs and verdicts, with
the adapter's functions, edits, frozen test command and reading of the run. Python is checked on this machine
in scratch copies with a venv; another language in containers of the task's own image (``_DockerBoxes``), so
generation runs the tests where Harbor grades them. A repo with both makes tasks of both.
"""

from __future__ import annotations

import ast
import contextlib
import difflib
import hashlib
import os
import queue
import random
import re
import shlex
import shutil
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
TEST_CONFIG = re.compile(
    r"(^|/)(package\.json|package-lock\.json|npm-shrinkwrap\.json|pnpm-lock\.yaml|pnpm-workspace\.yaml|yarn\.lock"
    r"|\.npmrc|\.nvmrc|(vitest|vite|jest|babel)\.config\.[cm]?[jt]s|vitest\.workspace\.[cm]?[jt]s|jest\.setup\.[cm]?[jt]s"
    r"|\.babelrc|tsconfig[\w.-]*\.json|go\.mod|go\.sum|go\.work|go\.work\.sum|Cargo\.toml|Cargo\.lock"
    r"|rust-toolchain(\.toml)?|\.cargo/config(\.toml)?|pom\.xml|build\.gradle(\.kts)?|settings\.gradle(\.kts)?"
    r"|gradle\.properties|gradle/wrapper/gradle-wrapper\.properties)$")
"""What a test run of another language depends on besides the test files: manifests, lockfiles and runner
configs. Never given a bug, and the grader puts them back as they stand at the task's commit."""
INLINE_TESTS = b"\n#[cfg(test)]"
"""Where a Rust file's own tests start (by convention its last items): code after it is never given a bug, and
the grader puts that part of the file back as it stands at the task's commit."""


def inline_tests_at(path: str, src: str) -> int | None:
    """Byte offset of a source file's in-file test region (Rust ``#[cfg(test)]`` at the start of a line), if any."""
    if not path.endswith(".rs"):
        return None
    b = src.encode()
    if b.startswith(INLINE_TESTS[1:]):
        return 0
    i = b.find(INLINE_TESTS)
    return None if i < 0 else i + 1


OTHER_CODE = re.compile(r"\.(ts|tsx|js|jsx|mjs|go|rs|java)$", re.M)


def _tree_sitter() -> bool:
    import importlib.util

    return all(importlib.util.find_spec(m) for m in ("tree_sitter", "tree_sitter_language_pack"))


def adapter_for(path: str):
    """The language adapter that reads ``path`` (``data/lang``), or None: Python keeps its own path below, and a
    file no adapter reads is no code of ours."""
    if path.endswith(".py"):
        return None
    from opentrain.data import lang

    return lang.for_file(path)


def language(path: str) -> str:
    a = adapter_for(path)
    return a.name if a else "python"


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


def candidates(repo: str | Path, commit: str) -> Iterator[tuple[str, str, Any, list[str]]]:
    """(file, function name, its node, the test files that mention it) for every source function a test names.
    Python first (its AST); then every language an adapter reads (``data/lang``), its tests by its own rule."""
    files = _files(repo, commit)
    yield from _python_candidates(repo, commit, files)
    yield from _lang_candidates(repo, commit, files)


def _mentions(name: str, tests: dict[str, str]) -> list[str]:
    return sorted(t for t, body in tests.items() if re.search(rf"\b{re.escape(name)}\b", body))


def _python_candidates(repo: str | Path, commit: str, files: list[str]) -> Iterator[tuple[str, str, Any, list[str]]]:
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
            used = _mentions(node.name, tests)
            if used:
                yield f, node.name, node, used


def _lang_candidates(repo: str | Path, commit: str, files: list[str]) -> Iterator[tuple[str, str, Any, list[str]]]:
    """Functions of the other languages: a source file's own in-file tests (Rust) count as a test file of it."""
    from opentrain.data.lang.base import SKIP_DIRS as LANG_SKIP

    owned = {f: a for f in files if not f.endswith(".py") and (a := adapter_for(f)) is not None}
    tests: dict[str, dict[str, str]] = {}
    for f, a in owned.items():
        if a.is_test(f) and not LANG_SKIP.search(f):
            try:
                tests.setdefault(a.name, {})[f] = _show(repo, commit, f)
            except (subprocess.CalledProcessError, UnicodeDecodeError):
                continue
    for f, a in owned.items():
        if a.name not in tests or TEST_CONFIG.search(f) or not a.is_source(f):
            continue
        try:
            src = _show(repo, commit, f)
            fns = a.functions(f, src)
        except Exception:  # noqa: BLE001 - one file an adapter cannot read must not stop the rest
            continue
        cut = inline_tests_at(f, src)
        own = {f: src[len(src.encode()[:cut].decode()):]} if cut is not None else {}
        for fn in fns:
            if cut is not None and fn.end > cut:
                continue  # in the file's own tests
            used = sorted(set(_mentions(fn.name, tests[a.name]) + _mentions(fn.name, own)))
            if used:
                yield f, fn.name, fn, used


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
        adapter = adapter_for(f)
        if adapter is not None:
            yield from ((b, tests) for b in _lang_bugs(adapter, f, name, node, src, per_function, rng))
            continue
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


def _lang_bugs(adapter: Any, f: str, name: str, fn: Any, src: str, per_function: int,
              rng: random.Random) -> Iterator[Bug]:
    """The same as Python's loop, with the adapter's edits: each must still parse."""
    seen: set[str] = set()
    for mod in rng.sample(list(adapter.supports), len(adapter.supports)):
        if len(seen) >= per_function:
            break
        try:
            new = adapter.mutate(f, src, fn, mod, rng)
        except Exception:  # noqa: BLE001 - an adapter's edit that breaks is no bug, not a stop
            continue
        if not new or new == src or not adapter.parses(f, new):
            continue
        patch = "".join(difflib.unified_diff(src.splitlines(True), new.splitlines(True), f"a/{f}", f"b/{f}"))
        if patch in seen:
            continue
        seen.add(patch)
        yield Bug(f, name, mod, patch)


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


def command_for(files: list[str], path: str, tests: list[str], read: Callable[[str], str | None]) -> str:
    """The frozen command that runs ``tests`` for a change to ``path``: pytest for Python, else the adapter's."""
    adapter = adapter_for(path)
    if adapter is None:
        return test_command(_project(files, path), tests)
    return adapter.test_command(adapter.project(files, path), tests, read)


def test_command(project: str, tests: list[str]) -> str:
    rel = [t[len(project) + 1:] if project and t.startswith(project + "/") else t for t in tests]
    cmd = f"python -m pytest -q -p no:cacheprovider {' '.join(shlex.quote(t) for t in rel)}"
    cmd = f"if [ -x .venv/bin/python ]; then .venv/{'bin/' + cmd}; else {cmd}; fi"
    return f"cd {shlex.quote(project)} && {cmd}" if project else cmd


def _run(ws: Path, cmd: str, timeout: float) -> tuple[int, str]:
    from opentrain.kernel.sandbox import wrap

    try:
        # no bytecode: a bug of the same size written and undone within a second would leave a stale .pyc
        p = subprocess.run(wrap(["bash", "-c", f"export PYTHONDONTWRITEBYTECODE=1; {cmd}"], server=False), cwd=ws, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr)[-6000:]
    except subprocess.TimeoutExpired:
        return 124, "timed out"


def _apply(ws: Path, patch: str, reverse: bool = False) -> bool:
    args = ["git", "-C", str(ws), "apply", "--whitespace=nowarn"] + (["-R"] if reverse else []) + ["-"]
    return subprocess.run(args, input=patch, capture_output=True, text=True).returncode == 0


def verdict(code: int, out: str, level: int = 1, outcome: Any = None) -> tuple[str | None, list[str]]:
    """Why a starting state makes a bad task (None: a good one), and the tests that fail in it.

    It must fail tests at run time (not only at collection or import), at most ``MAX_FAILS`` of them; a level 2
    revert must fail at least one on an assertion (a removed name alone tests nothing about behaviour).
    ``outcome``: another language's run, read by its adapter (``lang.Outcome``); pytest output otherwise."""
    if outcome is not None:
        return _lang_verdict(code, outcome, level)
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


def _lang_verdict(code: int, o: Any, level: int) -> tuple[str | None, list[str]]:
    fails = list(dict.fromkeys(o.failed))
    if code == 0:
        return "tests do not catch it", fails
    if code in (124, 126, 127):
        return "environment error or timeout", fails
    if o.build_error:
        return "fails only at build", fails
    if not fails:
        return ("environment error or timeout" if not o.parsed else "fails only at build"), fails
    if len(fails) > MAX_FAILS:
        return f"more than {MAX_FAILS} tests fail (a crash, not one behaviour)", fails
    if level == 2 and not o.assertion:
        return "no test fails on an assertion", fails
    return None, fails


INSTRUCTION_HEAD = "These tests fail and should pass. Find the bug in the code and fix it; do not change the tests."


def instruction(fails: list[str], output: str, show_error: bool = True, messages: list[str] | None = None) -> str:
    """What a person would write after seeing the failure: which tests fail and (``show_error``) how. No hint
    at the fix. ``messages``: another language's failure lines (``Outcome.messages``), in place of pytest's."""
    if messages is not None:
        err = [m.strip() for m in messages if m.strip()][:6] if show_error else []
    else:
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
    messages: list[str] | None = None  # another language's failure lines (``Outcome.messages``)


class _Boxes:
    """Copies of the repo at one commit, each with its own environment, checked out one job at a time."""

    def __init__(self, boxes: list[Any], timeout: float):
        self.free: queue.Queue[Any] = queue.Queue()
        for b in boxes:
            self.free.put(b)
        self.timeout = timeout
        self.clean: dict[str, bool] = {}
        self.locks: dict[str, threading.Lock] = {}
        self.lock = threading.Lock()

    def clean_ok(self, ws: Any, cmd: str) -> bool:
        """The tests pass on clean code three times in a row (once per command; flaky tests make no task)."""
        with self.lock:
            lk = self.locks.setdefault(cmd, threading.Lock())
        with lk:
            if cmd not in self.clean:
                self.clean[cmd] = all(self._passes(ws, cmd) for _ in range(3))
            return self.clean[cmd]

    def check(self, level: int, item: Any, cmd: str) -> _Checked:
        ws = self.free.get()
        try:
            return self._check(ws, level, item, cmd)
        finally:
            self._reset(ws)
            self.free.put(ws)

    def _check(self, ws: Any, level: int, item: Any, cmd: str) -> _Checked:
        c = _Checked(level, item, cmd)
        if not self.clean_ok(ws, cmd):
            c.reason = "tests fail on clean code (or are flaky)"
            return c
        if level == 2:
            if not self._apply(ws, item.diff, reverse=True):
                c.reason = "does not undo cleanly at HEAD"
                return c
        else:
            for bug in item if isinstance(item, tuple) else (item,):
                if not self._apply(ws, bug.patch):
                    c.reason = "did not apply"
                    return c
        c.patch, c.answer = self._diff(ws), self._diff(ws, reverse=True)
        code, out = self._run(ws, cmd)
        c.out = out[-6000:]
        c.reason, c.fails = self._verdict(c, code, out, level)
        return c

    # the host: a scratch copy with its own venv
    def _passes(self, ws: Path, cmd: str) -> bool:
        return _run(ws, cmd, self.timeout)[0] == 0

    def _run(self, ws: Path, cmd: str) -> tuple[int, str]:
        return _run(ws, cmd, self.timeout)

    def _apply(self, ws: Path, patch: str, reverse: bool = False) -> bool:
        return _apply(ws, patch, reverse)

    def _diff(self, ws: Path, reverse: bool = False) -> str:
        return _git(ws, "diff", "--no-color", *(["-R"] if reverse else []))

    def _reset(self, ws: Path) -> None:
        subprocess.run(["git", "-C", str(ws), "reset", "-q", "--hard"], capture_output=True)

    def _verdict(self, c: _Checked, code: int, out: str, level: int) -> tuple[str | None, list[str]]:
        return verdict(code, out, level)

    def close(self) -> None:
        pass


class BoxError(RuntimeError):
    """The containers to check another language's candidates could not be made (no Docker, a failed build)."""


class _DockerBoxes(_Boxes):
    """Containers of the task's own image (``data/envs.py``, built with no bug in it), for a language other than
    Python: candidates are checked where Harbor grades them, not on this machine's toolchain.

    One image per repo and project folder; ``n`` long-running containers of it, with no network (everything the
    tests need was installed at build) and a memory and CPU cap each. A job applies its patch with ``git apply``
    and resets with ``git reset --hard`` plus ``git clean`` that keeps the installed dependencies and build
    caches: ``node_modules`` is in the image's baseline commit, or ignored by the repo's ``.gitignore``; a
    ``target``/``build`` folder made by the first run is untracked, so it is excluded from the clean."""

    MEMORY = "4g"
    CPUS = 2
    BUILD_SECONDS = 1800
    KEEP = ("node_modules", "target", "build", ".gradle", ".venv")

    def __init__(self, repo: str, commit: str, cmd: str, adapter: Any, n: int, timeout: float,
                 say: Callable[[str], None] = lambda _: None):
        from opentrain.data import envs

        self.adapter = adapter
        self.docker = docker_bin()
        key = hashlib.sha256(f"{repo}\0{commit}\0{envs.project_dir(cmd)}".encode()).hexdigest()[:12]
        self.image = f"opentrain-generate:{adapter.name}-{key}"
        self.ids: list[str] = []
        with tempfile.TemporaryDirectory(prefix="ot-genimg-") as tmp:
            tc = envs.write(Path(tmp), repo, commit, test_command=cmd)
            say(f"building the {adapter.name} environment ({tc.base_image}) to check candidates in")
            try:
                r = subprocess.run([self.docker, "build", "-q", "-t", self.image, tmp], capture_output=True, text=True,
                                   timeout=self.BUILD_SECONDS)
            except subprocess.TimeoutExpired:
                raise BoxError(f"the {adapter.name} environment did not build in {self.BUILD_SECONDS} s") from None
            if r.returncode:
                tail = " ".join((r.stderr or r.stdout).split())[-400:]
                raise BoxError(f"the {adapter.name} environment did not build: {tail}")
        _reap(self.docker)
        try:
            for _ in range(max(1, n)):
                r = subprocess.run([self.docker, "run", "-d", "--init", "--network", "none", "--memory", self.MEMORY,
                                    "--cpus", str(self.CPUS), "--label", "opentrain.generate=1",
                                    "--label", f"opentrain.generate.pid={os.getpid()}", "-w", envs.APP,
                                    self.image, "sleep", "infinity"], capture_output=True, text=True, timeout=120)
                if r.returncode:
                    raise BoxError(f"could not start a {adapter.name} container: {r.stderr.strip()[-300:]}")
                self.ids.append(r.stdout.strip())
        except BaseException:
            self.close()
            raise
        super().__init__(list(self.ids), timeout)

    def _exec(self, box: str, args: list[str], *, stdin: str | None = None, timeout: float = 120) -> tuple[int, str]:
        cmd = [self.docker, "exec", *(["-i"] if stdin is not None else []), box, *args]
        try:
            p = subprocess.run(cmd, input=stdin, capture_output=True, text=True, errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired:
            return 124, "timed out"
        return p.returncode, p.stdout + p.stderr

    def _run(self, box: str, cmd: str) -> tuple[int, str]:
        secs = max(1, int(self.timeout))
        return self._exec(box, ["timeout", "-k", "10", str(secs), "bash", "-c", cmd], timeout=secs + 60)

    def _passes(self, box: str, cmd: str) -> bool:
        code, out = self._run(box, cmd)
        o = self.adapter.read(code, out)
        self._reset(box)  # a run that rewrote a tracked file (a snapshot, a lockfile) must not reach the diff
        return code == 0 and o.parsed and not o.failed and not o.build_error  # no tests ran: no verifier

    def _apply(self, box: str, patch: str, reverse: bool = False) -> bool:
        args = ["git", "apply", "--whitespace=nowarn", *(["-R"] if reverse else []), "-"]
        return self._exec(box, args, stdin=patch)[0] == 0

    def _diff(self, box: str, reverse: bool = False) -> str:
        code, out = self._exec(box, ["git", "diff", "--no-color", *(["-R"] if reverse else [])])
        return out if code == 0 else ""

    def _reset(self, box: str) -> None:
        keep = [x for k in self.KEEP for x in ("-e", k)]
        self._exec(box, ["git", "reset", "-q", "--hard"])
        self._exec(box, ["git", "clean", "-fdq", *keep])

    def _verdict(self, c: _Checked, code: int, out: str, level: int) -> tuple[str | None, list[str]]:
        o = self.adapter.read(code, out)
        c.messages = list(o.messages)
        return verdict(code, out, level, outcome=o)

    def close(self) -> None:
        """Remove the containers (the image stays: its layers are the ones Harbor builds the tasks from)."""
        if self.ids:
            subprocess.run([self.docker, "rm", "-f", *self.ids], capture_output=True, timeout=120)
            self.ids = []


def _reap(docker: str) -> None:
    """Remove check containers left by a run of this machine that was killed (no ``finally`` ran)."""
    r = subprocess.run([docker, "ps", "-a", "--filter", "label=opentrain.generate=1", "--format",
                        '{{.ID}} {{.Label "opentrain.generate.pid"}}'], capture_output=True, text=True, timeout=60)
    dead = []
    for line in r.stdout.splitlines():
        cid, _, pid = line.partition(" ")
        try:
            os.kill(int(pid), 0)
        except (ValueError, ProcessLookupError):
            dead.append(cid)
        except PermissionError:
            pass
    if dead:
        subprocess.run([docker, "rm", "-f", *dead], capture_output=True, timeout=120)


def docker_bin() -> str:
    """The docker CLI, with a daemon answering; else why not, in words a person can act on."""
    docker = shutil.which("docker")
    if not docker:
        raise BoxError("checking tasks in this language needs Docker (the tests run in the task's own image), and "
                       "the docker command was not found: install Docker and start it")
    try:
        ok = subprocess.run([docker, "info"], capture_output=True, timeout=60).returncode == 0
    except subprocess.TimeoutExpired:
        ok = False
    if not ok:
        raise BoxError("checking tasks in this language needs Docker (the tests run in the task's own image), and "
                       "the Docker daemon is not answering: start Docker")
    return docker


class _NoBoxes(_Boxes):
    """A language whose containers could not be made: every candidate of it is dropped with that reason."""

    def __init__(self, why: str):
        super().__init__([], 0)
        self.why = why

    def check(self, level: int, item: Any, cmd: str) -> _Checked:
        return _Checked(level, item, cmd, reason=self.why)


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


@contextlib.contextmanager
def _closing(boxes: dict[str, _Boxes]) -> Iterator[None]:
    """Remove every container made for a run, also when it is cancelled or fails."""
    try:
        yield
    finally:
        for b in boxes.values():
            try:
                b.close()
            except Exception:  # noqa: BLE001 - one stuck container must not keep the others
                pass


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
    ``progress`` gets the running counts after every candidate checked. Candidates of another language are
    checked in containers (Docker); the time their image takes to build does not count against ``minutes``."""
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
    other = OTHER_CODE.search("\n".join(files))
    if other and not _tree_sitter():
        say(f"{Path(repo).name} has {other.group(1)} code, and tasks from it need the language extra: "
            "install opentrain-cli[modal,langs] (Python tasks are still made)")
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
            instruction=instruction(c.fails, c.out, show, c.messages), repo=repo, base_commit=commit, reference_commit=commit,
            test_command=c.cmd, family=bs[0].file.split("/", 1)[0] if "/" in bs[0].file else "root",
            source_session=f"generated:{'+'.join(b.modifier for b in bs)}", created_at=when, start_patch=c.patch,
            timeout=TASK_TIMEOUT,
            meta={"source": "generated", "level": 1, "tier": "easy", "language": language(bs[0].file),
                  "modifier": bs[0].modifier, "file": bs[0].file,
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
            meta={"source": "replay", "level": 2, "tier": level_tier, "language": language(r.files[0]),
                  "commit": r.commit, "file": r.files[0],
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

    shown: dict[str, str | None] = {}

    def read(path: str) -> str | None:
        if path not in shown:
            try:
                shown[path] = _show(repo, commit, path)
            except (subprocess.CalledProcessError, UnicodeDecodeError):
                shown[path] = None
        return shown[path]

    lang_boxes: dict[str, _Boxes] = {}
    setup = [0.0]   # seconds spent building other languages' containers: not counted against ``minutes``
    lang_lock = threading.Lock()

    def boxes_for(path: str, cmd: str) -> _Boxes:
        """Python: the scratch copies. Another language: containers of the task's image, made the first time
        a candidate of that language and project folder comes up."""
        adapter = adapter_for(path)
        if adapter is None:
            return boxes
        from opentrain.data.envs import project_dir

        key = f"{adapter.name}:{project_dir(cmd)}"
        with lang_lock:
            if key not in lang_boxes:
                t0 = time.monotonic()
                try:
                    lang_boxes[key] = _DockerBoxes(repo, commit, cmd, adapter, n, timeout, say)
                except BoxError as e:
                    say(str(e))
                    lang_boxes[key] = _NoBoxes(str(e))
                setup[0] += time.monotonic() - t0
            return lang_boxes[key]

    def check(level: int, item: Any, tests: list[str], parts: tuple[_Checked, ...] = ()) -> _Checked:
        first = item[0] if isinstance(item, tuple) else item
        path = first.files[0] if level == 2 else first.file
        cmd = command_for(files, path, tests, read)
        c = boxes_for(path, cmd).check(level, item, cmd)
        c.tests, c.parts = tests, parts
        return c

    def keep_single(c: _Checked) -> None:
        if len(kept[1]) < limit:
            keep_bugs(c)

    waiting: dict[str, list[_Checked]] = {}   # caught bugs holding out for a second one in the same file
    capped = False
    python = any(f.endswith(".py") and TEST_PATH.search(f) and not SKIP_DIRS.search(f) for f in files)
    n = max(1, int(workers))
    with tempfile.TemporaryDirectory(prefix="ot-synth-") as tmp, _closing(lang_boxes):
        boxes: _Boxes = _NoBoxes("no Python tests")
        if python:  # Python candidates need Python tests: a repo of another language makes no venv copies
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
                if not stopping and (cancelled() or time.monotonic() - started - setup[0] > minutes * 60):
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

"""Tasks generated from your own repos: break code your tests cover, keep the bugs the tests catch.

The procedure follows SWE-smith (MIT, https://github.com/SWE-bench/SWE-smith): procedural modifications of
real functions, each kept only when the repo's own tests fail with it and pass without it, so the tests are
the verifier and no model or person writes an answer. Python first; each modifier makes one small edit at an
exact source position, so the diff is the bug and nothing else.

A generated task starts from the repo at a commit with the bug applied (``Task.start_patch``); its answer is
the reverse patch; its tests are the repo's tests that caught the bug. Their tier is easy (one edit, and the
failing tests are named): Qwen3.5-4B passed 7 of 10 even with two bugs per task. They fill the easy slice of
the eval (``data/eval_pick.py``) and are the bulk of the RL pool; medium and hard stay real work.
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import random
import re
import shlex
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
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
            if len(node.body) < 2:
                continue
            used = sorted(t for t, body in tests.items() if re.search(rf"\b{re.escape(node.name)}\b", body))
            if used:
                yield f, node.name, node, used


def bugs(repo: str | Path, commit: str, *, per_function: int = 2, seed: int = 0) -> Iterator[tuple[Bug, list[str]]]:
    """Bugs (with the test files to run) for functions the tests mention, a few modifiers per function."""
    rng = random.Random(seed)
    names = list(MODIFIERS)
    pool = list(candidates(repo, commit))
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
    cmd = f"python -m pytest -q -x -p no:cacheprovider {' '.join(shlex.quote(t) for t in rel)}"
    cmd = f"if [ -x .venv/bin/python ]; then .venv/{'bin/' + cmd}; else {cmd}; fi"
    return f"cd {shlex.quote(project)} && {cmd}" if project else cmd


def _run(ws: Path, cmd: str, timeout: float) -> tuple[int, str]:
    from opentrain.kernel.sandbox import wrap

    try:
        p = subprocess.run(wrap(["bash", "-c", cmd]), cwd=ws, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr)[-6000:]
    except subprocess.TimeoutExpired:
        return 124, "timed out"


def _apply(ws: Path, patch: str, reverse: bool = False) -> bool:
    args = ["git", "-C", str(ws), "apply", "--whitespace=nowarn"] + (["-R"] if reverse else []) + ["-"]
    return subprocess.run(args, input=patch, capture_output=True, text=True).returncode == 0


def instruction(fails: list[str], output: str) -> str:
    """What a person would write after seeing the failure: which tests fail and how. No hint at the fix."""
    err = [ln.strip() for ln in output.splitlines() if re.match(r"\s*E\s+", ln)][:6]
    lines = ["These tests fail and should pass. Find the bug in the code and fix it; do not change the tests.", ""]
    lines += [f"- {f}" for f in fails[:8]]
    if err:
        lines += ["", "The failure:", "```", *[re.sub(r"^E\s+", "", e) for e in err], "```"]
    return "\n".join(lines) + "\n"


def generate(repo: str | Path, out_dir: Path, *, commit: str = "HEAD", limit: int = 100, per_function: int = 2,
             timeout: float = 120, seed: int = 0, say: Callable[[str], None] = lambda _: None,
             cancelled: Callable[[], bool] = lambda: False, store: Any = None,
             progress: Callable[[dict[str, Any]], None] = lambda _: None) -> dict[str, Any]:
    """Write up to ``limit`` checked tasks under ``out_dir`` (and add each to ``store`` when given); return
    counts and why bugs were dropped. ``progress`` gets the running counts after every bug tried."""
    from opentrain.data.mine import write_task
    from opentrain.data.workspace import export, prepare_env

    repo = str(Path(repo).expanduser().resolve())
    try:
        commit = _git(repo, "rev-parse", "--verify", f"{commit}^{{commit}}").strip()
    except subprocess.CalledProcessError:
        raise ValueError(f"{Path(repo).name} has no commit {commit!r} (a repo with no commits yet has no "
                         "tests to catch bugs)") from None
    when = _git(repo, "show", "-s", "--format=%cI", commit).strip() or datetime.now(UTC).isoformat()
    files = _files(repo, commit)
    kept: list[str] = []
    dropped: dict[str, int] = {}
    clean_ok: dict[str, bool] = {}
    tried = 0

    def counts() -> dict[str, Any]:
        return {"kept": len(kept), "tried": tried, "dropped": dict(dropped), "limit": limit}

    with tempfile.TemporaryDirectory(prefix="ot-synth-") as tmp:
        ws = Path(tmp) / "repo"
        say(f"copying {Path(repo).name} at {commit[:10]} to a scratch folder and setting up its environment")
        export(repo, commit, ws)
        prepare_env(Path(repo), ws, python=True)
        say("trying bugs one at a time: the tests must pass on clean code, then fail with the bug")
        progress(counts())
        for bug, tests in bugs(repo, commit, per_function=per_function, seed=seed):
            if len(kept) >= limit or cancelled():
                break
            if tried:
                progress(counts())
            tried += 1
            project = _project(files, bug.file)
            cmd = test_command(project, tests)
            if cmd not in clean_ok:  # the tests must pass on clean code first
                code, _ = _run(ws, cmd, timeout)
                clean_ok[cmd] = code == 0
            if not clean_ok[cmd]:
                dropped["tests fail without the bug"] = dropped.get("tests fail without the bug", 0) + 1
                continue
            if not _apply(ws, bug.patch):
                dropped["did not apply"] = dropped.get("did not apply", 0) + 1
                continue
            code, out = _run(ws, cmd, timeout)
            _apply(ws, bug.patch, reverse=True)
            fails = FAILED.findall(out)
            if code == 0:
                dropped["tests do not catch it"] = dropped.get("tests do not catch it", 0) + 1
                continue
            if code in (124, 126, 127) or not fails and "error" in out.lower() and "assert" not in out.lower():
                dropped["environment or import error"] = dropped.get("environment or import error", 0) + 1
                continue
            name = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(repo).name).strip("-") or "repo"
            task = Task(
                task_id=f"{name}-gen-{bug.id}", instruction=instruction(fails or tests, out), repo=repo,
                base_commit=commit, reference_commit=commit, test_command=cmd, test_files=(),
                family=bug.file.split("/", 1)[0] if "/" in bug.file else "root",
                source_session=f"generated:{bug.modifier}", created_at=when, start_patch=bug.patch,
                meta={"source": "generated", "tier": "easy", "modifier": bug.modifier, "file": bug.file, "function": bug.function,
                      "verifier": "tests", "caught_by": fails[:8]},
            )
            folder = write_task(task, out_dir, reverse_patch(bug.patch))
            if store is not None:
                from opentrain.data.tasks import Controls

                store.add(folder, Controls(reference=True, noop=False, detail=f"caught by {', '.join(fails[:3])}"))
            kept.append(task.task_id)
            say(f"kept {task.task_id}: {bug.modifier} in {bug.file}:{bug.function}, caught by {len(fails) or 1} test(s)")
    progress(counts())
    return {"kept": kept, "tried": tried, "dropped": dropped, "commit": commit}


def reverse_patch(patch: str) -> str:
    """The fix: the bug's diff with sides swapped."""
    out = []
    for ln in patch.splitlines(True):
        if ln.startswith("--- a/"):
            out.append(ln)
        elif ln.startswith("+++ b/"):
            out.append(ln)
        elif ln.startswith("@@"):
            m = re.match(r"@@ -(\d+(?:,\d+)?) \+(\d+(?:,\d+)?) @@(.*)", ln, re.S)
            out.append(f"@@ -{m.group(2)} +{m.group(1)} @@{m.group(3)}" if m else ln)
        elif ln.startswith("+"):
            out.append("-" + ln[1:])
        elif ln.startswith("-"):
            out.append("+" + ln[1:])
        else:
            out.append(ln)
    return "".join(out)

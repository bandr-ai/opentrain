"""Repair pieces: coding tasks cut into short, exactly-checked RL problems. No Docker, no tests run.

A coding task asks an agent to find a bug and fix it across many tool calls, minutes per attempt. RL on
that is too slow for an hour (a 4B model passed 2 of 29 easy tasks, many attempts ran out of steps). Each
task here becomes up to three single-turn pieces, the stages of a repair (Agentless; SoRFT, ACL 2025;
SWE-Ladder, arXiv 2610.33667, which found localization first, then patching, works best):

1. ``file``: the instruction, the failing tests' code and the repo's source files by path. Name the
   file with the bug.
2. ``function``: the same, plus that file's code. Name the function with the bug.
3. ``fix``: the same, plus that function's code. Fix it with one call of pi's ``edit`` tool.

Each piece starts from the answer to the one before, so a later piece is the earlier one solved.

Every row also carries an ``env`` (the repo snapshot it starts from, the files as the task starts them, the task
as written): RL trains it as a pi episode on the GPU (``recipes/backends/pi_env``), with pi's tools on a copy of
the repo, rather than as the single answer of the prompt here. The prompt stays the row's identity, and the
single-answer form a cheap eval. Snapshots are packed once per repo and commit under ``<state>/envs``. The
answer key comes from the task itself: the generated bug's exact place and the code before it (only
generated tasks get a ``fix`` piece), or a real commit's changed files and functions. The reward is
``pieces_reward.reward`` (standard library only: it runs on the GPU in the RL loop and here in evals).

Tasks in the task store become training rows and held-out tasks become held-out rows, never the other
way. A training task that shares a file and function with a held-out one is left out, so a localization
answer is never learned from the held-out side.

``python -m opentrain.data.pieces <state>`` writes the dataset ``pieces``; train it with ``dataset_train``
(method ``rl``, ``settings.stages`` for the order: see ``recipes.backends.algorithm.rl``).
"""

from __future__ import annotations

import ast
import json
import re
import shlex
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from opentrain.data.tasks import Task, read_task

NAME = "pieces"
STAGES = ("file", "function", "fix")
SKIP_DIRS = re.compile(r"(^|/)(\.?venv|node_modules|site-packages|build|dist|\.git|__pycache__|migrations)(/|$)")
TEST_PATH = re.compile(r"(^|/)(tests?/|test_[^/]+\.py$|[^/]+_test\.py$|conftest\.py$)")
MAX_FILES = 400  # source paths listed in a ``file`` prompt; a repo with more lists the folder the tests run in
MAX_TEST_CHARS = 6000
MAX_FILE_CHARS = 24000  # a ``function`` prompt shows the whole file; a longer file gets no such piece
CONTEXT_LINES = 3  # lines shown around the function in a ``fix`` prompt

SYSTEM = ("You are a coding agent fixing a bug in a repository. Answer exactly in the format asked for, "
          "with nothing after it.")


def reward_source() -> str:
    return (Path(__file__).parent / "pieces_reward.py").read_text()


def grader() -> dict[str, Any]:
    return {"type": "python", "source": reward_source(), "function": "reward", "threshold": 1.0}


# ---------------------------------------------------------------- reading a task's repo


def _git(repo: str, *args: str) -> str:
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, check=True).stdout


def _show(repo: str, commit: str, path: str) -> str | None:
    try:
        return _git(repo, "show", f"{commit}:{path}")
    except subprocess.CalledProcessError:
        return None


def _apply(files: dict[str, str], patch: str) -> dict[str, str]:
    """``files`` with ``patch`` applied (``git apply`` on a scratch folder holding just those files)."""
    with tempfile.TemporaryDirectory() as tmp:
        for path, text in files.items():
            p = Path(tmp) / path
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        (Path(tmp) / ".start.patch").write_text(patch)
        subprocess.run(["git", "apply", "--whitespace=nowarn", ".start.patch"], cwd=tmp, check=True,
                       capture_output=True)
        return {path: (Path(tmp) / path).read_text() for path in files}


def _patched_paths(patch: str) -> list[str]:
    return sorted({m.group(1) for m in re.finditer(r"^\+\+\+ [ab]/(\S+)", patch, re.M)})


def _test_dir(test_command: str) -> str:
    """The folder the tests run in, from a leading ``cd <dir> &&``; "" for the repo root."""
    m = re.match(r"\s*cd\s+(\S+)\s*&&", test_command)
    return shlex.split(m.group(1))[0].strip("/") if m else ""


def _source_files(repo: str, commit: str, under: str) -> list[str]:
    paths = [p for p in _git(repo, "ls-tree", "-r", "--name-only", commit).splitlines()
             if p.endswith(".py") and not SKIP_DIRS.search(p) and not TEST_PATH.search(p)]
    if len(paths) > MAX_FILES and under:
        paths = [p for p in paths if p.startswith(under + "/")]
    return paths


def _failing(instruction: str) -> list[tuple[str, str]]:
    """The ``(test file, test function)`` pairs the instruction names (``tests/x.py::test_y``)."""
    out = []
    for m in re.finditer(r"([\w./-]+\.py)::([\w\[\]-]+?)(?:::(\w+))?(?=[\s`]|$)", instruction):
        name = (m.group(3) or m.group(2)).split("[", 1)[0]
        if (m.group(1), name) not in out:
            out.append((m.group(1), name))
    return out


def _test_code(t: Task, folder: Path) -> str:
    """The failing tests' source, as the agent would read it: each test file's imports and the failing
    test functions. From the repo at the starting commit, else the verifier's own copy in the task."""
    base = _test_dir(t.test_command)
    parts: list[str] = []
    by_file: dict[str, list[str]] = {}
    for f, name in _failing(t.instruction):
        by_file.setdefault(f, []).append(name)
    for f, names in by_file.items():
        rel = f"{base}/{f}" if base else f
        src = _show(t.repo, t.base_commit, rel)
        if src is None:
            hit = next(iter(sorted((folder / "tests" / "files").rglob(Path(f).name))), None) \
                if (folder / "tests" / "files").is_dir() else None
            src = hit.read_text() if hit else None
        if src is None:
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        lines = src.splitlines()
        keep = [ast.get_source_segment(src, n) or "" for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names:
                keep.append("\n".join(lines[n.lineno - 1 - len(n.decorator_list):n.end_lineno]))
        parts.append(f"# {rel}\n" + "\n".join(k for k in keep if k))
    text = "\n\n".join(parts)
    return text if len(text) <= MAX_TEST_CHARS else text[:MAX_TEST_CHARS] + "\n# ... (cut)"


def _function_at(src: str, line: int) -> ast.AST | None:
    """The innermost function whose body holds ``line`` (1-based)."""
    best = None
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.lineno <= line <= n.end_lineno:
            if best is None or n.lineno >= best.lineno:
                best = n
    return best


def skeleton(src: str) -> str:
    """The file as its classes and function signatures, bodies left out (SoRFT's function-localization view):
    for a file too long to show whole."""
    lines = src.splitlines()
    out: list[str] = []

    def walk(nodes: list[ast.stmt], depth: int) -> None:
        for n in nodes:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                head = n.lineno - 1 - len(n.decorator_list)
                body = n.body[0].lineno - 1 if n.body else n.lineno
                out.extend(lines[head:max(body, n.lineno)])
                if isinstance(n, ast.ClassDef):
                    walk(n.body, depth + 1)
                else:
                    out.append("    " * (depth + 1) + "...")

    walk(ast.parse(src).body, 0)
    return "\n".join(out)


def _first_change(a: str, b: str) -> int:
    """The first line (1-based) where ``a`` and ``b`` differ."""
    for i, (x, y) in enumerate(zip(a.splitlines(), b.splitlines()), 1):
        if x != y:
            return i
    return min(len(a.splitlines()), len(b.splitlines())) + 1


# ---------------------------------------------------------------- the repo an episode works in

TEXT = re.compile(r"\.(py|pyi|md|rst|txt|toml|cfg|ini|json|ya?ml|sh|js|ts|tsx|jsx|html|css|sql)$|(^|/)"
                  r"(Makefile|Dockerfile|README[^/]*|LICENSE)$")
MAX_SNAPSHOT_FILE = 200_000  # bytes; larger files (data, lockfiles) stay out of the episode's repo


def snapshot_id(repo: str, commit: str) -> str:
    import hashlib

    return hashlib.sha1(f"{Path(repo).resolve()}@{commit}".encode()).hexdigest()[:16]


def snapshot(repo: str, commit: str) -> dict[str, str]:
    """The repo's text files at ``commit`` (``{path: text}``): what a piece's episode can ls, grep and read."""
    keep = []
    for line in _git(repo, "ls-tree", "-r", "-l", commit).splitlines():
        meta, path = line.split("\t", 1)
        kind, size = meta.split()[1], meta.split()[3]
        if kind == "blob" and size.isdigit() and int(size) <= MAX_SNAPSHOT_FILE and TEXT.search(path) \
                and not SKIP_DIRS.search(path):
            keep.append(path)
    p = subprocess.run(["git", "-C", repo, "cat-file", "--batch"], input="".join(f"{commit}:{x}\n" for x in keep).encode(),
                       capture_output=True, check=True)
    out, data, pos = {}, p.stdout, 0
    for path in keep:
        head_end = data.index(b"\n", pos)
        head = data[pos:head_end].split()
        n = int(head[2]) if len(head) == 3 else 0
        body = data[head_end + 1:head_end + 1 + n]
        pos = head_end + 1 + n + 1
        try:
            out[path] = body.decode()
        except UnicodeDecodeError:
            continue
    return out


def envs_dir(state: Path) -> Path:
    return Path(state) / "envs"


def write_snapshots(state: Path, rows: list[dict[str, Any]], repos: dict[str, tuple[str, str]]) -> list[str]:
    """Each snapshot the rows start from, packed once under ``<state>/envs`` (shipped with the training job)."""
    from opentrain.recipes.backends.pi_env import pack

    d = envs_dir(state)
    d.mkdir(parents=True, exist_ok=True)
    made = []
    for snap in sorted({r["env"]["snap"] for r in rows if r.get("env")}):
        f = d / f"{snap}.b64"
        if not f.exists():
            f.write_text(pack(snapshot(*repos[snap])))
            made.append(snap)
    return made


def load_snapshots(state: Path, snaps: set[str]) -> dict[str, str]:
    d = envs_dir(state)
    missing = [s for s in snaps if not (d / f"{s}.b64").exists()]
    if missing:
        raise FileNotFoundError(f"repo snapshots {', '.join(missing)} are not in {d}: run tasks pick again")
    return {s: (d / f"{s}.b64").read_text() for s in snaps}


# ---------------------------------------------------------------- the pieces of one task


def _ask(t: Task, tests: str) -> str:
    return f"{t.instruction.strip()}\n\nThe failing tests:\n```python\n{tests}\n```" if tests else t.instruction.strip()


def pieces(folder: Path) -> tuple[list[dict[str, Any]], str]:
    """The rows of one task folder, and why any piece is missing ("" when none is)."""
    t = read_task(folder)
    m = t.meta or {}
    files = list(m.get("files") or ([m["file"]] if m.get("file") else []))
    if not files:
        return [], "no answer key: the task names no file"
    start = t.start_patch
    before = {}
    for f in files:
        text = _show(t.repo, t.base_commit, f)
        if text is None:
            return [], f"{f} is not in the repo at {t.base_commit[:10]}"
        before[f] = text
    if start:
        try:
            before = {**before, **_apply({p: before.get(p) or _show(t.repo, t.base_commit, p) or ""
                                          for p in _patched_paths(start)}, start)}
        except subprocess.CalledProcessError:
            return [], "the start patch does not apply"
    tests = _test_code(t, folder)
    ask = _ask(t, tests)
    rows: list[dict[str, Any]] = []
    why: list[str] = []
    base = {"task": t.task_id, "source": m.get("source") or "", "tier": m.get("tier") or ""}

    # the episode's starting point (``pi_env``): the repo at the base commit, these files as the task starts them
    env = {"snap": snapshot_id(t.repo, t.base_commit), "files": before, "instruction": t.instruction.strip()}
    listing = _source_files(t.repo, t.base_commit, _test_dir(t.test_command))
    if not all(f in listing for f in files):
        why.append("file: a changed file is not among the listed sources")
    else:
        rows.append({**base, "stage": "file", "prompt": (
            f"{ask}\n\nThe repository's source files:\n" + "\n".join(listing) +
            "\n\nWhich file has the bug? Answer with its path as listed, alone on the last line."),
            "answer": json.dumps({"stage": "file", "gold": files})})

    if len(files) != 1:
        return [{**r, "env": env} for r in rows], "; ".join(why + ["function and fix: the change spans more than one file"])
    f = files[0]
    code = before[f]
    funcs = [x.rsplit(".", 1)[-1] for x in (m.get("functions") or ([m["function"]] if m.get("function") else []))]
    if not funcs:
        why.append("function: the task names no function")
    else:
        try:
            view, how = (code, "") if len(code) <= MAX_FILE_CHARS else (skeleton(code), " (its signatures; bodies left out)")
        except SyntaxError:
            view = ""
        # only what exists before the change can be found: a function the commit added is not an answer
        funcs = [x for x in funcs if re.search(r"\b(?:def|class)\s+" + re.escape(x) + r"\b", view or "")]
        if not view or len(view) > MAX_FILE_CHARS:
            why.append(f"function: {f} is too long to show even as signatures")
        elif not funcs:
            why.append("function: none of the changed functions exists before the change")
        else:
            rows.append({**base, "stage": "function", "prompt": (
                f"{ask}\n\nThe bug is in `{f}`{how}:\n```python\n{view}\n```\n\n"
                "Which function has the bug? Answer with its name alone on the last line."),
                "answer": json.dumps({"stage": "function", "gold": funcs, "path": f})})

    if not start or m.get("source") != "generated":
        return [{**r, "env": env} for r in rows], "; ".join(why + ["fix: only generated bugs have an exact fix to check"])
    clean = _show(t.repo, t.base_commit, f) or ""
    line = _first_change(code, clean)
    try:
        node = _function_at(code, line)
    except SyntaxError:
        node = None
    if node is None:
        return [{**r, "env": env} for r in rows], "; ".join(why + ["fix: the bug is not inside a function"])
    lines, clean_lines = code.splitlines(), clean.splitlines()
    lo, hi = node.lineno - 1 - len(node.decorator_list), node.end_lineno
    shift = len(clean_lines) - len(lines)
    buggy_fn, clean_fn = "\n".join(lines[lo:hi]), "\n".join(clean_lines[lo:hi + shift])
    if buggy_fn == clean_fn or "\n".join(lines[hi:]) != "\n".join(clean_lines[hi + shift:]):
        return [{**r, "env": env} for r in rows], "; ".join(why + ["fix: the bug reaches outside one function"])
    shown = "\n".join(lines[max(0, lo - CONTEXT_LINES):lo] + lines[lo:hi] + lines[hi:hi + CONTEXT_LINES])
    rows.append({**base, "stage": "fix", "prompt": (
        f"{ask}\n\nThe bug is in `{node.name}` in `{f}`:\n```python\n{shown}\n```\n\n"
        "Fix it with one call of the edit tool. Reply with only its arguments as JSON:\n"
        '{"path": "<file>", "edits": [{"oldText": "<exact text to replace>", "newText": "<replacement>"}]}\n'
        "oldText must appear exactly once in the function."),
        "answer": json.dumps({"stage": "fix", "path": f, "function": node.name, "buggy": buggy_fn,
                              "clean": clean_fn})})
    return [{**r, "env": env} for r in rows], "; ".join(why)


# ---------------------------------------------------------------- the dataset


def _key(folder: Path) -> tuple[str, str] | None:
    try:
        m = json.loads((folder / "meta.json").read_text())
    except (OSError, ValueError):
        return None
    return (m.get("file") or "", (m.get("function") or "").rsplit(".", 1)[-1]) if m.get("file") else None


def collect(state: Path) -> dict[str, Any]:
    """Every piece of the project's tasks: ``{"train": rows, "heldout": rows, "skipped": {task: why}}``."""
    held = sorted(p for p in (state / "heldout").glob("*/") if (p / "task.toml").exists())
    train = sorted(p for p in (state / "tasks").glob("*/") if (p / "task.toml").exists())
    held_keys = {k for k in map(_key, held) if k}
    out: dict[str, Any] = {"train": [], "heldout": [], "skipped": {}, "repos": {}}
    for side, folders in (("heldout", held), ("train", train)):
        for folder in folders:
            if side == "train" and _key(folder) in held_keys:
                out["skipped"][folder.name] = "shares its file and function with a held-out task"
                continue
            try:
                t = read_task(folder)
                out["repos"][snapshot_id(t.repo, t.base_commit)] = (t.repo, t.base_commit)
                rows, why = pieces(folder)
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                rows, why = [], f"{type(exc).__name__}: {exc}"
            out[side] += rows
            if why:
                out["skipped"][folder.name] = why
    return out


def as_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Dataset rows: the prompt, and the answer key as the reference (what the reward reads)."""
    return [{"id": f"{r['task']}-{r['stage']}", "system": SYSTEM, "prompt": r["prompt"], "answer": r["answer"],
             "stage": r["stage"], "task": r["task"], "tier": r["tier"], **({"env": json.dumps(r["env"])} if r.get("env") else {})}
            for r in rows]


def build(state: Path, name: str = NAME) -> dict[str, Any]:
    """Write the dataset: training tasks' pieces to its training rows, held-out tasks' pieces sealed."""
    from opentrain.data.datasets import Datasets

    got = collect(state)
    ds = Datasets(state)
    desc = ("Repair pieces of the project's coding tasks: find the file, find the function, fix it with one "
            "edit. Trained as pi episodes on a copy of the repo; checked exactly against the task's own answer.")
    held = ds.add(name, as_rows(got["heldout"]), description=desc, source={"type": "pieces"}, heldout=1.0)
    train = ds.add(name, as_rows(got["train"]), description=desc, source={"type": "pieces"}, heldout=0.0)
    ds.update_meta(name, grader=grader())
    write_snapshots(state, got["train"], got["repos"])  # only training episodes run on the GPU
    count = {s: {side: sum(1 for r in got[side] if r["stage"] == s) for side in ("train", "heldout")} for s in STAGES}
    return {"dataset": name, "pieces": count, "added": {"train": train["added_train"], "heldout": held["added_heldout"]},
            "duplicates": train["duplicates"] + held["duplicates"], "skipped": got["skipped"]}


def main(argv: list[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m opentrain.data.pieces", description=__doc__.split("\n")[0])
    ap.add_argument("state", type=Path, help="the project's state folder (holds tasks/ and heldout/)")
    ap.add_argument("--name", default=NAME)
    ap.add_argument("--dry-run", action="store_true", help="count the pieces; write nothing")
    a = ap.parse_args(argv)
    if a.dry_run:
        got = collect(a.state)
        res = {"pieces": {s: {side: sum(1 for r in got[side] if r["stage"] == s) for side in ("train", "heldout")}
                          for s in STAGES}, "skipped": got["skipped"]}
    else:
        res = build(a.state, a.name)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))

"""Level 2 tasks: a small real commit from the repo's history, undone at HEAD, for the agent to redo.

Mined commit tasks (level 3) start at the commit's parent: one environment per commit, and most are too big
for a 4B model. Here the commit's code change (at most 3 non-test Python files and 60 added lines) is
reverse-applied onto HEAD instead, so every task of a repo shares the one HEAD environment ``synth.generate`` prepares. A
replay is kept only when its covering tests pass at HEAD three times in a row and fail with the change undone
on an assertion (not only an import or collection error). The answer is the change, redone.

Covering tests: the test files the commit touched (as they are at HEAD), else the test files that name a
function the commit changed. Other languages (``data/lang``) the same way: the code files all of one language,
its tests by its adapter's rule, the functions from its adapter (a Rust commit that changes a file's own
``#[cfg(test)]`` part is passed over: the grader puts that part back as it stands at HEAD). The instruction is the person's request from the session that made the commit
when one links (``history.session_requests``), else the commit message, then the failing tests by name.
"""

from __future__ import annotations

import ast
import re
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from opentrain.data.synth import SKIP_DIRS, TEST_CONFIG, TEST_PATH, _files, _git, _show, adapter_for, inline_tests_at

HISTORY = 300
"""Commits read back from HEAD."""
MAX_FILES = 3
"""Most non-test code files (all of one language) a level 2 commit may change."""
MAX_ADDED = 60
"""Most lines it may add in them."""
MAX_TESTS = 6


@dataclass
class Replay:
    commit: str
    parent: str
    at: str
    message: str
    files: list[str]          # the code files it changes (tests and docs left out)
    diff: str                 # those files, parent -> commit
    added: int
    functions: list[str]
    tests: list[str]          # covering test files at HEAD
    touched_tests: bool       # the commit changed these test files itself
    added_lines: set[str] = field(default_factory=set)
    language: str = "python"

    @property
    def id(self) -> str:
        return self.commit[:10]


def _changed_lines(diff: str) -> dict[str, list[int]]:
    """New-side line numbers each file's hunks touch (``git diff -U0``)."""
    out: dict[str, list[int]] = {}
    path = ""
    for ln in diff.splitlines():
        if ln.startswith("+++ "):
            path = ln[6:] if ln.startswith("+++ b/") else ""
        elif ln.startswith("@@") and path:
            m = re.match(r"@@ -\S+ \+(\d+)(?:,(\d+))? @@", ln)
            if m:
                start, n = int(m.group(1)), int(m.group(2) or 1)
                out.setdefault(path, []).extend(range(start, start + max(n, 1)))
    return out


def _lang_functions(path: str, src: str, lines: list[int]) -> list[str]:
    """Another language's functions around the changed lines, from its adapter."""
    a = adapter_for(path)
    try:
        fns = a.functions(path, src) if a else []
    except Exception:  # noqa: BLE001 - a file the adapter cannot read names nothing
        return []
    b = src.encode()
    names = []
    for fn in fns:
        lo, hi = b[:fn.start].count(b"\n") + 1, b[:fn.end].count(b"\n") + 1
        if any(lo <= n <= hi for n in lines):
            names.append(fn.name)
    return list(dict.fromkeys(names))


def _is_test(path: str) -> bool:
    a = adapter_for(path)
    return bool(TEST_PATH.search(path) or (a is not None and a.is_test(path)))


def _functions(src: str, lines: list[int]) -> list[str]:
    """Names of the functions and classes around the changed lines (dunder methods left out)."""
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return []
    names = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not node.name.startswith("__"):
            if any(node.lineno <= n <= (node.end_lineno or node.lineno) for n in lines):
                names.append(node.name)
    return list(dict.fromkeys(names))


def candidates(repo: str | Path, head: str, *, history: int = HISTORY, exclude_files: set[str] | frozenset[str] = frozenset(),
               dropped: dict[str, int] | None = None) -> Iterator[Replay]:
    """Small code commits (Python, or one other language an adapter reads) in the last ``history`` commits before
    ``head``, newest first, with their covering tests. ``dropped`` counts the commits passed over, by reason."""
    from opentrain.data.history import DOCS

    dropped = dropped if dropped is not None else {}

    def drop(why: str) -> None:
        dropped[why] = dropped.get(why, 0) + 1

    repo = str(repo)
    log = _git(repo, "log", f"-n{int(history)}", "--no-merges", "--format=%H%x00%P%x00%cI", head)
    at_head = _files(repo, head)
    head_tests = [f for f in at_head if f.endswith(".py") and TEST_PATH.search(f) and not SKIP_DIRS.search(f)]
    from opentrain.data.lang.base import SKIP_DIRS as LANG_SKIP

    lang_tests: dict[str, list[str]] = {}
    for f in at_head:
        a = None if f.endswith(".py") else adapter_for(f)
        if a is not None and a.is_test(f) and not LANG_SKIP.search(f):
            lang_tests.setdefault(a.name, []).append(f)
    texts: dict[str, str] = {}
    for row in log.splitlines():
        sha, parents, at = (row.split("\x00") + ["", ""])[:3]
        if not parents.strip():
            continue  # the first commit undoes the whole repo
        parent = parents.split()[0]
        numstat = _git(repo, "diff", "--numstat", "--no-renames", parent, sha)
        code: list[str] = []
        touched: list[str] = []
        added = 0
        other = False
        langs: set[str] = set()
        for ln in numstat.splitlines():
            a, _, path = ln.split("\t", 2)
            ad = None if path.endswith(".py") else adapter_for(path)
            if _is_test(path):
                touched.append(path)
            elif DOCS.search(path):
                continue
            elif path.endswith(".py") and not SKIP_DIRS.search(path) and a != "-":
                code.append(path)
                added += int(a)
                langs.add("python")
            elif ad is not None and ad.is_source(path) and not TEST_CONFIG.search(path) and a != "-":
                code.append(path)
                added += int(a)
                langs.add(ad.name)
            else:
                other = True
        lang = next(iter(langs)) if len(langs) == 1 else "python"
        if other or not code or len(code) > MAX_FILES or not 0 < added <= MAX_ADDED or len(langs) > 1:
            drop("not a small commit in one language" if len(langs) > 1
                 else f"not a small {'Python' if lang == 'python' else lang} commit")
            continue
        if exclude_files & set(code):
            drop("changes a file the sealed eval uses")
            continue
        if any(f not in at_head for f in code):
            drop("its file is gone at HEAD")
            continue
        diff = _git(repo, "diff", "--no-color", "--no-renames", parent, sha, "--", *code)
        changed = _changed_lines(_git(repo, "diff", "--no-color", "-U0", "--no-renames", parent, sha, "--", *code))
        names: list[str] = []
        inline = False
        for f in code:
            try:
                src = _show(repo, sha, f)
            except subprocess.CalledProcessError:
                continue
            names += _functions(src, changed.get(f, [])) if lang == "python" else _lang_functions(
                f, src, changed.get(f, []))
            cut = inline_tests_at(f, src)
            if cut is not None:
                start = src.encode()[:cut].count(b"\n") + 1
                inline = inline or any(n >= start for n in changed.get(f, []))
        if inline:
            drop("changes a file's own tests")
            continue
        names = list(dict.fromkeys(names))
        pool = head_tests if lang == "python" else list(lang_tests.get(lang, []))
        for f in code if lang != "python" else []:  # a Rust file's own tests cover it too: that part of it only
            src = _show(repo, head, f)
            cut = inline_tests_at(f, src)
            if cut is not None:
                pool.append(f)
                texts[f] = src.encode()[cut:].decode()
        tests = sorted(t for t in touched if t in pool and (t.endswith(".py") or lang != "python"))
        own = bool(tests)
        if not tests and names:
            for t in pool:
                if t not in texts:
                    texts[t] = _show(repo, head, t)
            tests = sorted(t for t in pool if any(re.search(rf"\b{re.escape(n)}\b", texts[t]) for n in names))
        if not tests:
            drop("no tests cover it")
            continue
        full = _git(repo, "diff", "--no-color", "-U0", "--no-renames", parent, sha)
        lines = {ln[1:].strip() for ln in full.splitlines() if ln.startswith("+") and not ln.startswith("+++")
                 and len(ln[1:].strip()) >= 8}
        message = _git(repo, "log", "-1", "--format=%B", sha).strip()
        yield Replay(sha, parent, at, message, code, diff, added, names, tests[:MAX_TESTS], own, lines, lang)


def request(r: Replay, repo: str, state: Path | None) -> tuple[str, dict[str, object]]:
    """The words of the instruction before the tests are named, and where they came from: the person's own
    request from the session that made the commit when one links, else the commit message, scrubbed."""
    from opentrain.data.history import MAX_SESSION_WORDS, commit_text, session_requests
    from opentrain.data.instruction_check import strip_answer

    if state is not None:
        from opentrain.data.mine import leans_on_chat

        matched = [m for m in sorted(set(session_requests(state, repo, r.added_lines, r.at)))
                   if not leans_on_chat(m[3], m[4])]  # a follow-up ("no so why ...") does not stand alone
        prompts = list(dict.fromkeys(m[3] for m in matched))
        words = "\n\n".join(prompts)
        if len(words.split()) > MAX_SESSION_WORDS:
            words = " ".join(words.split()[:MAX_SESSION_WORDS]) + " ..."
        words = strip_answer(words, repo, r.parent, r.commit, r.tests).strip() if words else ""
        if words:
            return words, {"instruction_source": "session", "linked_sessions": sorted({m[1] for m in matched}),
                           "linked_requests": [m[2] for m in matched]}
    return strip_answer(commit_text(r.message), repo, r.parent, r.commit, r.tests), {"instruction_source": "commit"}


def instruction(words: str, fails: list[str]) -> str:
    return f"{words.rstrip()}\n\nThe tests that check it: {', '.join(fails[:8])}\n"

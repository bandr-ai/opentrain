"""Mine tasks from sessions (skill ``data/mine``): from a judged session to an accepted task.

Sessions come from every coding agent's logs (Claude Code, Codex, Cursor, opencode, Gemini CLI,
Cline, Aider, pi, Copilot, Grok; :mod:`opentrain.data.sessions.from_traces`). A session the yield judge passed
(or could repair) becomes a Harbor task folder (layout in
:mod:`opentrain.data.tasks`): the person's instruction verbatim, the repo at the base commit as the
environment, the test files changed by the reference as the verifier, and the rest of the
reference change as the solution. The folder is then certified (:mod:`opentrain.data.certify`) and
added to the store only if its controls hold. Anything that cannot be built is reported with a
reason; nothing is accepted on trust.

The test command is the one the person's session used, cleaned so it runs from the repo root:
``cd <dir> &&`` prefixes become a ``cd <sub> &&`` relative to the root (or vanish), pipes and
redirections that would hide the exit code are cut, and environment noise is dropped. When the
session never ran tests, a command is inferred from the repo. When the command does not detect
the change (doing nothing passes, usually because the session ran tests that do not touch it),
the command is retargeted at the changed test files before the session is given up on.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from opentrain.data.bench.gitstate import TEST_FILE
from opentrain.data.bench.yield_ import Verdict as YieldVerdict
from opentrain.data.certify import run_controls
from opentrain.data.sessions.from_traces import TEST_COMMAND
from opentrain.data.tasks import Controls, HeldoutStore, Store, Task, TaskRejected, read_task, task_toml
from opentrain.data.workspace import PY_MANIFESTS, reference_patch
from opentrain.evals.judge import JUDGE, is_judged


class MineError(ValueError):
    """A session that cannot become a task. ``reason`` is the short category for reports."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason, self.detail = reason, detail


# Variables that change how output looks, not what the tests check.
_NOISE_VARS = {"CI", "FORCE_COLOR", "NO_COLOR", "TERM", "COLUMNS", "LINES", "PAGER", "GIT_PAGER",
               "PYTHONUNBUFFERED", "PYTHONDONTWRITEBYTECODE", "PY_COLORS"}
_TOOL_DIRS = {".venv", "venv", "env", ".tox", ".nox", "node_modules", "target"}
_ASSIGN = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(\S*)\s+")
_WRAPPER = re.compile(r"^(timeout\s+(-\S+\s+)*\S+|time|env)\s+")
_REDIRECT = re.compile(r"\s+(\d?>&\d|&>>?\s*\S+|\d?>>?\s*\S+|<\s*\S+)")
_PYTEST = re.compile(r"^(.*?(?<![\w-])(?:pytest|py\.test))(?=\s|$)")


def _git(repo: str, *args: str) -> str:
    out = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True)
    if out.returncode != 0:
        raise MineError("git error", out.stderr.strip()[:300])
    return out.stdout


def _split(cmd: str, seps: tuple[str, ...]) -> list[str]:
    """Split a shell command on top-level separators (outside quotes). Good enough for the
    one-liners agents run; anything stranger is left whole."""
    parts, buf, quote, i = [], [], None, 0
    while i < len(cmd):
        c = cmd[i]
        if quote:
            buf.append(c)
            if c == quote:
                quote = None
            elif c == "\\" and quote == '"' and i + 1 < len(cmd):
                buf.append(cmd[i + 1])
                i += 1
            i += 1
            continue
        if c in "'\"":
            quote = c
        sep = next((s for s in seps if cmd.startswith(s, i)), None)
        if sep and not (sep == "|" and cmd.startswith("||", i)):
            parts.append("".join(buf).strip())
            buf = []
            i += len(sep)
            continue
        buf.append(c)
        i += 1
    parts.append("".join(buf).strip())
    return [p for p in parts if p]


def _root_commits(path: str) -> set[str]:
    out = subprocess.run(["git", "-C", path, "rev-list", "--max-parents=0", "HEAD"], capture_output=True, text=True)
    return set(out.stdout.split()) if out.returncode == 0 else set()


def other_clone_root(here: str, repo_root: str) -> str | None:
    """The root of another clone of the same repo that ``here`` sits in, if it is one.

    People keep several clones (a main checkout, workspace worktrees, a scratch clone) and a
    session often edits one and runs the tests in another. A folder that still exists is matched
    by its root commit; one that is gone, by the repo's folder name in its path.
    """
    if os.path.isdir(here):
        out = subprocess.run(["git", "-C", here, "rev-parse", "--show-toplevel"], capture_output=True, text=True)
        top = out.stdout.strip() if out.returncode == 0 else ""
        if top and _root_commits(top) & _root_commits(repo_root):
            return top
        return None
    name = os.path.basename(repo_root.rstrip("/"))
    parts = here.split(os.sep)
    if name in parts:
        i = len(parts) - 1 - parts[::-1].index(name)
        return os.sep.join(parts[: i + 1])
    return None


def normalize_command(raw: str, cwd: str | None, bases: list[str]) -> str | None:
    """The session's test command, made to run from the repo root.

    ``bases`` are the absolute paths that stand for the repo root (the root, its resolved path,
    and a vanished worktree's path). Returns None when no test command is found in ``raw``.
    """
    here = cwd or bases[0]
    test = None
    for seg in _split(raw, ("&&", "||", ";", "\n")):
        seg = seg.strip().lstrip("(").rstrip(")").strip()
        words = seg.split(maxsplit=1)
        if words and words[0] == "cd" and test is None:
            target = os.path.expanduser(words[1].strip("'\"")) if len(words) > 1 else "~"
            here = os.path.normpath(os.path.join(here, os.path.expanduser(target)))
        elif TEST_COMMAND.search(seg):
            test = seg
            break
    if test is None:
        return None
    test = next((p for p in _split(test, ("|",)) if TEST_COMMAND.search(p)), test)
    test = _REDIRECT.sub("", test).strip()
    kept: list[str] = []
    while True:  # leading noise: VAR=x for display-only vars, `timeout N`, `time`, `env`
        m = _ASSIGN.match(test)
        w = _WRAPPER.match(test)
        if m:
            if m.group(1) not in _NOISE_VARS:
                kept.append(m.group(0).strip())
            test = test[m.end():]
        elif w:
            test = test[w.end():]
        else:
            break
    test = " ".join([*kept, test])

    bases = list(bases)
    if not any(here == b or here.startswith(b.rstrip("/") + "/") for b in bases):
        other = other_clone_root(here, bases[0])
        if other:
            bases.append(other)
    sub = ""
    for base in bases:
        if here == base or here.startswith(base.rstrip("/") + "/"):
            sub = os.path.relpath(here, base)
            break
    sub = "" if sub == "." else sub
    def rel(m: re.Match) -> str:
        inside = (m.group(1) or "").lstrip("/")
        if inside.split("/", 1)[0] in _TOOL_DIRS:
            return m.group(0)  # an untracked toolchain (a venv): not in a fresh worktree, keep absolute
        return os.path.relpath(inside or ".", sub or ".")

    for base in sorted(bases, key=len, reverse=True):  # absolute paths into the repo -> relative
        test = re.sub(re.escape(base.rstrip("/")) + r"(/[^\s'\"]*)?", rel, test)
    return f"cd {shlex.quote(sub)} && {test}" if sub else test


def _test_extras(repo: str, commit: str, pyproject: str) -> list[str]:
    """The extras that bring pytest, read from ``pyproject`` as it stood at ``commit``."""
    from opentrain.data.workspace import pytest_extras

    try:
        return pytest_extras(_git(repo, "show", f"{commit}:{pyproject}"))
    except MineError:
        return []




def _python_for(repo: str, sub: str, files: set[str], commit: str = "HEAD") -> str:
    """How this repo (or its subfolder ``sub``) runs Python: its own venv, else uv (with the extras that
    hold pytest), else the venv the box builds from the project's own manifests (``workspace.prepare_env``),
    and only with no Python project at all the machine's python3."""
    pre = f"{sub}/" if sub else ""
    if Path(repo, sub, ".venv", "bin", "python").exists():
        return ".venv/bin/python"
    if Path(repo, sub, "venv", "bin", "python").exists():
        return "venv/bin/python"
    if f"{pre}uv.lock" in files:
        extras = _test_extras(repo, commit, f"{pre}pyproject.toml") if f"{pre}pyproject.toml" in files else []
        return "uv run " + "".join(f"--extra {shlex.quote(e)} " for e in extras) + "python"
    if any(f"{pre}{m}" in files for m in PY_MANIFESTS):
        return ".venv/bin/python"
    return "python3"


def _project_dir(test_file: str, files: set[str], markers: tuple[str, ...], repo: str) -> str:
    """The nearest folder above ``test_file`` that holds one of ``markers`` (tracked, or a venv on disk)."""
    parts = Path(test_file).parts[:-1]
    for i in range(len(parts), -1, -1):
        d = "/".join(parts[:i])
        pre = f"{d}/" if d else ""
        if any(f"{pre}{m}" in files for m in markers) or Path(repo, d, ".venv").is_dir():
            return d
    return ""


def infer_command(repo: str, commit: str, test_files: tuple[str, ...] = (), state: Path | None = None) -> str | None:
    """A test command for a commit or session that never ran one, by the repo's own conventions: run from
    the project folder that holds the tests (``cd api && ...`` in a monorepo), with the runner the person's
    own sessions used in that folder (:mod:`opentrain.data.repo_env`), else the repo's own venv or uv, and aimed
    at the changed test files when there are any."""
    from opentrain.data import repo_env

    override = repo_env.command_override(state, repo)
    if override:
        return override
    files = set(_git(repo, "ls-tree", "-r", "--name-only", commit).splitlines())

    def py(sub: str) -> str:
        """Who decides how Python tests run, strongest first: the agent's setting; the repo's own venv or
        uv project (exact for this machine); the runner the person's sessions used; the box's venv."""
        chosen = repo_env.runner(state, repo, sub, "python", source="agent")
        if chosen:
            return chosen
        own = _python_for(repo, sub, files, commit)
        if own.startswith("uv run") or Path(repo, sub, own).exists():
            return f"{own} -m pytest"
        return repo_env.runner(state, repo, sub, "python") or f"{own} -m pytest"

    tests = [f for f in files if TEST_FILE.search(f)]
    exts = Counter(Path(f).suffix for f in (list(test_files) or tests))
    py_markers = ("pyproject.toml", "setup.py", "setup.cfg", "pytest.ini", "uv.lock", "requirements.txt")

    def wrap(sub: str, cmd: str) -> str:
        return f"cd {shlex.quote(sub)} && {cmd}" if sub else cmd

    if exts[".py"] and exts[".py"] == max(exts.values()):
        py_tests = [f for f in test_files if f.endswith(".py")]
        if py_tests:
            # every project folder the change touched runs its own tests, and all of them must pass
            groups: dict[str, list[str]] = {}
            for f in py_tests:
                groups.setdefault(_project_dir(f, files, py_markers, repo), []).append(f)
            parts = []
            for sub, fs in sorted(groups.items()):
                rel = " ".join(shlex.quote(os.path.relpath(f, sub or ".")) for f in fs)
                parts.append(wrap(sub, f"{py(sub)} -q {rel}"))
            return parts[0] if len(parts) == 1 else " && ".join(f"( {p} )" for p in parts)
        subs = Counter(_project_dir(f, files, py_markers, repo) for f in tests)
        sub = subs.most_common(1)[0][0] if subs else ""
        return wrap(sub, f"{py(sub)} -q")
    js = [f for f in (list(test_files) or tests) if re.search(r"\.(c|m)?[jt]sx?$", f)]
    if js:
        sub = Counter(_project_dir(f, files, ("package.json",), repo) for f in js).most_common(1)[0][0]
        pkg_path = f"{sub}/package.json" if sub else "package.json"
        js_runner = repo_env.runner(state, repo, sub, "js")
        if js_runner:
            rel = [os.path.relpath(f, sub or ".") for f in test_files if re.search(r"\.(c|m)?[jt]sx?$", f)]
            sel = " ".join(shlex.quote(f) for f in rel)
            if not sel:
                return wrap(sub, js_runner)
            return wrap(sub, f"{js_runner} -- {sel}" if re.search(r"\btest$", js_runner) else f"{js_runner} {sel}")
        if pkg_path in files:
            pkg = json.loads(_git(repo, "show", f"{commit}:{pkg_path}") or "{}")
            if (pkg.get("scripts") or {}).get("test"):
                return wrap(sub, "npm test")
    if "package.json" in files:
        pkg = json.loads(_git(repo, "show", f"{commit}:package.json") or "{}")
        if (pkg.get("scripts") or {}).get("test"):
            return "npm test"
    if "go.mod" in files:
        return "go test ./..."
    if "Cargo.toml" in files:
        return repo_env.runner(state, repo, "", "rust") or "cargo test"
    if exts[".py"]:
        return f"{py('')} -q"
    return None


def narrow_command(command: str, test_files: tuple[str, ...]) -> str | None:
    """Retarget ``command`` at just the changed test files, or None when it cannot be done.

    Used when doing nothing passes: the session's command ran tests that never touch the change.
    """
    sub, cmd = "", command
    m = re.match(r"^cd (\S+) && (.*)$", command)
    if m:
        sub, cmd = shlex.split(m.group(1))[0], m.group(2)
    rel = [os.path.relpath(f, sub) for f in test_files if not sub or f.startswith(sub.rstrip("/") + "/")]
    if not rel:
        return None
    quoted = " ".join(shlex.quote(f) for f in rel)
    out = None
    if (pm := _PYTEST.match(cmd)) or re.search(r"-m unittest", cmd):
        py = [f for f in rel if f.endswith(".py")]
        if py:
            head = pm.group(1) if pm else cmd.split("-m unittest")[0] + "-m pytest"
            out = f"{head} -q {' '.join(shlex.quote(f) for f in py)}"
    elif re.search(r"(?<![\w-])go test", cmd):
        pkgs = sorted({"./" + str(Path(f).parent) if str(Path(f).parent) != "." else "."
                       for f in rel if f.endswith("_test.go")})
        out = f"go test {' '.join(pkgs)}" if pkgs else None
    elif re.search(r"(?<![\w-])(jest|vitest)", cmd):
        out = f"{cmd.split(' -- ')[0]} {quoted}"
    elif re.search(r"(?<![\w-])(npm|pnpm|yarn|bun)( run)? test\b", cmd):
        out = f"{cmd.split(' -- ')[0]} -- {quoted}"
    elif re.search(r"cargo test", cmd):
        names = [Path(f).stem for f in rel if f.startswith("tests/") and f.endswith(".rs")]
        out = "cargo test " + " ".join(f"--test {shlex.quote(n)}" for n in names) if names else None
    if out is None:
        return None
    return f"cd {shlex.quote(sub)} && {out}" if sub else out


MAX_DESELECT = 10


def deselect_command(command: str, failed: tuple[str, ...]) -> str | None:
    """``command`` with the given pytest tests left out, or None when it is not a single pytest run or too
    many tests fail (more than ``MAX_DESELECT``: then the suite, not a few tests, is broken here)."""
    if not failed or len(failed) > MAX_DESELECT or " && (" in command or "pytest" not in command:
        return None
    return command + "".join(f" --deselect {shlex.quote(t)}" for t in failed)


def _bases(v: YieldVerdict) -> list[str]:
    root = v.repo.root or ""
    bases = [root, os.path.realpath(root)]
    if v.repo.resolved_from:
        bases.append(v.repo.resolved_from)
    return list(dict.fromkeys(b for b in bases if b))


def _command(v: YieldVerdict, test_files: tuple[str, ...], state: Path | None = None) -> tuple[str, str]:
    """(command, where it came from): the last passing run, else the last run, else inferred."""
    runs = sorted(v.session.test_runs, key=lambda r: r.at)
    for r in [x for x in runs if x.outcome == "pass"][::-1] + runs[::-1]:
        cmd = normalize_command(r.command, r.cwd or v.session.cwd, _bases(v))
        if cmd:
            return cmd, "session" if r.outcome == "pass" else f"session ({r.outcome} run)"
    cmd = infer_command(v.repo.root or "", v.repo.base_commit or "", test_files, state)
    if cmd is None:
        raise MineError("no test command", "the session ran none and none can be inferred from the repo")
    from opentrain.data import repo_env

    if repo_env.command_override(state, v.repo.root or ""):
        return cmd, "set for the repo"
    return cmd, "inferred"


MAX_PROMPTS = 12


def compose_instruction(prompts: list[str], first: str, before_work: int | None = None) -> tuple[str, str]:
    """The task as the person asked for it before the work began.

    Only the prompts typed before the agent's first file change go in (``before_work``; just the first
    prompt when that is unknown), in order and verbatim. Later prompts react to the work in progress
    ("no, the bug is in X", "use the other function") and can carry the answer, so they never go in.
    Nothing comes from the agent's replies or the diff.
    """
    asks = [p for p in prompts if p.strip()] or [first]
    asks = asks[: max(1, before_work or 1)]
    if len(asks) == 1:
        return asks[0], "first prompt"
    if len(asks) > MAX_PROMPTS:
        asks = asks[: MAX_PROMPTS // 2] + asks[-MAX_PROMPTS // 2:]
    body = "\n\n".join(f"{i}. {a.strip()}" for i, a in enumerate(asks, 1))
    head = "The user asked for the following, in this order, before any work began. Do all of it.\n\n"
    return head + body, f"{len(asks)} prompts before the work began"


_REACTION = re.compile(
    r"^\W*(?:no|nope|nah|yes|yeah|yep|yup|ok|okay|k|so|but|and|also|then|now|still|again|hmm+|wait|actually|"
    r"great|nice|cool|thanks|thank you|perfect|good|why|what about|how about|same|that|this|it|those|these|they|"
    r"do it|go|go ahead|continue|keep going|try again|lgtm)\b", re.IGNORECASE)
_BACKREF = re.compile(
    r"\b(?:like|as) (?:u|you) (?:said|suggested|mentioned)\b|\b(?:you|u) (?:said|mentioned|suggested)\b"
    r"|\bas (?:above|before|discussed)\b|\bthe (?:above|previous|last) (?:one|answer|message|step|change|fix)\b"
    r"|\bthat (?:one|approach|way|idea)\b", re.IGNORECASE)
STANDALONE_WORDS = 8
"""A request after the first of its session needs at least this many words to stand on its own."""


def leans_on_chat(text: str, first: bool) -> str | None:
    """Why a request typed in a coding session cannot be read without the chat before it, or None.

    The first request of a session starts the conversation, so it stands alone. A later one stands alone only
    when it is long enough to say what it wants and does not open by reacting ("no so why was it slow?", "yes
    make the pr", "ok now the tests") or point back at the chat ("like you said", "that approach")."""
    words = text.split()
    if not words:
        return "empty"
    if first:
        return None
    if len(words) < STANDALONE_WORDS:
        return f"a {len(words)}-word follow-up"
    if _REACTION.match(text):
        return f"it reacts to the chat before it ({' '.join(words[:4])} ...)"
    m = _BACKREF.search(text)
    if m:
        return f"it points back at the chat ({m.group(0)!r})"
    return None


def _instruction(s) -> tuple[str, str]:
    return compose_instruction(s.prompts, s.instruction, (s.extra or {}).get("prompts_before_work"))


def task_id(v: YieldVerdict) -> str:
    """Stable across re-mining: repo name, short session id, digest of what the task is built from."""
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(v.repo.root or "repo").name).strip("-.") or "repo"
    sid = re.sub(r"[^A-Za-z0-9]", "", v.session.session_id)[:8] or "session"
    key = f"{v.repo.root}|{v.session.session_id}|{v.repo.base_commit}|{v.repo.reference_commit}"
    return f"{name}-{sid}-{hashlib.sha256(key.encode()).hexdigest()[:6]}"


def _family(changed: list[str]) -> str | None:
    tops = Counter(f.split("/", 1)[0] if "/" in f else "root" for f in changed)
    return tops.most_common(1)[0][0] if tops else None


def _in_container(task: Task) -> str:
    """The test command as it runs inside the task's container, where the repo is at /app."""
    from opentrain.data.envs import container_command

    return container_command(task.test_command, task.repo)


_GRADE_PY = """\
import json, re, sys
want = json.load(open(sys.argv[1]))
out = open(sys.argv[2], errors="replace").read()
ok = {m.group(1).strip() for m in re.finditer(r"^PASSED (.+)$", out, re.M)}
bad = [m.group(1).strip() for m in re.finditer(r"^FAILED (.+)$", out, re.M)]
ok = {t for t in ok if not any(b == t or b.startswith(t + " - ") for b in bad)}  # pytest never says both of a test
f2p, p2p = want.get("fail_to_pass") or [], want.get("pass_to_pass") or []
miss = [t for t in f2p + p2p if t not in ok]
print(f"graded on {len(f2p)} fail-to-pass and {len(p2p)} pass-to-pass tests: "
      + (f"{len(miss)} did not pass ({', '.join(miss[:5])})" if miss else "all passed"))
sys.exit(1 if miss else 0)
"""


_INLINE_SH = r"""# A source file's own tests (Rust #[cfg(test)], its last part): put back as they stood at the reference.
inline() {
  local body head; body="$(cat "$1" 2>/dev/null; printf x)"; body="${body%x}"
  case "$body" in
    "#[cfg(test)]"*) head="" ;;
    *$'\n#[cfg(test)]'*) head="${body%%$'\n'"#[cfg(test)]"*}"$'\n' ;;
    *) head="$body"; [ -z "$head" ] || [ "${head: -1}" = $'\n' ] || head="$head"$'\n' ;;
  esac
  { printf '%s' "$head"; cat "$2"; } > "$1"
}
if [ -d "$HERE/inline" ]; then
  while IFS= read -r -d '' t; do inline "${t#"$HERE/inline/"}" "$t"; done < <(find "$HERE/inline" -type f -print0)
fi
"""


_SETTINGS_SH = r"""# Files that decide how tests run (conftest.py, pytest.ini, ...) are the grader's: as they stood at the reference,
# and none the answer added. Read from the files: the answer may have committed or ignored its own in git.
if [ -f "$HERE/settings.names" ]; then
  find . \( -name .git -o -name .venv -o -name venv -o -name node_modules -o -name .tox -o -path '*/vendor/bundle' \) -prune \
    -o \( -type f -o -type l \) -print | sed 's|^\./||' | grep -E -f "$HERE/settings.names" \
    | while IFS= read -r f; do [ -f "$HERE/settings/$f" ] || rm -f -- "$f"; done
  [ ! -d "$HERE/settings" ] || cp -R "$HERE/settings/." .
fi
"""


def _write_settings(folder: Path, task: Task) -> None:
    """What ``_SETTINGS_SH`` works from: ``tests/settings.names``, the pattern of the names, and ``tests/settings/``,
    every such file at the reference (the set ``workspace.overlay_tests`` puts back)."""
    from opentrain.data.workspace import TEST_CONFIG, _dependency, tree

    own = folder / "tests" / "settings"
    shutil.rmtree(own, ignore_errors=True)
    for rel in tree(task.repo, task.reference_commit):
        if not TEST_CONFIG.search(rel) or _dependency(rel):
            continue
        blob = subprocess.run(["git", "-C", task.repo, "show", f"{task.reference_commit}:{rel}"],
                              capture_output=True, check=True)
        (own / rel).parent.mkdir(parents=True, exist_ok=True)
        (own / rel).write_bytes(blob.stdout)
    (folder / "tests" / "settings.names").write_text(TEST_CONFIG.pattern + "\n")


def _test_sh(task: Task, deleted: list[str]) -> str:
    from opentrain.data.workspace import PYTEST_REPORT

    removes = "".join(f"rm -f {shlex.quote(f)}\n" for f in deleted)
    inline = _INLINE_SH if (task.meta or {}).get("language", "python") != "python" else ""
    cmd = shlex.quote(_in_container(task))
    return f"""\
#!/usr/bin/env bash
# Verifier: put the test files in place as they stood at the reference commit and run the test command.
# With tests/expected.json (pytest tasks whose controls recorded them) it passes when every fail-to-pass test
# passes and no pass-to-pass test breaks; without it, by the exit code alone.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "${{APP_DIR:-/app}}"
if [ -d "$HERE/files" ]; then cp -R "$HERE/files/." .; fi
{removes}{_SETTINGS_SH}{inline}mkdir -p /logs/verifier
# A hard stop inside the box: Harbor's verifier cap can leave a hung test running (Dec 9: 74 min on 900 s).
limit() {{ if command -v timeout >/dev/null 2>&1; then timeout -k 10 {_test_limit(task)} "$@"; else "$@"; fi; }}
if [ -f "$HERE/expected.json" ] && command -v python3 >/dev/null 2>&1; then
  export PYTEST_ADDOPTS="${{PYTEST_ADDOPTS:-}} {PYTEST_REPORT}"
  limit bash -c {cmd} > /logs/verifier/test-output.txt 2>&1
  cat /logs/verifier/test-output.txt
  if python3 - "$HERE/expected.json" /logs/verifier/test-output.txt <<'GRADE'
{_GRADE_PY}GRADE
  then echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi
elif limit bash -c {cmd}; then echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi
"""


def refresh_test_sh(folder: Path) -> None:
    """Rewrite a stored task's ``tests/test.sh`` in the current form (tasks from before per-test grading have
    one that reads only the exit code). The deleted test files are the ones it does not ship."""
    task = read_task(folder)
    sh = folder / "tests" / "test.sh"
    if not sh.exists() or is_judged(task.test_command):
        return
    deleted = [f for f in task.test_files if not (folder / "tests" / "files" / f).exists()]
    if task.start_patch:  # generated tasks bring no reference tests of their own: nothing is removed
        deleted = []
    if Path(task.repo).is_dir():
        _write_settings(folder, task)
    sh.write_text(_test_sh(task, deleted))
    sh.chmod(0o755)


def _test_limit(task: Task) -> int:
    """Seconds the tests may run in the box: under the verifier's own cap (``task.timeout``), so the score is
    written first: a minute under it, or half of a cap of two minutes or less."""
    cap = int(task.timeout)
    return cap - 60 if cap > 120 else max(1, cap // 2)


_SOLVE_SH = """\
#!/usr/bin/env bash
# Reference solution: the recorded change, test files left out (the verifier brings its own).
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "${APP_DIR:-/app}"
git apply --whitespace=nowarn "$HERE/solution.patch"
"""


def write_task(task: Task, out_dir: Path, solution: str) -> Path:
    """A task folder for a task that brings no test files of its own (it runs the repo's tests as they are):
    generated tasks. Sessions and commits go through :func:`mine`, which also overlays the reference's tests."""
    from opentrain.data import envs

    folder = Path(out_dir) / task.task_id
    if folder.exists():
        shutil.rmtree(folder)
    for d in ("environment", "tests", "solution"):
        (folder / d).mkdir(parents=True)
    envs.write(folder / "environment", task.repo, task.base_commit, snapshot=False, test_command=task.test_command,
               start_patch=task.start_patch)
    (folder / "task.toml").write_text(task_toml(task))
    (folder / "instruction.md").write_text(task.instruction)
    # The grader puts the tests back as they stand at the base commit, so an attempt that edits a test
    # (instead of the code) gains nothing; tasks from real work do the same with the reference's tests.
    # Another language's task also gets back what its run reads besides the tests (manifests, lockfiles, runner
    # configs) and a Rust file's own #[cfg(test)] part: with those the frozen command's exit code is the grade.
    from opentrain.data.synth import TEST_CONFIG, adapter_for, inline_tests_at

    other = (task.meta or {}).get("language", "python") != "python"
    changed = set((task.meta or {}).get("files") or [])  # never put back: the answer is in them

    def grader_owns(rel: str) -> bool:
        if TEST_FILE.search(rel):
            return True
        a = adapter_for(rel) if other else None
        return other and (bool(TEST_CONFIG.search(rel)) or (a is not None and a.is_test(rel)))

    for rel in _git(task.repo, "ls-tree", "-r", "--name-only", task.base_commit).splitlines():
        if rel in changed or not grader_owns(rel):
            continue
        blob = subprocess.run(["git", "-C", task.repo, "show", f"{task.base_commit}:{rel}"], capture_output=True)
        if blob.returncode == 0:
            dest = folder / "tests" / "files" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(blob.stdout)
    for rel in sorted(changed) if other else []:
        blob = subprocess.run(["git", "-C", task.repo, "show", f"{task.base_commit}:{rel}"], capture_output=True)
        src = blob.stdout.decode(errors="replace") if blob.returncode == 0 else ""
        cut = inline_tests_at(rel, src)
        if cut is not None:
            dest = folder / "tests" / "inline" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(blob.stdout[cut:])
    _write_settings(folder, task)
    (folder / "tests" / "test.sh").write_text(_test_sh(task, []))
    (folder / "solution" / "solution.patch").write_text(solution)
    (folder / "solution" / "solve.sh").write_text(_SOLVE_SH)
    for sh in (folder / "tests" / "test.sh", folder / "solution" / "solve.sh"):
        sh.chmod(0o755)
    (folder / "meta.json").write_text(json.dumps(task.meta, indent=2))
    return folder


def answer_size(repo: str, base: str, ref: str, test_files: tuple[str, ...]) -> dict[str, int]:
    """Lines and files the answer changes in code (tests and docs left out)."""
    from opentrain.data.history import DOCS

    lines = files = 0
    for row in _git(repo, "diff", "--numstat", "--no-renames", base, ref).splitlines():
        parts = row.split("\t")
        if len(parts) != 3 or parts[2] in test_files or DOCS.search(parts[2]):
            continue
        files += 1
        lines += sum(int(x) for x in parts[:2] if x.isdigit())
    return {"lines": lines, "files": files}


_CODE_COMMENT = re.compile(r"^\s*(#|//|/\*|\*|\*/|<!--)")
_IMPORT_EXPORT = re.compile(r"^\s*(from\s+\S+\s+import\b|import\b|export\s+(\*|\{|default\s+\{)|__all__\b"
                            r"|[\"'][\w.]+[\"'],?\s*$"
                            r"|(?!(?:return|pass|break|continue|raise|yield|else|try|finally|await|None|True|False)\b)"
                            r"[\w.]+(\s+as\s+\w+)?,\s*$|[)\]}],?;?\s*$)")


def exposes_only(patch: str) -> str | None:
    """Why the answer is not real work, or None: its code changes (docs, locks and comments left out) only
    add ``export`` to existing definitions or change import/export lists. Such a task tests whether the agent
    guessed a name to expose, not whether it can change behaviour."""
    from opentrain.data.certify import DOC_FILE, LOCK_FILE

    added: list[str] = []
    removed: list[str] = []
    path = ""
    for line in patch.splitlines():
        if line.startswith("+++ "):
            path = line[6:] if line.startswith("+++ b/") else ""
            continue
        if line.startswith("--- ") or not path or DOC_FILE.search(path) or LOCK_FILE.search(path):
            continue
        if line[:1] in "+-" and line[1:].strip() and not _CODE_COMMENT.match(line[1:]):
            (added if line[0] == "+" else removed).append(line[1:].strip())
    if not added and not removed:
        return "the answer changes only comments and docs"
    strip = lambda ln: re.sub(r"^export\s+(default\s+)?", "", ln)  # noqa: E731
    left = Counter(strip(a) for a in added)
    left.subtract(Counter(strip(r) for r in removed))
    rest = [ln for ln, k in left.items() for _ in range(abs(k)) if k]
    exported = sum(1 for a in added if a.startswith("export ") and strip(a) in removed)
    if not rest and not exported:
        return None  # lines moved, not exposed: an order change can be the fix
    statement = any(re.match(r"(from\s+\S+\s+import\b|import\b|export\b|__all__\b)", ln) for ln in rest)
    if (exported or statement) and all(_IMPORT_EXPORT.match(ln) for ln in rest):
        return "the answer only adds exports, imports or comments to existing code"
    return None


DATA_LINES = 50
"""An added text data file longer than this, read by the tests, was made outside the repo (a dump, a lab
export, a generated table): the agent cannot produce it."""


def outside_data(repo: str, base: str, ref: str, test_files: tuple[str, ...]) -> str | None:
    """Why the answer needs files the agent cannot make, or None: it adds a binary file, or a long data file
    the tests name."""
    stat = _git(repo, "diff", "--numstat", "--no-renames", "--diff-filter=A", base, ref).splitlines()
    tests_text = "\n".join(_git(repo, "show", f"{ref}:{t}") for t in test_files)
    for row in stat:
        parts = row.split("\t")
        if len(parts) != 3 or parts[2] in test_files or TEST_FILE.search(parts[2]):
            continue
        added, _, path = parts
        if added == "-":
            return f"it adds the binary file {path}"
        name = Path(path).name
        is_data = Path(path).suffix.lower() in {".json", ".jsonl", ".csv", ".tsv", ".txt", ".parquet", ".xml",
                                                ".yaml", ".yml", ".npy", ""} and not name.startswith(".")
        if is_data and added.isdigit() and int(added) > DATA_LINES and (name in tests_text or path in tests_text):
            return f"it adds {path} ({added} lines of data) that the tests read"
    return None


def mine(verdict: YieldVerdict, out_dir: Path, test_command: str | None = None, *,
         checks: list[str] | None = None, state: Path | None = None) -> Path:
    """Build the task folder for one judged session under ``out_dir``; return the folder.

    Raises :class:`MineError` when the session cannot become a task. ``test_command`` overrides
    the command taken from the session (the miner passes a narrowed one).
    """
    s, rs = verdict.session, verdict.repo
    if not s.instruction:
        raise MineError("no instruction")
    if not rs.root or not rs.base_commit:
        raise MineError("no repo state", verdict.detail or "")
    if not Path(rs.root).is_dir():
        raise MineError("no repo state", f"repo {rs.root} is not on this machine")
    if not rs.reference_commit:
        raise MineError("no reference", "the edits were never committed")
    changed = _git(rs.root, "diff", "--name-only", "--no-renames", rs.base_commit, rs.reference_commit).splitlines()
    test_files = tuple(f for f in changed if TEST_FILE.search(f))
    if test_command and is_judged(test_command):
        command, source = test_command, "judge"
    else:
        command, source = (test_command, "narrowed") if test_command else _command(verdict, test_files, state)
    from opentrain.data.instruction_check import strip_answer
    from opentrain.recipes.data.interfaces import test_contract

    asked = strip_answer(_instruction(s)[0], rs.root, rs.base_commit, rs.reference_commit, test_files)
    task = Task(
        task_id=task_id(verdict),
        instruction=asked + test_contract(rs.root, rs.base_commit, rs.reference_commit, test_files, asked),
        repo=rs.root,
        base_commit=rs.base_commit,
        reference_commit=rs.reference_commit,
        test_command=command,
        test_files=test_files,
        family=_family([f for f in changed if f not in test_files]),
        source_session=s.session_id,
        created_at=s.started_at.isoformat(),
        instruction_source="commit" if s.agent == "git" else "session",
    )
    from opentrain.data.instruction_check import check
    from opentrain.data.tier import features, tier

    text, problems = check(task.instruction, rs.root, rs.base_commit, rs.reference_commit, test_files)
    if problems:
        raise MineError("instruction", "; ".join(problems))
    task = dataclasses.replace(task, instruction=text)
    patch = reference_patch(task)
    if not patch.strip():
        raise MineError("patch empty", "the reference changes only test files")
    trivial = exposes_only(patch)
    if trivial:
        raise MineError("answer changes no behaviour", trivial)
    outside = outside_data(rs.root, rs.base_commit, rs.reference_commit, test_files)
    if outside:
        raise MineError("answer needs data from outside the repo", outside)
    shape = features(rs.root, rs.base_commit, rs.reference_commit, test_files)
    task = dataclasses.replace(task, meta={"tier": tier(shape), "features": shape})
    size = answer_size(rs.root, rs.base_commit, rs.reference_commit, test_files)
    from opentrain.data.history import MAX_FILES, MAX_LINES

    if size["lines"] > MAX_LINES or size["files"] > MAX_FILES:
        raise MineError("too big for a short task",
                        f"the answer changes {size['lines']} lines in {size['files']} files "
                        f"(short: at most {MAX_LINES} lines in {MAX_FILES} files)")

    folder = Path(out_dir) / task.task_id
    if folder.exists():
        shutil.rmtree(folder)
    for d in ("environment", "tests/files", "solution"):
        (folder / d).mkdir(parents=True)
    (folder / "task.toml").write_text(task_toml(task))
    (folder / "instruction.md").write_text(task.instruction)
    from opentrain.data import envs

    envs.write(folder / "environment", rs.root, rs.base_commit, snapshot=False, test_command=command)
    deleted = []
    for rel in test_files:
        blob = subprocess.run(["git", "-C", rs.root, "show", f"{rs.reference_commit}:{rel}"], capture_output=True)
        if blob.returncode != 0:
            deleted.append(rel)
            continue
        dest = folder / "tests" / "files" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(blob.stdout)
    _write_settings(folder, task)
    (folder / "tests" / "test.sh").write_text(_test_sh(task, deleted))
    (folder / "solution" / "solution.patch").write_text(patch)
    (folder / "solution" / "solve.sh").write_text(_SOLVE_SH)
    for sh in (folder / "tests" / "test.sh", folder / "solution" / "solve.sh"):
        sh.chmod(0o755)
    meta = {"test_command_source": source, "instruction_source": "commit message" if s.agent == "git" else _instruction(s)[1],
            "session_path": s.path, "agent": s.agent, "verifier": "judge" if source == "judge" else "tests",
            **({"checks": list(checks)} if checks else {}),
            "yield": "verified" if verdict.verified else f"repairable ({verdict.skip})", **task.meta}
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))
    return folder


def _patch(folder: Path) -> str:
    """Certify the exact bytes the task ships, not a fresh diff."""
    return (folder / "solution" / "solution.patch").read_text()


def _rejection(c: Controls) -> tuple[str, str]:
    if c.flaky:
        return "flaky", c.detail
    if c.detail.startswith("environment"):
        return "environment", c.detail
    if c.detail.startswith("patch"):
        return "reference patch does not apply", c.detail
    if not c.reference:
        return "controls failed: reference fails", c.detail
    if c.noop:
        return "controls failed: noop passes", c.detail
    return "controls failed: wrong passes", c.detail


def _evidence(c: Controls, runs: dict[str, Any]) -> str:
    """The end of the output of the run that decided the rejection: the reference when it failed, else
    the control that passed when it should not have. Rejected tasks are never stored, so this is the only
    place the real cause survives (a missing module, a wrong command, an assertion)."""
    key = ("reference" if not c.reference else "reference (repeat)" if c.flaky else "noop" if c.noop is not False
           else "wrong")
    o = runs.get(key)
    return f"[{key}] {o.tail}" if o is not None and getattr(o, "tail", "") else ""


def same_change(v: YieldVerdict, state: Path) -> str | None:
    """The task already made from this change, in either store: same project, base and reference commit."""
    from opentrain.data.tasks import repo_identity

    repo = getattr(v, "repo", None)
    if not repo or not repo.root or not repo.base_commit or not repo.reference_commit:
        return None
    key = (repo_identity(repo.root), repo.base_commit, repo.reference_commit)
    for store in (HeldoutStore(state), Store(state)):
        for t in store:
            if (t.base_commit, t.reference_commit) == key[1:] and repo_identity(t.repo) == key[0]:
                return t.task_id
    return None


def mine_one(v: YieldVerdict, state: Path, timeout: float = 900, *, judged: bool = False,
             checks: list[str] | None = None) -> dict[str, Any]:
    """Build, certify (narrowing once if doing nothing passes) and store one session's task."""
    tid = task_id(v)
    if tid in HeldoutStore(state) or tid in Store(state):
        return {"outcome": "kept", "task_id": tid, "reason": "already in the store"}
    # Ids can change when a worktree vanishes and the session resolves to the main clone; the
    # session cannot, so a session already mined is never mined again under a new id.
    sid = v.session.session_id
    for store in (HeldoutStore(state), Store(state)):
        for existing in store:
            if existing.source_session == sid:
                return {"outcome": "kept", "task_id": existing.task_id, "reason": "session already mined"}
    # The same change from a session and from the repo's history is one task: two would let the date split
    # put one copy in training and the other in held-out.
    if same := same_change(v, state):
        return {"outcome": "kept", "task_id": same, "reason": "the same commit is already a task"}
    with tempfile.TemporaryDirectory(prefix="ot-mine-") as tmp:
        folder = mine(v, Path(tmp), JUDGE if judged else None, checks=checks, state=state)
        task = read_task(folder)
        command = task.test_command
        controls, runs = run_controls(task, _patch(folder), timeout)
        narrowed_from = None
        noop_passed = controls.reference and runs.get("noop") and runs["noop"].kind == "pass"
        # A reference that fails on tests may only be failing tests the change never touched
        # (a suite needing a database, a known-flaky test). The changed test files alone may hold.
        ref_failed = not controls.reference and runs.get("reference") and runs["reference"].kind == "tests"
        if (noop_passed or ref_failed) and not judged:
            narrowed = narrow_command(task.test_command, task.test_files)
            if narrowed and narrowed != task.test_command:
                folder = mine(v, Path(tmp), test_command=narrowed, state=state)
                meta = json.loads((folder / "meta.json").read_text())
                meta["narrowed_from"] = narrowed_from = task.test_command
                (folder / "meta.json").write_text(json.dumps(meta, indent=2))
                controls, runs = run_controls(read_task(folder), _patch(folder), timeout)
                command = narrowed
        deselected: tuple[str, ...] = ()
        ref = runs.get("reference")
        if not controls.reference and ref is not None and ref.kind == "tests" and ref.failed and not judged:
            # Tests already failing with the person's own change (a macOS permission, a missing extra, a test
            # broken at that commit) say nothing about the task. Grade on the rest, as SWE-bench and FrogNano do
            # (fail-to-pass and pass-to-pass tests only); the controls still decide whether the rest can tell
            # the answer from doing nothing.
            deselect = deselect_command(command, ref.failed)
            if deselect:
                folder = mine(v, Path(tmp), test_command=deselect, state=state)
                meta = json.loads((folder / "meta.json").read_text())
                meta["deselected"] = deselected = ref.failed
                if narrowed_from:
                    meta["narrowed_from"] = narrowed_from
                (folder / "meta.json").write_text(json.dumps(meta, indent=2))
                controls, runs = run_controls(read_task(folder), _patch(folder), timeout)
                command = deselect
        row: dict[str, Any] = {"task_id": tid, "controls": controls.detail, "seconds": controls.seconds}
        if controls.fail_to_pass is not None:
            row["fail_to_pass"], row["pass_to_pass"] = len(controls.fail_to_pass), len(controls.pass_to_pass or [])
        if controls.weak:
            row["weak"] = controls.weak
        setup = getattr(runs.get("reference"), "setup", None)
        if setup:  # how the box made the environment: what the container and the eval must reproduce
            meta = json.loads((folder / "meta.json").read_text())
            meta["environment"] = setup
            (folder / "meta.json").write_text(json.dumps(meta, indent=2))
        if narrowed_from:
            row["narrowed_from"] = narrowed_from
        if deselected:
            row["deselected"] = list(deselected)
        try:
            Store(state).add(folder, controls)
        except TaskRejected:
            reason, detail = _rejection(controls)
            return {**row, "outcome": "rejected", "reason": reason, "detail": detail, "command": command,
                    "output": _evidence(controls, runs)}
        return {**row, "outcome": "accepted", "reason": "controls passed"}


def mine_all(verdicts: list[YieldVerdict], state: Path, include_repairable: bool = False,
             timeout: float = 900, say: Any = None, progress: Any = None) -> dict[str, Any]:
    """Mine every eligible session into the store; one row per session with its outcome and reason.

    Sessions the yield judge skipped are recorded with its reason. A session that errors is
    recorded as an error and the rest carry on: one odd repo must not cost the whole batch. ``say`` gets
    one line per session tried; ``progress(done, total)`` is called after each.
    """
    rows: list[dict[str, Any]] = []
    todo = []
    for v in verdicts:
        if v.verified or (include_repairable and v.repairable):
            todo.append(v)
        else:
            base = {"session_id": v.session.session_id, **({"repo": v.repo.root} if v.repo.root else {})}
            rows.append({**base, "outcome": "skipped", "reason": v.skip, "detail": v.detail})
    for k, v in enumerate(todo, 1):
        base = {"session_id": v.session.session_id, **({"repo": v.repo.root} if v.repo.root else {})}
        try:
            row = {**base, **mine_one(v, state, timeout)}
        except MineError as exc:
            row = {**base, "outcome": "rejected", "reason": exc.reason, "detail": exc.detail}
        except Exception as exc:  # noqa: BLE001 - report, never crash the batch
            row = {**base, "outcome": "rejected", "reason": "error", "detail": f"{type(exc).__name__}: {exc}"[:500]}
        rows.append(row)
        if say:
            where = f" in {Path(v.repo.root).name}" if v.repo.root else ""
            say(f"  session {v.session.session_id[:12]}{where}: {row['outcome']} ({row.get('reason', '')})")
        if progress:
            progress(k, len(todo))
    outcomes = Counter(r["outcome"] for r in rows)
    return {
        "verifiers": verifier_counts(rows),
        "sessions": len(rows),
        "accepted": outcomes["accepted"],
        "kept": outcomes["kept"],
        "rejected": outcomes["rejected"],
        "skipped": outcomes["skipped"],
        "reasons": dict(Counter(r["reason"] for r in rows if r["outcome"] in ("rejected", "skipped")).most_common()),
        "rows": rows,
    }


def verifier_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    """How this run's new tasks are graded: per test (with their fail-to-pass and pass-to-pass totals) or by
    exit code; how many are weak (train only) and how many were rejected as flaky."""
    new = [r for r in rows if r.get("outcome") == "accepted"]
    per_test = [r for r in new if "fail_to_pass" in r]
    return {"per_test": len(per_test), "exit_code": len(new) - len(per_test),
            "fail_to_pass": sum(r["fail_to_pass"] for r in per_test),
            "pass_to_pass": sum(r["pass_to_pass"] for r in per_test),
            "weak": sum(1 for r in new if r.get("weak")),
            "flaky": sum(1 for r in rows if r.get("outcome") == "rejected" and r.get("reason") == "flaky")}


def verifier_line(counts: dict[str, int]) -> str:
    """``verifier_counts`` in one line for the mining summary."""
    return (f"verifiers: {counts['per_test']} graded per test (F2P {counts['fail_to_pass']}, "
            f"P2P {counts['pass_to_pass']}), {counts['exit_code']} by exit code; {counts['weak']} weak (train only, "
            f"never sealed); {counts['flaky']} flaky (rejected)")


REJECTIONS = "mining/rejections.jsonl"
"""Every rejected session or commit, with its command and the end of its output, one JSON row each."""
SETTLED = frozenset({"patch empty", "too big for a short task", "controls failed: noop passes",
                     "controls failed: wrong passes"})
"""Rejections that a better environment cannot change: a commit rejected for one of these is not tried
again (``retry`` tries it anyway). Environment and reference failures are always tried again."""


def record_rejections(state: Path, rows: list[dict[str, Any]], source: str) -> Path:
    """Append this run's rejections to ``<state>/mining/rejections.jsonl`` and return its path."""
    from datetime import UTC, datetime

    path = Path(state) / REJECTIONS
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    with path.open("a") as f:
        for r in rows:
            if r.get("outcome") == "rejected":
                f.write(json.dumps({"at": now, "source": source, **r}) + "\n")
    return path


def rejections(state: Path) -> list[dict[str, Any]]:
    from opentrain.kernel.state import read_jsonl

    return read_jsonl(Path(state) / REJECTIONS, tolerant=True)


def settled_commits(state: Path) -> set[str]:
    """Commits (first 12 characters) whose latest rejection was one an environment fix cannot change."""
    latest: dict[str, str] = {}
    for r in rejections(state):
        if r.get("commit"):
            latest[r["commit"][:12]] = r.get("reason", "")
    return {c for c, why in latest.items() if why in SETTLED}


def report(rows: list[dict[str, Any]], samples: int = 2, tail: int = 600) -> dict[str, Any]:
    """Rejections grouped by repo and reason, each reason with a few examples and the end of their output:
    what the agent reads to decide what to fix first (a missing tool, a wrong command, a flaky test)."""
    groups: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for r in rows:
        if r.get("outcome") != "rejected":
            continue
        repo = Path(r.get("repo") or "sessions").name
        groups.setdefault(repo, {}).setdefault(r.get("reason", "?"), []).append(r)
    out: dict[str, Any] = {}
    for repo, reasons in groups.items():
        out[repo] = {}
        for why, rs in sorted(reasons.items(), key=lambda kv: -len(kv[1])):
            out[repo][why] = {"count": len(rs), "examples": [
                {k: v for k, v in {"commit": x.get("commit"), "session_id": x.get("session_id"),
                                   "command": x.get("command"), "detail": (x.get("detail") or "")[:500],
                                   "output": (x.get("output") or "")[-tail:]}.items() if v}
                for x in rs[:samples]]}
    return out

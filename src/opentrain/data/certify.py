"""Verifier controls (skill ``data/mine``): prove a task's verifier before anyone trusts it.

A verifier is only worth something if it tells right from wrong. Each task is run three ways
against answers whose outcome is known in advance:

    reference   the recorded answer                          must pass
    noop        no change at all                             must fail
    wrong       the reference with its biggest part withheld must fail (when there is one to try)

"Fail" has to mean *the tests failed*. A command that cannot start (interpreter or module
missing, command not found, nothing collected, timeout) fails for every answer, so it says
nothing about the answer. Such a run is classed ``environment`` and never counts as a good
noop or wrong failure; a reference that fails that way is reported with a detail starting
``environment:``, so the miner can say the machine, not the task, is the problem.

The known-wrong answer is chosen mechanically, from the reference patch alone:

* if the patch touches more than one file, withhold the largest code file's change (docs and
  lockfiles are never chosen: dropping them should not change a test outcome);
* else, if that one file has several hunks, withhold its largest hunk;
* else there is no answer distinct from the noop, and ``wrong`` stays None.

If withholding the biggest part of the answer still passes, the tests do not check the answer.

For pytest (SWE-bench style) each run's per-test outcomes are read too, and the controls record
``fail_to_pass`` (fail with no change, pass with the reference) and ``pass_to_pass`` (pass with both); an
answer is then graded on those tests (``workspace.run_tests``). A task needs at least one fail-to-pass test
that fails on behaviour (an assertion) with no change; when the noop only fails to import or collect the tests
(a name they import does not exist yet), the verifier is ``weak``: the task may train, never be sealed. Other
test runners keep the exit-code controls, and the detail says so.

The reference runs ``REFERENCE_RUNS`` times (in fresh boxes); runs that disagree reject the task as ``flaky``.
A run that fails for the environment says what is missing and the command that would supply it
(``env_hint``).

``lint`` reruns the controls on every stored task. Environments drift (a dependency upgrade, a
deleted clone), so the evaluator reruns it before every evaluation rather than trusting
controls recorded weeks ago.
"""

from __future__ import annotations

import dataclasses
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from opentrain.data.tasks import Controls, HeldoutStore, Store, Task, read_task, write_controls
from opentrain.data.workspace import Verdict, is_pytest, missing_tests, reference_patch, verify

DOC_FILE = re.compile(r"(^|/)(docs?|doc)/|\.(md|rst|txt|adoc)$|(^|/)(CHANGELOG|LICENSE|README)[^/]*$", re.I)
LOCK_FILE = re.compile(r"(\.lock|-lock\.(json|yaml)|\.lockb)$|(^|/)go\.sum$")

# Both the exception form (``ModuleNotFoundError: No module named 'x'``) and the interpreter's own
# (``/usr/bin/python3: No module named pytest``, printed by ``python -m pytest`` without pytest).
_NO_MODULE = re.compile(r"No module named '?([\w.]+)'?")
_NODE_MODULE = re.compile(r"Cannot find module '([^']+)'")
_ENV_PATTERNS = (
    # Only messages from the shell or the test runner itself: a test may legitimately fail with
    # "No such file or directory" or "Permission denied" from the code under test.
    (re.compile(r"command not found|^(/bin/)?(ba|z|da)?sh: .*(No such file or directory|not found)$"
                r"|can't open file .*No such file or directory", re.M), "command not found"),
    (re.compile(r"npm (ERR!|error) Missing script", re.I), "npm script missing"),
    (re.compile(r"error: Failed to spawn: |error: No virtual environment found|"
                r"^error: (No interpreter found|Distribution not found)", re.M), "uv could not start the command"),
    (re.compile(r"(Poetry could not find a pyproject\.toml|Command not found: \S+$)", re.M), "poetry command missing"),
    (re.compile(r"\w+: error: unrecognized arguments:"), "test runner plugin missing (unrecognized arguments)"),
    (re.compile(r"fixture '(mocker|benchmark|httpx_mock|requests_mock|freezer|snapshot|event_loop|aiohttp_client)'"
                r" not found"), "pytest plugin missing (fixture not found)"),
    (re.compile(r"async def functions are not natively supported"), "pytest plugin missing (async)"),
    (re.compile(r"(error: )?externally-managed-environment"), "python environment not installable"),
    (re.compile(r"sqlite3\.OperationalError: unable to open database file"),
     "a test could not open its sqlite file (a path outside the box, or a folder that does not exist)"),
    (re.compile(r"could not connect to server|Connection refused|connection to server at \S+ .*failed"
                r"|Is the server running|(?<!sqlite3\.)\bOperationalError\b|(Postgres|PostgreSQL|MySQL|Redis) is required"),
     "a service the tests need is not running (database, cache)"),
    (re.compile(r"ERROR: file or directory not found|ERROR: usage:"), "test command usage error"),
    (re.compile(r"\bno tests ran\b"), "no tests ran"),
    (re.compile(r"go: cannot find main module|go: go\.mod file not found|no required module provides"),
     "go module missing"),
    (re.compile(r"error: no such (sub)?command|could not find `Cargo\.toml`"), "cargo command missing"),
)


@dataclass(frozen=True)
class Outcome:
    """What one control run showed."""

    kind: str
    """``pass``, ``tests`` (the tests ran and failed), ``environment`` or ``patch`` (did not apply)."""
    why: str
    seconds: float
    tail: str = ""
    """The last part of the run's output: kept so a rejection says what actually happened."""
    failed: tuple[str, ...] = ()
    """pytest node ids that failed or errored (from its summary lines), so a test already failing with the
    reference can be left out of grading (``mine.mine_one``)."""
    tests: dict[str, str] | None = None
    """Per-test outcomes (pytest), see ``workspace.pytest_outcomes``."""
    setup: dict[str, str] = dataclasses.field(default_factory=dict)
    """What the box did to its environment (``workspace.prepare_env``)."""
    exit_code: int | None = None


def _repo_names(task: Task) -> set[str]:
    """Every path component (``.py`` dropped) in the reference tree: what the repo itself provides."""
    out = subprocess.run(["git", "-C", task.repo, "ls-tree", "-r", "--name-only", task.reference_commit],
                         capture_output=True, text=True)
    names: set[str] = set()
    for line in out.stdout.splitlines():
        for part in line.split("/"):
            names.add(part.removesuffix(".py"))
    return names


TAIL = 1500
"""Characters of output kept on each outcome (the end of the run, where the error is)."""


_SKIPPED = re.compile(r"^SKIPPED \[\d+\] [^:\s]+:\d+: (.+)$", re.M)
_PYTEST_FAILED = re.compile(r"^(?:FAILED|ERROR) (\S+?::\S.*?)(?: - .*)?$", re.M)


def failed_tests(output: str) -> tuple[str, ...]:
    """The pytest node ids its short summary lists as failed or errored, in order."""
    return tuple(dict.fromkeys(m.group(1).strip() for m in _PYTEST_FAILED.finditer(output or "")))


def classify(v: Verdict, repo_names: set[str]) -> Outcome:
    """Tell "the tests failed" from "the tests could not run"; keeps the output's tail on the outcome."""
    o = _classify(v, repo_names)
    return Outcome(o.kind, o.why, o.seconds, (v.output or "")[-TAIL:], failed_tests(v.output or ""), v.tests,
                   dict(v.setup), v.exit_code)


def _classify(v: Verdict, repo_names: set[str]) -> Outcome:
    """Tell "the tests failed" from "the tests could not run".

    A missing module counts as the environment's fault only when the repo does not provide it:
    a test importing a module the reference adds fails at base for the right reason.
    """
    if v.passed:
        return Outcome("pass", "passed", v.seconds)
    if v.timed_out:
        return Outcome("environment", "hangs: timed out", v.seconds)
    if v.over_memory:
        from opentrain.data.workspace import MEMORY_MB
        return Outcome("environment", f"uses too much memory: over {MEMORY_MB} MB", v.seconds)
    if v.exit_code is None:
        first = v.output.strip().splitlines()[0] if v.output.strip() else "patch failed"
        return Outcome("patch", f"patch does not apply: {first.removeprefix('patch does not apply: ')}", v.seconds)
    if v.exit_code == 5:
        # pytest's "no tests collected": every test skipped here (GPU, a service, an API key) or none found
        skip = _SKIPPED.search(v.output or "")
        why = f"all skipped: {skip.group(1).strip()[:200]}" if skip else "all skipped or none collected"
        return Outcome("environment", f"no tests ran here ({why})", v.seconds)
    if v.exit_code in (126, 127):
        return Outcome("environment", f"exit {v.exit_code}: command not found or not executable", v.seconds)
    for m in _NO_MODULE.finditer(v.output):
        if m.group(1).split(".")[0] not in repo_names:
            return Outcome("environment", f"missing module {m.group(1)!r}", v.seconds)
    for m in _NODE_MODULE.finditer(v.output):
        if not m.group(1).startswith("."):
            return Outcome("environment", f"missing node module {m.group(1)!r}", v.seconds)
    for pattern, why in _ENV_PATTERNS:
        if pattern.search(v.output):
            return Outcome("environment", why, v.seconds)
    return Outcome("tests", f"tests failed (exit {v.exit_code})", v.seconds)


@dataclass
class _Section:
    path: str
    header: list[str]
    hunks: list[list[str]]
    binary: bool

    def text(self, drop: int | None = None) -> str:
        lines = self.header + [ln for i, h in enumerate(self.hunks) if i != drop for ln in h]
        return "".join(lines)

    def size(self, hunk: list[str] | None = None) -> int:
        lines = hunk if hunk is not None else [ln for h in self.hunks for ln in h]
        return sum(1 for ln in lines if ln[:1] in "+-" and not ln.startswith(("+++", "---")))


def _sections(patch: str) -> list[_Section]:
    out: list[_Section] = []
    for line in patch.splitlines(keepends=True):
        if line.startswith("diff --git "):
            path = line.rstrip("\n").split(" b/", 1)[-1]
            out.append(_Section(path, [line], [], False))
        elif not out:
            continue
        elif line.startswith("@@"):
            out[-1].hunks.append([line])
        elif out[-1].hunks:
            out[-1].hunks[-1].append(line)
        else:
            out[-1].header.append(line)
            if line.startswith(("GIT binary patch", "Binary files")):
                out[-1].binary = True
    return out


def known_wrong(patch: str) -> tuple[str, str] | None:
    """A partial answer that should fail, and what was withheld; None when there is none distinct
    from doing nothing. See the module docstring for the rule."""
    secs = _sections(patch)
    code = [s for s in secs if not s.binary and s.hunks and not DOC_FILE.search(s.path)
            and not LOCK_FILE.search(s.path)]
    if not code:
        return None
    biggest = max(code, key=lambda s: s.size())
    if len(secs) > 1:
        return "".join(s.text() for s in secs if s is not biggest), f"withheld {biggest.path}"
    if len(biggest.hunks) > 1:
        i = max(range(len(biggest.hunks)), key=lambda k: biggest.size(biggest.hunks[k]))
        return biggest.text(drop=i), f"withheld hunk {i + 1} of {biggest.path}"
    return None


REFERENCE_RUNS = 3
"""Times the reference runs (each in a fresh box) before a task is accepted; any disagreement is ``flaky``.
Tests take seconds, so two more runs are cheap next to a task that grades at random."""


def run_controls(task: Task, patch: str | None = None, timeout: float = 900,
                 runs_of_reference: int = REFERENCE_RUNS) -> tuple[Controls, dict[str, Outcome]]:
    """Run the controls; return them with each run's outcome (the miner uses the outcomes to
    decide whether narrowing the test command is worth a try)."""
    start = time.monotonic()
    patch = reference_patch(task) if patch is None else patch
    # The controls decide the grading tests, so they run on raw outcomes (exit code and per-test), never on
    # tests recorded earlier (a stored task being linted).
    task = dataclasses.replace(task, fail_to_pass=(), pass_to_pass=())
    names = _repo_names(task)
    runs: dict[str, Outcome] = {}

    def took() -> float:
        return round(time.monotonic() - start, 2)

    runs["reference"] = ref = classify(verify(task, patch, timeout), names)
    if ref.kind != "pass":
        prefix = {"environment": "environment: ", "patch": "patch: "}.get(ref.kind, "")
        detail = f"{prefix}reference {ref.why}; noop and wrong not run" + _fix(task, ref)
        return Controls(False, None, None, took(), detail), runs

    runs["noop"] = noop = classify(verify(task, "", timeout), names)
    parts = [f"reference passed ({ref.seconds}s)"]
    if noop.kind == "environment":
        # Inconclusive: a failure that every answer would get proves nothing about the verifier.
        detail = f"environment: noop {noop.why} while the reference passed; wrong not run" + _fix(task, noop)
        return Controls(True, None, None, took(), detail), runs
    parts.append(f"noop {noop.why} ({noop.seconds}s)")
    if noop.kind == "pass":
        return Controls(True, True, None, took(), "; ".join(parts)), runs

    f2p, p2p, weak, note = split_tests(task, ref, noop)
    parts.append(note)

    wrong_flag: bool | None = None
    alt = known_wrong(patch)
    if alt is None:
        parts.append("wrong: none distinct from noop")
    else:
        runs["wrong"] = w = classify(verify(task, alt[0], timeout), names)
        if w.kind in ("pass", "tests"):
            # graded the way an answer is: on the fail-to-pass and pass-to-pass tests when they are recorded
            wrong_flag = not missing_tests(w.tests, tuple(f2p), tuple(p2p or ())) if f2p else w.kind == "pass"
            parts.append(f"wrong ({alt[1]}) {'passed' if wrong_flag else w.why} ({w.seconds}s)")
        else:
            parts.append(f"wrong ({alt[1]}) inconclusive: {w.why}")

    flaky = ""
    if wrong_flag is not True:
        for i in range(2, runs_of_reference + 1):
            again = classify(verify(task, patch, timeout), names)
            flaky = _disagree(ref, again, i, runs_of_reference)
            if flaky:
                runs["reference (repeat)"] = again
                parts.append(f"flaky: {flaky}")
                break
        else:
            if runs_of_reference > 1:
                parts[0] = f"reference passed {runs_of_reference} of {runs_of_reference} runs ({ref.seconds}s)"
    if weak:
        parts.append(f"weak: {weak}")
    return Controls(True, False, wrong_flag, took(), "; ".join(parts), f2p, p2p, weak, flaky), runs


def _passed(o: Outcome) -> set[str]:
    return {t for t, v in (o.tests or {}).items() if v == "passed"}


def _disagree(first: Outcome, again: Outcome, i: int, n: int) -> str:
    """Why run ``i`` of the reference differs from the first, or "" when it agrees."""
    if again.kind != "pass":
        return f"the reference passed on run 1 but on run {i} of {n} {again.why}"
    if first.tests is not None and _passed(first) != _passed(again):
        changed = sorted(_passed(first) ^ _passed(again))
        return f"on run {i} of {n} these tests changed outcome: {', '.join(changed[:5])}"
    return ""


def split_tests(task: Task, ref: Outcome, noop: Outcome) -> tuple[list[str] | None, list[str] | None, str, str]:
    """(fail_to_pass, pass_to_pass, weak reason, a note for the detail) from the reference and noop runs.
    Both lists are None when there are no per-test outcomes to read (not pytest, or no summary)."""
    if not is_pytest(task.test_command):
        return None, None, "", "per-test outcomes: not a pytest command, graded by exit code"
    passed = [t for t, v in (ref.tests or {}).items() if v == "passed"]
    if not passed:
        return None, None, "", "per-test outcomes: pytest listed no passing tests, graded by exit code"
    at_noop = noop.tests or {}
    f2p = [t for t in passed if at_noop.get(t) != "passed"]
    p2p = [t for t in passed if at_noop.get(t) == "passed"]
    if not f2p:
        weak = f"no test fails with no change and passes with the reference (the noop failed with exit {noop.exit_code})"
        return None, None, weak, f"F2P 0, P2P {len(p2p)}, graded by exit code"
    behaviour = [t for t in f2p if at_noop.get(t) == "failed"]
    note = f"F2P {len(f2p)} ({len(behaviour)} fail on an assertion with no change), P2P {len(p2p)}"
    if behaviour:
        return f2p, p2p, "", note
    if noop.exit_code == 2 or any("::" not in t for t, v in at_noop.items() if v == "error"):
        weak = ("with no change the test files fail to import or collect (exit 2): the tests check that a "
                "name exists, not what it does")
    else:
        weak = "with no change the fail-to-pass tests only error (setup or import), never fail an assertion"
    return f2p, p2p, weak, note


def _fix(task: Task, o: Outcome) -> str:
    hint = env_hint(task, o)
    return f". To fix: {hint}" if hint else ""


_COMPOSE = re.compile(r"(^|/)(docker-)?compose[\w.-]*\.ya?ml$")
_SERVICE = re.compile(r"postgres|pg|db|database|mysql|mariadb|redis|mongo|valkey|rabbit|kafka|elastic", re.I)


def env_hint(task: Task, o: Outcome) -> str:
    """The missing piece behind an ``environment`` outcome and the command that supplies it, when it can be
    told from the repo and the run; "" otherwise. Setup steps that failed in the box come first."""
    folder = _project_dir(task)
    hints = [f"{d}: {msg}" for d, msg in o.setup.items() if "failed" in msg]
    m = re.match(r"missing module '([\w.]+)'", o.why)
    if m:
        hints.append(_module_hint(task, m.group(1), folder))
    elif o.why.startswith("a service the tests need"):
        hints.append(_service_hint(task))
    elif o.why.startswith("a test could not open its sqlite file"):
        hints.append("point the tests' database path inside the repo or a temp folder (the box may not write "
                     "elsewhere), or set the repo's test command with repo_env")
    elif "plugin missing" in o.why:
        hints.append(f"add the pytest plugin to the project's test dependencies and sync its venv "
                     f"(`cd {_where(task, folder)} && uv sync --frozen`, or `uv pip install --python .venv/bin/python "
                     f"<plugin>`)")
    return "; ".join(h for h in hints if h)


def _where(task: Task, folder: str) -> str:
    return task.repo if folder == "." else f"{task.repo}/{folder}"


def _project_dir(task: Task) -> str:
    from opentrain.data.envs import project_dir

    return project_dir(task.test_command) or "."


def _show(task: Task, path: str) -> str:
    out = subprocess.run(["git", "-C", task.repo, "show", f"{task.reference_commit}:{path}"],
                         capture_output=True, text=True)
    return out.stdout if out.returncode == 0 else ""


def _dist(spec: str) -> str:
    return re.split(r"[<>=!~;\[\s@]", str(spec).strip(), maxsplit=1)[0].lower().replace("-", "_").replace(".", "_")


def _module_hint(task: Task, module: str, folder: str) -> str:
    """Where the project declares a missing module, and how to install it."""
    import tomllib

    top = module.split(".")[0].lower()
    pre = "" if folder == "." else f"{folder}/"
    where = _where(task, folder)
    try:
        doc = tomllib.loads(_show(task, f"{pre}pyproject.toml") or "")
    except ValueError:
        doc = {}
    proj = doc.get("project") or {}
    names = lambda deps: {_dist(d) for d in deps if isinstance(d, str)}  # noqa: E731
    for extra, deps in (proj.get("optional-dependencies") or {}).items():
        if top in names(deps):
            return (f"`{module}` is in the project's extra '{extra}', which the box does not install: run the tests "
                    f"with it (repo_env runner `uv run --extra {extra} pytest` for {task.repo}), or install it into the "
                    f"repo's venv: `cd {where} && uv pip install --python .venv/bin/python -e '.[{extra}]'`")
    for group, deps in (doc.get("dependency-groups") or {}).items():
        if top in names(deps):
            return (f"`{module}` is in the dependency group '{group}': `cd {where} && uv sync --frozen --group {group}`, "
                    f"or set the repo's runner with repo_env to `uv run --group {group} pytest`")
    if top in names(proj.get("dependencies") or []):
        return (f"`{module}` is a declared dependency the environment lacks: `cd {where} && uv sync --frozen` (or "
                f"`uv pip install --python .venv/bin/python -e .`), then mine again")
    return (f"no manifest at the commit declares `{module}`: install it into the repo's venv "
            f"(`cd {where} && uv pip install --python .venv/bin/python {module}`) and mine again")


def _service_hint(task: Task) -> str:
    """The compose service that provides the database or cache the tests need, and how to start it."""
    files = subprocess.run(["git", "-C", task.repo, "ls-tree", "-r", "--name-only", task.reference_commit],
                           capture_output=True, text=True).stdout.splitlines()
    for f in sorted((f for f in files if _COMPOSE.search(f)), key=lambda f: (f.count("/"), "prod" in f, f)):
        text = _show(task, f)
        block = re.search(r"^services:\s*\n((?:[ \t]+.*\n?|\s*\n)*)", text, re.M)
        services = re.findall(r"^[ \t]{2}([\w.-]+):", block.group(1), re.M) if block else []
        wanted = [x for x in services if _SERVICE.search(x)]
        if wanted:
            return (f"start it with `cd {task.repo} && docker compose -f {f} up -d {' '.join(wanted)}`, then mine "
                    f"again (the tests run with CI=1, so tests that skip without it on your machine fail here)")
    return ("start the database or cache the tests need and make its address reachable the way the tests read it "
            "(no compose file in the repo names one), then mine again")


def _load(task_or_folder: Task | Path | str) -> tuple[Task, str | None]:
    if isinstance(task_or_folder, Task):
        return task_or_folder, None
    folder = Path(task_or_folder)
    sol = folder / "solution" / "solution.patch"
    return read_task(folder), sol.read_text() if sol.is_file() else None


def certify(task_or_folder: Task | Path | str, timeout: float = 900) -> Controls:
    """Run the verifier controls on a task (or a task folder, using the exact patch it ships)."""
    task, patch = _load(task_or_folder)
    return run_controls(task, patch, timeout)[0]


def lint(state: Path, timeout: float = 900, *, only_heldout: bool = False) -> dict[str, Any]:
    """Re-run the controls on every stored task and list the verifiers that no longer hold.

    Nothing is moved: a broken verifier is reported, and fixing it (or dropping the task) is a decision.
    Controls that still hold are stored again (``controls.json``, ``tests/expected.json`` and ``tests/test.sh``),
    so a task from before per-test grading gets its fail-to-pass and pass-to-pass tests and its weak flag. For
    held-out tasks only the id and the reason are reported, never test output, so the report is safe to show
    the trainer.
    """
    from opentrain.data.mine import refresh_test_sh

    start = time.monotonic()
    rows: list[dict[str, Any]] = []
    stores = (HeldoutStore(state),) if only_heldout else (Store(state), HeldoutStore(state))
    for store in stores:
        for tid in store.ids():
            weak = ""
            try:
                folder = store.folder(tid)
                c = certify(folder, timeout)
                ok, reason, detail, weak = c.valid, c.reason(), c.detail, c.weak
                if c.flaky:
                    reason = "flaky"
                elif detail.startswith("environment"):
                    reason = "environment"
                if ok and (folder / "controls.json").exists():
                    write_controls(folder, c)
                    refresh_test_sh(folder)
            except Exception as exc:  # noqa: BLE001 - a broken task must not stop the lint of the rest
                ok, reason, detail = False, "error", f"{type(exc).__name__}: {exc}"
            row = {"task_id": tid, "store": store.subdir, "ok": ok, "reason": reason}
            if weak:
                row["weak"] = True
            if store.subdir != HeldoutStore.subdir:
                row["detail"] = detail
            rows.append(row)
    broken = [r for r in rows if not r["ok"]]
    weak_rows = [{"task_id": r["task_id"], "store": r["store"]} for r in rows if r.get("weak")]
    return {"checked": len(rows), "ok": len(rows) - len(broken), "broken": broken, "weak": weak_rows,
            "seconds": round(time.monotonic() - start, 2)}

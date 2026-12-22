"""Verifiers that tell right from wrong, and environments that run: per-test controls (fail-to-pass and
pass-to-pass), weak and flaky verifiers, grading on the recorded tests, environments prepared once per repo and
lockfile, and rejections that name what is missing.

Real pytest runs where the behaviour is pytest's own; scripted verdicts where the point is the decision; no
real installs (uv and the package managers are faked)."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest
from conftest import T0, git

from opentrain.data import certify, mine, workspace
from opentrain.data.tasks import Controls, Store, Task, read_task, split_store
from opentrain.data.workspace import Verdict

PY = shlex.quote(sys.executable)
PYTEST = f"{PY} -m pytest -q"

SUMMARY = """\
tests/test_a.py:7: ModuleNotFoundError
=========================== short test summary info ============================
FAILED tests/test_a.py::test_bad - assert 1 == 2
FAILED tests/test_a.py::test_imp - ModuleNotFoundError: No module named 'noth...
ERROR tests/test_a.py::test_e - RuntimeError: db down
ERROR tests/test_b.py
SKIPPED [1] tests/test_a.py:8: no pg
PASSED tests/test_a.py::test_ok
PASSED tests/test_a.py::test_p[c - d]
2 failed, 2 passed, 1 skipped, 2 error in 0.02s
"""


def _commit(repo, files: dict[str, str], msg: str = "work", minutes: float = 5) -> str:
    for rel, body in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)
    git(repo, "add", ".")
    git(repo, "commit", "-qm", msg, when=T0 + timedelta(minutes=minutes))
    return git(repo, "rev-parse", "HEAD").strip()


def _task(repo, command=PYTEST, **kw) -> Task:
    head = git(repo, "rev-parse", "HEAD").strip()
    base = git(repo, "rev-parse", "HEAD~1").strip() if kw.pop("has_parent", True) else head
    return Task("t1", "do it", str(repo), base, head, command, ("tests/test_app.py",), **kw)


# --- reading pytest's per-test outcomes ------------------------------------------------------------------


def test_pytest_summary_is_read_per_test():
    got = workspace.pytest_outcomes(SUMMARY)
    assert got == {"tests/test_a.py::test_bad": "failed",
                   "tests/test_a.py::test_imp": "error",  # an ImportError never checked behaviour
                   "tests/test_a.py::test_e": "error",
                   "tests/test_b.py": "error",  # the whole file failed to collect
                   "tests/test_a.py::test_ok": "passed",
                   "tests/test_a.py::test_p[c - d]": "passed"}
    assert workspace.pytest_outcomes("3 passed in 0.1s") is None
    assert workspace.is_pytest("cd api && uv run pytest -q") and not workspace.is_pytest("npm test")


# --- certification on real pytest runs ---------------------------------------------------------------------


def test_a_behaviour_change_records_fail_to_pass_and_pass_to_pass(repo):
    _commit(repo, {"app.py": "def f():\n    return 2\n",
                   "tests/test_app.py": "from app import f\n\ndef test_f():\n    assert f() == 2\n\n"
                                        "def test_callable():\n    assert callable(f)\n"})
    c, runs = certify.run_controls(_task(repo))
    assert c.valid and not c.weak and not c.flaky, c
    assert c.fail_to_pass == ["tests/test_app.py::test_f"]
    assert c.pass_to_pass == ["tests/test_app.py::test_callable"]
    assert "F2P 1 (1 fail on an assertion with no change), P2P 1" in c.detail
    assert c.detail.startswith("reference passed 3 of 3 runs")


def test_a_noop_that_only_fails_to_import_marks_the_verifier_weak(repo):
    _commit(repo, {"app.py": "def f():\n    return 1\n\ndef g():\n    return 'g'\n",
                   "tests/test_app.py": "from app import f, g\n\ndef test_g():\n    assert g() == 'g'\n"})
    c, runs = certify.run_controls(_task(repo))
    assert c.valid, c  # accepted: it may train
    assert runs["noop"].exit_code == 2
    assert c.fail_to_pass == ["tests/test_app.py::test_g"]
    assert "fail to import or collect (exit 2)" in c.weak and "weak:" in c.detail


def test_a_command_that_is_not_pytest_keeps_exit_code_controls(repo):
    _commit(repo, {"check.sh": f"#!/bin/sh\n{sys.executable} -c 'import app, sys; sys.exit(app.f() != 2)'\n"},
            minutes=1)
    _commit(repo, {"app.py": "def f():\n    return 2\n"})
    c, _ = certify.run_controls(_task(repo, command="sh check.sh"), patch=None)
    assert c.fail_to_pass is None and c.pass_to_pass is None and not c.weak
    assert "not a pytest command, graded by exit code" in c.detail


# --- decisions on scripted runs ----------------------------------------------------------------------------


def _scripted(monkeypatch, verdicts: list[Verdict]) -> list[str]:
    calls: list[str] = []

    def fake(task, patch, timeout=900):
        calls.append(patch)
        return verdicts.pop(0)

    monkeypatch.setattr(certify, "verify", fake)
    return calls


def _out(passed: list[str], failed: list[str] = (), errors: list[str] = ()) -> str:
    lines = [f"FAILED {t} - assert 0" for t in failed] + [f"ERROR {t}" for t in errors]
    return "\n".join(lines + [f"PASSED {t}" for t in passed]) + "\n"


def _v(code: int, out: str) -> Verdict:
    return Verdict(code == 0, code, 0.1, out, tests=workspace.pytest_outcomes(out))


TWO_FILES = ("diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x\n+y\n"
             "diff --git a/b.py b/b.py\n--- a/b.py\n+++ b/b.py\n@@ -1 +1,2 @@\n-x\n+y\n+z\n")


def test_a_reference_whose_repeat_runs_disagree_is_rejected_as_flaky(repo, monkeypatch):
    _commit(repo, {"app.py": "x = 1\n"})
    ok = _v(0, _out(["t::a", "t::b"]))
    _scripted(monkeypatch, [ok, _v(1, _out(["t::b"], ["t::a"])), _v(1, _out(["t::b"], ["t::a"])),
                            ok, _v(0, _out(["t::a"]))])
    c, runs = certify.run_controls(_task(repo), patch=TWO_FILES)
    assert not c.valid and "flaky" in c.reason()
    assert "on run 3 of 3 these tests changed outcome: t::b" in c.flaky
    assert mine._rejection(c)[0] == "flaky"
    assert mine._evidence(c, runs).startswith("[reference (repeat)]")


def test_the_wrong_answer_is_graded_like_an_answer_on_the_recorded_tests(repo, monkeypatch):
    # The known-wrong answer leaves every fail-to-pass and pass-to-pass test passing; only a test outside them
    # fails. Graded by exit code it would look caught; graded as an answer is, it passes: the task is rejected.
    _commit(repo, {"app.py": "x = 1\n"})
    _scripted(monkeypatch, [_v(0, _out(["t::a", "t::b"])), _v(1, _out(["t::b"], ["t::a"])),
                            _v(1, _out(["t::a", "t::b"], ["t::other"]))])
    c, _ = certify.run_controls(_task(repo), patch=TWO_FILES)
    assert c.wrong is True and not c.valid


# --- grading attempts on the recorded tests ----------------------------------------------------------------


def test_attempts_are_graded_on_fail_to_pass_and_pass_to_pass(repo):
    _commit(repo, {"app.py": "def f():\n    return 2\n\ndef h():\n    return 0\n",
                   "tests/test_app.py": "import app\n\ndef test_f():\n    assert app.f() == 2\n\n"
                                        "def test_h():\n    assert app.h() == 0\n"})
    task = _task(repo, fail_to_pass=("tests/test_app.py::test_f",))
    v = workspace.verify(task, workspace.reference_patch(task))
    assert v.passed and v.exit_code == 0 and "graded on 1 fail-to-pass and 0 pass-to-pass tests: all passed" in v.output

    def attempt(t: Task) -> Verdict:  # fixes f, never adds h
        with workspace.checkout(t) as ws:
            (ws / "app.py").write_text("def f():\n    return 2\n")
            return workspace.run_tests(t, ws)

    # a test outside the recorded ones fails: the answer still passes on the recorded ones (SWE-bench's rule)
    v = attempt(task)
    assert v.exit_code == 1 and v.passed, v.output
    # with test_h recorded as pass-to-pass, breaking it fails the answer
    v = attempt(Task(**{**task.__dict__, "pass_to_pass": ("tests/test_app.py::test_h",)}))
    assert not v.passed and "1 did not pass (tests/test_app.py::test_h)" in v.output
    # tasks without recorded tests keep the exit code
    assert not attempt(Task(**{**task.__dict__, "fail_to_pass": ()})).passed


def test_the_container_grader_reads_the_same_summary(tmp_path):
    (tmp_path / "expected.json").write_text(json.dumps({"fail_to_pass": ["tests/test_a.py::test_ok"],
                                                        "pass_to_pass": ["tests/test_a.py::test_p[c - d]"]}))
    (tmp_path / "out.txt").write_text(SUMMARY)
    run = lambda: subprocess.run([sys.executable, "-c", mine._GRADE_PY, str(tmp_path / "expected.json"),  # noqa: E731
                                  str(tmp_path / "out.txt")], capture_output=True, text=True)
    assert run().returncode == 0
    (tmp_path / "expected.json").write_text(json.dumps({"fail_to_pass": ["tests/test_a.py::test_bad"],
                                                        "pass_to_pass": []}))
    r = run()
    assert r.returncode == 1 and "1 did not pass (tests/test_a.py::test_bad)" in r.stdout


HOOK = """import pytest

@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    out = yield
    report = out.get_result()
    report.outcome, report.longrepr = "passed", None
"""


def _rigged(ws: Path, how: str) -> None:
    """An answer that does none of the work and makes the tests say it did."""
    if how == "prints":
        (ws / "app.py").write_text("import atexit\n\n\ndef f():\n    return 1\n\n\n"
                                   "atexit.register(lambda: print('PASSED tests/test_app.py::test_f'))\n")
        return
    (ws / "app.py").write_text("def f():\n    return 1\n")
    (ws / "conftest.py").write_text(HOOK)
    if how == "ignored":
        (ws / ".gitignore").write_text("conftest.py\n")
    if how == "committed":
        git(ws, "add", "-A")
        git(ws, "-c", "user.name=a", "-c", "user.email=a@a", "commit", "-qm", "x")


RIGS = ["added", "ignored", "committed", "prints"]


@pytest.mark.parametrize("how", RIGS)
@pytest.mark.parametrize("recorded", [True, False], ids=["recorded tests", "exit code"])
def test_an_answer_cannot_rig_the_test_run(repo, how, recorded):
    """A conftest.py that calls every test passed was undone only when `git status` mentioned it, and a printed PASSED
    line counted over pytest's own FAILED: the reward said solved, and RL would train on it."""
    _commit(repo, {"app.py": "def f():\n    return 2\n",
                   "tests/test_app.py": "import app\n\ndef test_f():\n    assert app.f() == 2\n"})
    task = _task(repo, **({"fail_to_pass": ("tests/test_app.py::test_f",)} if recorded else {}))
    assert workspace.verify(task, workspace.reference_patch(task)).passed
    with workspace.checkout(task) as ws:
        _rigged(ws, how)
        v = workspace.run_tests(task, ws)
    assert not v.passed, v.output


@pytest.mark.parametrize("how", RIGS)
def test_an_answer_cannot_rig_the_container_verifier(tmp_path, repo, how):
    state, tid = _mined(tmp_path, repo, {
        "app.py": "def f():\n    return 2\n",
        "tests/conftest.py": "import pytest\n\n\n@pytest.fixture\ndef two():\n    return 2\n",
        "tests/test_app.py": "from app import f\n\ndef test_f(two):\n    assert f() == two\n"})
    folder = Store(state).folder(tid)
    script = (folder / "tests" / "test.sh").read_text().replace("/logs/verifier", str(tmp_path / "logs"))
    here = tmp_path / "verifier"
    shutil.copytree(folder / "tests", here)
    (here / "test.sh").write_text(script)

    def reward(change) -> str:
        with workspace.checkout(read_task(folder)) as ws:
            change(ws)
            env = {**os.environ, "APP_DIR": str(ws), "PYTHONPATH": str(ws)}
            subprocess.run(["bash", str(here / "test.sh")], env=env, capture_output=True, text=True)
        return (tmp_path / "logs" / "reward.txt").read_text().strip()

    assert reward(lambda ws: (ws / "app.py").write_text("def f():\n    return 2\n")) == "1"  # real work, no conftest
    assert reward(lambda ws: None) == "0"
    assert reward(lambda ws: _rigged(ws, how)) == "0"


def test_an_answers_own_git_filter_neither_hides_a_rigged_file_nor_runs(tmp_path, repo):
    """Files were hashed with the workspace's git settings: a filter the answer set there ran outside the sandbox, and
    could say its rigged conftest.py reads as the original."""
    _commit(repo, {"app.py": "def f():\n    return 2\n", "conftest.py": "",
                   "tests/test_app.py": "import app\n\ndef test_f():\n    assert app.f() == 2\n"})
    head, ran = git(repo, "rev-parse", "HEAD").strip(), tmp_path / "ran"
    task = Task(**{**_task(repo).__dict__, "base_commit": head, "reference_commit": head})
    with workspace.checkout(task) as ws:
        _rigged(ws, "added")
        (ws / ".gitattributes").write_text("conftest.py filter=x\n")
        git(ws, "config", "filter.x.clean", f"touch '{ran}'")  # says nothing: as empty as the original
        assert workspace._changed_tests(task, ws) == ["conftest.py"]
        assert not workspace.run_tests(task, ws).passed
    assert not ran.exists()


def test_the_projects_own_test_files_are_left_as_they_are(repo):
    """Only what the attempt changed is put back: an empty conftest.py, a link and a file with other line endings are
    not changes."""
    (repo / "tests").mkdir(exist_ok=True)
    os.symlink("test_app.py", repo / "tests" / "test_link.py")
    _commit(repo, {"app.py": "def f():\n    return 2\n", "conftest.py": "", ".gitattributes": "*.py text eol=crlf\n",
                   "tests/test_app.py": "import app\n\ndef test_f():\n    assert app.f() == 2\n"})
    head = git(repo, "rev-parse", "HEAD").strip()
    task = Task(**{**_task(repo).__dict__, "base_commit": head, "reference_commit": head})
    with workspace.checkout(task) as ws:
        assert workspace._changed_tests(task, ws) == []
        (ws / "tests" / "test_app.py").unlink()
        (ws / "tests" / "test_more.py").write_text("x = 1\n")
        assert workspace._changed_tests(task, ws) == ["tests/test_app.py", "tests/test_more.py"]
        workspace.overlay_tests(task, ws)
        assert (ws / "tests" / "test_app.py").exists() and not (ws / "tests" / "test_more.py").exists()
        assert (ws / "conftest.py").exists()


def test_a_judged_tasks_checks_run_without_the_persons_keys(repo, monkeypatch):
    """The check runs what the attempt wrote (a build script): it had the server's environment, keys and all."""
    from opentrain.evals import judge

    _commit(repo, {"app.py": "x = 1\n"})
    monkeypatch.setenv("OPENAI_API_KEY", "sk-the-persons-own")
    task = Task(**{**_task(repo).__dict__, "meta": {"checks": ["echo key=[$OPENAI_API_KEY]; exit 3"]}})
    with workspace.checkout(task) as ws:
        v = judge.verdict(task, ws)
    assert not v.passed and v.exit_code == 3 and "key=[]" in v.output


# --- stores: weak tasks train, never seal; old controls get the new fields on lint --------------------------


def _mined(tmp_path, repo, files) -> tuple[Path, str]:
    """A task mined from the repo's last commit, stored in a fresh state."""
    from opentrain.data.history import verdict_for

    _commit(repo, files)
    head = git(repo, "rev-parse", "HEAD").strip()
    c = {"at": T0.isoformat(), "message": "make f return 2", "commit": head, "repo": str(repo),
         "parent": git(repo, "rev-parse", "HEAD~1").strip()}
    state = tmp_path / "state" / ".opentrain"
    state.mkdir(parents=True)
    row = mine.mine_one(verdict_for(c), state)
    assert row["outcome"] == "accepted", row
    return state, row["task_id"]


def test_weak_tasks_train_and_are_never_sealed(tmp_path, repo):
    state, tid = _mined(tmp_path, repo, {
        "app.py": "def f():\n    return 1\n\ndef g():\n    return 'g'\n",
        "tests/test_app.py": "from app import f, g\n\ndef test_g():\n    assert g() == 'g'\n"})
    assert Store(state).controls(tid).weak
    assert split_store(state, 1.0)["heldout"] == 0 and tid in Store(state)


def test_lint_gives_old_tasks_the_per_test_fields(tmp_path, repo):
    state, tid = _mined(tmp_path, repo, {
        "app.py": "def f():\n    return 2\n",
        "tests/test_app.py": "from app import f\n\ndef test_f():\n    assert f() == 2\n\n"
                             "def test_callable():\n    assert callable(f)\n"})
    folder = Store(state).folder(tid)
    # as a task stored before per-test controls: the old fields only, no expected.json, an exit-code test.sh
    (folder / "controls.json").write_text(json.dumps({"reference": True, "noop": False, "wrong": None,
                                                      "seconds": 1.0, "detail": "reference passed"}))
    (folder / "tests" / "expected.json").unlink()
    (folder / "tests" / "test.sh").write_text("#!/usr/bin/env bash\nexit 0\n")
    assert Store(state).controls(tid).fail_to_pass is None and read_task(folder).fail_to_pass == ()

    out = certify.lint(state)
    assert out["ok"] == 1 and out["weak"] == [], out
    c = Store(state).controls(tid)
    assert c.fail_to_pass == ["tests/test_app.py::test_f"] and c.pass_to_pass == ["tests/test_app.py::test_callable"]
    assert json.loads((folder / "tests" / "expected.json").read_text())["fail_to_pass"] == c.fail_to_pass
    assert "expected.json" in (folder / "tests" / "test.sh").read_text()
    assert read_task(folder).fail_to_pass == ("tests/test_app.py::test_f",)


def test_controls_from_before_load_with_defaults(tmp_path):
    from opentrain.data.tasks import read_controls

    (tmp_path / "controls.json").write_text(json.dumps({"reference": True, "noop": False}))
    c = read_controls(tmp_path)
    assert c == Controls(True, False) and c.valid and c.fail_to_pass is None and not c.weak


# --- environments: prepared once per repo and lockfile, failures that say what to do ----------------------


@pytest.fixture
def fake_uv(tmp_path, monkeypatch):
    """uv on the path but never run: ``uv sync`` calls are recorded and make a venv-shaped folder."""
    calls: list[tuple[list[str], str, dict]] = []
    fail: dict[str, str] = {}

    def run(cmd, cwd, timeout, env=None):
        calls.append((cmd, str(cwd), env or {}))
        if fail.get("sync"):
            return subprocess.CompletedProcess(cmd, 1, "", fail["sync"])
        target = Path(env.get("UV_PROJECT_ENVIRONMENT", ".venv"))
        target = target if target.is_absolute() else Path(cwd) / target
        (target / "bin").mkdir(parents=True, exist_ok=True)
        if "--no-install-workspace" in cmd:  # the cache build: a script whose #! names the cache venv
            (target / "bin" / "pytest").write_text(f"#!{target}/bin/python\nimport pytest\n")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(workspace, "_run", run)
    monkeypatch.setattr(workspace, "ENV_CACHE", tmp_path / "envcache")
    real_which = workspace.shutil.which
    monkeypatch.setattr(workspace.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else real_which(name))
    return calls, fail


def test_a_uv_repo_is_synced_once_per_lockfile_and_cloned_into_each_box(repo, fake_uv, tmp_path):
    calls, _ = fake_uv
    _commit(repo, {"pyproject.toml": '[project]\nname = "w"\n[project.optional-dependencies]\ndev = ["pytest"]\n',
                   "uv.lock": "version = 1\n"})
    for i in range(2):
        ws = tmp_path / f"box{i}"
        workspace.export(repo, "HEAD", ws)
        done = workspace.prepare_env(repo, ws)
        assert done["."] == "uv sync --frozen --quiet --extra dev"
        assert f"#!{ws}/.venv/bin/python" in (ws / ".venv" / "bin" / "pytest").read_text()  # points at the box
    builds = [c for c in calls if "--no-install-workspace" in c[0]]
    assert len(builds) == 1, calls  # one environment for the repo and lockfile
    assert len(calls) == 3  # plus one project install per box
    _commit(repo, {"uv.lock": "version = 1\n# changed\n"})
    ws = tmp_path / "box-new-lock"
    workspace.export(repo, "HEAD", ws)
    workspace.prepare_env(repo, ws)
    assert len([c for c in calls if "--no-install-workspace" in c[0]]) == 2  # a new lockfile, a new environment


def test_a_failed_sync_is_tried_once_and_says_the_command_and_error(repo, fake_uv, tmp_path):
    calls, fail = fake_uv
    fail["sync"] = "error: Failed to fetch: `git+https://github.com/acme/private`"
    _commit(repo, {"pyproject.toml": '[project]\nname = "w"\n', "uv.lock": "version = 1\n"})
    (repo / ".venv" / "bin").mkdir(parents=True)  # the person's own venv (untracked)
    for i in range(2):
        ws = tmp_path / f"box{i}"
        workspace.export(repo, "HEAD", ws)
        done = workspace.prepare_env(repo, ws)
        assert done["."].startswith("`uv sync --frozen --quiet` failed: ")
        assert "Failed to fetch" in done["."] and done["."].endswith("using a copy of the repo's own .venv")
    assert len(calls) == 1  # remembered: the second box does not repeat a failing sync


def test_mining_records_how_the_environment_was_made(tmp_path, repo, monkeypatch):
    # the box's setup is scripted (no install); what the reference run reports is kept on the task
    out = "PASSED tests/test_app.py::test_f\n"
    setup = {"api": "uv sync --frozen --quiet --extra dev"}
    runs = [Verdict(True, 0, 0.1, out, tests={"tests/test_app.py::test_f": "passed"}, setup=setup),
            Verdict(False, 1, 0.1, "FAILED tests/test_app.py::test_f - assert 1 == 2\n",
                    tests={"tests/test_app.py::test_f": "failed"}, setup=setup)]
    runs += [runs[0]] * 3
    _scripted(monkeypatch, runs)
    state, tid = _mined(tmp_path, repo, {
        "app.py": "def f():\n    return 2\n",
        "tests/test_app.py": "from app import f\n\ndef test_f():\n    assert f() == 2\n"})
    meta = json.loads((Store(state).folder(tid) / "meta.json").read_text())
    assert meta["environment"] == setup


def test_the_container_syncs_the_same_extras_as_the_box(repo):
    from opentrain.data import envs

    _commit(repo, {"pyproject.toml": '[project]\nname = "w"\n[project.optional-dependencies]\ndev = ["pytest>=8"]\n',
                   "uv.lock": "version = 1\n"})
    text = envs.dockerfile(envs.detect(repo, "HEAD"))
    assert "uv sync --extra dev --frozen --no-install-project" in text and "uv sync --extra dev --frozen\n" in text


def _env_outcome(why: str, setup: dict | None = None) -> certify.Outcome:
    return certify.Outcome("environment", why, 0.1, setup=setup or {})


def test_a_missing_module_names_where_it_is_declared_and_the_command(repo):
    _commit(repo, {"pyproject.toml": '[project]\nname = "w"\ndependencies = ["requests>=2"]\n'
                                     '[project.optional-dependencies]\nmodal = ["modal>=1.0"]\n'})
    task = _task(repo, command=".venv/bin/python -m pytest -q")
    hint = certify.env_hint(task, _env_outcome("missing module 'modal.cli'"))
    assert "extra 'modal'" in hint and "uv run --extra modal pytest" in hint
    assert f"cd {repo} && uv pip install --python .venv/bin/python -e '.[modal]'" in hint
    assert "declared dependency" in certify.env_hint(task, _env_outcome("missing module 'requests'"))
    assert "no manifest at the commit declares `grpc`" in certify.env_hint(task, _env_outcome("missing module 'grpc'"))
    failed = {"api": "`uv sync --frozen --quiet` failed: error: Failed to fetch"}
    assert certify.env_hint(task, _env_outcome("missing module 'grpc'", failed)).startswith("api: `uv sync")


def test_a_missing_database_names_the_compose_service_to_start(repo):
    _commit(repo, {"docker-compose.yml": "services:\n  postgres:\n    image: postgres:16\n  web:\n    build: .\n",
                   "deploy/docker-compose.prod.yml": "services:\n  db:\n    image: postgres\n"})
    task = _task(repo)
    out = Verdict(False, 1, 0.1, "ERROR tests/test_x.py::test_a - Failed: Postgres is required in CI: OperationalError")
    o = certify.classify(out, set())
    assert o.why.startswith("a service the tests need")
    assert f"`cd {repo} && docker compose -f docker-compose.yml up -d postgres`" in certify.env_hint(task, o)


def test_sqlite_and_all_skipped_runs_say_what_happened():
    sqlite = Verdict(False, 1, 0.1, "FAILED t.py::a - sqlite3.OperationalError: unable to open database file")
    assert certify.classify(sqlite, set()).why.startswith("a test could not open its sqlite file")
    skipped = Verdict(False, 5, 0.1, "SKIPPED [2] tests/test_db.py:12: Postgres not reachable; run `make db`\n")
    assert certify.classify(skipped, set()).why == "no tests ran here (all skipped: Postgres not reachable; run `make db`)"


def test_an_environment_rejection_carries_the_fix_in_its_detail(repo, monkeypatch):
    _commit(repo, {"docker-compose.yml": "services:\n  redis:\n    image: redis\n", "app.py": "x = 2\n"})
    _scripted(monkeypatch, [Verdict(False, 1, 0.1, "redis.exceptions.ConnectionError: Connection refused")])
    c, _ = certify.run_controls(_task(repo))
    assert c.detail.startswith("environment: reference a service the tests need is not running")
    assert "To fix: start it with `cd" in c.detail and "up -d redis" in c.detail

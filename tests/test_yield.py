"""Task yield: why commits were rejected, how each repo runs its tests, and the personal eval's health.

These cover the causes behind a mining run that rejected most commits as "reference fails": a guessed
``python3 -m pytest`` with no pytest behind it, misread as the tests failing, with the output thrown away.
"""

from __future__ import annotations

import shlex
import sys
from datetime import timedelta
from types import SimpleNamespace

import pytest
from conftest import T0, git

from opentrain.data import certify, history, mine, repo_env
from opentrain.data.bench.gitstate import TEST_FILE
from opentrain.data.tasks import Controls
from opentrain.data.workspace import Verdict, python_requirements
from opentrain.evals.personal import report

PY = shlex.quote(sys.executable)
NAMES = {"app", "tests", "test_app"}


def _commit(repo, files: dict[str, str], minutes: float = 5, msg: str = "make f return two now"):
    for rel, body in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)
    git(repo, "add", ".")
    git(repo, "commit", "-qm", msg, when=T0 + timedelta(minutes=minutes))
    return git(repo, "rev-parse", "HEAD")


def _state(tmp_path):
    d = tmp_path / "state" / ".opentrain"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ------------------------------------------------------------------ classifying a failed run


@pytest.mark.parametrize("output,code", [
    ("/usr/bin/python3: No module named pytest\n", 1),  # python -m pytest without pytest
    ("error: Failed to spawn: `pytest`\n  Caused by: No such file or directory (os error 2)", 2),
    ("npm error Missing script: \"test\"", 1),
    ("npm ERR! missing script: test", 1),
    ("ERROR: usage: pytest [options]\npytest: error: unrecognized arguments: -n auto", 4),
    ("E       fixture 'mocker' not found", 1),
    ("async def functions are not natively supported.\n1 failed", 1),
    ("bash: line 1: vitest: command not found", 1),  # a chain that changed the exit code
])
def test_a_run_that_could_not_start_is_environment(output, code):
    o = certify.classify(Verdict(False, code, 0.2, output), NAMES)
    assert o.kind == "environment", (output, o)
    assert o.tail.endswith(output[-50:])


def test_a_real_test_failure_stays_a_test_failure_and_keeps_its_output():
    out = "E   assert 1 == 2\nFAILED tests/test_app.py::test_f\n1 failed"
    o = certify.classify(Verdict(False, 1, 0.3, out), NAMES)
    assert o.kind == "tests" and "assert 1 == 2" in o.tail
    # a module the repo itself provides is the change's to add, not the machine's
    assert certify.classify(Verdict(False, 2, 0.1, "No module named 'app.new'"), NAMES).kind == "tests"


def test_a_patch_that_does_not_apply_is_its_own_reason():
    o = certify.classify(Verdict(False, None, 0, "patch does not apply: error: app.py: patch failed"), NAMES)
    assert o.kind == "patch"
    c = Controls(False, None, None, 0.1, f"patch: reference {o.why}; noop and wrong not run")
    assert mine._rejection(c)[0] == "reference patch does not apply"


def test_a_rejected_commit_keeps_its_command_and_output(tmp_path, repo):
    """The run that rejected it says why; nothing is left to guess."""
    _commit(repo, {"app.py": "def f():\n    return 2\n",
                   "tests/test_app.py": "import numpy_not_here\nfrom app import f\n\n"
                                        "def test_f():\n    assert f() == 2\n"})
    state = _state(tmp_path)
    repo_env.set_runner(state, str(repo), test_command=f"{PY} -m pytest -q tests/test_app.py")
    r = history.mine_history(state, [str(repo)], limit=5, workers=1)
    row = next(x for x in r["rows"] if x["outcome"] == "rejected")
    assert row["reason"] == "environment", row
    assert row["command"] == f"{PY} -m pytest -q tests/test_app.py"
    assert "numpy_not_here" in row["output"]
    logged = mine.rejections(state)
    assert logged and logged[-1]["commit"] == row["commit"] and "numpy_not_here" in logged[-1]["output"]
    rep = mine.report(r["rows"])
    assert rep[repo.name]["environment"]["count"] == 1


# ------------------------------------------------------------------ the test command for a commit


def test_runner_of_keeps_the_runner_and_drops_the_selection():
    assert repo_env.runner_of("uv run pytest -q tests/test_x.py") == ("", "python", "uv run pytest")
    assert repo_env.runner_of("cd api && .venv/bin/python -m pytest -x") == ("api", "python",
                                                                             ".venv/bin/python -m pytest")
    assert repo_env.runner_of("pnpm vitest run src/a.test.ts") == ("", "js", "pnpm vitest run")
    assert repo_env.runner_of("cd web && npm run test -- a.test.ts") == ("web", "js", "npm run test")
    assert repo_env.runner_of("/Users/x/repo/.venv/bin/pytest -q") is None  # one clone's absolute venv
    assert repo_env.runner_of("make lint") is None


def test_runners_are_learned_from_the_sessions_passing_runs(tmp_path, repo):
    state = _state(tmp_path)
    run = lambda cmd, outcome="pass": SimpleNamespace(command=cmd, outcome=outcome, cwd=str(repo))  # noqa: E731
    s = SimpleNamespace(cwd=str(repo), test_runs=[run("uv run pytest -q tests/test_app.py"),
                                                   run("uv run pytest tests"), run("python3 -m pytest", "fail")])
    learned = repo_env.learn(state, [s])
    assert learned == {repo.name: {".:python": "uv run pytest"}}
    head = git(repo, "rev-parse", "HEAD")
    assert mine.infer_command(str(repo), head, ("tests/test_app.py",), state) == "uv run pytest -q tests/test_app.py"
    # the agent's choice wins over what the sessions show, and survives learning again
    repo_env.set_runner(state, str(repo), kind="python", runner="poetry run pytest")
    repo_env.learn(state, [s])
    assert mine.infer_command(str(repo), head, ("tests/test_app.py",), state).startswith("poetry run pytest")


def test_a_python_project_without_a_venv_gets_the_box_venv_not_bare_python3(repo):
    head = _commit(repo, {"pyproject.toml": "[project]\nname='w'\nversion='0'\ndependencies=['attrs']\n"})
    assert mine.infer_command(str(repo), head) == ".venv/bin/python -m pytest -q"


def test_python_requirements_reads_what_the_project_declares(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        "[project]\nname='w'\nversion='0'\nrequires-python='>=3.11'\ndependencies=['attrs>=22']\n"
        "[project.optional-dependencies]\ntest=['pytest-mock']\ndocs=['sphinx']\n"
        "[dependency-groups]\ndev=['hypothesis', {include-group='lint'}]\n")
    (tmp_path / "requirements-dev.txt").write_text("freezegun\n")
    specs, files, version = python_requirements(tmp_path)
    assert specs == ["attrs>=22", "pytest-mock", "hypothesis"]
    assert [f.name for f in files] == ["requirements-dev.txt"] and version == ">=3.11"


def test_python_requirements_reads_setup_py_and_poetry(tmp_path):
    (tmp_path / "setup.py").write_text("from setuptools import setup\nsetup(name='w', install_requires=['six'])\n")
    (tmp_path / "pyproject.toml").write_text("[tool.poetry.dependencies]\npython='^3.10'\nrequests='*'\n"
                                             "[tool.poetry.group.dev.dependencies]\npytest-asyncio='*'\n")
    specs, _, version = python_requirements(tmp_path)
    assert set(specs) == {"six", "requests", "pytest-asyncio"} and version == "^3.10"


@pytest.mark.parametrize("path", ["app/tests.py", "src/lib_test.rs", "web/a.test.mjs", "Sources/FooTests.swift",
                                  "src/FooSpec.scala", "lib/x_test.exs"])
def test_more_test_file_names_are_recognised(path):
    assert TEST_FILE.search(path)


# ------------------------------------------------------------------ reaching further back in history


def test_decided_commits_do_not_use_up_the_limit(repo):
    shas = [_commit(repo, {"app.py": f"def f():\n    return {i}\n",
                           "tests/test_app.py": f"from app import f\n\ndef test_f():\n    assert f() == {i}\n"},
                    minutes=i, msg=f"make f return {i} for the caller") for i in range(2, 6)]
    found, _ = history.candidates(str(repo), limit=2)
    assert [c["commit"] for c in found] == shas[::-1][:2]
    found, skipped = history.candidates(str(repo), limit=2, skip={s[:12]: "already a task" for s in shas[2:]})
    assert [c["commit"] for c in found] == shas[:2][::-1]
    assert skipped["already a task"] == 2


def test_settled_rejections_are_not_retried_but_environment_ones_are(tmp_path):
    state = _state(tmp_path)
    mine.record_rejections(state, [
        {"commit": "a" * 12, "outcome": "rejected", "reason": "controls failed: noop passes"},
        {"commit": "b" * 12, "outcome": "rejected", "reason": "environment"},
        {"commit": "c" * 12, "outcome": "accepted"},
    ], "history")
    assert mine.settled_commits(state) == {"a" * 12}


# ------------------------------------------------------------------ crashes


def test_generating_bugs_in_a_repo_with_no_commits_says_so(tmp_path):
    from opentrain.data import synth

    empty = tmp_path / "empty"
    empty.mkdir()
    git(empty, "init", "-q")
    with pytest.raises(ValueError, match="no commit"):
        synth.generate(empty, tmp_path / "out")


# ------------------------------------------------------------------ the personal eval's health


def test_an_empty_personal_eval_says_so(tmp_path):
    r = report(_state(tmp_path))
    assert r["sealed_total"] == 0 and r["tracks"]["tasks"]["trust"] == "too small" and "No personal eval" in r["verdict"]


@pytest.mark.parametrize("cmd", ["pgrep -fl pytest", "/tmp/pr154-review-venv/bin/pytest -q", "grep -r pytest .",
                                 "echo npm test"])
def test_commands_that_only_mention_a_runner_are_not_runners(cmd):
    assert repo_env.runner_of(cmd) is None


def test_settings_in_front_of_the_runner_are_kept():
    assert repo_env.runner_of("PATH=$HOME/bin:$PATH .venv/bin/python -m pytest -q") == (
        "", "python", "PATH=$HOME/bin:$PATH .venv/bin/python -m pytest")


def test_a_with_pytest_option_is_not_the_runner():
    assert repo_env.runner_of("uv run --with pytest pytest -q tests/x_test.py") == (
        "", "python", "uv run --with pytest pytest")
    assert repo_env.runner_of("uv run --with pytest -q tests/x_test.py") is None


def test_the_repos_own_venv_beats_a_runner_from_sessions(tmp_path, repo):
    state = _state(tmp_path)
    (repo / ".venv" / "bin").mkdir(parents=True)
    (repo / ".venv" / "bin" / "python").write_text("")
    repo_env.set_runner(state, str(repo), kind="python", runner="uv run pytest")
    data = repo_env.load(state)
    slot = next(iter(data.values()))["runners"][""]
    slot["source"]["python"] = "sessions"
    repo_env._save(state, data)
    head = git(repo, "rev-parse", "HEAD")
    assert mine.infer_command(str(repo), head, ("tests/test_app.py",), state) == \
        ".venv/bin/python -m pytest -q tests/test_app.py"


def test_a_database_that_is_not_running_is_environment():
    out = "ERROR tests/test_x.py::test_a - Failed: Postgres is required in CI: OperationalError\n7 errors"
    assert certify.classify(Verdict(False, 1, 1.0, out), NAMES).kind == "environment"


def test_the_box_never_runs_in_opentrains_own_venv(monkeypatch):
    from opentrain.data.workspace import box_env

    monkeypatch.setenv("VIRTUAL_ENV", "/somewhere/opentrain/.venv")
    assert "VIRTUAL_ENV" not in box_env()

"""Short tasks from history, a split inside each repo, boxes without history, keep-what-passes data."""

from __future__ import annotations

import subprocess
from datetime import timedelta
from pathlib import Path

from conftest import T0, git

from opentrain.data.history import candidates, main_repos, mine_history
from opentrain.data.tasks import HeldoutStore, Store, Task, split_store, task_toml
from opentrain.data.workspace import checkout
from opentrain.evals.sample import shortest_per_model
from opentrain.kernel.plugs import Attempt


def _commit(repo: Path, files: dict[str, str], msg: str, hours: int = 0) -> str:
    for rel, body in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", msg, when=T0 + timedelta(hours=hours))
    return git(repo, "rev-parse", "HEAD")


def test_candidates_keep_short_answers_and_measure_code_only(repo):
    _commit(repo, {"app.py": "def f():\n    return 2\n",
                   "tests/test_app.py": "from app import f\n\n" + "def test_f():\n    assert f() == 2\n" * 200},
            "Return two from f so the counter starts right", 1)
    _commit(repo, {"app.py": "def f():\n    return 3\n" + "x = 1\n" * 300,
                   "tests/test_app.py": "from app import f\n\ndef test_f():\n    assert f() == 3\n"},
            "Return three from f and add a lot of constants", 2)
    found, skipped = candidates(str(repo), limit=10)
    assert [c["message"].split()[1] for c in found] == ["two"]  # big tests are fine; a big answer is not
    assert found[0]["lines"] == 2
    assert skipped["too big for a short task"] == 1


def test_box_has_no_history_so_the_answer_cannot_be_read(repo):
    base = git(repo, "rev-parse", "HEAD")
    ref = _commit(repo, {"app.py": "def f():\n    return 42\n"}, "the answer", 1)
    t = Task(task_id="t1", instruction="x", repo=str(repo), base_commit=base, reference_commit=ref,
             test_command="true")
    with checkout(t) as ws:
        log = subprocess.run(["git", "-C", str(ws), "log", "--all", "--oneline"], capture_output=True, text=True).stdout
        assert len(log.splitlines()) == 1
        shown = subprocess.run(["git", "-C", str(ws), "show", ref], capture_output=True, text=True)
        assert shown.returncode != 0 and "42" not in shown.stdout
        assert (ws / "app.py").read_text() == "def f():\n    return 1\n"
        (ws / "app.py").write_text("def f():\n    return 5\n")
        diff = subprocess.run(["git", "-C", str(ws), "diff"], capture_output=True, text=True).stdout
        assert "+    return 5" in diff


def _task(state: Path, store: Store, tid: str, repo: str, day: int, judged: bool = False) -> None:
    folder = state / "build" / tid
    folder.mkdir(parents=True)
    t = Task(task_id=tid, instruction="do it", repo=repo, base_commit="a", reference_commit="b",
             test_command="opentrain-judge" if judged else "pytest", created_at=f"2026-11-{day:02d}T00:00:00+00:00")
    (folder / "task.toml").write_text(task_toml(t))
    (folder / "instruction.md").write_text("do it")
    from opentrain.data.tasks import Controls

    store.add(folder, Controls(reference=True, noop=False))


def test_split_seals_newest_of_each_repo_and_never_a_judged_task(tmp_path):
    state = tmp_path / ".opentrain"
    store = Store(state)
    for i in range(10):
        _task(state, store, f"a{i}", "/x/alpha", i + 1)
        _task(state, store, f"b{i}", "/x/beta", i + 11)
    _task(state, store, "j1", "/x/alpha", 28, judged=True)
    out = split_store(state, 0.3)
    held = set(HeldoutStore(state).ids())
    assert held == {"a7", "a8", "a9", "b7", "b8", "b9"}  # both repos on both sides
    assert "j1" in Store(state).ids()
    assert out["heldout"] == 6


def test_inferred_command_uses_the_project_folder_and_its_venv(repo):
    from opentrain.data.mine import infer_command

    _commit(repo, {"api/pyproject.toml": "[project]\nname='api'\n", "api/tests/test_x.py": "def test_x():\n    pass\n"},
            "add an api", 1)
    (repo / "api" / ".venv" / "bin").mkdir(parents=True)
    (repo / "api" / ".venv" / "bin" / "python").write_text("")
    head = git(repo, "rev-parse", "HEAD")
    assert infer_command(str(repo), head, ("api/tests/test_x.py",)) == "cd api && .venv/bin/python -m pytest -q tests/test_x.py"


def test_main_repos_folds_worktrees_and_clones(repo, tmp_path):
    _commit(repo, {"app.py": "def f():\n    return 2\n"}, "more history", 1)
    wt = tmp_path / "wt"
    git(repo, "worktree", "add", "-q", "--detach", str(wt), "HEAD")
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(repo), str(clone)], check=True)
    git(clone, "reset", "-q", "--hard", "HEAD~1")
    assert main_repos([str(wt), str(clone), str(repo), str(tmp_path / "gone")]) == [str(repo)]


def test_history_mines_short_commits_with_their_tests(repo, tmp_path):
    import sys

    (repo / ".venv" / "bin").mkdir(parents=True)  # the repo's own environment, untracked as usual
    py = repo / ".venv" / "bin" / "python"
    py.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    py.chmod(0o755)
    (repo / ".gitignore").write_text(".venv/\n")
    git(repo, "add", ".gitignore")
    git(repo, "commit", "-q", "-m", "ignore the venv", when=T0)
    _commit(repo, {"app.py": "def f():\n    return 2\n",
                   "tests/test_app.py": "from app import f\n\ndef test_f():\n    assert f() == 2\n"},
            "Make f return two because callers count from two", 1)
    state = tmp_path / ".opentrain"
    r = mine_history(state, [str(repo)], rewrite_with=None, timeout=120)
    assert r["accepted"] == 1, [(x.get("reason"), x.get("detail")) for x in r["rows"]]
    again = mine_history(state, [str(repo)], rewrite_with=None, timeout=120)
    assert again["tried"] == 0 and again["not_tried"]["already a task"] == 1


def test_keep_what_passes_keeps_each_models_shortest_pass():
    def att(task, model, steps, passed=True):
        return Attempt(task_id=task, model=model, passed=passed, seconds=1.0,
                       messages=[{"role": "assistant", "content": ""}] * steps)

    out = shortest_per_model([att("t", "claude", 5), att("t", "claude", 3), att("t", "v1", 9),
                              att("t", "v1", 4, passed=False), att("u", "v1", 2)])
    assert sorted((a.task_id, a.model, a.steps) for a in out) == [("t", "claude", 3), ("t", "v1", 9), ("u", "v1", 2)]


def test_uv_projects_run_pytest_with_the_extra_that_holds_it(repo):
    from opentrain.data.mine import infer_command

    _commit(repo, {"pyproject.toml": "[project]\nname='w'\n[project.optional-dependencies]\ndev = ['pytest>=8']\n",
                   "uv.lock": "version = 1\n"}, "use uv", 1)
    head = git(repo, "rev-parse", "HEAD")
    assert infer_command(str(repo), head, ("tests/test_app.py",)) == "uv run --extra dev python -m pytest -q tests/test_app.py"


def test_each_box_gets_its_own_dependency_copy(repo):
    (repo / "node_modules" / "vitest").mkdir(parents=True)
    (repo / "node_modules" / "vitest" / "vitest.mjs").write_text("export {}\n")
    base = git(repo, "rev-parse", "HEAD")
    t = Task(task_id="t", instruction="x", repo=str(repo), base_commit=base, reference_commit=base, test_command="true")
    with checkout(t) as ws:
        (ws / "node_modules" / "vitest" / "vitest.mjs").unlink()  # a run that damages its dependencies
    with checkout(t) as ws:
        assert (ws / "node_modules" / "vitest" / "vitest.mjs").exists()
    assert (repo / "node_modules" / "vitest" / "vitest.mjs").exists()


def test_main_repos_prefers_the_fuller_clone_elsewhere_on_the_machine(repo, tmp_path):
    scratch = tmp_path / "scratch"
    subprocess.run(["git", "clone", "-q", str(repo), str(scratch)], check=True)
    _commit(repo, {"app.py": "def f():\n    return 2\n"}, "more history in the main clone", 1)
    other = tmp_path / "unrelated"
    other.mkdir()
    git(other, "init", "-q")
    (other / "x").write_text("x")
    git(other, "add", ".")
    git(other, "-c", "user.email=a@b", "-c", "user.name=a", "commit", "-q", "-m", "x")
    assert main_repos([str(scratch)], others=[str(repo), str(other)]) == [str(repo)]


def test_box_keeps_files_marked_export_ignore(repo):
    (repo / ".gitattributes").write_text("tests export-ignore\n")
    git(repo, "add", ".gitattributes")
    git(repo, "commit", "-q", "-m", "package without tests", when=T0)
    base = git(repo, "rev-parse", "HEAD")
    t = Task(task_id="t", instruction="x", repo=str(repo), base_commit=base, reference_commit=base, test_command="true")
    with checkout(t) as ws:
        assert (ws / "tests" / "test_app.py").exists()
        assert git(ws, "log", "--oneline").count("\n") == 0


def test_two_unrelated_repos_with_the_same_name_get_their_own_split(tmp_path):
    from opentrain.data.tasks import repo_identity

    state = tmp_path / ".opentrain"
    store = Store(state)
    paths = []
    for side in ("a", "b"):
        r = tmp_path / side / "api"
        r.mkdir(parents=True)
        git(r, "init", "-q", "-b", "main")
        (r / f"{side}.txt").write_text(side)
        git(r, "add", ".")
        git(r, "-c", "user.email=t@e", "-c", "user.name=t", "commit", "-q", "-m", side)
        paths.append(str(r))
    assert repo_identity(paths[0]) != repo_identity(paths[1])
    for i in range(4):
        _task(state, store, f"a{i}", paths[0], i + 1)
        _task(state, store, f"b{i}", paths[1], i + 11)
    out = split_store(state, 0.25)
    held = set(HeldoutStore(state).ids())
    assert held == {"a3", "b3"} and len(out["cutoffs"]) == 2


def test_a_training_run_keeps_its_own_copy_of_the_data(tmp_path):
    import json

    from opentrain.recipes.service import _freeze_training_data

    state = tmp_path / ".opentrain"
    (state / "data").mkdir(parents=True)
    data, manifest = state / "data" / "train.jsonl", state / "data" / "manifest.json"
    data.write_text('{"messages": []}\n')
    manifest.write_text(json.dumps({"tasks": []}))
    frozen, snap = _freeze_training_data(state, data, manifest, "run1")
    data.write_text("changed later by another data_build\n")
    assert frozen.read_text() == '{"messages": []}\n' and snap["data"] == str(frozen)
    assert (frozen.parent / "manifest.json").exists() and snap["heldout_count"] == 0


def test_a_change_to_two_python_projects_runs_both_test_groups(repo):
    from opentrain.data.mine import infer_command

    _commit(repo, {"api/pyproject.toml": "[project]\nname='api'\n", "api/tests/test_a.py": "def test_a():\n    pass\n",
                   "web/pyproject.toml": "[project]\nname='web'\n", "web/tests/test_b.py": "def test_b():\n    pass\n"},
            "two projects", 1)
    head = git(repo, "rev-parse", "HEAD")
    cmd = infer_command(str(repo), head, ("api/tests/test_a.py", "web/tests/test_b.py"))
    assert "cd api &&" in cmd and "cd web &&" in cmd and cmd.count("pytest") == 2 and " && " in cmd


def test_box_code_never_sees_credentials(monkeypatch):
    from opentrain.data.workspace import box_env

    monkeypatch.setenv("OPENAI_API_KEY", "sk-x")
    monkeypatch.setenv("GH_TOKEN", "ghp")
    monkeypatch.setenv("MY_SERVICE_PASSWORD", "p")
    monkeypatch.setenv("LANG", "en_US.UTF-8")
    env = box_env({"CI": "1"})
    assert "OPENAI_API_KEY" not in env and "GH_TOKEN" not in env and "MY_SERVICE_PASSWORD" not in env
    assert env["LANG"] == "en_US.UTF-8" and env["CI"] == "1" and "PATH" in env


def _with_venv(repo):
    import sys

    (repo / ".venv" / "bin").mkdir(parents=True)
    py = repo / ".venv" / "bin" / "python"
    py.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    py.chmod(0o755)
    (repo / ".gitignore").write_text(".venv/\n")
    git(repo, "add", ".gitignore")
    git(repo, "commit", "-q", "-m", "ignore the venv", when=T0)


def test_rewriting_changes_only_the_instruction_and_keeps_the_original(repo, tmp_path, monkeypatch):
    import opentrain.data.history as history

    _with_venv(repo)
    _commit(repo, {"app.py": "def f():\n    return 2\n",
                   "tests/test_app.py": "from app import f\n\ndef test_f():\n    assert f() == 2\n"},
            "Make f return two because callers count from two", 1)
    state = tmp_path / ".opentrain"
    assert mine_history(state, [str(repo)], timeout=120)["accepted"] == 1
    tid = Store(state).ids()[0]
    before = (Store(state).folder(tid) / "instruction.md").read_text()
    monkeypatch.setattr(history, "rewrite", lambda c, model: "Callers count from two: make f start there.")
    r = history.rewrite_tasks(state)
    folder = Store(state).folder(tid)
    assert r["rewritten"] == 1 and (folder / "instruction.md").read_text().startswith("Callers count")
    assert (folder / "instruction.original.md").read_text() == before
    assert Store(state).get(tid).test_command  # tests untouched

"""The OpenTrain home: one project per repository, one server per project, and moving old folders in."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from opentrain.app.migrate import move, pending, repo_folders
from opentrain.app.migrate import run as migrate_run
from opentrain.kernel import home
from opentrain.kernel.project import Project
from opentrain.kernel.state import state_dir
from opentrain.kernel.store import Store


def _git(*args: str, cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture(autouse=True)
def _no_running_server(monkeypatch):
    """The person's own OpenTrain server, if one is running, is not these tests' business."""
    from opentrain.server import service

    monkeypatch.setattr(service, "read_registration", lambda: None)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "myrepo"
    r.mkdir()
    _git("init", "-q", "-b", "main", cwd=r)
    (r / "Trainfile").write_text("goal: from the repo\n")
    _git("add", ".", cwd=r)
    _git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "one", cwd=r)
    return r


def _worktree(repo: Path, name: str) -> Path:
    w = repo.parent / name
    _git("worktree", "add", "-q", "-b", name, str(w), cwd=repo)
    return w


# ---------------------------------------------------------------------- where a project lives


def test_state_lives_in_the_home_not_the_folder(repo):
    s = state_dir(repo)
    assert s.parent == home.projects_dir() and s.name.startswith("myrepo-")
    assert str(home.projects_dir()).startswith(os.environ["OPENTRAIN_HOME"])
    assert not (repo / ".opentrain").exists()
    assert home.info(s)["root"] == str(repo.resolve())


def test_every_worktree_of_a_repo_is_one_project(repo):
    w = _worktree(repo, "feature")
    assert state_dir(w) == state_dir(repo) == state_dir(repo / ".")
    assert Project(w).directory == repo.resolve()  # the main checkout names the project
    assert home.repo_of(state_dir(w)) == repo.resolve()


def test_a_folder_outside_git_is_its_own_project(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    assert state_dir(a) != state_dir(b) and home.repo_of(state_dir(a)) == a.resolve()


def test_a_named_state_folder_is_used_as_it_is(tmp_path):
    assert state_dir(tmp_path / ".opentrain") == tmp_path / ".opentrain"
    s = state_dir(tmp_path)
    assert state_dir(s) == s


def test_the_trainfile_is_read_from_the_repository(repo):
    from opentrain.web import api

    assert api.trainfile_path(state_dir(repo)) == repo.resolve() / "Trainfile"


def test_projects_are_listed_last_opened_first(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    sa, sb = state_dir(a), state_dir(b)
    home.touch(sa, a)
    home.touch(sb, b)
    home.touch(sa, a)
    assert [p["name"] for p in home.projects()] == ["a", "b"]


# ---------------------------------------------------------------------- one server per person


HOLD = """
import sys, time
from pathlib import Path
from opentrain.kernel.home import OwnerLock
lock = OwnerLock(Path(sys.argv[1]))
lock.acquire("http://127.0.0.1:9")
print("held", flush=True)
time.sleep(30)
"""


def test_a_second_owner_is_refused_until_the_first_one_exits(tmp_path):
    where = tmp_path / "home"
    p = subprocess.Popen([sys.executable, "-c", HOLD, str(where)], stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "held"
        with pytest.raises(home.ServerBusy) as e:
            home.OwnerLock(where).acquire()
        assert f"pid {p.pid}" in str(e.value) and "127.0.0.1:9" in str(e.value)
    finally:
        p.kill()
        p.wait()
    lock = home.OwnerLock(where)  # the system let go of it when the holder died
    lock.acquire()
    lock.release()


def test_a_second_server_on_the_same_home_refuses_to_start(tmp_path):
    p = subprocess.Popen([sys.executable, "-c", HOLD, os.environ["OPENTRAIN_HOME"]], stdout=subprocess.PIPE,
                         text=True)
    try:
        p.stdout.readline()
        r = subprocess.run([sys.executable, "-m", "opentrain", "serve", "--port", "0", "--dir", str(tmp_path)],
                           capture_output=True, text=True, timeout=60,
                           env={**os.environ, "OPENTRAIN_TELEMETRY": "0", "OPENTRAIN_GPU_RECONCILE": "0"})
        assert r.returncode == 1 and "another OpenTrain server already uses" in r.stderr
    finally:
        p.kill()
        p.wait()


def test_one_server_opens_one_project_for_all_worktrees(repo):
    from opentrain.server.app import Hub

    hub = Hub(repo)
    w = _worktree(repo, "two")
    try:
        assert hub.project(repo) is hub.project(w)
        assert len(hub.by_state) == 1
        assert set(home.info(state_dir(repo))["folders"]) == {str(repo.resolve()), str(w.resolve())}
    finally:
        hub.close()


def test_a_chat_records_the_folder_it_was_started_in(repo):
    w = _worktree(repo, "side")
    p = Project(w)
    assert p.create_session(folder=w)["directory"] == str(w.resolve())
    assert p.create_session()["directory"] == str(repo.resolve())
    p.store.close()


# ---------------------------------------------------------------------- moving old folders in


def _old_project(folder: Path, title: str, task: str, index_line: str, models: str) -> Store:
    """An in-repo .opentrain/ the way older versions left it."""
    old = folder / ".opentrain"
    st = Store(old)
    s = st.create("session", {"title": title, "agent": "train"})
    st.create("message", {"session_id": s["id"], "role": "user", "time": {"created": 1}})
    (old / "tasks" / task).mkdir(parents=True)
    (old / "tasks" / task / "instruction.md").write_text(f"do {task}")
    (old / "heldout" / "h1").mkdir(parents=True)
    (old / "heldout" / "h1" / "instruction.md").write_text("sealed")
    (old / "traces").mkdir()
    (old / "traces" / "index.jsonl").write_text(index_line + "\n")
    (old / "models").mkdir()
    (old / "models" / "registry.json").write_text(models)
    (old / "agents").mkdir()
    (old / "agents" / "mine.md").write_text("a committed agent")
    st.close()
    return st


def test_migrate_merges_a_checkout_and_its_worktree_into_one_project(repo, monkeypatch):
    w = _worktree(repo, "lakshman")
    _old_project(repo, "main chat", "t-main", '{"id": "a"}', '{"v": 1}')
    _old_project(w, "worktree chat", "t-wt", '{"id": "b"}', '{"v": 2}')
    monkeypatch.chdir(w)
    assert set(repo_folders(w)) == {repo.resolve(), w.resolve()}

    assert migrate_run([], dry_run=True, say=lambda *_: None) == 0
    assert pending(repo / ".opentrain") and pending(w / ".opentrain")  # a dry run moves nothing

    out: list[str] = []
    assert migrate_run([], say=out.append) == 0
    target = state_dir(repo)
    st = Store(target)
    try:
        assert sorted(s["title"] for s in st.find("session")) == ["main chat", "worktree chat"]
        ok, why = st.verify()
        assert ok, why  # the merged log is one valid chain
        merged = [e for e in st.events(limit=100) if e["type"] == "store.merged"]
        assert len(merged) == 1 and merged[0]["data"]["source"] == str((w / ".opentrain").resolve())
    finally:
        st.close()
    assert {p.name for p in (target / "tasks").iterdir()} == {"t-main", "t-wt"}
    assert (target / "traces" / "index.jsonl").read_text().splitlines() == ['{"id": "a"}', '{"id": "b"}']
    assert (target / "heldout" / "h1" / "instruction.md").read_text() == "sealed"  # identical: one copy
    assert stat.S_IMODE((target / "heldout").stat().st_mode) == 0o700
    reg = sorted(p.name for p in (target / "models").iterdir())
    assert reg == ["registry.json", "registry.json.from-lakshman"]  # a real clash keeps both
    for f in (repo, w):
        old = f / ".opentrain"
        assert (old / "agents" / "mine.md").exists()  # config stays in the repository
        assert json.loads((old / "MIGRATED").read_text())["to"] == str(target.resolve())
        assert (old / "opentrain.db.migrated").exists() and not (old / "opentrain.db").exists()
        assert not pending(old)
    assert any("kept both copies" in line for line in out)


def test_migrate_twice_moves_nothing_the_second_time(repo, monkeypatch):
    _old_project(repo, "chat", "t1", '{"id": "a"}', "{}")
    monkeypatch.chdir(repo)
    migrate_run([], say=lambda *_: None)
    out: list[str] = []
    migrate_run([], say=out.append)
    assert out and out[0].startswith("Nothing to move")


def test_opening_a_project_never_moves_an_old_folder(repo):
    from opentrain.server.app import Hub

    _old_project(repo, "old chat", "t1", '{"id": "a"}', "{}")
    hub = Hub(repo)
    try:
        assert hub.project().sessions() == []  # the old chats wait for `opentrain migrate`
        assert (repo / ".opentrain" / "opentrain.db").exists() and pending(repo / ".opentrain")
    finally:
        hub.close()


def test_migrate_refuses_while_a_server_answers(tmp_path, monkeypatch):
    from opentrain.server import service

    (tmp_path / ".opentrain" / "tasks").mkdir(parents=True)
    monkeypatch.setattr(service, "read_registration",
                        lambda: service.Registration(url="http://127.0.0.1:1", pid=1, version="x", password="p"))
    monkeypatch.setattr(service, "probe", lambda reg, timeout=1.5: {"ok": True})
    out: list[str] = []
    assert migrate_run([str(tmp_path)], say=out.append) == 1 and "opentrain stop" in out[0]
    assert pending(tmp_path / ".opentrain")


def test_moving_into_itself_is_refused(tmp_path):
    with pytest.raises(ValueError):
        move(tmp_path / ".opentrain", tmp_path / ".opentrain")


# ---------------------------------------------------------------------- sealed at the new path


def test_the_sandbox_profile_names_each_known_project_exactly(tmp_path):
    from opentrain.kernel import sandbox

    s = state_dir(tmp_path)
    sandbox.register(s)
    prof = sandbox.seatbelt_profile()
    assert f'(subpath "{s.resolve()}/heldout")' in prof
    assert "(projects/[^/]+/)?(heldout|evaluator)" in prof  # the default home, by pattern


def test_the_file_tools_seal_both_the_home_and_an_old_folder(tmp_path):
    from opentrain.kernel.tools.paths import sealed

    p = Project(tmp_path)
    assert sealed(p, p.state / "heldout" / "x")
    assert sealed(p, tmp_path / ".opentrain" / "opentrain.db")
    assert not sealed(p, p.state / "tasks" / "x") and not sealed(p, tmp_path / "src.py")

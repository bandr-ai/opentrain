"""The sidebar's data: every project in the home with its newest chats, and folders to pick by typing."""

from __future__ import annotations

import os
from pathlib import Path

from opentrain.kernel import home
from opentrain.kernel.project import Project


def _project_with_chats(folder: Path, *titles: str) -> Project:
    folder.mkdir(parents=True, exist_ok=True)
    p = Project(folder)
    for t in titles:
        p.create_session(title=t)
    home.touch(p.state, folder)
    return p


def test_recent_chats_are_read_without_opening_the_project(tmp_path):
    p = _project_with_chats(tmp_path / "a", "one", "two", "three")
    p.create_session(title="child", parent_id="x")  # a subagent's chat is not listed
    p.store.close()
    n, recent = home.recent_chats(p.state, limit=2)
    assert n == 3 and [r["title"] for r in recent] == ["three", "two"]
    assert recent[0]["directory"] == str((tmp_path / "a").resolve())
    assert home.recent_chats(tmp_path / "nowhere") == (0, [])


def test_the_projects_route_lists_every_project_and_marks_this_one(live, tmp_path):
    other = _project_with_chats(tmp_path / "notes", "a note")
    other.store.close()
    (tmp_path / "looked-at").mkdir()
    Project(tmp_path / "looked-at").store.close()  # opened once, never chatted in: not listed
    (tmp_path / "set-up").mkdir()
    (tmp_path / "set-up" / "Trainfile").write_text("goal  my own coding model\n")
    Project(tmp_path / "set-up").store.close()  # `opentrain web` set it up: listed before its first chat
    c = live.client(live.proj)
    c.post("/api/session", {"title": "here"})
    got = {p["name"]: p for p in c.get("/api/projects")["projects"]}
    assert got[live.proj.name]["current"] and got[live.proj.name]["chats"] == 1
    assert got["notes"]["chats"] == 1 and not got["notes"]["current"] and got["notes"]["git"] is False
    assert got["notes"]["recent"][0]["title"] == "a note"
    assert "looked-at" not in got
    assert got["set-up"]["chats"] == 0 and not got["set-up"]["current"]


def test_folder_suggestions_follow_what_was_typed(live, tmp_path):
    for name in ("alpha", "alps", "beta", ".hidden"):
        (tmp_path / name).mkdir()
    (tmp_path / "afile").write_text("x")
    import json
    import urllib.request

    c = live.client(live.proj)
    req = urllib.request.Request(c._url("/api/folders", {"prefix": str(tmp_path / "al")}), headers=c.headers)
    with urllib.request.urlopen(req) as r:
        got = json.loads(r.read())["folders"]
    assert got == [str(tmp_path / "alpha"), str(tmp_path / "alps")]
    assert str(tmp_path / ".hidden") not in home.folders(str(tmp_path) + os.sep)
    assert home.folders(str(tmp_path / ".h")) == [str(tmp_path / ".hidden")]
    assert home.folders(str(tmp_path / "missing" / "x")) == []


def test_a_path_typed_with_a_tilde_stays_short(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "Desktop" / "projects").mkdir(parents=True)
    assert home.folders("~/Des") == ["~/Desktop"]
    assert home.folders("~/Desktop/") == ["~/Desktop/projects"]
    assert home.folders(str(tmp_path / "Des")) == [str(tmp_path / "Desktop")]  # typed in full, stays full


def test_the_project_route_names_the_folder_a_tilde_path_means(live, monkeypatch):
    import json
    import urllib.request

    monkeypatch.setenv("HOME", str(live.proj.parent))
    c = live.client(live.proj)
    req = urllib.request.Request(c._url("/api/project", {"directory": f"~/{live.proj.name}"}), headers=c.headers)
    with urllib.request.urlopen(req) as r:
        got = json.loads(r.read())
    assert got["folder"] == str(live.proj.resolve()) and got["directory"] == str(live.proj.resolve())


def test_a_tab_naming_no_folder_opens_the_last_project_not_the_home_folder(tmp_path, monkeypatch):
    from opentrain.server.app import Hub

    monkeypatch.setenv("HOME", str(tmp_path))
    proj = tmp_path / "work"
    _project_with_chats(proj, "a chat").store.close()
    hub = Hub(tmp_path)  # a service starts in the home folder
    try:
        assert hub.fallback() == proj and hub.project().directory == proj.resolve()
    finally:
        hub.close()
    empty = Hub(tmp_path / "work")  # started in a project folder: that folder, as before
    try:
        assert empty.fallback() == tmp_path / "work"
    finally:
        empty.close()


def test_the_home_folder_is_refused_as_a_project_and_ignored_as_a_tab_folder(live, monkeypatch):
    import json
    import urllib.error
    import urllib.request

    monkeypatch.setenv("HOME", str(live.proj.parent))
    c = live.client(live.proj)
    for asked in ("~", "~/", str(live.proj.parent), "/"):
        req = urllib.request.Request(c._url("/api/project", {"directory": asked}), headers=c.headers)
        try:
            urllib.request.urlopen(req)
            raise AssertionError(f"{asked} was opened as a project")
        except urllib.error.HTTPError as e:
            assert e.code == 400 and "home folder" in json.loads(e.read())["error"]["message"]


def test_a_project_whose_folder_is_gone_is_not_listed(live, tmp_path):
    import shutil

    gone = _project_with_chats(tmp_path / "pytest-tmp", "a test's chat")
    gone.store.close()
    shutil.rmtree(tmp_path / "pytest-tmp")
    c = live.client(live.proj)
    names = {p["name"] for p in c.get("/api/projects")["projects"]}
    assert "pytest-tmp" not in names and live.proj.name in names

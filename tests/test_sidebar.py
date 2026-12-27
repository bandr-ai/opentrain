"""The sidebar's facts: where each chat of every project stands, an order that opening a project never changes,
hidden projects, two folders with one name, search, and the event stream that keeps it live."""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from pathlib import Path

from opentrain.kernel import home
from opentrain.kernel.project import Project
from opentrain.server import sidebar


def _project(folder: Path) -> Project:
    folder.mkdir(parents=True, exist_ok=True)
    p = Project(folder)
    home.touch(p.state, folder)
    return p


def _reply(p: Project, sid: str, text: str, finish: str = "stop", role: str = "assistant") -> None:
    m = p.store.create("message", {"session_id": sid, "role": role, "finish": finish,
                                   "error": "no credit" if finish == "error" else None, "time": {"completed": 100.0}})
    p.store.create("part", {"session_id": sid, "message_id": m["id"], "type": "text", "text": text})


def _query(c, path: str, **q):
    with urllib.request.urlopen(urllib.request.Request(c._url(path, q), headers=c.headers)) as r:
        return json.loads(r.read())


def _listed(c) -> dict[str, dict]:
    return {p["root"]: p for p in c.get("/api/projects")["projects"]}


def test_where_each_chat_stands_is_read_without_opening_its_project(tmp_path):
    p = _project(tmp_path / "a")
    ids = {t: p.create_session(title=t)["id"] for t in ("plan", "job", "failed", "fine", "gone", "empty plan")}
    child = p.create_session(title="helper", parent_id=ids["job"])["id"]
    p.store.create("plan", {"session_id": ids["plan"], "approved": False, "steps": [{"id": "s1"}]})
    p.store.create("plan", {"session_id": ids["empty plan"], "approved": False, "steps": []})
    p.store.create("job", {"session_id": child, "kind": "train", "title": "Train", "state": "running", "progress": 0.42,
                           "backend_job": "fc-1"})
    p.store.create("job", {"session_id": ids["gone"], "kind": "eval", "title": "Score", "state": "running"})
    p.store.create("job", {"session_id": ids["fine"], "kind": "train", "title": "Old", "state": "succeeded", "backend_job": "x"})
    _reply(p, ids["failed"], "half an answer", finish="error")
    _reply(p, ids["fine"], "done")
    p.store.close()
    n, rows = sidebar.chats(p.state, None)
    got = {r["title"]: r for r in rows}
    assert n == 6 and "helper" not in got
    assert [t for t, r in got.items() if r["waiting"]] == ["plan"]
    assert got["job"]["job"] == {"kind": "train", "title": "Train", "progress": 0.42}  # its subagent's job
    # nobody follows this project, and a job of the server's own ended with the server: not said to run
    assert "gone" not in got or got["gone"]["job"] is None
    assert home.open_work(p.state, followed=True)["jobs"].keys() == {ids["job"], ids["gone"]}
    assert got["failed"]["failed"] and not got["fine"]["failed"] and got["fine"]["replied"] == 100.0


def test_a_chat_that_waits_or_works_is_listed_however_old(tmp_path):
    p = _project(tmp_path / "a")
    old = p.create_session(title="old plan")["id"]
    p.store.create("plan", {"session_id": old, "approved": False, "steps": [{"id": "s1"}]})
    for i in range(home.RECENT + 2):
        p.create_session(title=f"chat {i}")
    p.store.close()
    n, rows = sidebar.chats(p.state, None)
    assert n == home.RECENT + 3 and [r["title"] for r in rows][-1] == "old plan" and len(rows) == home.RECENT + 1


def test_search_finds_titles_and_what_was_said_in_every_project(live, tmp_path):
    a, b = _project(tmp_path / "work" / "a"), _project(tmp_path / "work" / "b")
    a.create_session(title="Voice clone")
    s = b.create_session(title="Something else")["id"]
    _reply(b, s, "We could tune the voice model at 100% speed with a longer warmup before the loss settles down.")
    tool = b.store.create("message", {"session_id": s, "role": "synthetic"})
    b.store.create("part", {"session_id": s, "message_id": tool["id"], "type": "text", "text": "voice internals"})
    c = live.client(live.proj)
    got = _query(c, "/api/chats", q="VOICE")["chats"]
    assert {(r["project"], r["title"]) for r in got} == {("a", "Voice clone"), ("b", "Something else")}
    assert next(r for r in got if r["project"] == "b")["said"].startswith("We could tune the voice model")
    assert [r["title"] for r in _query(c, "/api/chats", q="100%")["chats"]] == ["Something else"]
    assert _query(c, "/api/chats", q="1_0%")["chats"] == []  # typed signs are the signs, not patterns
    assert [r["title"] for r in _query(c, "/api/chats", root=str(b.directory))["chats"]] == ["Something else"]


def test_listing_all_chats_of_another_project_only_reads_it(live, tmp_path):
    """"N more" sent the other project's folder with its request, and the server opened it for that: the jobs it had
    running were marked failed and its MCP servers started."""
    b = _project(tmp_path / "work" / "b")
    s = b.create_session(title="Long run")["id"]
    job = b.store.create("job", {"session_id": s, "kind": "eval", "title": "Score", "state": "running"})["id"]
    b.store.close()
    project_json = (b.state / "project.json").read_text()
    c = live.client(live.proj)
    c.get("/api/session")
    there = live.client(b.directory)  # as the sidebar asks: with that project's folder
    assert [r["title"] for r in _query(there, "/api/chats", root=str(b.directory))["chats"]] == ["Long run"]
    assert [r["title"] for r in _query(there, "/api/chats", q="long")["chats"]] == ["Long run"]
    assert str(b.state) not in live.hub.by_state
    assert (b.state / "project.json").read_text() == project_json  # not moved up as the one used last
    again = Project(b.directory)
    assert again.store.get("job", job)["state"] == "running"
    again.store.close()


def test_opening_a_project_never_moves_it_and_the_person_can(live, tmp_path):
    a, b = _project(tmp_path / "work" / "a"), _project(tmp_path / "work" / "b")
    for p in (a, b):
        p.create_session(title="hi")
        p.store.close()
    c = live.client(live.proj)
    c.post("/api/session", {"title": "here"})
    first = list(_listed(c))
    for p in (a, b, a):
        live.client(p.directory).get("/api/session")
        assert list(_listed(c)) == first
    wanted = [str(b.directory), str(live.proj.resolve()), str(a.directory)]
    c.post("/api/projects/arrange", {"order": wanted})
    assert list(_listed(c)) == wanted
    new = _project(tmp_path / "work" / "new")
    new.create_session(title="hi")
    assert list(_listed(c)) == [str(new.directory), *wanted]


def test_a_temporary_folder_is_hidden_until_the_person_shows_it(live, tmp_path, monkeypatch):
    monkeypatch.setattr(sidebar.tempfile, "gettempdir", lambda: str(tmp_path / "temp"))
    monkeypatch.setattr(sidebar, "_temporary", lambda root, real=sidebar._temporary: "temp" in Path(root).parts and real(root))
    t, w = _project(tmp_path / "temp" / "x"), _project(tmp_path / "work" / "w")
    for p in (t, w):
        p.create_session(title="hi")
    c = live.client(live.proj)
    got = _listed(c)
    assert got[str(t.directory)]["hidden"] and not got[str(w.directory)]["hidden"]
    c.post("/api/projects/arrange", {"hidden": {str(t.directory): False, str(w.directory): True}})
    got = _listed(c)
    assert not got[str(t.directory)]["hidden"] and got[str(w.directory)]["hidden"]
    assert Path(w.directory).is_dir() and w.sessions()  # hidden, not deleted


def test_two_folders_with_one_name_say_where_they_are():
    def rows(*roots):
        return [{"root": r, "name": Path(r).name, "created": i, "hidden": False} for i, r in enumerate(roots)]

    got = rows("/u/projects/app", "/u/runs/02-trl/app", "/u/other")
    sidebar.tell_apart(got)
    assert [p.get("where") for p in got] == [None, "02-trl", None]
    got = rows("/u/a/x/app", "/u/b/x/app", "/u/c/app")
    sidebar.tell_apart(got)
    assert [p.get("where") for p in got] == [None, "b/x", "c"]


def _stream(live, folder: Path, **q):
    """Collect a tab's event stream in the background."""
    c, got = live.client(folder), []

    def read():
        try:
            with urllib.request.urlopen(urllib.request.Request(c._url("/api/event", q), headers=c.headers), timeout=20) as r:
                for line in r:
                    if line.startswith(b"data:"):
                        got.append(json.loads(line[5:]))
        except Exception:  # noqa: BLE001 - the server stops under it at the end of the test
            pass

    threading.Thread(target=read, daemon=True).start()
    _until(lambda: got)
    return got


def _until(true, seconds: float = 10):
    end = time.time() + seconds
    while not true():
        assert time.time() < end, "timed out"
        time.sleep(0.05)


def test_a_tab_hears_that_another_project_changed_but_not_what_was_said(live, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    app, plain = _stream(live, live.proj, others="1"), _stream(live, live.proj)
    s = live.client(other).post("/api/session", {"title": "a secret title"})
    live.hub.project(other).store.publish("part.delta", {"session_id": s["id"], "text": "hush"}, durable=False)
    live.client(live.proj).post("/api/session", {"title": "mine"})
    for got in (app, plain):
        _until(lambda got=got: any(e["type"] == "session.created" and not e.get("elsewhere") for e in got))
    away = [e for e in app if e.get("elsewhere")]
    assert [e["type"] for e in away] == ["session.created"] and away[0]["data"] == {}
    assert not any(e.get("elsewhere") for e in plain) and "secret" not in json.dumps(app + plain)


def test_a_tab_opened_on_a_worktree_hears_its_project(live, tmp_path):
    import subprocess

    repo, tree = tmp_path / "repo", tmp_path / "tree"
    run = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=repo, check=True, capture_output=True)  # noqa: E731
    repo.mkdir()
    run("init", "-q")
    run("commit", "-q", "--allow-empty", "-m", "x")
    run("worktree", "add", "-q", str(tree))
    got = _stream(live, tree)
    live.client(tree).post("/api/session", {"title": "from the worktree"})
    _until(lambda: any(e["type"] == "session.created" for e in got))


def test_a_page_that_cannot_be_read_does_not_take_the_list_down(live, tmp_path):
    p = _project(tmp_path / "work" / "a")
    p.create_session(title="hi")
    bad = p.state / "artifacts" / "bad"
    bad.mkdir(parents=True)
    (bad / "v1.json").write_text('{"id": "bad", "kind": "pa')
    p.store.close()
    c = live.client(live.proj)
    assert _listed(c)[str(p.directory)]["chats"] == 1
    assert _query(c, "/api/chats", q="hi")["chats"]


def test_an_order_that_cannot_be_read_is_not_written_over(live, tmp_path):
    c = live.client(live.proj)
    c.post("/api/session", {"title": "here"})
    _listed(c)
    f = sidebar._file()
    f.write_text('{"order": ["/x"], "hidden": {"/y": tr')
    assert _listed(c)
    assert f.read_text() == '{"order": ["/x"], "hidden": {"/y": tr'


def test_search_finds_a_word_in_any_script_whatever_its_case(tmp_path):
    p = _project(tmp_path / "a")
    sid = p.create_session()["id"]
    _reply(p, sid, "Trained on \u00dcn\u00efcode and \u00c9CLAIR voices, 50% off_x")
    for find in ("\u00e9clair", "\u00c9clair", "\u00fcn\u00cfCODE", "trained", "50%", "off_x"):
        n, got = home.recent_chats(Path(p.state), find=find)
        assert [c["id"] for c in got] == [sid] and "voices" in got[0]["said"], find
    for find in ("offxx", "5%0", "' OR 1=1"):
        assert home.recent_chats(Path(p.state), find=find)[1] == []


def test_a_tab_opened_on_a_worktree_stays_in_the_worktree(live, tmp_path):
    """The worktree is listed under its project's main checkout: a tab whose address named no folder took that one,
    and its next chat edited the main checkout."""
    import subprocess

    repo, tree = tmp_path / "repo", tmp_path / "tree"
    run = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=repo, check=True, capture_output=True)  # noqa: E731
    repo.mkdir()
    run("init", "-q")
    run("commit", "-q", "--allow-empty", "-m", "x")
    run("worktree", "add", "-q", str(tree))
    got = live.client(tree).get("/api/projects")
    assert [p["root"] for p in got["projects"] if p["current"]] == [str(repo.resolve())]
    assert got["folder"] == str(tree.resolve())


def test_another_projects_job_is_heard_only_when_it_changes_what_the_sidebar_shows():
    def seen(type_, **data):
        return sidebar.glimpse({"type": type_, "time": 1.0, "data": {"id": "j", "session_id": "s", **data}})

    assert seen("job.updated", series={"loss": [[0, 1]]}, rows_n=40, detail="step 4") is None  # what it prints
    assert seen("job.warning", kind="slow") is None
    assert seen("job.updated", progress=0.4, detail="step 4")["data"] == {"progress": True}  # which, never to what
    assert seen("job.updated", state="succeeded", title="a secret")["data"] == {"state": True, "title": True}
    assert seen("job.created", title="a secret")["data"] == {} and seen("session.updated", title="x")["data"] == {}

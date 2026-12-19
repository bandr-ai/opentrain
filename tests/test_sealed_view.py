"""The person reads their own sealed items in the web app; the agent, its tools and training never can.

Sealed content is served only to a browser signed in by a link the person's terminal made from the cookie key
(``opentrain web``). The server password, a cookie from a pairing link the agent can ask for, and no
credentials at all get 403; the agent's shell cannot read the cookie key; and reading leaves no trace of the
content in the event store or the logs.
"""

from __future__ import annotations

import hashlib
import hmac
import http.client
import json
import logging
import sys
import time
import urllib.parse
from http.cookies import SimpleCookie
from pathlib import Path

import pytest

from opentrain.app.commands.top import _person_link
from opentrain.data.tasks import Task, task_toml
from opentrain.evals import scores
from opentrain.kernel import sandbox
from opentrain.kernel.engines.scripted import ScriptedProvider
from opentrain.kernel.state import state_dir, write_json
from opentrain.server.app import COOKIE, PERSON_COOKIE, Auth, person_link_code
from opentrain.server.service import cookie_key_path

SECRET = "Make the zorbulate-7f3a export keep invoice rounding stable across currencies"
PATCH = "diff --git a/zorb.py b/zorb.py\n+ROUNDING_7F3A = 'bankers'\n"


def _sealed_task(state: Path, tid: str = "widget-s1-abc123") -> str:
    t = Task(task_id=tid, instruction=SECRET, repo="/r/widget", base_commit="a" * 40, reference_commit="b" * 40,
             test_command="pytest tests/test_zorb.py", test_files=("tests/test_zorb.py",), source_session="tr1",
             created_at="2026-11-01T10:00:00+00:00")
    f = state / "heldout" / tid
    (f / "tests").mkdir(parents=True)
    (f / "task.toml").write_text(task_toml(t))
    (f / "instruction.md").write_text(SECRET)
    (f / "tests" / "test.sh").write_text("#!/bin/sh\npytest tests/test_zorb.py\n")
    write_json(f / "controls.json", {"reference": True, "noop": False, "wrong": None, "seconds": 2.5})
    path = scores.path(state, "base")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, {"name": "base", "scores": [{"task_id": tid, "passed": False, "seconds": 41.0, "tokens": 900}]})
    a = state / "heldout" / "attempts" / "x1"
    a.mkdir(parents=True)
    write_json(a / "attempt.json", {"task_id": tid, "model": "base-model", "passed": False, "seconds": 41.0,
                                    "tool_calls": 7, "patch": PATCH, "end_reason": "finished",
                                    "messages": [{"role": "user", "content": SECRET}, {"role": "assistant", "content": "x"}]})
    return tid


def _trace(state: Path) -> None:
    """A trace example from the session the sealed task came from: sealed too."""
    (state / "traces").mkdir(parents=True, exist_ok=True)
    ex = {"messages": [{"role": "user", "content": "zorbulate the invoices, the 7f3a way"},
                       {"role": "assistant", "content": "Done."}],
          "meta": {"trace": "tr1", "request": "0", "agent": "claude-code", "repo": "", "at": "2026-11-20T10:00:00+00:00"}}
    (state / "traces" / "examples.jsonl").write_text(json.dumps(ex) + "\n")


def _request(live, path: str, *, cookies: dict | None = None, password: str | None = None,
             query: dict | None = None) -> tuple[int, dict, http.client.HTTPResponse]:
    q = urllib.parse.urlencode({"directory": str(live.proj), **(query or {})})
    headers = {}
    if cookies:
        headers["Cookie"] = "; ".join(f"{k}={v}" for k, v in cookies.items())
    if password is not None:
        import base64

        headers["Authorization"] = "Basic " + base64.b64encode(f"opentrain:{password}".encode()).decode()
    conn = http.client.HTTPConnection("127.0.0.1", live.port, timeout=30)
    conn.request("GET", f"{path}?{q}" if "?" not in path else path, headers=headers)
    r = conn.getresponse()
    raw = r.read()
    try:
        body = json.loads(raw) if raw else {}
    except ValueError:
        body = {}
    return r.status, body, r


def _sign_in(live, link: str) -> dict[str, str]:
    """Open a sign-in link the way a browser does: the cookies it sets."""
    parts = urllib.parse.urlsplit(link)
    conn = http.client.HTTPConnection("127.0.0.1", live.port, timeout=30)
    conn.request("GET", f"{parts.path}?{parts.query}")
    r = conn.getresponse()
    r.read()
    if r.status == 403:  # a link already used (or not signed with the server's key): the "sign in again" page
        return {}
    assert r.status == 302
    jar: SimpleCookie = SimpleCookie()
    for h in r.headers.get_all("Set-Cookie") or []:
        jar.load(h)
    return {k: v.value for k, v in jar.items()}


def _person(live) -> dict[str, str]:
    link = _person_link(live.client(live.proj), "/")
    assert link and "/auth/connect/p." in link
    return _sign_in(live, link)


def test_the_persons_browser_reads_a_sealed_task_in_full(live):
    state = state_dir(live.proj)
    tid = _sealed_task(state)
    live.hub.project(live.proj)
    browser = _person(live)
    assert PERSON_COOKIE in browser and COOKIE in browser
    assert _request(live, "/api/sealed", cookies=browser)[1] == {"person": True}
    status, t, _ = _request(live, f"/api/sealed/tasks/{tid}", cookies=browser)
    assert status == 200, t
    assert t["instruction"] == SECRET and t["repo"] == "/r/widget" and t["base_commit"] == "a" * 40
    assert t["test_command"] == "pytest tests/test_zorb.py" and "pytest" in t["verifier"]
    assert t["controls"]["reference"] is True and t["controls"]["noop"] is False
    assert t["columns"] == ["base"] and t["results"]["base"]["passed"] is False
    assert t["attempts"] == [{"model": "base-model", "passed": False, "seconds": 41.0, "tool_calls": 7, "steps": 1,
                              "end_reason": "finished", "error": None, "patch": PATCH}]
    assert _request(live, "/api/sealed/tasks/nope", cookies=browser)[0] == 404
    assert _request(live, "/api/sealed/tasks/..", cookies=browser)[0] == 404


def test_the_agents_credentials_get_403(live):
    state = state_dir(live.proj)
    tid = _sealed_task(state)
    _trace(state)
    live.hub.project(live.proj)
    paths = [f"/api/sealed/tasks/{tid}", "/api/sealed/traces/tr1:0"]
    paired = _sign_in(live, live.client(live.proj).post("/api/pair")["url"] + "?next=/")  # the agent can ask for one
    assert PERSON_COOKIE not in paired
    browser = _person(live)
    forged = {PERSON_COOKIE: paired[COOKIE]}  # a session cookie is signed for another scope
    for path in paths:
        for who in [{"password": live.password}, {}, {"cookies": paired}, {"cookies": forged},
                    {"cookies": browser, "password": live.password}]:  # a tool's password next to the cookie
            status, body, _ = _request(live, path, **who)
            # 401: not signed in at all (no password, no valid session); 403: signed in, but not as the person
            assert status in (401, 403) and SECRET not in json.dumps(body), (path, who, body)
            assert "opentrain web" in body["error"]["message"]
    assert _request(live, "/api/sealed", password=live.password)[1] == {"person": False}
    # the agent's own client (the one its tools and the MCP bridge use)
    from opentrain.app.client import ClientError

    with pytest.raises(ClientError) as e:
        live.client(live.proj).get(f"/api/sealed/tasks/{tid}")
    assert e.value.status == 403
    # the sealed trace opens for the person only; the old route still refuses everyone
    status, ex, _ = _request(live, "/api/sealed/traces/tr1:0", cookies=browser)
    assert status == 200 and ex["sealed"] and "7f3a" in json.dumps(ex["messages"])
    assert _request(live, "/api/traces/examples/tr1:0", cookies=browser)[0] == 403


def test_a_person_link_works_once_and_only_with_the_key_on_disk(live, tmp_path, monkeypatch):
    c = live.client(live.proj)
    link = _person_link(c, "/")
    assert PERSON_COOKIE in _sign_in(live, link)
    assert PERSON_COOKIE not in _sign_in(live, link)  # opened again: no second person cookie
    monkeypatch.setenv("OPENTRAIN_COOKIE_KEY_FILE", str(tmp_path / "other.key"))
    (tmp_path / "other.key").write_bytes(b"k" * 32)
    assert PERSON_COOKIE not in _sign_in(live, _person_link(c, "/"))  # signed with a key that is not the server's
    (tmp_path / "other.key").unlink()
    assert _person_link(c, "/") is None  # no key to read (as inside the agent's sandbox): no person link
    auth = Auth("pw")
    assert not auth.person_ok(auth.token()) and auth.person_ok(auth.person_token())
    assert not auth.redeem_person(f"p.{int(time.time()) + 10**6}.n.{'0' * 64}")


NO_KEY = "/dev/null/opentrain-cookie.key"  # a key file that can be neither read nor made


def test_no_key_on_disk_means_no_person_sign_in(monkeypatch):
    """The review's reproduction: with no key file, the session key is worked out from the password, which the
    agent holds. A person link or cookie signed with it must not work."""
    monkeypatch.setenv("OPENTRAIN_COOKIE_KEY_FILE", NO_KEY)
    from_password = hashlib.sha256(b"opentrain-cookie:known-password").digest()
    auth = Auth("known-password")
    assert auth.person_key is None
    assert not auth.redeem_person(person_link_code(from_password))
    exp = str(int(time.time()) + 3600)
    forged = f"{exp}.{hmac.new(from_password, f'person:{exp}'.encode(), hashlib.sha256).hexdigest()}"
    assert not auth.person_ok(forged)
    assert Auth("known-password").token_ok(auth.token())  # session cookies still work, as the password does


@pytest.fixture
def keyless(monkeypatch):
    monkeypatch.setenv("OPENTRAIN_COOKIE_KEY_FILE", NO_KEY)


def test_sealed_routes_refuse_when_the_key_file_is_unusable(keyless, live):
    state = state_dir(live.proj)
    tid = _sealed_task(state)
    live.hub.project(live.proj)
    from_password = hashlib.sha256(b"opentrain-cookie:" + live.password.encode()).digest()
    link = f"{live.url}/auth/connect/{person_link_code(from_password)}?next=/"
    exp = str(int(time.time()) + 3600)
    forged = {PERSON_COOKIE: f"{exp}.{hmac.new(from_password, f'person:{exp}'.encode(), hashlib.sha256).hexdigest()}"}
    parts = urllib.parse.urlsplit(link)
    conn = http.client.HTTPConnection("127.0.0.1", live.port, timeout=30)
    conn.request("GET", f"{parts.path}?{parts.query}")
    r = conn.getresponse()
    r.read()
    assert PERSON_COOKIE not in (r.headers.get("Set-Cookie") or "")
    assert _person_link(live.client(live.proj), "/") is None  # no key to read: no link either
    for path, q in [(f"/api/sealed/tasks/{tid}", None), ("/api/board/grid", {"dataset": "x", "reveal": "1"})]:
        for who in [{"cookies": forged}, {"password": live.password}, {}]:
            status, body, _ = _request(live, path, query=q, **who)
            assert status in (401, 403) and SECRET not in json.dumps(body), (path, who, body)
            if status == 403:  # signed in (the password): why the person's own sign-in cannot work here
                assert NO_KEY in body["error"]["message"] and "chmod 600" in body["error"]["message"]
    assert _request(live, "/api/sealed", cookies=forged, password=live.password)[1] == {"person": False}


def test_held_out_rows_are_revealed_to_the_person_only(live):
    c = live.client(live.proj)
    content = "".join(json.dumps({"question": f"q{i}", "answer": "done"}) + "\n" for i in range(30))
    c.post("/api/dataset/bd/upload", {"filename": "bd.jsonl", "content": content})
    c.patch("/api/dataset/bd", {"grader": {"type": "exact"}})
    ScriptedProvider.register("bd-good", [])
    c.post("/api/dataset/bd/eval", {"model": "scripted/bd-good"})
    t0 = time.time()
    while not [j for j in c.get("/api/job") if j["kind"] == "eval" and j["state"] != "running"]:
        assert time.time() - t0 < 15
        time.sleep(0.1)
    q = {"dataset": "bd", "reveal": "1"}
    status, body, _ = _request(live, "/api/board/grid", password=live.password, query=q)
    assert status == 403 and "prompt" not in json.dumps(body)
    assert _request(live, "/api/board/grid", query=q)[0] == 401  # not signed in at all
    assert "prompt" not in c.get("/api/board/grid", dataset="bd")["rows"][0]  # counts and pass/fail stay open
    status, g, _ = _request(live, "/api/board/grid", cookies=_person(live), query=q)
    r = g["rows"][0]
    assert status == 200 and r["prompt"].startswith("q") and r["reference"] == "done"
    assert r["cells"]["scripted/bd-good"]["answer"]


def test_reading_sealed_items_leaves_no_trace_in_events_or_logs(live, caplog):
    state = state_dir(live.proj)
    tid = _sealed_task(state)
    _trace(state)
    p = live.hub.project(live.proj)
    before = len(p.store.events(limit=5000))
    browser = _person(live)
    with caplog.at_level(logging.DEBUG):
        assert _request(live, f"/api/sealed/tasks/{tid}", cookies=browser)[0] == 200
        assert _request(live, "/api/sealed/traces/tr1:0", cookies=browser)[0] == 200
        assert _request(live, f"/api/sealed/tasks/{tid}", password=live.password)[0] == 403
    events = p.store.events(limit=5000)
    assert len(events) == before and "7f3a" not in json.dumps(events, default=str)
    assert "7f3a" not in caplog.text and "zorbulate" not in caplog.text
    for f in state.rglob("*"):  # job logs, run records, the event store: none holds the task's words
        if f.is_file() and "heldout" not in f.relative_to(state).parts and f.name != "examples.jsonl":
            assert b"zorbulate-7f3a" not in f.read_bytes(), f
    for f in (Path(live.proj).parent / "xdg_state_home").rglob("*"):
        if f.is_file():
            assert b"zorbulate-7f3a" not in f.read_bytes(), f


def test_the_sandbox_walls_off_the_cookie_key(tmp_path, monkeypatch):
    key = tmp_path / "cookie.key"
    key.write_bytes(b"k" * 32)
    monkeypatch.setenv("OPENTRAIN_COOKIE_KEY_FILE", str(key))
    assert f'(deny file-read* file-write* (literal "{key.resolve()}"))' in sandbox.seatbelt_profile()
    monkeypatch.setattr(sandbox, "kind", lambda: "bwrap")
    argv = sandbox.wrap(["true"])
    assert argv[argv.index(str(key.resolve())) - 2:argv.index(str(key.resolve()))] == ["--ro-bind", "/dev/null"]


@pytest.mark.skipif(sandbox.kind() not in ("seatbelt", "bwrap"), reason="no OS sandbox here")
def test_the_agents_shell_cannot_read_the_cookie_key(live):
    key = cookie_key_path()
    assert key.exists()  # the server made it at start
    code = f"print(open({str(key)!r}, 'rb').read().hex())"
    c = live.client(live.proj)
    ScriptedProvider.register("ck", [[{"tool": "shell", "input": {"command": f"{sys.executable} -c \"{code}\""}}], ["ok"]])
    s = c.post("/api/session", {"model": "scripted/ck",
                                "permissions": [{"action": "*", "resource": "*", "effect": "allow"}]})
    c.post(f"/api/session/{s['id']}/prompt", {"text": "go"})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 30})
    t = [p["tool"] for m in c.get(f"/api/session/{s['id']}/message") for p in m["parts"] if p["type"] == "tool"][0]
    assert key.read_bytes().hex() not in t["output"], t["output"][-400:]


def test_on_linux_the_confined_command_can_read_and_write_its_own_scratch(tmp_path, monkeypatch):
    # the scratch lives under the hidden evaluator folder (and often /tmp): its bind comes after both
    state = tmp_path / "state"
    scratch = state / "evaluator" / "predict-1"
    scratch.mkdir(parents=True)
    sandbox.register(state)
    monkeypatch.setattr(sandbox, "kind", lambda: "bwrap")
    argv = sandbox.confine(["true"], scratch)
    s = str(scratch.resolve())
    at = argv.index("--bind")
    assert argv[at:at + 3] == ["--bind", s, s] and argv[-1] == "true"
    assert at > argv.index("--tmpfs") and at > argv.index(str((state / "evaluator").resolve()))

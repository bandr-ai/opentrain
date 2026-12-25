import json
import threading
import time
import urllib.request

import pytest
from harness import NO_GRAPH

from opentrain.app.client import Client, ClientError
from opentrain.server import service


def test_health_and_auth(live):
    c = live.client(live.proj)
    assert c.get("/api/health")["ok"] is True
    bad = Client(live.url, "wrong", live.proj)
    with pytest.raises(ClientError) as e:
        bad.get("/api/health")
    assert e.value.status == 401


def test_host_header_is_checked(live):
    req = urllib.request.Request(live.url + "/api/health", headers={"Host": "evil.example:80"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 403


def test_sessions_crud_and_project_scoping(live, tmp_path):
    c = live.client(live.proj)
    s = c.post("/api/session", {"title": "first"})
    assert s["id"].startswith("ses_") and s["agent"] == "train"
    assert [x["id"] for x in c.get("/api/session")] == [s["id"]]
    other = tmp_path / "other"
    other.mkdir()
    assert live.client(other).get("/api/session") == []
    c.patch(f"/api/session/{s['id']}", {"title": "renamed"})
    assert c.get(f"/api/session/{s['id']}")["title"] == "renamed"
    assert c.get(f"/api/session/{s['id']}/message") == []
    with pytest.raises(ClientError) as e:
        c.get("/api/session/ses_nope")
    assert e.value.status == 404
    c.delete(f"/api/session/{s['id']}")
    assert c.get("/api/session") == []
    log = c.get("/api/event/log")
    assert log["verified"] and [e["type"] for e in log["events"]][:2] == ["session.created", "session.updated"]


def test_event_stream_delivers_project_events(live):
    c = live.client(live.proj)
    got = []

    def listen():
        for ev in c.events():
            got.append(ev)
            if ev["type"] == "session.created":
                return

    t = threading.Thread(target=listen, daemon=True)
    t.start()
    time.sleep(0.3)
    c.post("/api/session", {"title": "x"})
    t.join(5)
    assert got[0]["type"] == "server.connected" and got[-1]["type"] == "session.created"


def test_pairing_gives_a_cookie_once(live, monkeypatch):
    c = live.client(live.proj)
    link = c.post("/api/pair")["url"]
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor())
    opener.open(link.replace("/auth/connect", "/auth/connect") + "?next=/api/health")
    # the same browser opening the link again (it was opened, then clicked) just goes on, signed in
    assert json.loads(opener.open(link + "?next=/api/health").read())["ok"]
    with pytest.raises(urllib.error.HTTPError) as e:  # another browser cannot reuse it
        urllib.request.build_opener(urllib.request.HTTPCookieProcessor()).open(link)
    assert e.value.code == 403
    # the cookie from the first use authenticates
    assert json.loads(opener.open(live.url + "/api/health").read())["ok"]


def test_pairing_only_redirects_within_the_server(live):
    from opentrain.server.app import safe_next

    assert safe_next("/?directory=/x") == "/?directory=/x"
    for bad in ("https://evil.example", "//evil.example/x", "/\\evil.example", "", None, "evil",
                "/\t/evil.example", "/\n//evil.example", "/%09/evil.example", "/%2F%2Fevil.example",
                "/%5Cevil.example", "/\r/evil.example"):
        assert safe_next(bad) == "/", bad
    assert safe_next("/?directory=/Users/a b/项目") == "/?directory=/Users/a b/项目"


def _auth() -> dict:
    import base64

    return {"Authorization": "Basic " + base64.b64encode(b"opentrain:pw").decode()}


def test_sign_in_is_needed_on_this_machine_too_and_other_sites_are_refused(live):
    # no credentials at all: refused, on localhost too (any local process could otherwise run commands)
    for path in ("/api/session", "/api/health"):
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(live.url + path)
        assert e.value.code == 401
    assert json.loads(urllib.request.urlopen(urllib.request.Request(live.url + "/api/health",
                                                                    headers=_auth())).read())["sign_in"] is True
    # a page on another site (or another port of this machine) using the person's browser is refused
    port = live.url.rsplit(":", 1)[1]
    for headers in ({"Origin": "https://evil.example"}, {"Sec-Fetch-Site": "cross-site"},
                    {"Sec-Fetch-Site": "same-site"}, {"Origin": "http://localhost:3000"},
                    {"Origin": f"http://localhost:{int(port) + 1}"}, {"Origin": "null"}):
        req = urllib.request.Request(live.url + "/api/session", headers={**headers, **_auth()})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        assert e.value.code == 403, headers
    # the app's own page is fine
    for headers in ({"Origin": live.url}, {"Sec-Fetch-Site": "same-origin"}, {"Sec-Fetch-Site": "none"}):
        ok = urllib.request.Request(live.url + "/api/health", headers={**headers, **_auth()})
        assert json.loads(urllib.request.urlopen(ok).read())["ok"]


def test_a_local_process_without_the_password_cannot_run_commands(live, monkeypatch):
    """The audit's repro: a candidate model's shell on this machine calling the API with no credential to start a
    command job that echoes a key, then reading it back from the job's log."""
    monkeypatch.setenv("HF_TOKEN", "hf_SECRETVALUE1234567890abcd")
    body = json.dumps({"name": "job_command", "input": {"title": "x", "command": "echo T=$HF_TOKEN", "view": NO_GRAPH}}).encode()
    req = urllib.request.Request(live.url + "/api/outside/call", data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 401


def test_a_url_encoded_project_header_is_decoded(live, tmp_path):
    import urllib.parse

    proj = tmp_path / "项目 x"
    proj.mkdir()
    req = urllib.request.Request(live.url + "/api/session",
                                 headers={"X-OpenTrain-Directory": urllib.parse.quote(str(proj)), **_auth()})
    assert json.loads(urllib.request.urlopen(req).read()) == []


def test_registration_file_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENTRAIN_SERVICE_FILE", str(tmp_path / "svc.json"))
    reg = service.Registration(url="http://127.0.0.1:1", pid=1, version="x", password="p")
    path = service.write_registration(reg)
    assert oct(path.stat().st_mode & 0o777) == "0o600"
    assert service.read_registration() == reg
    assert service.discover() is None  # nothing answers


@pytest.mark.web_bundle
def test_a_remembered_folder_that_is_gone_falls_back_instead_of_failing(live, tmp_path):
    gone = tmp_path / "moved-away"
    stale = {"Cookie": f"opentrain_dir={gone}", **_auth()}
    # every API call works, on the server's own folder, as if no folder were named
    board = json.loads(urllib.request.urlopen(urllib.request.Request(live.url + "/api/board", headers=stale)).read())
    assert board["project"]["directory"] == str((tmp_path / "proj").resolve())
    # the page forgets the stale cookie
    page = urllib.request.urlopen(urllib.request.Request(live.url + "/", headers=stale))
    assert "opentrain_dir=" in page.headers.get("Set-Cookie", "") and "Max-Age=0" in page.headers["Set-Cookie"]
    # a folder the tab names itself is still checked: a typo is reported, not hidden
    named = urllib.request.Request(live.url + "/api/board", headers={"X-OpenTrain-Directory": str(gone), **_auth()})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(named)
    assert e.value.code == 404


def test_systemd_env_values_are_taken_literally():
    from opentrain.server.service import _systemd_quote

    assert _systemd_quote('a\\b"c`d$e%f') == 'a\\\\b\\"c\\`d\\$e%f'


def test_detached_start_falls_back_to_a_child_when_the_service_manager_declines(tmp_path, monkeypatch):
    import subprocess

    from opentrain.server import service

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setattr(service, "_start_with_launchd", lambda argv, log: False)
    monkeypatch.setattr(service, "_start_with_systemd", lambda argv, log: False)
    started = []
    monkeypatch.setattr(subprocess, "Popen", lambda argv, **kw: started.append((argv, kw)))
    service.start_detached(lock_wait=5)
    assert started and started[0][0][-3:] == ["--service", "--lock-wait", "5"]
    assert started[0][1]["start_new_session"] is True


def test_deleting_a_chat_stops_the_jobs_it_left_running(live):
    """Deleting a chat removed its running jobs' records and nothing else: they ran (and billed) on, and nothing
    could show or stop them."""
    import time

    c = live.client(live.proj)
    s = c.post("/api/session", {})
    jobs = next(iter(live.hub.projects.values())).services["jobs"]
    ended = []

    def work(job):
        while not job.cancel_event.wait(0.05):
            pass
        ended.append(job.cancelled_by)
        job.check()

    job = jobs.start_local(s["id"], "command", "long run", work)
    out = c.delete(f"/api/session/{s['id']}")
    assert [j["id"] for j in out["stopped"]] == [job["id"]]
    end = time.time() + 10
    while not ended and time.time() < end:
        time.sleep(0.05)
    assert ended == ["the person, who deleted its chat"]

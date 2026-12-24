"""The server audit's fixes: approvals are the person's own, logs hide keys, the model proxy needs a password off
this machine, one Project per state, Modal stops and deploys that cannot lie or block, stale pids left alone,
uploads and imports that say their limits, and plan steps that parallel calls cannot share."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from opentrain.app.client import ClientError
from opentrain.kernel import plan
from opentrain.kernel.store import Store
from opentrain.serve import gpus as _gpus

REAL_MODAL_APPS = _gpus._modal_apps  # the real listing, before the autouse stub replaces it in each test

# ---------------------------------------------------------------- approvals are the person's


def test_the_agent_cannot_answer_its_own_cards_with_the_password(live):
    agent = live.client(live.proj, person=False)  # what `ot` and the engines hold: the password only
    person = live.client(live.proj)  # `opentrain run` in the person's terminal: signed with the cookie key
    sid = person.post("/api/session", {})["id"]
    for path, body in ((f"/api/session/{sid}/autonomous", {"on": True}),
                       (f"/api/session/{sid}/plan/approve", {}),
                       (f"/api/session/{sid}/permission/perm_x/reply", {"reply": "once"}),
                       (f"/api/session/{sid}/proposal/prop_x/reply", {"reply": "approve"}),
                       ("/api/artifacts/page_x/decide", {"option": "Go"})):
        with pytest.raises(ClientError) as e:
            agent.post(path, body)
        assert e.value.status == 403 and "Only the person" in e.value.message, path
    with pytest.raises(ClientError) as e:  # nor make a chat that approves for the person
        agent.post("/api/session", {"metadata": {"autonomous": True}})
    assert e.value.status == 403
    assert agent.post("/api/session", {"metadata": {"unattended": True}})  # denies asks: approves nothing
    for meta in ({"autonomous": True}, {"unattended": True, "auto_approve": ["*"]}):
        with pytest.raises(ClientError) as e:
            agent.patch(f"/api/session/{sid}", {"metadata": meta})
        assert e.value.status == 403
    # saying no, or turning autonomy off, is safe from anyone
    assert agent.post(f"/api/session/{sid}/autonomous", {"on": False})["session"]["id"] == sid
    with pytest.raises(ClientError) as e:
        agent.post(f"/api/session/{sid}/permission/perm_x/reply", {"reply": "reject"})
    assert e.value.status == 404  # past the check: there is just no such card
    # the person can
    assert person.post(f"/api/session/{sid}/autonomous", {"on": True})["session"]["metadata"]["autonomous"]
    assert person.post("/api/session", {"metadata": {"autonomous": True}})["metadata"]["autonomous"]


def test_the_persons_browser_approves_with_its_cookie(live):
    from opentrain.server.app import person_link_code
    from opentrain.server.service import cookie_key_path

    sid = live.client(live.proj).post("/api/session", {})["id"]
    browser = urllib.request.build_opener(urllib.request.HTTPCookieProcessor())
    code = person_link_code(cookie_key_path().read_bytes()[:32])
    browser.open(f"{live.url}/auth/connect/{code}?next=/api/health")
    def req():  # a fresh one each time: a cookie jar writes its cookie into the request it sends
        return urllib.request.Request(f"{live.url}/api/session/{sid}/autonomous?directory={live.proj}",
                                      data=b'{"on": true}', method="POST", headers={"Content-Type": "application/json"})

    assert json.loads(browser.open(req()).read())["session"]["metadata"]["autonomous"]
    # a pair link (made with the password, which the agent holds) signs a browser in, but not as the person
    other = urllib.request.build_opener(urllib.request.HTTPCookieProcessor())
    other.open(live.client(live.proj).post("/api/pair")["url"] + "?next=/api/health")
    with pytest.raises(urllib.error.HTTPError) as e:
        other.open(req())
    assert e.value.code == 403


def test_a_terminal_token_is_short_lived_and_signed_with_the_key(live):
    from opentrain.server.app import AUTH, _sign, terminal_token
    from opentrain.server.service import cookie_key_path

    auth = live.app[AUTH]
    key = cookie_key_path().read_bytes()[:32]
    assert auth.terminal_ok(terminal_token(key))
    far = str(int(time.time() + 30 * 24 * 3600))
    assert not auth.terminal_ok(f"{far}.{_sign(key, 'terminal:' + far)}")  # no standing credential
    assert not auth.terminal_ok(terminal_token(b"x" * 32))  # another key
    assert not auth.terminal_ok(auth.person_token())  # the browser's cookie is another scope


def test_an_ask_card_is_answered_by_the_person_not_the_agent(live, asking):
    from opentrain.kernel.engines.scripted import ScriptedProvider

    person, agent = live.client(live.proj), live.client(live.proj, person=False)
    ScriptedProvider.register("ap1", [[{"tool": "shell", "input": {"command": "echo hi"}}], ["done"]])
    s = person.post("/api/session", {"model": "scripted/ap1", "agent": "train"})
    person.post(f"/api/session/{s['id']}/prompt", {"text": "go"})
    for _ in range(100):
        if pending := person.get("/api/permission"):
            break
        time.sleep(0.05)
    with pytest.raises(ClientError) as e:
        agent.post(f"/api/session/{s['id']}/permission/{pending[0]['id']}/reply", {"reply": "always"})
    assert e.value.status == 403
    assert person.post(f"/api/session/{s['id']}/permission/{pending[0]['id']}/reply", {"reply": "once"})


def test_always_with_no_resources_saves_no_rule(live):
    perms = live.hub.project(live.proj).services["permissions"]
    req = perms.store.create("permission", {"session_id": "s", "action": "spend", "resources": ["$5 on modal"],
                                            "always": [], "status": "pending", "metadata": {}})
    loop = asyncio.new_event_loop()
    perms.waiting[req["id"]] = loop.create_future()
    perms.reply(req["id"], "always")
    loop.close()
    assert perms.store.find("approval") == []  # a spend's "always" is no standing yes


# ---------------------------------------------------------------- job logs hide keys


def test_job_logs_hide_keys(live, monkeypatch, tmp_path):
    from opentrain.recipes.backends import JobStore

    monkeypatch.setenv("HF_TOKEN", "hf_SECRETVALUE1234567890abcd")
    jobs = live.hub.project(live.proj).services["jobs"]
    j = jobs.store.create("job", {"kind": "command", "state": "succeeded", "title": "x"})
    jobs.append_log(j["id"], "token is hf_SECRETVALUE1234567890abcd and sk-ant-api03-abcdefghijklmnop")
    assert "SECRET" not in "\n".join(jobs.logs(j["id"])) and "abcdefghijklmnop" not in "\n".join(jobs.logs(j["id"]))
    store = JobStore(tmp_path / "st")  # a trainer's own log, read the same way
    store.save({"job_id": "job_t", "state": "running"})
    store.log("job_t", "HF_TOKEN=hf_SECRETVALUE1234567890abcd")
    assert "SECRET" not in "\n".join(store.logs("job_t"))


# ---------------------------------------------------------------- the model proxy off this machine


def test_model_serve_beyond_this_machine_needs_a_password(tmp_path):
    from opentrain.serve.serving import make_server

    with pytest.raises(ValueError, match="--password"):
        make_server(tmp_path, "0.0.0.0", 0)
    srv = make_server(tmp_path, "0.0.0.0", 0, password="s3cret-pw")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1/models"
    try:
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(url)
        assert e.value.code == 401
        for h in ({"Authorization": "Bearer s3cret-pw"}, {"x-api-key": "s3cret-pw"}):
            assert json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=h)).read())["data"]
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------- one Project per state


def test_two_requests_at_once_open_one_project(tmp_path, monkeypatch):
    from opentrain.server import app as app_mod

    made = []

    class Slow(app_mod.Project):
        def __init__(self, *a, **kw):
            made.append(1)
            time.sleep(0.2)  # wide enough for a second thread to arrive
            super().__init__(*a, **kw)

    monkeypatch.setattr(app_mod, "Project", Slow)
    hub = app_mod.Hub(tmp_path)
    (tmp_path / "p").mkdir()
    got = []
    threads = [threading.Thread(target=lambda: got.append(hub.project(tmp_path / "p"))) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(made) == 1 and len({id(p) for p in got}) == 1
    hub.close()


# ---------------------------------------------------------------- uploads and imports say their limits


def test_a_body_fits_an_upload_after_json_escaping():
    from opentrain.server.app import MAX_BODY, MAX_UPLOAD, make_app

    app = make_app(password="pw")
    assert app._client_max_size == MAX_BODY >= 2 * MAX_UPLOAD


def test_a_hugging_face_import_says_when_it_was_cut(live, monkeypatch):
    from opentrain.data import datasets

    asked = []

    def fake(hf, split=None, config=None, limit=None):
        asked.append(limit)
        return [{"question": f"q{i}", "answer": "a"} for i in range(30)], {"hf": hf}

    monkeypatch.setattr(datasets, "read_hf", fake)
    c = live.client(live.proj)
    r = c.post("/api/dataset/big/hf", {"hf": "org/big", "limit": 200_000})
    assert asked == [50_000] and r["limited_to"] == 50_000
    r = c.post("/api/dataset/small/hf", {"hf": "org/small", "limit": 100})
    assert "limited_to" not in r


# ---------------------------------------------------------------- Modal: stops that cannot lie, envs kept


def _ran(out: str, code: int = 1):
    return subprocess.CompletedProcess([], code, stdout="", stderr=out)


def test_modal_stop_takes_only_modals_app_not_found_for_gone(monkeypatch):
    from opentrain.serve import gpus

    monkeypatch.setattr(gpus.time, "sleep", lambda s: None)
    for out, gone in (("Environment 'dev' not found", False), ("Profile not found", False),
                      ("Error: token not found", False),
                      ("No App with name 'opentrain-serve-x' found in the 'main' environment.", True),
                      ("NotFoundError: App ap-abcdefghijklmnopqrstuv not found", True)):
        monkeypatch.setattr(gpus, "_modal", lambda args, env, timeout, out=out: _ran(out))
        ok, _ = gpus.modal_stop("ap-abcdefghijklmnopqrstuv", retries=0)
        assert ok is gone, out


def test_a_modal_app_is_stopped_and_listed_in_its_own_environment(monkeypatch):
    from opentrain.serve import gpus

    monkeypatch.setenv("MODAL_ENVIRONMENT", "dev")
    gpus.remember("modal", "training", "ap-1", name="opentrain-train-x", job_id="j1")
    assert gpus.registry()["ap-1"]["environment"] == "dev"
    monkeypatch.setenv("MODAL_ENVIRONMENT", "main")  # the server runs with another environment now
    calls = []

    def fake(args, env, timeout):
        calls.append((args[:2], env))
        if args[:2] == ["app", "list"]:
            apps = [{"app_id": "ap-1", "description": "opentrain-train-x", "state": "deployed", "tasks": 1}]
            return subprocess.CompletedProcess([], 0, stdout=json.dumps(apps if env == "dev" else []), stderr="")
        return _ran("", 0)

    monkeypatch.setattr(gpus, "_modal", fake)
    monkeypatch.setattr(gpus, "_modal_apps", REAL_MODAL_APPS)
    from opentrain.recipes.backends import modal_backend

    monkeypatch.setattr(modal_backend, "configured", lambda: (True, ""))
    items, notes = gpus.inventory(providers=("modal",))
    assert [i.id for i in items] == ["ap-1"] and items[0].extra["environment"] == "dev"
    gpus.modal_stop("ap-1", retries=0)
    assert (["app", "stop"], "dev") in calls


# ---------------------------------------------------------------- Modal: a deploy does not hold the state file


def test_a_stop_during_a_deploy_is_not_blocked_and_wins(tmp_path, monkeypatch):
    from opentrain.recipes.backends import modal_backend as mb

    monkeypatch.setenv("OPENTRAIN_MODAL_STATE", str(tmp_path / "modal.json"))
    monkeypatch.setenv("OPENTRAIN_AUTH_FILE", str(tmp_path / "auth.json"))
    monkeypatch.setattr(mb, "_live", {})
    monkeypatch.setattr(mb, "_gpu_of", {})
    monkeypatch.setattr(mb, "_live_url", lambda base: "unknown")
    stopped = []
    monkeypatch.setattr(mb, "stop_app", lambda app: stopped.append(app) or (True, "stopped"))
    finished = []

    def deploy(base, adapters=None, gpu=None):
        t = threading.Thread(target=lambda: finished.append(mb.serving_stopped(mb.app_name(base), "the person")))
        t.start()
        t.join(10)  # the person's stop records itself while the deploy runs
        return "https://x--y.modal.run"

    monkeypatch.setattr(mb, "deploy", deploy)
    (tmp_path / "modal.json").write_text(json.dumps({"Qwen/Qwen3.5-9B": {"users": {"p": 1.0}}}))
    with pytest.raises(mb.ServerStopped, match="stopped while it was being deployed"):
        mb.endpoint("Qwen/Qwen3.5-9B")
    assert finished == ["Qwen/Qwen3.5-9B"] and stopped == [mb.app_name("Qwen/Qwen3.5-9B")]
    assert mb._deployments()["Qwen/Qwen3.5-9B"].get("stopped")  # and it stays stopped


# ---------------------------------------------------------------- stale pids


def test_stop_never_signals_a_pid_a_dead_server_left_behind(tmp_path, monkeypatch):
    from opentrain.server import service

    monkeypatch.setenv("OPENTRAIN_SERVICE_FILE", str(tmp_path / "service.json"))
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        service.write_registration(service.Registration(url="http://127.0.0.1:9", pid=other.pid, version="x",
                                                        password="pw"))
        assert service.stop(wait=1) is False
        assert other.poll() is None  # still running: it was never the server
        assert service.read_registration() is None  # the stale file is gone
    finally:
        other.kill()
        other.wait()


# ---------------------------------------------------------------- the candidate's shell is off the server


@pytest.mark.skipif(sys.platform != "darwin" or not os.path.exists("/usr/bin/sandbox-exec"), reason="Seatbelt only")
@pytest.mark.web_bundle
def test_a_candidates_shell_cannot_reach_the_server_but_the_agents_can(live):
    from opentrain.kernel import sandbox

    sandbox.register_server(live.port)
    probe = [sys.executable, "-c", f"import urllib.request as u\ntry: u.urlopen('{live.url}/', timeout=5)\n"
             "except Exception as e: raise SystemExit(str(e))"]
    assert subprocess.run(sandbox.wrap(probe), capture_output=True).returncode == 0
    assert subprocess.run(sandbox.wrap(probe, server=False), capture_output=True).returncode != 0


# ---------------------------------------------------------------- plan steps


def _project(tmp_path):
    store = Store(tmp_path / ".opentrain")
    p = SimpleNamespace(state=tmp_path / ".opentrain", store=store, session=lambda sid: store.get("session", sid))
    store.create("session", {"id": "ses_a", "title": "a"})
    return p


def test_a_base_eval_never_takes_the_version_evals_step(tmp_path):
    p = _project(tmp_path)
    plan.set_plan(p, "ses_a", "own-model", [{"kind": "train", "label": "SFT", "estimate_usd": 5.0},
                                            {"kind": "eval", "label": "Score v1", "estimate_usd": 2.0}])
    plan.approve(p, "ses_a")
    step = plan.require(p, "ses_a", "eval", about="base")
    assert step != "s2" and plan.require(p, "ses_a", "eval", about="version") == "s2"


def test_two_paid_calls_at_once_take_two_steps(tmp_path):
    p = _project(tmp_path)
    plan.set_plan(p, "ses_a", "own-model", [{"kind": "train", "label": "SFT a", "estimate_usd": 5.0},
                                            {"kind": "train", "label": "SFT b", "estimate_usd": 5.0}])
    plan.approve(p, "ses_a")

    async def call(name=None):  # as kernel.tool.run runs each call of one model step
        c = plan.Call()
        plan.CALL.set(c)
        step = plan.require(p, "ses_a", "train", prefer=name, named=bool(name))
        await asyncio.sleep(0.05)  # the ask and the launch, before the job is linked
        job = p.store.create("job", {"session_id": "ses_a", "kind": "train", "state": "running"})
        plan.link(p, "ses_a", step, job["id"])
        c.ended = True
        return step

    async def both():
        return await asyncio.gather(call(), call()), await asyncio.gather(call("s1"), call("s2"))

    unnamed, named = asyncio.run(both())
    assert named == ["s1", "s2"]
    shown = plan.show(p, "ses_a")  # the two that named none are on neither step: both show, and are asked for
    assert len(set(unnamed)) == 2 and len(shown["others"]) == 2 == len(plan.unfiled(p, "ses_a"))
    assert all(len(s["all_runs"]) == 1 for s in shown["steps"] if s["id"] in ("s1", "s2"))


def test_a_step_a_failed_call_took_is_free_again(tmp_path):
    p = _project(tmp_path)
    plan.set_plan(p, "ses_a", "own-model", [{"kind": "train", "label": "SFT", "estimate_usd": 5.0}])
    plan.approve(p, "ses_a")
    c = plan.Call()
    token = plan.CALL.set(c)
    try:
        assert plan.require(p, "ses_a", "train") == "s1"
        c.ended = True  # its launch failed: the call is over, no job was linked
        assert plan.require(p, "ses_a", "train") == "s1"
    finally:
        plan.CALL.reset(token)


def _said(p, text):
    m = p.store.create("message", {"session_id": "ses_a", "role": "user", "time": {"created": time.time() + 5}})
    p.store.create("part", {"session_id": "ses_a", "message_id": m["id"], "type": "text", "text": text})


def test_approving_in_words_needs_real_words_and_can_drop_steps(tmp_path):
    p = _project(tmp_path)
    plan.set_plan(p, "ses_a", "own-model", [{"kind": "train", "label": "SFT", "estimate_usd": 5.0},
                                            {"kind": "eval", "label": "Score it", "estimate_usd": 2.0}])
    _said(p, "Sounds great, but skip the eval for now")
    for quote in ("a", "s", "great", "ounds grea"):  # a letter, or part of a word, is in nearly any reply
        with pytest.raises(plan.PlanError):
            plan.approve_from_reply(p, "ses_a", quote)
    with pytest.raises(plan.PlanError, match="no step"):
        plan.approve_from_reply(p, "ses_a", "sounds great", skip=["s9"])
    shown = plan.approve_from_reply(p, "ses_a", "Sounds great", skip=["Score it"])
    assert [s["state"] for s in shown["steps"]] == ["ready", "skipped"]


def test_a_one_word_reply_approves_when_it_is_the_whole_reply(tmp_path):
    p = _project(tmp_path)
    plan.set_plan(p, "ses_a", "own-model", [{"kind": "train", "label": "SFT", "estimate_usd": 5.0}])
    _said(p, "yes")
    assert plan.approve_from_reply(p, "ses_a", "yes")["approved"]


# ---------------------------------------------------------------- serving and subagents


def test_the_agent_cannot_serve_a_version_the_gate_rejected(tmp_path):
    from opentrain.evals.registry import Registry
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.train import version_use
    from opentrain.serve.serving import live_version

    state = tmp_path / ".opentrain"
    reg = Registry(state)
    good = reg.add(run_id=None, base_model="b", backend="fake", checkpoint="c1")
    bad = reg.add(run_id=None, base_model="b", backend="fake", checkpoint="c2")
    reg.promote(good.version, "gate")
    reg.record_gate(bad.version, "rejected: worse", {})
    ctx = SimpleNamespace(project=SimpleNamespace(state=state))
    with pytest.raises(ToolError, match="not promoted"):
        version_use(ctx, bad.version)
    reg.promote(bad.version, "gate")
    reg.revert("worse in use")  # promoted once, then rolled back: going back to it is a rollback
    version_use(ctx, bad.version)
    assert live_version(state) == bad.version


def test_a_subagent_never_runs_a_held_out_eval(tmp_path):
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.data import dataset_eval

    ctx = SimpleNamespace(session_id="ses_sub",
                          project=SimpleNamespace(session=lambda sid: {"id": sid, "parent_id": "ses_main"}))
    with pytest.raises(ToolError, match="held-out and final evals are the chat's own agent's"):
        dataset_eval(ctx, "qa", "scripted/m", split="heldout")


def test_a_chat_whose_rules_approve_spending_is_the_persons_to_start(live):
    """Autonomous mode was the person's alone, but the same chat could be had by its rules: allow everything."""
    person, agent = live.client(live.proj), live.client(live.proj, person=False)
    for rule in ({"action": "*", "resource": "*", "effect": "allow"}, {"action": "sp*", "effect": "allow"}):
        with pytest.raises(ClientError):
            agent.post("/api/session", {"permissions": [rule]})
        assert person.post("/api/session", {"permissions": [rule]})["permissions"] == [rule]
    fine = [{"action": "shell", "resource": "*", "effect": "allow"}, {"action": "*", "resource": "*", "effect": "ask"}]
    assert agent.post("/api/session", {"permissions": fine})["permissions"] == fine  # what never waits for the person


def test_the_file_tools_do_not_open_what_the_shell_cannot(tmp_path):
    """The shell could not read the key that signs the person's sign-in; the read tool could."""
    from types import SimpleNamespace

    from opentrain.kernel import sandbox
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.paths import guard, hidden

    project = SimpleNamespace(state=tmp_path / "state", directory=tmp_path)
    for path in sandbox.secrets():
        for write in (False, True):
            with pytest.raises(ToolError, match="own secrets"):
                guard(project, Path(path), write=write)
        assert hidden(project, Path(path))
    guard(project, tmp_path / "notes.md", write=True)

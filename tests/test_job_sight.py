"""What a running job prints, saves and reports reaches the agent while it can still act on it.

Round 10 of the open benchmark: of 11 Modal jobs that ran over 20 minutes, 6 never had a log line read and 5
stopped 8 to 22 s after their start (``modal app logs`` without ``-f`` prints what is there and exits); alerts waited
up to 54 minutes for a turn to end; and $12.56 of generated rows was lost with a client whose results were only in
its memory, after an alert that could not say so."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import subprocess
import time
from types import SimpleNamespace

import pytest
from harness import told

from opentrain.kernel import failures, job_facts, plan, remote
from opentrain.kernel import managed_job as mj
from opentrain.kernel.jobs import Jobs
from opentrain.kernel.project import Project
from opentrain.kernel.tools import command
from opentrain.kernel.tools.command import job_command


@pytest.fixture
def env(tmp_path):
    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session()["id"]
    said: list[str] = []
    project.services["runner"] = SimpleNamespace(prompt=lambda s, text, **k: said.append(text))
    jobs = Jobs(project)
    project.services["jobs"] = jobs
    plan.set_plan(project, sid, "x", [{"kind": "command", "label": "s", "estimate_usd": 5.0}])
    plan.approve(project, sid)
    ctx = SimpleNamespace(project=project, session_id=sid, agent=SimpleNamespace(name="train"))
    yield SimpleNamespace(project=project, jobs=jobs, ctx=ctx, told=said, dir=tmp_path, sid=sid)
    jobs.close()


def _until(ok, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        if got := ok():
            return got
        time.sleep(0.05)
    raise AssertionError("did not happen in time")


# ------------------------------------------------------------------ logs


class _App:
    """A provider whose log client prints what the app logged so far and exits, as a dropped stream does."""

    provider, launch_file = "modal", "launch.json"

    def __init__(self, path, stops_after: float, hold: str = ""):
        self.path, self.t0, self.stops_after, self.hold, self.opened = path, time.time(), stops_after, hold, 0

    def state(self, ref):
        return remote.Seen("stopped" if time.time() - self.t0 > self.stops_after else "running", said="as asked")

    def logs(self, ref):
        self.opened += 1
        return subprocess.Popen(["bash", "-c", f"echo 'Following logs for ap-1'; cat {self.path}{self.hold}"],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def _stamp(text: str, at: float) -> str:
    return f"{dt.datetime.fromtimestamp(at).astimezone().isoformat(sep=' ', timespec='seconds')} {text}\n"


def _follow(env, app, **kw):
    got: list[str] = []

    def work(job):
        def line(text, at):
            job.log(text)
            got.append(text)

        remote.follow(job, app, {"provider": "modal", "app_id": "ap-1"}, on_line=line, tick=lambda: None, poll=0.2,
                      sleep=0.05, **kw)

    jid = env.jobs.start_local(env.sid, "command", "t", work)["id"]
    return jid, got


def test_a_log_stream_that_ends_while_the_work_runs_is_opened_again_and_no_line_is_read_twice(env):
    path, t = env.dir / "app.log", time.time()
    path.write_text(_stamp("starting", t))
    app = _App(path, stops_after=1.5)
    jid, got = _follow(env, app)
    _until(lambda: got)
    with open(path, "a") as f:
        f.write(_stamp("OPENTRAIN_METRIC step=10 total=20", t + 1) + _stamp("same text", t + 2)
                + _stamp("same text", t + 2))
    _until(lambda: env.jobs.get(jid)["state"] == "succeeded")
    assert got == ["starting", "OPENTRAIN_METRIC step=10 total=20", "same text", "same text"]
    assert app.opened > 1
    log = env.jobs.logs(jid)
    assert sum("Following logs" in ln for ln in log) == 1  # the client's own words: once, and not the job's output
    assert not any(ln.startswith("Following") for ln in log)
    assert env.jobs.get(jid)["log_cursor"]["n"] == 2


def test_the_last_lines_of_work_that_stopped_are_read_before_its_log_client_is_ended(env):
    path = env.dir / "app.log"
    path.write_text("")
    late = f"; sleep 1; printf '%s' '{_stamp('ValueError: the reason it died', time.time())}'"
    jid, got = _follow(env, _App(path, stops_after=0.5, hold=late))
    _until(lambda: env.jobs.get(jid)["state"] == "succeeded")
    assert got == ["ValueError: the reason it died"]


@pytest.mark.parametrize("raised,state", [(TimeoutError(), "running"),  # what Modal 1.6 raises: Python's own
                                          ("FunctionTimeoutError", "stopped"), ("ConnectionError", "unknown")])
def test_a_call_that_has_not_returned_is_running(monkeypatch, raised, state):
    modal = pytest.importorskip("modal")
    exc = getattr(modal.exception, raised)("x") if isinstance(raised, str) else raised

    def get(timeout=None):
        raise exc

    monkeypatch.setattr(modal.FunctionCall, "from_id", lambda *a, **k: SimpleNamespace(get=get))
    assert remote.call_state("fc-1").state == state


@pytest.mark.parametrize("log_reads", [True, False])
@pytest.mark.parametrize("restarted", [True, False])
def test_the_first_lines_of_an_app_its_launch_client_showed_too_are_counted_once(env, monkeypatch, log_reads, restarted):
    """Seen on Modal, Dec 25: the client shows the app's first 6 to 8 s, then the log sends them again."""
    said = ["OpenTrain: the run's container is up (1300)", "OPENTRAIN_METRIC step=1 total=2 loss=0.5"]
    launch = f"echo building; echo '{mj.LAUNCHED}app ap-1, call fc-1)'; echo \"{said[0]}\"; echo '{said[1]}'; sleep 1.5"
    looks, t = [], time.time()
    path = env.dir / "app.log"
    path.write_text("".join(_stamp(x, t + i) for i, x in enumerate([*said, "OPENTRAIN_METRIC step=2 total=2 loss=0.4"])))

    def state(self, ref):
        looks.append(1)
        ref["app_id"] = "ap-1"
        return remote.Seen("running" if len(looks) < 4 else "stopped", said="as asked")

    monkeypatch.setattr(remote.ModalJob, "state", state)
    monkeypatch.setattr(remote, "DRAIN", 1.0)
    monkeypatch.setattr(command, "REMOTE_POLL", 0.3)
    monkeypatch.setattr(command, "app_logs", lambda app: subprocess.Popen(
        ["cat", str(path)] if log_reads else ["false"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT))
    monkeypatch.setattr(command, "_managed", lambda *a, **k: (launch, None, None))
    monkeypatch.setattr(mj, "ran", lambda key: (True, None, None))
    monkeypatch.setattr(mj, "left_on_volume", lambda key: {"path": "/vol/jobs/k1", "files": 1, "exit": {"code": 0}})
    monkeypatch.setattr(mj, "fetch_small", lambda key, out, facts=None: 0)
    if restarted:
        out = env.dir / "client.out"
        proc = subprocess.Popen(["bash", "-c", launch], stdout=open(out, "wb"), start_new_session=True)
        j = env.project.store.create("job", {
            "session_id": env.sid, "kind": "command", "title": "t", "state": "running", "pid": proc.pid,
            "workdir": str(env.dir), "entry": "python train.py", "run_key": "k1", "outputs": str(env.dir / "out"),
            "command": launch, "out_path": str(out), "began": t, "time": {"created": t}})
        (env.dir / "out").mkdir()
        assert command.resume(env.jobs, j)
        jid = j["id"]
        proc.wait()
    else:
        jid = job_command(env.ctx, title="s", command="python train.py", pip=["x"], kernels="off").metadata["job_id"]
    _until(lambda: env.jobs.get(jid)["state"] != "running")
    job, log = env.jobs.get(jid), env.jobs.logs(jid)
    assert job["state"] == "succeeded", log
    assert "building" in log and all(log.count(x) == 1 for x in said), log
    assert [p[2]["step"] for p in job["series"]["loss"]] == ([1, 2] if log_reads else [1])
    assert job["work_began"] == 1300.0


@pytest.mark.parametrize("how", ["cancelled", "the next server finds it ended"])
def test_the_app_s_first_lines_are_kept_when_its_log_was_never_read(env, monkeypatch, how):
    """The job ends before its app's log is opened: what the client showed of it is all there is to say why."""
    died = "ModuleNotFoundError: No module named 'trl'"
    launch = f"echo building; echo '{mj.LAUNCHED}app ap-1, call fc-1)'; echo \"{died}\"; sleep 60"
    monkeypatch.setattr(remote.ModalJob, "state", lambda self, ref: remote.Seen("stopped", said="app ap-1 is stopped"))
    monkeypatch.setattr(command, "_managed", lambda *a, **k: (launch, None, None))
    monkeypatch.setattr(command, "cancel_remote", lambda *a: "")
    monkeypatch.setattr(mj, "ran", lambda key: (True, None, None))
    monkeypatch.setattr(mj, "left_on_volume", lambda key: {"path": "/vol/jobs/k1", "files": 0})
    monkeypatch.setattr(mj, "fetch_small", lambda key, out, facts=None: 0)
    if how == "cancelled":
        jid = job_command(env.ctx, title="s", command="python train.py", pip=["x"], kernels="off").metadata["job_id"]
        _until(lambda: env.jobs.get(jid).get("client_held"))
        time.sleep(1.5)
        env.jobs.cancel(jid)
    else:
        out = env.dir / "client.out"
        out.write_text(f"building\n{mj.LAUNCHED}app ap-1, call fc-1)\n{died}\n")
        j = env.project.store.create("job", {  # the server that is gone had read all of it, and held the last line
            "session_id": env.sid, "kind": "command", "title": "t", "state": "running", "pid": 2**22 + 7,
            "workdir": str(env.dir), "entry": "python train.py", "run_key": "k1", "outputs": str(env.dir / "out"),
            "command": launch, "out_path": str(out), "out_pos": out.stat().st_size, "client_held": True,
            "provider_ref": {"provider": "modal", "app_id": "ap-1", "function_call_id": "fc-1"},
            "began": time.time(), "time": {"created": time.time()}})
        (env.dir / "out").mkdir()
        assert command.resume(env.jobs, j)
        jid = j["id"]
    _until(lambda: env.jobs.get(jid)["state"] != "running")
    assert env.jobs.logs(jid).count(died) == 1, env.jobs.logs(jid)


@pytest.mark.parametrize("app,state", [("stopped", "stopped"), ("ephemeral (detached)", "running"), (None, "running"),
                                       ("not listed", "running")])
def test_an_app_stopped_from_outside_ends_its_job(monkeypatch, app, state):
    """Its call may read "not returned" for good: Modal's app list then says so. None: the list could not be asked. An app
    it does not hold may run in another environment: its GPU bills, so its job is not ended."""
    monkeypatch.setattr(remote, "call_state", lambda fc: remote.Seen("running", said="not returned"))
    monkeypatch.setattr(mj, "apps_of", lambda key, ids: app and [
        {"app_id": "ap-1", "state": app}][:app != "not listed"])
    assert remote.ModalJob("k1").state({"app_id": "ap-1", "function_call_id": "fc-1"}).state == state


def test_the_launch_line_is_the_one_the_client_prints():
    assert mj.LAUNCHED in mj.MODAL_APP


def test_modals_log_is_followed_not_printed_once(monkeypatch):
    ran = []
    monkeypatch.setattr(command.subprocess, "Popen", lambda argv, **k: ran.append(argv))
    command.app_logs("ap-1")
    assert "-f" in ran[0] and "--timestamps" in ran[0] and "-u" in ran[0][:2]


def test_a_line_a_second_behind_another_is_new_and_one_that_cannot_be_taken_in_hides_nothing(env):
    path, t = env.dir / "app.log", time.time()
    path.write_text(_stamp("step 1", t + 1) + _stamp("Traceback (most recent call last):", t) + "  File x\n"
                    + _stamp("bad", t + 2) + _stamp("after", t + 3))
    got = []

    def work(job):
        def line(text, at):
            got.append(text)
            if text == "bad":
                raise OverflowError("cannot convert float infinity to integer")

        remote.follow(job, _App(path, stops_after=1), {"provider": "modal", "app_id": "ap-1"}, on_line=line,
                      tick=lambda: None, poll=0.2, sleep=0.05)

    jid = env.jobs.start_local(env.sid, "command", "t", work)["id"]
    _until(lambda: env.jobs.get(jid)["state"] == "succeeded")
    assert got == ["step 1", "Traceback (most recent call last):", "  File x", "bad", "after"]


def test_a_log_client_that_crashed_is_not_a_job_that_crashed():
    lines = ["step 1/1", *(f"{failures.OWN}modal's log client: {x}" for x in (
        "Traceback (most recent call last):", '  File "x.py", line 1, in <module>', "ConnectionError: no route"))]
    assert failures.crash_in_log(lines) is None and failures.last_traceback(lines) == []
    assert failures.crash_in_log([*lines, "Traceback (most recent call last):", "ValueError: bad"]) == "ValueError: bad"


def test_the_log_client_ends_with_the_server_and_the_work_goes_on(env):
    path = env.dir / "app.log"
    path.write_text(_stamp("starting", time.time()))
    app = _App(path, stops_after=60, hold="; exec sleep 60")
    opened, logs = [], app.logs
    app.logs = lambda ref: opened.append(logs(ref)) or opened[-1]
    jid, got = _follow(env, app)
    _until(lambda: got)
    env.jobs.close()
    _until(lambda: opened[0].poll() is not None, 5)
    assert env.jobs.get(jid)["state"] == "running"


# ------------------------------------------------------------------ saves


def test_a_paid_job_with_an_empty_output_folder_is_told_once_with_where_files_did_change(env, monkeypatch):
    monkeypatch.setattr(command, "WROTE_EVERY", 0.1)
    monkeypatch.setattr(failures, "UNSAVED_MINUTES", 0.05)
    env.jobs.watch_every = 0.2
    (env.dir / "gen").mkdir()
    r = job_command(env.ctx, title="gen", cost_usd=1, usd_per_hour=1, expected_minutes=5,
                    command="sleep 0.2; echo '{}' > gen/rows.jsonl; sleep 7")
    said = told(env, "output folder ($OT_OUT) is empty")
    assert "held 0 files" in said and "gen/rows.jsonl" in said and "edits and other runs" in said
    jid = r.metadata["job_id"]
    _until(lambda: env.jobs.get(jid)["state"] == "succeeded")
    assert sum("is empty" in t and "still running" in t for t in env.told) == 1


def test_a_job_that_saved_is_not_told_it_did_not_and_an_unread_folder_is_not_an_empty_one():
    j = {"estimate_usd": 1.0, "time": {"started": 0.0}}
    now = failures.UNSAVED_MINUTES * 60 + 1
    kinds = [[w["kind"] for w in failures.unsaved({**j, "outputs_seen": seen}, now)]
             for seen in ({"files": 0}, {"files": 2}, {"error": "NotFoundError"}, {})]
    assert kinds == [["nothing_saved"], [], [], []]
    assert not failures.unsaved({"time": {"started": 0.0}, "outputs_seen": {"files": 0}}, now)  # nothing bills it


def test_a_modal_jobs_saves_are_read_from_its_volume_and_a_failed_look_is_neither_kept_nor_read_as_empty(
        env, monkeypatch):
    """On the real store, which merges: an early failed look stayed on the record beside every good one after it."""
    files = None

    def listing(path):
        if files is None:
            raise OSError("no such folder")
        return list(files)

    monkeypatch.setattr(mj, "_vol_files", listing)
    monkeypatch.setattr(command, "VOLUME_EVERY", 0.0)
    jid = env.project.store.create("job", {"estimate_usd": 1.0, "entry": "python t.py", "workdir": "/", "state":
                                           "running", "time": {"started": 1.0}})["id"]
    touched = []
    looks = command._outputs(SimpleNamespace(
        touch=lambda: touched.append(1), note=lambda **f: env.project.store.update("job", jid, f)), "k1", None)

    def look():
        looks.check()
        looks.thread.join()
        j = env.project.store.get("job", jid)
        return j["outputs_seen"], job_facts.saved_line(j), bool(failures.unsaved(j, time.time()))

    seen, line, empty = look()
    assert seen.get("files") is None and "not known" in line and not empty
    files = [("jobs/k1/opentrain_starts.json", 9, 50.0)]  # OpenTrain's own files are not the job's
    seen, line, empty = look()
    assert seen["files"] == 0 and not seen.get("error") and empty and not touched
    saved = time.time() - 600
    files.append(("jobs/k1/step-10/adapter.safetensors", 1 << 20, saved))
    seen, line, empty = look()
    assert not empty and touched and "1 file, 1.0 MB, last changed" in line and "(10 min ago)" in line
    files[-1] = (files[-1][0], 1 << 20, saved + 300)  # saved again at the same size
    look()
    assert len(touched) == 2
    files = None
    seen, line, empty = look()
    assert seen.get("files") is None and "not known" in line and not empty


def test_a_folder_on_the_volume_is_not_a_saved_file(monkeypatch):
    modal = pytest.importorskip("modal")
    from modal.volume import FileEntry, FileEntryType

    entries = [FileEntry("jobs/k1/checkpoints", FileEntryType.DIRECTORY, 5, 0),
               FileEntry("jobs/k1/a.jsonl", FileEntryType.FILE, 7, 3)]
    monkeypatch.setattr(modal.Volume, "from_name", staticmethod(
        lambda name, **k: SimpleNamespace(listdir=lambda path, recursive: entries)))
    assert mj._vol_list("jobs/k1") == [("jobs/k1/checkpoints", 0, True), ("jobs/k1/a.jsonl", 3, False)]
    assert mj.saved_now("k1")["files"] == 1
    entries.pop()
    assert mj.saved_now("k1")["files"] == 0


def test_an_attached_modal_run_says_at_launch_what_a_dropped_connection_loses():
    assert command.attached_modal("modal run gen.py") and not command.leaves_remote("modal run gen.py")
    assert not command.attached_modal("modal run --detach gen.py") and command.leaves_remote("modal run -d gen.py")
    assert not command.attached_modal("python gen.py") and not command.leaves_remote("python gen.py")


# ------------------------------------------------------------------ news reaches a busy agent


class _Busy:
    """An agent provider in one long turn: a call during which a job has news, then another call."""

    kind = "agent"
    results: list = []
    turns = 0

    async def run_turn(self, runner, turn, agent, ref):
        type(self).turns += 1
        msg = runner.store.create("message", {"session_id": turn.session_id, "role": "assistant", "agent": agent.name,
                                              "model": ref, "time": {"created": time.time()},
                                              "tokens": {"input": 0, "output": 0}, "cost": 0.0})
        turn.message_id = msg["id"]
        sid = turn.session_id
        asyncio.get_running_loop().call_later(0.3, lambda: runner.prompt(
            sid, "Job job_1 is still running but: it is empty", delivery="queue", synthetic=True, in_call=True))
        for i, cmd in enumerate(("sleep 1; echo slept", "echo next")):
            self.results.append(await runner.external_tool_call(sid, "shell", {"command": cmd}, f"c{i}"))
        runner.store.update("message", msg["id"], {"finish": "stop", "time": {"completed": time.time()}})


@pytest.fixture
def busy(live, monkeypatch):
    from opentrain.kernel import engines

    _Busy.results, _Busy.turns = [], 0
    real = engines.get
    monkeypatch.setattr(engines, "get", lambda ref: _Busy() if ref == "fake/busy" else real(ref))
    c = live.client(live.proj)
    s = c.post("/api/session", {"model": "fake/busy", "agent": "train"})
    c.post(f"/api/session/{s['id']}/prompt", {"text": "go"})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
    return SimpleNamespace(c=c, sid=s["id"], runner=live.hub.project(live.proj).services["runner"])


def test_job_news_comes_with_the_call_that_was_running_and_cuts_nothing_short(busy):
    first, second = _Busy.results
    assert "slept" in first.output and "News of this chat's runs" in first.output and "it is empty" in first.output
    assert "News" not in second.output
    assert _Busy.turns == 1  # no turn started later to say it again
    msgs = busy.c.get(f"/api/session/{busy.sid}/message")
    line = [m for m in msgs if m["role"] == "synthetic"]
    assert len(line) == 1 and line[0]["answered_in_turn"]  # the person still sees it in the chat
    from opentrain.kernel.loop import neutral

    assert json.dumps(neutral(msgs)).count("it is empty") == 1  # once in the history, in the call's result


def test_news_whose_caller_was_gone_is_told_again(busy):
    busy.runner.wake = lambda sid: None
    item = _Busy.results[0].metadata["news"][0]
    busy.runner.news_lost(busy.sid, _Busy.results[0])
    assert not busy.runner._pending(busy.sid)  # the agent answered that result: it had the news
    busy.runner.store.update("inbox", item, {"unread": True})
    busy.runner.news_lost(busy.sid, _Busy.results[0])
    waiting = busy.runner._pending(busy.sid)
    assert [i["text"] for i in waiting] == ["Job job_1 is still running but: it is empty"]
    assert not [m for m in busy.c.get(f"/api/session/{busy.sid}/message") if m["role"] == "synthetic"]


def test_news_that_came_with_the_last_call_before_the_model_failed_is_told_in_a_turn_of_its_own(live):
    from opentrain.kernel.engines.scripted import ScriptedProvider
    from opentrain.kernel.llm import Finish

    prov = ScriptedProvider.register("dies", [[{"tool": "shell", "input": {"command": "sleep 1"}}]])
    stream = prov.stream

    async def fails_once(req):
        if len(prov.requests) == 1:
            prov.requests.append(req)
            yield Finish("error", "the model refused this request")
            return
        async for ev in stream(req):
            yield ev

    prov.stream = fails_once
    c = live.client(live.proj)
    s = c.post("/api/session", {"model": "scripted/dies", "agent": "train"})
    runner = live.hub.project(live.proj).services["runner"]
    c.post(f"/api/session/{s['id']}/prompt", {"text": "go"})
    _until(lambda: any(p["type"] == "tool" for m in c.get(f"/api/session/{s['id']}/message") for p in m["parts"]))
    runner.prompt(s["id"], "Job job_1 succeeded", delivery="queue", synthetic=True, job_news=True, in_call=True)
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
    assert len(prov.requests) == 3  # the call, the failure, and a new turn that starts with the news
    said = [m for m in c.get(f"/api/session/{s['id']}/message") if m["role"] == "synthetic"]
    assert len(said) == 1 and not said[0].get("answered_in_turn")
    assert not runner._pending(s["id"])


class _Holds:
    """An agent provider whose turn stays open while its calls come in over HTTP, as the MCP bridge makes them."""

    kind = "agent"

    async def run_turn(self, runner, turn, agent, ref):
        msg = runner.store.create("message", {"session_id": turn.session_id, "role": "assistant", "agent": agent.name,
                                              "model": ref, "time": {"created": time.time()},
                                              "tokens": {"input": 0, "output": 0}, "cost": 0.0})
        turn.message_id = msg["id"]
        await asyncio.sleep(3)
        runner.store.update("message", msg["id"], {"finish": "stop", "time": {"completed": time.time()}})


def test_a_caller_that_hung_up_before_its_result_did_not_have_the_news(live, monkeypatch):
    from opentrain.kernel import engines

    real = engines.get
    monkeypatch.setattr(engines, "get", lambda ref: _Holds() if ref == "fake/holds" else real(ref))
    c = live.client(live.proj)
    sid = c.post("/api/session", {"model": "fake/holds", "agent": "train"})["id"]
    runner = live.hub.project(live.proj).services["runner"]
    c.post(f"/api/session/{sid}/prompt", {"text": "go"})
    _until(lambda: (t := runner.turns.get(sid)) and t.message_id)
    monkeypatch.setattr(runner, "wake", lambda s: None)
    runner.prompt(sid, "Job job_1 succeeded", delivery="queue", synthetic=True, in_call=True)
    with pytest.raises(OSError):
        c.request("POST", f"/api/session/{sid}/tool-call", {"name": "shell", "input": {"command": "sleep 1"},
                                                             "call_id": "c1"}, timeout=0.3)
    _until(lambda: any(p.get("tool", {}).get("state") == "completed" for p in runner.store.find("part", session_id=sid)))
    _until(lambda: [i for i in runner.store.find("inbox", session_id=sid)
                    if i["text"] == "Job job_1 succeeded" and i["status"] in ("pending", "delivered")
                    and not i.get("unread") and not i.get("in_call")], 2)


def test_what_the_person_wrote_while_the_engine_was_starting_comes_with_its_first_call(live, monkeypatch):
    """It waited for the turn's end, yet counted as news: every `jobs wait` of that turn returned at once for it."""
    from opentrain.kernel import engines

    real = engines.get
    monkeypatch.setattr(engines, "get", lambda ref: _Holds() if ref == "fake/holds" else real(ref))
    c = live.client(live.proj)
    sid = c.post("/api/session", {"model": "fake/holds", "agent": "train"})["id"]
    runner = live.hub.project(live.proj).services["runner"]
    c.post(f"/api/session/{sid}/prompt", {"text": "go"})
    _until(lambda: (t := runner.turns.get(sid)) and t.message_id)
    c.post(f"/api/session/{sid}/prompt", {"text": "use the small model"})  # no process and no call yet
    assert runner.has_news(sid)
    call = {"name": "shell", "input": {"command": "echo hi"}}
    first = c.post(f"/api/session/{sid}/tool-call", {**call, "call_id": "c1"})
    assert "use the small model" in json.dumps(first) and not runner.has_news(sid)
    assert "use the small model" not in json.dumps(c.post(f"/api/session/{sid}/tool-call", {**call, "call_id": "c2"}))
    c.post(f"/api/session/{sid}/wait", {"timeout": 20})
    wrote = [m for m in c.get(f"/api/session/{sid}/message") if m["role"] == "user"]
    assert len(wrote) == 2 and wrote[1]["answered_in_turn"]


def test_waiting_on_a_job_ends_when_the_chat_has_news(env):
    from opentrain.kernel.tools.train import job_wait

    news = [False]
    env.project.services["runner"].has_news = lambda sid: news[0]
    jid = env.jobs.start_local(env.sid, "command", "t", lambda job: job.cancel_event.wait(20))["id"]
    ctx = SimpleNamespace(project=env.project, session_id=env.sid, abort=asyncio.Event())

    async def go():
        asyncio.get_running_loop().call_later(0.5, lambda: news.__setitem__(0, True))
        return await job_wait(ctx, jid, timeout=60)

    t0 = time.time()
    res = asyncio.run(go())
    assert time.time() - t0 < 10 and "there is news for you" in json.loads(res.output)["waited"]
    env.jobs.cancel(jid)


def test_waiting_again_and_again_on_a_quiet_job_is_not_going_in_circles():
    from opentrain.kernel.loop_guard import LoopGuard

    g = LoopGuard()
    for _ in range(6):
        assert g.record("job_status", {"job_id": "j"}, "same", False) is None
        g.waited()
    assert not g.stop


# ------------------------------------------------------------------ a plan step with several jobs


def test_a_steps_jobs_that_run_side_by_side_count_what_each_costs_by_now(env):
    p, sid = env.project, env.sid
    jobs = []
    for _ in range(3):
        step = plan.require(p, sid, "command", prefer="s1", named=True)
        j = p.store.create("job", {"session_id": sid, "kind": "command", "title": "arm", "state": "running",
                                   "cost_usd": 0.0})
        plan.link(p, sid, step, j["id"])
        jobs.append(j["id"])
    steps = plan.show(p, sid)["steps"]
    assert [s.get("of") for s in steps] == [None, "s1", "s1"] and {r["job_id"] for r in steps[0]["all_runs"]} == set(jobs)
    p.store.update("job", jobs[0], {"cost_usd": 7.0})  # after the others had started
    last = p.store.get("job", jobs[2])
    assert last["plan_prior_usd"] == 0.0  # what they had cost when it joined
    now = plan.spend_now(p, last)
    assert (now["plan_runs"], now["plan_prior_usd"], now["plan_estimate_usd"]) == (3, 7.0, 5.0)
    p.store.update("job", jobs[2], {"cost_usd": 4.0})
    env.jobs._warn(jobs[0], p.store.get("job", jobs[0]), {"cost_usd": 7.0}, time.time())  # the first job counts them too
    env.jobs._warn(jobs[2], p.store.get("job", jobs[2]), {"cost_usd": 4.0}, time.time())
    assert sum("this planned step has now cost $11.00 over 3 runs" in t for t in env.told) == 1  # said once a step


def test_the_same_call_sent_twice_is_not_a_second_arm(env):
    p, sid = env.project, env.sid

    (env.dir / "t.py").write_text("lr = 1")

    def launch(args, smoke=False):
        token = plan.CALL.set(plan.Call("job_command", args))
        try:
            return plan.require(p, sid, "command", smoke=smoke, prefer="s1", named=True)
        finally:
            plan.CALL.reset(token)

    def linked(args, step):
        token = plan.CALL.set(plan.Call("job_command", args))
        try:
            plan.link(p, sid, step, p.store.create("job", {"session_id": sid, "kind": "command", "title": "arm",
                                                           "state": "running"})["id"])
        finally:
            plan.CALL.reset(token)

    a, b = {"command": "python t.py --seed 1"}, {"command": "python t.py --seed 2"}
    assert launch(a) == "s1"
    with pytest.raises(plan.PlanError, match="this same call is already starting"):
        launch(a)
    linked(a, "s1")
    with pytest.raises(plan.PlanError, match="this same call already runs as run"):
        launch(a)
    with pytest.raises(plan.PlanError, match="this same call already runs as run"):
        launch(a, smoke=True)
    assert launch(b) not in ("s1", "")
    (env.dir / "t.py").write_text("lr = 2")  # the same command, another script: another arm
    assert launch(a) not in ("s1", "")


@pytest.mark.parametrize("given", ["ckpts", "absolute"])
def test_a_job_that_saves_where_output_dir_says_is_not_told_it_saved_nothing(env, monkeypatch, given):
    monkeypatch.setattr(command, "WROTE_EVERY", 0.1)
    env.jobs.watch_every = 0.1
    folder = env.dir / "ckpts"
    folder.mkdir()
    (folder / "old.bin").write_text("of an earlier run")
    r = job_command(env.ctx, "pilot", f"echo x > {folder}/adapter.bin; sleep 4", cost_usd=1.0, expected_minutes=5,
                    output_dir=str(folder) if given == "absolute" else given)
    jid = r.metadata["job_id"]
    _until(lambda: (env.jobs.get(jid).get("outputs_seen") or {}).get("files") == 1)
    monkeypatch.setattr(failures, "UNSAVED_MINUTES", 0.02)  # only now: a slow machine starts the command after 1.2 s
    _until(lambda: env.jobs.get(jid)["state"] == "succeeded")
    seen = env.jobs.get(jid)["outputs_seen"]
    assert (seen["files"], seen["newest"]) == (1, "adapter.bin")
    assert not any("is empty" in t for t in env.told)


def test_old_files_in_output_dir_do_not_count_as_saved(env, monkeypatch):
    monkeypatch.setattr(failures, "UNSAVED_MINUTES", 0.02)
    monkeypatch.setattr(command, "WROTE_EVERY", 0.1)
    env.jobs.watch_every = 0.1
    (env.dir / "ckpts").mkdir()
    old = env.dir / "ckpts" / "old.bin"
    old.write_text("of an earlier run")
    os.utime(old, (1.0, 1.0))
    job_command(env.ctx, "pilot", "sleep 4", cost_usd=1.0, expected_minutes=5, output_dir="ckpts")
    assert "held 0 files" in told(env, "is empty")


@pytest.mark.parametrize("ends", ["stop", "error", "raises"])
def test_job_news_during_a_call_left_running_is_told_once(live, monkeypatch, ends):
    """The person had written, so nobody waited for that call: its result, a message of its own, carried the news, and
    the turn's end told it again."""
    from opentrain.kernel import engines
    from opentrain.kernel.loop import neutral

    turns = []

    async def run_turn(runner, turn, agent, ref):
        sid = turn.session_id
        turns.append(1)
        turn.message_id = runner.store.create("message", {
            "session_id": sid, "role": "assistant", "agent": agent.name, "model": ref, "time": {"created": time.time()},
            "tokens": {"input": 0, "output": 0}, "cost": 0.0})["id"]
        finish = "stop"
        if len(turns) == 1:
            later = asyncio.get_running_loop().call_later
            later(0.3, lambda: runner.prompt(sid, "is it cooking?"))
            later(0.8, lambda: runner.prompt(sid, "Job job_1 succeeded", delivery="queue", synthetic=True, job_news=True,
                                             in_call=True))
            left = await runner.external_tool_call(sid, "shell", {"command": "sleep 1.5; echo slept"}, "c1")
            assert "is it cooking?" in left.output
            await asyncio.sleep(2)  # the call has ended, and this turn goes on without another
            if ends == "raises":
                raise RuntimeError("the engine died")
            finish = ends
        runner.store.update("message", turn.message_id, {"finish": finish, "time": {"completed": time.time()}})

    real = engines.get
    monkeypatch.setattr(engines, "get", lambda ref: SimpleNamespace(kind="agent", run_turn=run_turn) if ref == "fake/x"
                        else real(ref))
    c = live.client(live.proj)
    sid = c.post("/api/session", {"model": "fake/x", "agent": "train"})["id"]
    c.post(f"/api/session/{sid}/prompt", {"text": "go"})
    c.post(f"/api/session/{sid}/wait", {"timeout": 20})
    msgs = c.get(f"/api/session/{sid}/message")
    assert not live.hub.project(live.proj).services["runner"]._pending(sid)
    assert json.dumps(neutral(msgs)).count("Job job_1 succeeded") == 1
    assert json.dumps([m["parts"] for m in msgs]).count("Job job_1 succeeded") == 1  # what the person sees
    assert json.dumps(neutral(msgs)).count("echo slept") == 1 and "Its result:\\nslept" in json.dumps(neutral(msgs))


def test_job_news_during_a_call_left_running_is_told_once_when_the_person_presses_stop(live, monkeypatch):
    """Stop takes the call over and ends an inline subagent first; the call ended meanwhile, and took the news with it."""
    from opentrain.kernel import engines
    from opentrain.kernel.loop import neutral

    p, turns = live.hub.project(live.proj), []

    async def run_turn(runner, turn, agent, ref):
        sid = turn.session_id
        turns.append(1)
        turn.message_id = runner.store.create("message", {
            "session_id": sid, "role": "assistant", "agent": agent.name, "model": ref, "time": {"created": time.time()},
            "tokens": {"input": 0, "output": 0}, "cost": 0.0})["id"]
        if len(turns) == 1:
            loop, child = asyncio.get_running_loop(), p.create_session(parent_id=sid, agent="train")["id"]
            runner.tasks[child] = loop.create_task(asyncio.sleep(20))
            interrupt = runner.interrupt

            async def slow(s, keep_left=False):
                await asyncio.sleep(1.5 if s == child else 0)
                return await interrupt(s, keep_left)

            monkeypatch.setattr(runner, "interrupt", slow)
            loop.call_later(0.3, lambda: runner.prompt(sid, "is it cooking?"))
            loop.call_later(0.8, lambda: runner.prompt(sid, "Job job_1 succeeded", delivery="queue", synthetic=True,
                                                       job_news=True, in_call=True))
            await runner.external_tool_call(sid, "shell", {"command": "sleep 1.2; echo slept"}, "c1")
            await asyncio.sleep(20)
        runner.store.update("message", turn.message_id, {"finish": "stop", "time": {"completed": time.time()}})

    real = engines.get
    monkeypatch.setattr(engines, "get", lambda ref: SimpleNamespace(kind="agent", run_turn=run_turn) if ref == "fake/x"
                        else real(ref))
    c = live.client(live.proj)
    sid = c.post("/api/session", {"model": "fake/x", "agent": "train"})["id"]
    c.post(f"/api/session/{sid}/prompt", {"text": "go"})
    time.sleep(0.6)
    c.post(f"/api/session/{sid}/interrupt", {"stop_subagents": True})
    c.post(f"/api/session/{sid}/prompt", {"text": "go on"})
    c.post(f"/api/session/{sid}/wait", {"timeout": 20})
    said = json.dumps(neutral(c.get(f"/api/session/{sid}/message")))
    assert len(turns) == 2 and said.count("Job job_1 succeeded") == 1 and "Its result:\\nslept" in said


def test_jobs_that_together_pass_what_was_approved_warn_and_never_ask_or_stop(env):
    """Four different jobs on one approved step: none is over its own estimate, together they are over the step's."""
    p, sid, jobs = env.project, env.sid, []
    for i in range(4):
        step = plan.require(p, sid, "command", prefer="s1", named=True)  # never refused for money
        j = p.store.create("job", {"session_id": sid, "kind": "command", "title": f"arm {i}", "state": "running",
                                   "estimate_usd": 1.5, "cost_usd": 0.0})
        plan.link(p, sid, step, j["id"])
        assert plan.covers(p, sid, "spend", {"usd": 1.5}, step)["ok"]
        jobs.append(j["id"])
    for n, jid in enumerate(jobs, 1):
        p.store.update("job", jid, {"cost_usd": 1.4})
        env.jobs._warn(jid, p.store.get("job", jid), {"cost_usd": 1.4}, time.time())
        assert len(env.told) == (1 if n == 4 else 0)  # $4.20 of $5.00, then $5.60
    assert "$5.60 over 4 runs, more than the $5.00 the person approved" in env.told[0]
    assert all(p.store.get("job", j)["state"] == "running" for j in jobs)


def test_a_job_that_ends_says_when_its_step_passed_what_was_approved(env):
    p, sid = env.project, env.sid
    for cost in (3.0, 2.5):
        step = plan.require(p, sid, "command", prefer="s1", named=True)
        j = p.store.create("job", {"session_id": sid, "kind": "command", "title": "arm", "state": "succeeded", "cost_usd": cost})
        plan.link(p, sid, step, j["id"])
        env.jobs._notify(j["id"], None)
    assert "approved" not in env.told[0]
    assert "$5.50 over 2 runs, more than the $5.00 the person approved" in env.told[1]

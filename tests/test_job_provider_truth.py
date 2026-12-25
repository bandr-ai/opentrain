"""A job's state comes from the provider and from what the job left on the volume, not from the local client or
from any number in its log: a server restart follows OpenTrain's detached Modal app again, or reads how it ended
and what it saved; Modal running an input again is a fact on the job and told to the chat; a trainer that starts
again returns its finished adapter or goes on from its own last save; and only progress a job declares counts."""

from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from harness import told

from opentrain.kernel import managed_job as mj
from opentrain.kernel import plan, remote
from opentrain.kernel.jobs import Jobs, provider_warnings
from opentrain.kernel.project import Project
from opentrain.kernel.tools import command
from opentrain.kernel.tools.command import job_command

DONE = ("succeeded", "failed", "cancelled")
SRC = Path(__file__).resolve().parents[1] / "src" / "opentrain"


@pytest.fixture
def env(tmp_path):
    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session()["id"]
    told: list[str] = []
    project.services["runner"] = SimpleNamespace(prompt=lambda s, text, **k: told.append(text))
    jobs = Jobs(project)
    project.services["jobs"] = jobs
    plan.set_plan(project, sid, "x", [{"kind": "command", "label": "s", "estimate_usd": 5.0}])
    plan.approve(project, sid)
    ctx = SimpleNamespace(project=project, session_id=sid, agent=SimpleNamespace(name="train"))
    yield SimpleNamespace(project=project, jobs=jobs, ctx=ctx, told=told, dir=tmp_path, sid=sid)
    jobs.close()


def _wait(env, jid, timeout=30.0):
    end = time.time() + timeout
    while time.time() < end:
        j = env.jobs.get(jid)
        if j["state"] in DONE:
            return j
        time.sleep(0.05)
    raise AssertionError(f"job {jid} did not end: {env.jobs.get(jid)}")


# ------------------------------------------------------------------ what the provider says while a job runs

def test_modal_running_an_input_again_is_a_fact_on_the_job_told_once(env):
    script = ("echo 'OPENTRAIN_METRIC phase=train step=90 total=90'; "
              "echo 'Worker disappeared, in-progress inputs will be re-scheduled'; "
              "echo 'Worker disappeared, in-progress inputs will be re-scheduled'; "
              "echo 'OPENTRAIN_METRIC phase=train step=3 total=90'; sleep 2.5")
    jid = job_command(env.ctx, title="grpo", command=script).metadata["job_id"]
    j = _wait(env, jid)
    assert [e["text"] for e in j["provider_events"]] == [
        "Worker disappeared, in-progress inputs will be re-scheduled"]  # the same line twice is one event
    said = [t for t in env.told if "): the provider reported" in t]
    assert len(said) == 1 and "re-scheduled" in said[0] and "runs again from its start" in said[0]
    end = told(env, f"Job {jid}", "succeeded")
    assert "The provider reported: Worker disappeared" in end
    assert j["steps_seen"]["last"][1] == 3  # the new start's steps, not the lost container's 90/90


def test_only_declared_progress_counts_and_its_phase_is_shown(env):
    script = ("for i in 10 20 40; do echo \"step $i/40 filtering\"; echo \"OPENTRAIN_METRIC phase=prep step=$i "
              "total=40\"; done; sleep 2.5; exit 3")
    jid = job_command(env.ctx, title="prep", command=script).metadata["job_id"]
    j = _wait(env, jid)
    assert j["state"] == "failed"
    assert j["steps_seen"]["phase"] == "prep" and j["steps_seen"]["declared"] is True
    assert "prep steps it declared: 40 of 40 planned" in j["error"]


def test_a_step_line_nobody_declared_is_text_not_progress(env):
    jid = job_command(env.ctx, title="filter", command="echo 'step 40/40 loss=0.1'; sleep 2.5").metadata["job_id"]
    j = _wait(env, jid)
    assert j["state"] == "succeeded" and not j["steps_seen"].get("declared")
    said = told(env, f"Job {jid}")
    assert "step lines in its text reached 40 of 40" in said and "not read as training steps done" in said


def test_provider_events_from_a_trainer_are_told_once_each(env):
    j = env.project.store.create("job", {"session_id": env.sid, "kind": "train", "title": "grpo", "state": "running"})
    events = [{"kind": "restarted", "attempt": 2, "text": "Modal started this job's function again (start 2)"}]
    env.jobs.say_warnings(j["id"], env.jobs.get(j["id"]), provider_warnings(events))
    env.jobs.say_warnings(j["id"], env.jobs.get(j["id"]), provider_warnings(events))
    said = [t for t in env.told if "the provider reported" in t]
    assert len(said) == 1 and "start 2" in said[0]


def test_the_modal_follower_keeps_a_restart_on_the_job(monkeypatch, tmp_path):
    import test_modal_follow as tmf

    restarted = {"event": "restarted", "attempt": 2, "note": "Modal started this job's function again (start 2)"}
    tmf.EVENTS.insert(3, restarted)
    try:
        store, job, _ = tmf._fake(monkeypatch, tmp_path, drop_after=None)
        from opentrain.recipes.backends import modal_backend

        modal_backend.run(store, job)
    finally:
        tmf.EVENTS.remove(restarted)
    got = store.load("j")
    assert got["state"] == "succeeded"
    assert [(e["kind"], e["attempt"]) for e in got["provider_events"]] == [("restarted", 2)]
    assert "start 2" in store.log_path("j").read_text()


# ------------------------------------------------------------------ the trainer on Modal: idempotent

def _modal_app_parts(tmp_path):
    """EventLog, _finished, _mark_done and _own_save from the Modal app, run against a stand-in Dict and volume."""
    tree = ast.parse((SRC / "recipes" / "backends" / "opentrain_modal.py").read_text())
    keep = {"EventLog", "_finished", "_mark_done", "_own_save", "_saves_of"}
    nodes = [n for n in tree.body if (isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in keep)
             or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in ("DONE_FILE", "EVENTS") for t in n.targets))]
    shared: dict = {}

    class Dict(dict):
        @staticmethod
        def from_name(name, create_if_missing=False):
            return shared.setdefault(name, Dict())

    ns = {"modal": SimpleNamespace(Dict=Dict), "json": json, "os": __import__("os"), "time": time,
          "ADAPTERS": str(tmp_path / "adapters"), "vol": SimpleNamespace(reload=lambda: None, commit=lambda: None)}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "opentrain_modal", "exec"), ns)  # noqa: S102
    return ns, shared


def test_a_second_start_of_a_training_function_goes_on_after_the_first_ones_events(tmp_path):
    ns, shared = _modal_app_parts(tmp_path)
    first = ns["EventLog"]("job1")
    assert first.attempt == 1 and first.restart() is None
    for i in range(3):
        first({"event": "step", "step": i})
    again = ns["EventLog"]("job1")  # Modal ran the input again in a new container
    assert again.n == 3 and again.attempt == 2
    again(again.restart())
    d = shared["opentrain-events"]
    assert d["job1/n"] == 4 and d["job1/3"]["event"] == "restarted" and d["job1/0"]["step"] == 0


def test_a_finished_job_started_again_returns_its_adapter_instead_of_training(tmp_path):
    ns, _ = _modal_app_parts(tmp_path)
    out = tmp_path / "adapters" / "job1"
    out.mkdir(parents=True)
    assert ns["_finished"]("job1") is None
    ns["_mark_done"]("job1", {"event": "done", "adapter": str(out), "step": 90, "remote_at": 1.0})
    assert ns["_finished"]("job1") is None  # a done record without the adapter beside it is not a finished job
    (out / "adapter_config.json").write_text("{}")
    got = ns["_finished"]("job1")
    assert got["event"] == "done" and got["step"] == 90 and got["replayed"] and "remote_at" not in got


def test_every_training_path_checks_for_its_finished_adapter_and_own_saves():
    app = (SRC / "recipes" / "backends" / "opentrain_modal.py").read_text()
    assert app.count("if (prior := _finished(job_id)) is not None") == 3  # SFT, own loop, other frameworks
    assert app.count("_mark_done(job_id, done)") == 3
    assert app.count("_own_save(job_id)") == 2  # SFT and own loop; frameworks go on in runners/common.durable
    common = (SRC / "recipes" / "frameworks" / "runners" / "common.py").read_text()
    assert "own = checkpoints.latest(root)" in common


# ------------------------------------------------------------------ OpenTrain's own Modal app

FAKE_MODAL = '''
class _Img:
    def __getattr__(self, name):
        return lambda *a, **k: self
class Image:
    debian_slim = staticmethod(lambda **k: _Img())
    from_registry = staticmethod(lambda *a, **k: _Img())
class Volume:
    from_name = staticmethod(lambda *a, **k: type("V", (), {"commit": lambda s: None, "reload": lambda s: None})())
class Secret:
    from_dict = staticmethod(lambda d: d)
class _Fn:
    def __init__(self, fn):
        self.fn = fn
    def remote(self):
        return self.fn()
class App:
    def __init__(self, name):
        pass
    def function(self, **k):
        return _Fn
    def local_entrypoint(self):
        return lambda fn: fn
'''


def _job_app(tmp_path, monkeypatch, entry):
    fake = types.ModuleType("modal")
    exec(FAKE_MODAL, fake.__dict__)  # noqa: S102 - a stand-in for the modal package, for this test only
    monkeypatch.setitem(sys.modules, "modal", fake)
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    spec = mj.modal_spec("k1", entry, work, tmp_path / "local", gpu="L4", image=None, pip=None, apt=None, python=None,
                         mounts=[], parent=None, secrets=None, timeout=60, state=tmp_path / "state", env={})
    app = tmp_path / "modal_job.py"
    app.write_text(mj.modal_app(spec))
    s = importlib.util.spec_from_file_location("job_app_k1", app)
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    mod.S["remote_out"] = str(tmp_path / "vol" / "jobs" / "k1")
    mod.S["remote_workdir"] = str(work)
    return mod


def test_the_job_app_counts_its_starts_and_does_not_run_an_ended_entry_again(tmp_path, monkeypatch, capsys):
    ran = tmp_path / "ran"
    mod = _job_app(tmp_path, monkeypatch, f'echo "attempt $OT_ATTEMPT" >> {ran}')
    first = mod.run.remote()
    assert first["code"] == 0 and ran.read_text() == "attempt 1\n"
    out = Path(mod.S["remote_out"])
    assert json.loads((out / mj.EXIT_FILE).read_text())["code"] == 0
    again = mod.run.remote()  # Modal ran the same input again after the entry ended
    assert again["code"] == 0 and ran.read_text() == "attempt 1\n"
    assert "already ended (exit 0)" in capsys.readouterr().out
    (out / mj.EXIT_FILE).unlink()  # a container lost before the entry ended: the next start says it
    mod.run.remote()
    assert ran.read_text() == "attempt 1\nattempt 2\n"  # the start that found it ended ran nothing, counted nothing
    assert "OpenTrain: container start 2 for this job" in capsys.readouterr().out
    assert command.PROVIDER_LINE.search("OpenTrain: container start 2 for this job (an earlier container ended")


def test_a_managed_job_runs_detached_and_is_stopped_on_modal_by_name(tmp_path, monkeypatch):
    from opentrain.serve import gpus

    stopped = []
    monkeypatch.setattr(gpus, "_modal_apps", lambda *a: [
        {"app_id": "ap-live01", "description": "opentrain-job-k1", "state": "ephemeral (detached)"},
        {"app_id": "ap-old001", "description": "opentrain-job-k1", "state": "stopped"},
        {"app_id": "ap-other1", "description": "someone-else", "state": "ephemeral"}])
    monkeypatch.setattr(gpus, "modal_stop", lambda app_id, **k: (stopped.append(app_id), (True, f"{app_id} stopped"))[1])
    assert mj.main(["stop", "opentrain-job-k1"]) == 0 and stopped == ["ap-live01"]
    assert "-m opentrain.kernel.managed_job stop opentrain-job-k1" in mj.stop_command("k1")
    assert command.leaves_remote("python -m modal run --detach /x/modal_job.py")


def test_what_a_job_left_on_the_volume_is_read_as_facts(monkeypatch):
    files = {"jobs/k1/opentrain_exit.json": b'{"code": 0}', "jobs/k1/opentrain_starts.json": b"[1, 2]"}
    listing = [("jobs/k1/ckpt", 0, True), ("jobs/k1/ckpt/checkpoint-100/adapter_config.json", 10, False),
               ("jobs/k1/ckpt/checkpoint-250/adapter_config.json", 10, False),
               ("jobs/k1/ckpt/checkpoint-250/adapter_model.safetensors", 9000, False),
               ("jobs/k1/opentrain_exit.json", 11, False), ("jobs/k1/opentrain_starts.json", 6, False)]
    monkeypatch.setattr(mj, "_vol_list", lambda path: listing)
    monkeypatch.setattr(mj, "_vol_read", lambda path: files[path])
    facts = mj.left_on_volume("k1")
    assert facts["exit"] == {"code": 0} and facts["starts"] == 2 and facts["files"] == 5
    assert [c["step"] for c in facts["checkpoints"]] == [100, 250]
    assert facts["checkpoints"][-1]["path"] == "/vol/jobs/k1/ckpt/checkpoint-250"
    line = mj.left_line(facts)
    assert "saves up to step 250" in line and "2 containers started it" in line and "exit code 0" in line
    monkeypatch.setattr(mj, "_vol_list", lambda path: (_ for _ in ()).throw(RuntimeError("offline")))
    assert "could not be read" in mj.left_line(mj.left_on_volume("k1"))


# ------------------------------------------------------------------ a server restart

def _managed_record(env, **more):
    out = env.dir / "state" / "outputs" / "k1"
    out.mkdir(parents=True, exist_ok=True)
    return env.project.store.create("job", {
        "session_id": env.sid, "kind": "command", "title": "train picker", "state": "running", "pid": 999_999,
        "workdir": str(env.dir), "entry": "python train.py", "run_key": "k1", "outputs": str(out),
        "command": "python -m modal run --detach modal_job.py", "cancel_command": mj.stop_command("k1"),
        "began": time.time() - 30, "time": {"created": time.time()}, **more})


def test_a_restart_follows_a_detached_job_still_running_on_modal_and_reads_how_it_ended(env, monkeypatch):
    looks = []

    def app(self, ref):
        looks.append(1)
        ref["app_id"] = "ap-live01"
        return remote.Seen("running" if len(looks) < 3 else "stopped", said="app ap-live01 is ephemeral (detached)")

    monkeypatch.setattr(remote.ModalJob, "_app_state", app)
    monkeypatch.setattr(command, "REMOTE_POLL", 0.05)
    monkeypatch.setattr(command, "app_logs", lambda app_id: subprocess.Popen(
        ["bash", "-c", "echo 'OPENTRAIN_METRIC phase=train step=320 total=2000'; sleep 30"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True))
    monkeypatch.setattr(mj, "left_on_volume", lambda key: {"path": "/vol/jobs/k1", "files": 4, "exit": {"code": 0},
                                                           "checkpoints": [{"path": "/vol/jobs/k1/ck/step-250",
                                                                            "step": 250}]})
    monkeypatch.setattr(mj, "fetch_small", lambda key, out, facts=None: 2)
    j = _managed_record(env)
    assert command.resume(env.jobs, j)
    got = _wait(env, j["id"])
    assert got["state"] == "succeeded", got
    assert got["left_on_volume"]["exit"] == {"code": 0} and got["provider_state"]["app"] == "ap-live01"
    assert any("following it there again" in ln for ln in env.jobs.logs(j["id"]))
    said = told(env, f"Job {j['id']}")
    assert "exited 0 on Modal" in said and "saves up to step 250" in said


def test_a_restart_after_the_app_stopped_records_what_it_saved_so_the_agent_can_resume(env, monkeypatch):
    monkeypatch.setattr(remote.ModalJob, "_app_state", lambda self, ref: remote.Seen("stopped", said="app ap-gone01 "
                                                                                                   "is stopped"))
    monkeypatch.setattr(mj, "left_on_volume", lambda key: {"path": "/vol/jobs/k1", "files": 9, "checkpoints": [
        {"path": "/vol/jobs/k1/ck/step-250", "step": 250}], "weights": ["/vol/jobs/k1/ck/step-250"]})
    monkeypatch.setattr(mj, "fetch_small", lambda key, out, facts=None: 0)
    j = _managed_record(env)
    assert command.resume(env.jobs, j)
    got = _wait(env, j["id"])
    assert got["state"] == "failed"
    assert "no record of its entry ending" in got["error"] and "saves up to step 250" in got["error"]
    assert got["left_on_volume"]["checkpoints"][-1]["step"] == 250


@pytest.mark.parametrize("ended", [True, False])
def test_a_job_that_ran_while_the_server_was_down_is_never_booked_at_zero(env, monkeypatch, ended):
    """Its container came up after the last line this machine has, so the end is read from what it left, else is now."""
    now = time.time()
    monkeypatch.setattr(remote.ModalJob, "_app_state", lambda self, ref: remote.Seen("stopped", said="stopped"))
    monkeypatch.setattr(command, "_seen_alive", lambda j, mtime: (now - 3500, "to its log's last line"))
    monkeypatch.setattr(mj, "left_on_volume", lambda key: {
        "path": "/vol/jobs/k1", "files": 3, "starts": 1, "started_at": now - 1800,
        **({"exit": {"code": 0, "ended": now - 900}} if ended else {})})
    monkeypatch.setattr(mj, "fetch_small", lambda key, out, facts=None: 0)
    j = _managed_record(env, began=now - 3600, usd_per_hour=40.0)
    assert command.resume(env.jobs, j)
    got = _wait(env, j["id"])
    assert got["cost_usd"] == pytest.approx(10.0 if ended else 20.0, abs=0.3)


def test_a_restart_cancel_of_a_followed_job_stops_it_on_modal(env, monkeypatch):
    stops = env.dir / "stopped"
    monkeypatch.setattr(remote.ModalJob, "_app_state", lambda self, ref: (
        ref.update(app_id="ap-live01"), remote.Seen("running", said="app ap-live01 is ephemeral (detached)"))[1])
    monkeypatch.setattr(command, "app_logs", lambda app_id: subprocess.Popen(["sleep", "30"], stdout=subprocess.PIPE,
                                                                             start_new_session=True))
    monkeypatch.setattr(mj, "left_on_volume", lambda key: {"path": "/vol/jobs/k1", "files": 0})
    monkeypatch.setattr(mj, "fetch_small", lambda key, out, facts=None: 0)
    j = _managed_record(env, cancel_command=f"touch {stops}")
    assert command.resume(env.jobs, j)
    time.sleep(0.5)
    env.jobs.cancel(j["id"])
    assert _wait(env, j["id"])["state"] == "cancelled"
    assert stops.exists()


def test_an_unmanaged_job_whose_client_died_says_what_modal_says_of_its_app(env, monkeypatch):
    monkeypatch.setattr(command, "remote_state", lambda cmd, lines, started=(): ("ap-abc123", "ephemeral"))
    j = env.project.store.create("job", {"session_id": env.sid, "kind": "command", "title": "mine", "state": "running",
                                         "pid": 999_999, "workdir": str(env.dir), "command": "modal run train.py",
                                         "time": {"created": time.time()}})
    env.jobs.close()
    jobs = Jobs(env.project)  # the server comes back
    try:
        err = jobs.get(j["id"])["error"]
        assert err.startswith("the server restarted during the job; its local process had ended; Modal app "
                              "ap-abc123 it started was ephemeral")
        assert "`--detach` keeps it running" in err
    finally:
        jobs.close()


# ------------------------------------------------------------------ the server's environment, the person's stop

def test_the_background_server_does_not_carry_the_callers_session():
    from opentrain.server.service import server_env

    env = server_env({"T3CODE_THREAD_ID": "t1", "CLAUDECODE": "1", "CLAUDE_CODE_SESSION_ID": "s",
                      "CLAUDE_CODE_OAUTH_TOKEN": "keep", "TERM_SESSION_ID": "x", "TMUX": "/tmp/t",
                      "PATH": "/bin", "MODAL_TOKEN_ID": "keep", "STYLE": "keep"})
    assert env == {"CLAUDE_CODE_OAUTH_TOKEN": "keep", "PATH": "/bin", "MODAL_TOKEN_ID": "keep", "STYLE": "keep"}


def test_the_persons_stop_ends_an_autonomous_run_and_its_jobs(live):
    from opentrain.kernel import autonomy

    c = live.client(live.proj)
    s = c.post("/api/session", {"metadata": {"autonomous": True}})
    p = live.hub.project(live.proj)
    jobs = p.services["jobs"]

    def waits(job):
        job.cancel_event.wait(30)
        job.check()

    j = jobs.start_local(s["id"], "command", "training script", waits)
    got = c.post(f"/api/session/{s['id']}/interrupt", {"stop_subagents": True, "end_autonomous_run": True})
    assert got["autonomous_ended"] and [x["id"] for x in got["cancelled"]] == [j["id"]] and got["running"] == []
    assert not autonomy.is_on(p, s["id"])
    end = time.time() + 10
    while jobs.get(j["id"])["state"] != "cancelled" and time.time() < end:
        time.sleep(0.05)
    assert jobs.get(j["id"])["state"] == "cancelled"
    # a chat that is not autonomous: the same Stop leaves its jobs running, as before
    s2 = c.post("/api/session", {})
    j2 = jobs.start_local(s2["id"], "command", "other", waits)
    got = c.post(f"/api/session/{s2['id']}/interrupt", {"stop_subagents": True, "end_autonomous_run": True})
    assert "autonomous_ended" not in got and [x["id"] for x in got["running"]] == [j2["id"]]
    jobs.cancel(j2["id"], quiet=True)


def _stamped(lines, at):
    import datetime as dt

    return "".join(f"{dt.datetime.fromtimestamp(t).astimezone().isoformat(sep=' ', timespec='seconds')} {ln}\n"
                   for t, ln in zip(at, lines))


def test_a_followed_app_whose_log_modal_sends_again_from_its_start_counts_each_line_once(env, monkeypatch, tmp_path):
    """Round 7, search-picks job nAYtetZ2: after the 20:01 restart the follower's `modal app logs` sent the app's
    lines from its start again, and steps 10 to 330 went into the job's log, its metrics and its progress twice."""
    fix = json.loads((Path(__file__).parent / "fixtures" / "r7_replayed_app_log.json").read_text())
    j = _managed_record(env)
    for ln in fix["client"]:  # what its client showed before the restart
        env.jobs.append_log(j["id"], ln)
    now = time.time()
    shown = len(fix["client"])
    at = [now - 900 + 15 * i for i in range(shown)] + [now + 2 + i for i in range(len(fix["followed"]) - shown)]
    stream = tmp_path / "modal_logs.txt"
    stream.write_text(_stamped(fix["followed"], at))
    looks = []

    def app(self, ref):
        looks.append(1)
        ref["app_id"] = "ap-tDs6maC9uOtZImGFUi3I3Y"
        return remote.Seen("running" if len(looks) < 3 else "stopped", said="app ap-tDs6maC9uOtZImGFUi3I3Y")

    monkeypatch.setattr(remote.ModalJob, "_app_state", app)
    monkeypatch.setattr(command, "REMOTE_POLL", 0.5)
    monkeypatch.setattr(command, "app_logs", lambda app_id: subprocess.Popen(
        ["bash", "-c", f"cat {stream}; sleep 30"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        start_new_session=True))
    monkeypatch.setattr(mj, "left_on_volume", lambda key: {"path": "/vol/jobs/k1", "files": 1, "exit": {"code": 0}})
    monkeypatch.setattr(mj, "fetch_small", lambda key, out, facts=None: 0)
    assert command.resume(env.jobs, j)
    assert _wait(env, j["id"])["state"] == "succeeded"
    log = env.jobs.logs(j["id"], 1000)
    steps = [ln.split("step=")[1].split()[0] for ln in log if "OPENTRAIN_METRIC" in ln and "loss=" in ln]
    assert len(steps) == len(set(steps)) and steps[-3:] == ["340", "350", "360"]
    loss = (env.jobs.get(j["id"]).get("series") or {}).get("loss") or []
    assert [p[2]["step"] for p in loss] == [340, 350, 360]  # only the lines it had not read are new metrics

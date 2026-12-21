"""Jobs survive OpenTrain going away, and what is said about them after a restart is what was seen.

Every test here starts from a record or a log line of round 7 (2026-12-20, homes7): the 0.6B picker training
goMrvubD (Modal app ap-FsYJBHIT2hm38ivFWERRU3), cancelled by a SIGTERM to the server at 19:47:35 and shown as
"running, train step 580/2288" after its app had stopped; the smoke run I1DSqXmA whose kernel check failed with
"DeserializationError: ... the 'torch' module is not available in the local environment"; the eval hNDrxgIm
whose predict process (pick.py) kept running after the restart; the generator job RrdgiHlc that wrote 3,371 rows
under its working folder and was recorded as "wrote 0 files"; and the reminders queued at 19:53 and handed over
at 20:02:11 with no time on them."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from types import SimpleNamespace

import pytest

from opentrain.kernel import managed_job as mj
from opentrain.kernel.jobs import Jobs
from opentrain.kernel.project import Project
from opentrain.kernel.tools import command

DONE = ("succeeded", "failed", "cancelled")
APP = "ap-FsYJBHIT2hm38ivFWERRU3"  # goMrvubD's app
KEY = "6cd6ca5eb6"  # goMrvubD's run key


@pytest.fixture
def env(tmp_path):
    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session()["id"]
    told: list[str] = []
    project.services["runner"] = SimpleNamespace(prompt=lambda s, text, **k: told.append(text))
    jobs = Jobs(project)
    project.services["jobs"] = jobs
    ctx = SimpleNamespace(project=project, session_id=sid, agent=SimpleNamespace(name="train"))
    yield SimpleNamespace(project=project, jobs=jobs, ctx=ctx, told=told, dir=tmp_path, sid=sid)
    jobs.close()


def _wait(jobs, jid, timeout=30.0, until=DONE):
    end = time.time() + timeout
    while time.time() < end:
        j = jobs.get(jid)
        if j["state"] in until:
            return j
        time.sleep(0.05)
    raise AssertionError(f"job {jid} did not end: {jobs.get(jid)}")


def _go_mrvubd(env, **more):
    """goMrvubD's record as the server had it when the SIGTERM came (paths moved under the test folder)."""
    out = env.dir / "state" / "outputs" / KEY
    out.mkdir(parents=True, exist_ok=True)
    return env.project.store.create("job", {
        "session_id": env.sid, "kind": "command", "title": "Train 0.6B picker, 18.3k lists", "state": "running",
        "pid": 999_999, "workdir": str(env.dir), "run_key": KEY, "outputs": str(out),
        "entry": "python train.py --base Qwen/Qwen3-0.6B-Base --train /root/inputs/train.jsonl --dev "
                 "/root/inputs/dev.jsonl --out $OT_OUT/q06 --eval-every 300",
        "command": f"python -m modal run --detach {out}/modal_job.py", "cancel_command": mj.stop_command(KEY),
        "estimate_usd": 2, "expected_minutes": 55, "detail": "train step 580/2288", "began": time.time() - 960,
        "time": {"created": time.time() - 960, "started": time.time() - 960}, **more})


def _modal_says(monkeypatch, state: str, exit_code: int | None = None):
    monkeypatch.setattr(mj, "apps_of", lambda key, ids=(): [
        {"app_id": APP, "description": mj.app_name(KEY), "state": state}])
    monkeypatch.setattr(command, "app_logs", lambda app_id: subprocess.Popen(
        ["bash", "-c", "echo 'OPENTRAIN_METRIC phase=train step=590 total=2288 loss=1.71'; sleep 30"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True))
    facts = {"path": f"/vol/jobs/{KEY}", "files": 6, **({"exit": {"code": exit_code}} if exit_code is not None else {})}
    monkeypatch.setattr(mj, "left_on_volume", lambda key: facts)
    monkeypatch.setattr(mj, "fetch_small", lambda key, out, facts=None: 0)


# ------------------------------------------------------------------ RC1: a shutdown is a detach, never a cancel

def test_a_sigterm_to_the_server_leaves_the_modal_training_running_and_the_next_server_finishes_it(env, monkeypatch):
    """goMrvubD: the SIGTERM at 19:47:35 ran its cancel_command and stopped its app 12 s later."""
    stopped = env.dir / "stopped-on-modal"
    _modal_says(monkeypatch, "ephemeral (detached)")
    j = _go_mrvubd(env, cancel_command=f"touch {stopped}")
    assert command.resume(env.jobs, j)
    end = time.time() + 10
    while not any("following it there again" in ln for ln in env.jobs.logs(j["id"])) and time.time() < end:
        time.sleep(0.05)
    env.jobs.close()  # what the SIGTERM handler does
    time.sleep(1.5)
    got = env.jobs.get(j["id"])
    assert not stopped.exists(), "shutting the server down ran the job's stop on Modal"
    assert got["state"] == "running" and got.get("detached_at")
    # the next server: Modal now says the app stopped, and the volume says the entry exited 0
    _modal_says(monkeypatch, "stopped", exit_code=0)
    again = Jobs(env.project)
    try:
        done = _wait(again, j["id"])
        assert done["state"] == "succeeded", done
        assert not stopped.exists()
    finally:
        again.close()


def test_the_launch_spawns_the_run_so_it_does_not_die_with_its_local_client():
    """Round 7's app blocked its local client on ``run.remote(install)``: Modal cancels that call about 2 min after
    the client dies (queue8.log:12), while a spawned call goes on."""
    app = mj.modal_app({"app": mj.app_name(KEY)})
    main = app.split("    @app.local_entrypoint()\n    def main():", 2)[-1]
    assert "run.spawn(install)" in main and "run.remote(" not in main
    assert "launch_file" in main  # the ids it is followed by are written before the client exits


def test_a_local_command_keeps_running_through_a_shutdown_and_the_next_server_reads_its_output(env):
    """The client of a job wrote into a pipe to the server: the server gone, its next line killed it."""
    from opentrain.kernel.tools.command import job_command

    r = job_command(env.ctx, title="picker client", command="sleep 2; echo 'after the restart'")
    jid = r.metadata["job_id"]
    end = time.time() + 10
    while not env.jobs.get(jid).get("pid") and time.time() < end:
        time.sleep(0.05)
    pid = env.jobs.get(jid)["pid"]
    env.jobs.close()
    time.sleep(0.3)
    os.kill(pid, 0)  # still running: raises if the shutdown stopped it
    assert env.jobs.get(jid)["state"] == "running"
    # the old server is gone, so its process is reaped by the system, not by this test's process
    import threading

    threading.Thread(target=os.waitpid, args=(pid, 0), daemon=True).start()
    again = Jobs(env.project)
    env.project.services["jobs"] = again
    try:
        done = _wait(again, jid)
        assert done["state"] == "succeeded", done
        assert "after the restart" in "\n".join(again.logs(jid))
    finally:
        again.close()


def _through_a_restart(env, command: str, down: float = 0.0):
    """Run ``command`` as a job, lose the server while it runs, and give the job to a new one ``down`` s later."""
    import threading

    from opentrain.kernel.tools.command import job_command

    jid = job_command(env.ctx, title="through a restart", command=command).metadata["job_id"]
    end = time.time() + 10
    while not env.jobs.get(jid).get("pid") and time.time() < end:
        time.sleep(0.02)
    env.jobs.close()
    pid = env.jobs.get(jid)["pid"]
    threading.Thread(target=os.waitpid, args=(pid, 0), daemon=True).start()  # reaped by the system, not the server
    time.sleep(down)
    again = Jobs(env.project)
    env.project.services["jobs"] = again
    try:
        return _wait(again, jid), again.logs(jid)
    finally:
        again.close()


@pytest.mark.parametrize("down", [0.0, 3.0], ids=["followed to its end", "ended while the server was down"])
def test_after_a_restart_a_job_ends_as_its_process_did(env, down):
    """A crashed run was recorded as succeeded when a new server followed it, and a finished one as failed when it
    ended before the new server came up: only a process's parent is told its exit code, so the job keeps it."""
    done, log = _through_a_restart(env, "sleep 1.5; echo trained", down)
    assert done["state"] == "succeeded" and done["result"]["exit"] == 0 and "trained" in "\n".join(log), done
    assert done["result"]["seconds"] < 8


@pytest.mark.parametrize("down", [0.0, 3.0], ids=["followed to its end", "ended while the server was down"])
def test_after_a_restart_a_crash_is_a_failure(env, down):
    done, _ = _through_a_restart(env, "sleep 1.5; echo 'torch.OutOfMemoryError: CUDA out of memory'; exit 3", down)
    assert done["state"] == "failed" and "exit code 3" in done["error"], done
    end = time.time() + 10  # the chat is told just after the end is recorded
    while not any("exit code 3" in t for t in env.told) and time.time() < end:
        time.sleep(0.05)
    assert any("exit code 3" in t for t in env.told)


def test_a_job_killed_with_no_exit_code_is_not_a_success(env):
    done, _ = _through_a_restart(env, "sleep 1; kill -9 0")
    assert done["state"] == "failed" and "killed" in done["error"], done


def test_a_pid_given_to_another_program_is_never_followed_or_stopped(env):
    """The job's process is gone and its pid now belongs to a program of the person's: it is left alone."""
    from opentrain.kernel import procs

    other = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        j = env.project.store.create("job", {
            "session_id": env.sid, "kind": "command", "title": "old job", "state": "running", "pid": other.pid,
            "command": "python train.py", "workdir": str(env.dir), "began": time.time() - 900,
            "deadline": time.time() - 60, "time": {"created": time.time() - 900, "started": time.time() - 900}})
        path = procs.record(env.project.state, other.pid, owner=j["id"], what="old job", resumable=True)
        path.write_text(json.dumps({**json.loads(path.read_text()), "lstart": "Mon Jan  1 00:00:00 2024"}))
        again = Jobs(env.project)
        try:
            assert _wait(again, j["id"])["state"] == "failed"
            time.sleep(0.5)
            assert other.poll() is None
        finally:
            again.close()
    finally:
        other.kill()
        other.wait()


# ------------------------------------------------------------------ RC6: the probe returns plain data

PROBE = textwrap.dedent('''
    import importlib.util, pickle, sys, types

    class TorchVersion(str):  # what torch.__version__ is: a str subclass that pickles by its class
        pass

    tv = types.ModuleType("torch.torch_version")
    tv.TorchVersion = TorchVersion
    TorchVersion.__module__ = "torch.torch_version"
    torch = types.ModuleType("torch")
    torch.__version__ = TorchVersion("2.8.0+cu128")
    torch.version = types.SimpleNamespace(cuda="12.8")
    sys.modules.update({"torch": torch, "torch.torch_version": tv})

    class Any:
        def __getattr__(self, name):
            return lambda *a, **k: self

    class Fn:
        def __init__(self, fn):
            self.fn = fn

        def remote(self, *a, **k):
            return self.fn(*a, **k)

    class App:
        def __init__(self, name):
            pass

        def function(self, **k):
            return Fn

        def local_entrypoint(self):
            return lambda fn: fn

    modal = types.ModuleType("modal")
    modal.Image = types.SimpleNamespace(debian_slim=lambda **k: Any(), from_registry=lambda *a, **k: Any())
    modal.Volume = types.SimpleNamespace(from_name=lambda *a, **k: Any())
    modal.Secret = types.SimpleNamespace(from_dict=lambda d: d)
    modal.App = App
    sys.modules["modal"] = modal
    fp = types.ModuleType("fastpath")
    fp.modeling_sources = lambda model: ("qwen3", [])
    fp.wanted_in = lambda sources: []
    fp.cache_of = lambda root: root
    fp.image_key = lambda: "img"
    sys.modules["fastpath"] = fp
    spec = importlib.util.spec_from_file_location("job_app", sys.argv[1])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.kernels_probe.remote("Qwen/Qwen3-1.7B-Base", False)
    open(sys.argv[2], "wb").write(pickle.dumps(out))
''')


def test_the_kernel_probe_returns_data_the_client_can_read_without_torch(tmp_path):
    """I1DSqXmA: "the kernel check failed: DeserializationError: Deserialization failed because the 'torch' module
    is not available in the local environment"."""
    spec = mj.modal_spec(KEY, "python train.py", tmp_path, tmp_path / "out", gpu="L40S", image=None, pip=[],
                         apt=[], python=None, mounts=[], parent=None, secrets=[], timeout=3600,
                         state=tmp_path / "state", env={}, kernels={"mode": "auto", "base_model": "m"})
    app = tmp_path / "modal_job.py"
    app.write_text(mj.modal_app(spec))
    probe, got = tmp_path / "probe.py", tmp_path / "probe.pickle"
    probe.write_text(PROBE)
    subprocess.run([sys.executable, str(probe), str(app), str(got)], check=True, cwd=tmp_path)
    # read where torch does not import, as OpenTrain's client is
    r = subprocess.run([sys.executable, "-c", "import pickle, sys; sys.modules['torch'] = None; "
                        "v = pickle.load(open(sys.argv[1], 'rb')); "
                        "print(type(v['torch']).__name__, v['torch'])", str(got)],
                       capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["str", "2.8.0+cu128"]


# ------------------------------------------------------------------ RC2: processes OpenTrain started are its own

def test_a_restart_stops_the_predict_process_an_eval_left_running_and_says_so(env):
    """hNDrxgIm: its predict (pick.py, pid 55893) ran on after the 20:01:30 restart until the harness killed it at
    20:47:23, beside the CPU eval that then timed out."""
    from opentrain.kernel import procs

    j = env.project.store.create("job", {
        "session_id": env.sid, "kind": "eval", "state": "running",
        "title": "score qwen3-1.7b-base-untrained-fp32 on search-picks", "time": {"created": time.time() - 600}})
    pick = subprocess.Popen(["sleep", "600"], start_new_session=True)
    try:
        procs.record(env.project.state, pick.pid, owner=j["id"], what="predict: python pick.py --device mps")
        env.jobs.close()
        again = Jobs(env.project)
        try:
            assert pick.wait(timeout=10) is not None  # stopped
            got = again.get(j["id"])
            assert got["state"] == "failed" and got["stopped_at_restart"]["pid"] == pick.pid
            stopped = again.restart_report["stopped"]
            assert [s["pid"] for s in stopped] == [pick.pid] and "pick.py" in stopped[0]["what"]
        finally:
            again.close()
    finally:
        if pick.poll() is None:
            pick.kill()


def test_a_recorded_pid_that_now_belongs_to_another_process_is_left_alone(env):
    from opentrain.kernel import procs

    other = subprocess.Popen(["sleep", "600"], start_new_session=True)
    try:
        path = procs.record(env.project.state, other.pid, owner="job_x", what="predict")
        rec = json.loads(path.read_text())
        rec["lstart"] = "Sun Dec 20 19:52:29 2026"  # the pid was reused since
        path.write_text(json.dumps(rec))
        done = procs.sweep(env.project.state, lambda rec: False)
        assert other.poll() is None and done["stopped"] == [] and [g["pid"] for g in done["gone"]] == [other.pid]
    finally:
        other.kill()


def test_the_restart_reminder_says_what_this_start_did_not_a_fixed_story(env):
    """At 20:02 the reminder said "tool calls that were running were stopped (jobs on a trainer keep running)":
    dev_local.py and pick.py were running, and both Modal trainings had stopped."""
    from opentrain.kernel.loop import Runner

    j = _go_mrvubd(env, state="failed")
    env.jobs.restart_report = {
        "followed": [{"job": j["id"], "title": j["title"], "how": "its work on the provider is asked about again"}],
        "stopped": [{"pid": 56388, "owner": env.sid, "what": "shell: python dev_local.py", "ran_s": 600}],
        "failed": []}
    text = Runner(env.project).restarted(env.sid)
    assert "tool calls that were running were stopped" not in text and "keep running" not in text
    assert f"job {j['id']}" in text and "process 56388" in text and "dev_local.py" in text


# ------------------------------------------------------------------ RC7: facts say what was measured, and when

def test_after_a_restart_a_job_says_its_state_is_from_before_until_something_looks(env, monkeypatch):
    """19:51:37: `jobs` showed goMrvubD "running, train step 580/2288"; its app had stopped at 19:50:30 and the
    agent told the person both trainings were still running."""
    from opentrain.kernel.tools.train import job_status, jobs_list

    j = _go_mrvubd(env)
    monkeypatch.setattr(command, "resume", lambda jobs, rec: True)  # followed, but not looked at yet
    env.jobs.close()
    again = Jobs(env.project)
    env.project.services["jobs"] = again
    try:
        row = next(r for r in jobs_list(env.ctx) if r["id"] == j["id"])
        assert row["state"] == "running" and "not checked since the restart" in row["seen"]
        assert "not checked since the restart" in job_status(env.ctx, j["id"])["seen"]
        again.store.update("job", j["id"], {"seen": {"by": "provider", "at": time.time(), "state": "stopped"}})
        assert "not checked" not in job_status(env.ctx, j["id"])["seen"]
    finally:
        again.close()


def test_what_a_local_command_wrote_under_its_working_folder_is_counted(env):
    """RrdgiHlc (`cd work/gen && ... python3 -u gen_train.py`) wrote its rows under work/gen; the record said
    ``{"files": 0}``, scanning only its output folder."""
    from opentrain.kernel.job_facts import wrote_line
    from opentrain.kernel.tools.command import job_command

    r = job_command(env.ctx, title="Generate rows", command="mkdir -p work/gen && cd work/gen && "
                    "printf '{\"a\": 1}\\n{\"a\": 2}\\n{\"a\": 3}\\n' > rows.jsonl")
    got = _wait(env.jobs, r.metadata["job_id"])
    assert got["state"] == "succeeded", got
    files = [f for p in got["wrote"]["places"] for f in p["files"]]
    assert {"path": "work/gen/rows.jsonl", "bytes": 27, "rows": 3} in files
    assert not any(f["path"].startswith("state/") for f in files)  # OpenTrain's own record is not the job's output
    assert "no other folder was looked at" in wrote_line(got["wrote"])


def test_a_reminder_handed_over_late_says_when_it_was_written():
    """Reminders queued at 19:53-20:00 (the early check at step 10) were handed over at 20:02:11 as if current."""
    from opentrain.kernel.loop import handed_over

    now = time.time()
    item = {"synthetic": True, "text": "Job goMrvubD: early check at step 10", "time": {"created": now - 540}}
    said = handed_over(item, now)
    assert said.startswith("[written at ") and "9 min before it was handed over" in said
    assert handed_over({**item, "time": {"created": now - 5}}, now) == item["text"]
    assert handed_over({**item, "synthetic": False}, now) == item["text"]  # the person's own words are untouched

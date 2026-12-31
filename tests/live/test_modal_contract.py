"""What OpenTrain assumes of Modal, checked against the real Modal. Opt-in: runs only with OPENTRAIN_LIVE_MODAL=1.

Each test is one assumption another part of OpenTrain depends on, on CPU containers only (a few cents at most):

- ``remote.follow`` / ``managed_job`` main: a call spawned by a ``modal run --detach`` local entrypoint goes on
  after the local client is killed (``.remote()`` is cancelled about 2 min after its client dies; ``.spawn()``
  is not), and ``remote.call_state`` reads it by its function call id from another process;
- the spend meter (``kernel.metering``) and the app lookup (``managed_job.apps_of``): the field names of
  ``modal container list --json`` (container_id, app_id, app_name, start_time) and ``modal app list --json``
  (app_id, description, state);
- ``remote.call_state``: a call that has not returned reads as running (the app list, its fallback, is off in tests);
- ``remote.ModalJob.state``: an app stopped from outside (``modal app stop``) reads as stopped;
- ``remote.LogStream``: ``modal app logs -f`` sends an app's earlier lines again, with the same times and in the same
  order, so a job's log client that died is opened again without losing a line or reading one twice;
- ``gpus.stop_modal_apps``: a cancelled job's `modal run` app is stopped by the id on the page Modal printed, where
  `modal app stop <name>` finds nothing, also through the CLI on PATH alone;
- ``managed_job._wire``: a function's return value made plain data unpickles where the job image's packages do
  not import.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import time
import uuid
from pathlib import Path

import pytest

from opentrain.serve import gpus

pytestmark = pytest.mark.skipif(os.environ.get("OPENTRAIN_LIVE_MODAL") != "1",
                                reason="live Modal contract: set OPENTRAIN_LIVE_MODAL=1 (CPU only, a few cents)")

APP = textwrap.dedent('''
    import json, os, sys, time
    import modal

    app = modal.App(os.environ.get("OT_CONTRACT_APP", "contract"))  # the container imports this without the client's env
    image = modal.Image.debian_slim(python_version="3.12").pip_install("packaging")


    @app.function(image=image, cpu=0.25, timeout=900)
    def sleeper(seconds: int) -> dict:
        for i in range(seconds // 10):
            print(f"tick {i}", flush=True)
            time.sleep(10)
        return {"code": 0}


    @app.function(image=image, cpu=0.25, timeout=300)
    def versioned() -> dict:
        from packaging.version import Version  # only the image has it here

        v = Version("2.8.0")
        return json.loads(json.dumps({"version": v}, default=str))  # managed_job._wire


    @app.local_entrypoint()
    def main(mode: str = "spawn"):
        out = os.environ["OT_CONTRACT_OUT"]
        if mode == "probe":
            open(out, "w").write(json.dumps(versioned.remote()))
            return
        call = sleeper.spawn(300)
        open(out, "w").write(json.dumps({"app_id": app.app_id, "function_call_id": call.object_id}))
        print("spawned", flush=True)
        time.sleep(600)  # the client stays until the test kills it
''')


def _modal(*args: str, timeout: float = 120) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "modal", *args], capture_output=True, text=True, timeout=timeout)


@pytest.fixture
def app_file(tmp_path):
    p = tmp_path / "contract_app.py"
    p.write_text(APP)
    return p


def test_a_spawned_call_outlives_its_killed_client_and_is_read_by_its_id(app_file, tmp_path):
    name = f"opentrain-contract-{uuid.uuid4().hex[:6]}"
    out = tmp_path / "launch.json"
    env = {**os.environ, "OT_CONTRACT_APP": name, "OT_CONTRACT_OUT": str(out)}
    client = subprocess.Popen([sys.executable, "-m", "modal", "run", "--detach", str(app_file)], env=env,
                              stdout=open(tmp_path / "client.log", "ab"), stderr=subprocess.STDOUT,
                              start_new_session=True)
    try:
        end = time.time() + 300
        while not out.exists() and time.time() < end:
            time.sleep(2)
        ref = json.loads(out.read_text())
        os.killpg(client.pid, signal.SIGKILL)  # the server and its client die (kill -9)
        client.wait(timeout=30)
        time.sleep(150)  # past the ~2 min after which Modal cancels a .remote() call whose client died
        from opentrain.kernel.remote import call_state

        seen = call_state(ref["function_call_id"])  # another process, by the id alone
        assert seen.state == "running", seen
        apps = json.loads(_modal("app", "list", "--json").stdout)
        mine = [a for a in apps if a.get("app_id") == ref["app_id"]]
        assert mine and {"app_id", "description", "state"} <= set(mine[0])
        assert not str(mine[0]["state"]).lower().startswith("stop")
        rows = json.loads(_modal("container", "list", "--json").stdout)
        ours = [r for r in rows if r.get("app_id") == ref["app_id"]]
        assert ours and {"container_id", "app_id", "app_name", "start_time"} <= set(ours[0])
    finally:
        if out.exists():
            _modal("app", "stop", "-y", json.loads(out.read_text())["app_id"])


def test_a_return_value_made_plain_unpickles_without_the_images_packages(app_file, tmp_path):
    name = f"opentrain-contract-{uuid.uuid4().hex[:6]}"
    out = tmp_path / "probe.json"
    env = {**os.environ, "OT_CONTRACT_APP": name, "OT_CONTRACT_OUT": str(out)}
    r = subprocess.run([sys.executable, "-c", "import sys; sys.modules['packaging'] = None; "
                        "sys.modules['packaging.version'] = None; import runpy; "
                        f"sys.argv = ['modal', 'run', {str(app_file)!r}, '--mode', 'probe']; "
                        "runpy.run_module('modal', run_name='__main__')"],
                       env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert json.loads(Path(out).read_text()) == {"version": "2.8.0"}


REAL_APPS = gpus._modal_apps  # the tests' conftest turns it off


def test_an_app_stopped_from_outside_reads_as_stopped(app_file, tmp_path, monkeypatch):
    """The dashboard, `modal app stop`, `opentrain gpus --stop`: its job must end, though nobody ended its call."""
    from opentrain.kernel import remote

    monkeypatch.setattr(gpus, "_modal_apps", REAL_APPS)
    out = tmp_path / "launch.json"
    env = {**os.environ, "OT_CONTRACT_APP": f"opentrain-contract-{uuid.uuid4().hex[:6]}", "OT_CONTRACT_OUT": str(out)}
    client = subprocess.Popen([sys.executable, "-m", "modal", "run", "--detach", str(app_file)], env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, start_new_session=True)
    ref = None
    try:
        end = time.time() + 300
        while not out.exists() and time.time() < end:
            time.sleep(2)
        ref = json.loads(out.read_text())
        time.sleep(20)
        assert remote.ModalJob("none").state(ref).state == "running"
        os.killpg(client.pid, signal.SIGKILL)
        assert _modal("app", "stop", "-y", ref["app_id"]).returncode == 0
        seen, end = None, time.time() + 120
        while (seen is None or seen.state != "stopped") and time.time() < end:
            time.sleep(5)
            seen = remote.ModalJob("none").state(ref)
        print("the call alone says:", remote.call_state(ref["function_call_id"]))
        assert seen.state == "stopped", seen
    finally:
        if client.poll() is None:
            os.killpg(client.pid, signal.SIGKILL)
        if ref:
            _modal("app", "stop", "-y", ref["app_id"])


TICKS = textwrap.dedent('''
    import sys, time

    for i in range(200):
        print(f"tick {i}", flush=True)
        print("same text", flush=True)  # a training log repeats lines: told apart by time and order only
        print("same text", flush=True)
        if i % 10 == 0:
            print(f"err {i}", file=sys.stderr, flush=True)
        time.sleep(1)
''')


def test_a_job_whose_log_client_dies_twice_misses_no_line_and_repeats_none(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from opentrain.kernel import plan
    from opentrain.kernel.jobs import Jobs
    from opentrain.kernel.project import Project
    from opentrain.kernel.tools import command

    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session()["id"]
    project.services["runner"] = SimpleNamespace(prompt=lambda *a, **k: None)
    jobs = project.services["jobs"] = Jobs(project)
    plan.set_plan(project, sid, "x", [{"kind": "command", "label": "s", "estimate_usd": 1.0}])
    plan.approve(project, sid)
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "ticks.py").write_text(TICKS)
    clients, opened = [], command.app_logs
    monkeypatch.setattr(command, "app_logs", lambda app: (clients.append(opened(app)), clients[-1])[1])
    ctx = SimpleNamespace(project=project, session_id=sid, agent=SimpleNamespace(name="train"))
    out = command.job_command(ctx, "ticks", command="python3 ticks.py", workdir="work", pip=["packaging"],
                              cost_usd=0.05, expected_minutes=6, timeout_minutes=15).output
    jid = out.split("Started run ")[1].split(" ")[0]

    def lines():
        return jobs.logs(jid, 5000)

    def until(ok, timeout):
        end = time.time() + timeout
        while not ok():
            assert time.time() < end and jobs.get(jid)["state"] == "running", "\n".join(lines()[-30:])
            time.sleep(1)

    try:
        for n, at in ((1, 20), (2, 110)):
            until(lambda n=n, at=at: len(clients) == n and any(ln == f"tick {at}" for ln in lines()), 400)
            clients[-1].kill()
        end = time.time() + 400
        while jobs.get(jid)["state"] == "running" and time.time() < end:
            time.sleep(1)
        got = lines()
        assert jobs.get(jid)["state"] == "succeeded", "\n".join(got[-30:])
        assert len(clients) >= 3
        assert [ln for ln in got if ln.startswith("tick ")] == [f"tick {i}" for i in range(200)]
        assert sorted(ln for ln in got if ln.startswith("err ")) == sorted(f"err {i}" for i in range(0, 200, 10))
        assert got.count("same text") == 400  # the first ones too, which the launch client shows as well
    finally:
        if jobs.get(jid)["state"] == "running":
            jobs.cancel(jid)
            time.sleep(20)
        jobs.close()


SAVES = textwrap.dedent('''
    import os, time

    out = os.environ["OT_OUT"]
    os.makedirs(f"{out}/tiny-model", exist_ok=True)
    open(f"{out}/tiny-model/config.json", "w").write("{}")
    open(f"{out}/tiny-model/model.safetensors", "wb").write(b"x" * 9000)
    print("saved", flush=True)
    for i in range(900):
        time.sleep(1)
''')


@pytest.mark.parametrize("how", ["cancelled", "time limit"])
def test_what_a_stopped_job_saved_is_on_its_record(tmp_path, monkeypatch, how):
    """A job that saved its model and was then stopped, by the agent or by its time limit: the files are named, and its
    app is stopped."""
    from types import SimpleNamespace

    from opentrain.kernel import managed_job as mj
    from opentrain.kernel import plan
    from opentrain.kernel.jobs import Jobs
    from opentrain.kernel.project import Project
    from opentrain.kernel.tools import command, train

    monkeypatch.setattr(gpus, "_modal_apps", REAL_APPS)
    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session()["id"]
    project.services["runner"] = SimpleNamespace(prompt=lambda *a, **k: None)
    jobs = project.services["jobs"] = Jobs(project)
    plan.set_plan(project, sid, "x", [{"kind": "command", "label": "s", "estimate_usd": 1.0}])
    plan.approve(project, sid)
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "saves.py").write_text(SAVES)
    ctx = SimpleNamespace(project=project, session_id=sid, agent=SimpleNamespace(name="train"))
    jid = command.job_command(ctx, "saves", command="python3 saves.py", workdir="work", pip=["packaging"],
                              cost_usd=0.05, expected_minutes=2,
                              timeout_minutes=3 if how == "time limit" else 15).metadata["job_id"]

    def until(ok, timeout):
        end = time.time() + timeout
        while not ok():
            assert time.time() < end, "\n".join(jobs.logs(jid, 40))
            time.sleep(1)

    def running():
        return jobs.get(jid)["state"] in ("queued", "running")

    try:
        if how == "cancelled":
            until(lambda: "saved" in jobs.logs(jid, 5000), 400)
            jobs.cancel(jid)
        until(lambda: not running(), 500)
        job = jobs.get(jid)
        print(json.dumps({k: job.get(k) for k in ("state", "error", "detail", "left_on_volume", "cost_usd")}, default=str))
        time.sleep(20)  # Modal may still be stopping it when the end is recorded
        seen = train.job_status(ctx, jid)
        left = jobs.get(jid)["left_on_volume"]
        print(json.dumps({"left": left, "wrote": seen["wrote"]}, default=str), "\n".join(jobs.logs(jid, 8)), sep="\n")
        assert job["state"] != "succeeded" and job.get("detail") != "cancelling"
        assert not left.get("error") and left["app"] == "stopped", left
        assert {f["path"] for p in seen["wrote"]["places"] for f in p["files"]} >= {
            "tiny-model/config.json", "tiny-model/model.safetensors"}
        assert mj.app_end(job["run_key"], (job.get("provider_ref") or {}).get("app_id")) == "stopped"
    finally:
        if running():
            jobs.cancel(jid)
            time.sleep(20)
        jobs.close()


@pytest.mark.parametrize("how", ["attached", "detached"])
def test_a_cancelled_modal_run_leaves_no_app_up(app_file, tmp_path, monkeypatch, how):
    """Attached, with the stop an agent writes (`modal app stop <name>`, which finds only deployed apps), on a server whose
    Python has no `modal`: NEON's cancelled runs (Dec 31), whose app stayed up. Detached, with no cancel_command."""
    from types import SimpleNamespace

    from opentrain.kernel import plan
    from opentrain.kernel.jobs import Jobs
    from opentrain.kernel.project import Project
    from opentrain.kernel.tools import command

    monkeypatch.setattr(gpus, "_modal_apps", REAL_APPS)
    if how == "attached":
        if subprocess.run(["bash", "-lc", "command -v modal"], capture_output=True).returncode:
            pytest.skip("no modal CLI for a login shell")
        monkeypatch.setattr(gpus, "find_spec", lambda name: None)
    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session()["id"]
    project.services["runner"] = SimpleNamespace(prompt=lambda *a, **k: None)
    jobs = project.services["jobs"] = Jobs(project)
    plan.set_plan(project, sid, "x", [{"kind": "command", "label": "s", "estimate_usd": 1.0}])
    plan.approve(project, sid)
    ctx = SimpleNamespace(project=project, session_id=sid, agent=SimpleNamespace(name="train"))
    name, out = f"opentrain-contract-{uuid.uuid4().hex[:6]}", tmp_path / "launch.json"
    modal = f"{sys.executable} -m modal"
    jid = command.job_command(
        ctx, "contract", command=f"{modal} run {'--detach ' if how == 'detached' else ''}{app_file}", cost_usd=0.05,
        expected_minutes=5, cancel_command=f"{modal} app stop -y {name}" if how == "attached" else None,
        env={"OT_CONTRACT_APP": name, "OT_CONTRACT_OUT": str(out)}).metadata["job_id"]
    try:
        end = time.time() + 300
        while not out.exists() and jobs.get(jid)["state"] == "running" and time.time() < end:
            time.sleep(1)
        assert out.exists(), "\n".join(jobs.logs(jid, 20))
        app = json.loads(out.read_text())["app_id"]
        jobs.cancel(jid)
        end = time.time() + 120
        while jobs.get(jid)["state"] == "running" and time.time() < end:
            time.sleep(1)
        job = jobs.get(jid)
        print("\n".join(jobs.logs(jid, 12)))
        assert job["state"] == "cancelled" and "may still be up" not in job["error"], job["error"]
        assert (f"Confirmed stopped by id: {app}" in job["error"]) == (how == "attached"), job["error"]  # its stop failed
        assert job["modal_apps"] == [app]
        state = next((a["state"] for a in json.loads(_modal("app", "list", "--json").stdout) if a["app_id"] == app), "stopped")
        assert gpus.modal_stopped(state), state
    finally:
        if out.exists():
            _modal("app", "stop", "-y", json.loads(out.read_text())["app_id"])
        jobs.close()

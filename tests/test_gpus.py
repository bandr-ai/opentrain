"""Every GPU OpenTrain starts is stopped cleanly, on every path, and anything left over is found.

All providers are faked: no network, no spend."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import types

import pytest

from opentrain.kernel import progress
from opentrain.kernel.plugs import TrainSpec
from opentrain.recipes.backends import JobStore, Stopped, modal_backend, runpod_backend
from opentrain.serve import gpus

# ---------------------------------------------------------------- stopping, per provider


def test_modal_stop_says_yes_and_has_no_terminal(monkeypatch):
    """Without -y the Modal CLI waits for a confirmation a detached worker cannot give and stops nothing."""
    calls = []

    def run(cmd, **kw):
        calls.append((cmd, kw))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(gpus.subprocess, "run", run)
    ok, msg = gpus.modal_stop("ap-1")
    assert ok and "stopped" in msg
    cmd, kw = calls[0]
    assert cmd[-3:] == ["stop", "-y", "ap-1"] and kw["stdin"] is subprocess.DEVNULL


def test_modal_stop_counts_already_stopped_and_reports_failure(monkeypatch):
    outs = iter([subprocess.CompletedProcess([], 1, "", "App is already stopped. (Stopped at ...)")])
    monkeypatch.setattr(gpus.subprocess, "run", lambda cmd, **kw: next(outs))
    assert gpus.modal_stop("ap-1")[0]

    monkeypatch.setattr(gpus.time, "sleep", lambda s: None)
    n = []
    monkeypatch.setattr(gpus.subprocess, "run",
                        lambda cmd, **kw: (n.append(1), subprocess.CompletedProcess(cmd, 1, "", "network down"))[1])
    ok, msg = gpus.modal_stop("ap-2", retries=2)
    assert not ok and "could not stop" in msg and "network down" in msg and len(n) == 3


@pytest.mark.parametrize("code,ok", [(204, True), (404, True), (500, False)])
def test_runpod_terminate_checks_the_answer(monkeypatch, code, ok):
    monkeypatch.setattr(gpus.time, "sleep", lambda s: None)
    calls = []
    monkeypatch.setattr(runpod_backend, "_api", lambda m, p, *a, **k: (calls.append((m, p)), (code, None))[1])
    got, msg = gpus.runpod_terminate("pod1")
    assert got is ok and calls[0] == ("DELETE", "/pods/pod1")
    assert len(calls) == (1 if ok else 3)


def test_kill_group_stops_a_detached_worker():
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    ok, msg = gpus.kill_group(p.pid, grace=5)
    p.wait(timeout=10)
    assert ok and "stopped" in msg


# ---------------------------------------------------------------- the registry


def test_registry_remembers_and_forgets():
    gpus.remember("modal", "training", "ap-1", job_id="j1")
    assert gpus.registry()["ap-1"]["job_id"] == "j1"
    gpus.forget("ap-1")
    assert "ap-1" not in gpus.registry()


# ---------------------------------------------------------------- Modal training: every way out stops the app


def _modal_job(monkeypatch, tmp_path, events, *, raise_in_stream=None):
    stopped = []

    def remote_gen(jid, spec, rows):
        yield from events
        if raise_in_stream:
            raise raise_in_stream

    app = types.SimpleNamespace(app_id="ap-x", run=lambda detach=False: contextlib.nullcontext())
    mod = types.SimpleNamespace(app=app, train=types.SimpleNamespace(remote_gen=remote_gen),
                                train_loop=types.SimpleNamespace(remote_gen=remote_gen))
    monkeypatch.setitem(sys.modules, "modal", types.SimpleNamespace(enable_output=contextlib.nullcontext))
    monkeypatch.setattr(modal_backend, "load_app", lambda **env: mod)
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (stopped.append(a), (True, f"Modal app {a} stopped"))[1])
    data = tmp_path / "d.jsonl"
    data.write_text('{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}\n')
    store = JobStore(tmp_path)
    job = store.new("modal", TrainSpec(base_model="Qwen/Qwen2.5-0.5B-Instruct", data=data))
    return store, job, stopped


START = {"event": "started", "gpu": "NVIDIA L40S", "versions": {}}
DONE = {"event": "done", "adapter": "/vol/adapters/x", "seconds": 4}


def test_modal_success_stops_the_app_once_and_says_so(monkeypatch, tmp_path):
    store, job, stopped = _modal_job(monkeypatch, tmp_path, [START, DONE])
    modal_backend.run(store, job)
    assert stopped == ["ap-x"]
    assert "GPU released" in store.log_path(job["job_id"]).read_text()
    assert "ap-x" not in gpus.registry()


def test_modal_error_stops_the_app(monkeypatch, tmp_path):
    store, job, stopped = _modal_job(monkeypatch, tmp_path, [START, {"event": "error", "error": "OOM"}])
    with pytest.raises(modal_backend.ModalError):
        modal_backend.run(store, job)
    assert stopped == ["ap-x"]


def test_modal_sigterm_mid_run_stops_the_app(monkeypatch, tmp_path):
    store, job, stopped = _modal_job(monkeypatch, tmp_path, [START], raise_in_stream=Stopped())
    with pytest.raises(Stopped):
        modal_backend.run(store, job)
    assert stopped == ["ap-x"]


def test_modal_cancel_stops_the_app(monkeypatch, tmp_path):
    store, job, stopped = _modal_job(monkeypatch, tmp_path, [START, {"event": "log", "note": "x"}])
    store.request_cancel(job["job_id"])
    modal_backend.run(store, job)
    assert store.load(job["job_id"])["state"] == "cancelled" and stopped == ["ap-x"]


def test_a_failed_stop_says_the_gpu_may_still_bill(monkeypatch, tmp_path):
    store, job, _ = _modal_job(monkeypatch, tmp_path, [START, DONE])
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (False, f"could not stop Modal app {a}: offline"))
    modal_backend.run(store, job)
    log = store.log_path(job["job_id"]).read_text()
    assert "may still be billing" in log and "opentrain gpus --stop" in log
    assert "ap-x" in gpus.registry()  # still remembered, so reconcile can stop it later


def test_cancel_with_a_dead_worker_stops_the_app_from_here(monkeypatch, tmp_path):
    store = JobStore(tmp_path)
    data = tmp_path / "d.jsonl"
    data.write_text("{}\n")
    job = store.new("modal", TrainSpec(base_model="Qwen/Qwen2.5-0.5B-Instruct", data=data),
                    state="running", pid=999999, modal_app="ap-dead")
    stopped = []
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (stopped.append(a), (True, "stopped"))[1])
    modal_backend.ModalBackend(tmp_path).cancel(job["job_id"])
    assert stopped == ["ap-dead"] and store.load(job["job_id"])["state"] == "cancelled"


def test_a_worker_that_died_releases_its_gpu_when_noticed(monkeypatch, tmp_path):
    store = JobStore(tmp_path)
    data = tmp_path / "d.jsonl"
    data.write_text("{}\n")
    job = store.new("modal", TrainSpec(base_model="x", data=data), state="running", pid=999999, modal_app="ap-z")
    stopped = []
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (stopped.append(a), (True, "stopped"))[1])
    st = store.status(job["job_id"])
    assert st.state == "failed" and "GPU was released" in st.detail and stopped == ["ap-z"]
    store.status(job["job_id"])
    assert stopped == ["ap-z"]  # once, not on every poll


# ---------------------------------------------------------------- RunPod: the pod is terminated unless it serves


def test_runpod_failure_terminates_the_pod(monkeypatch, tmp_path):
    deleted = []
    monkeypatch.setattr(runpod_backend, "create_pod", lambda name, gpus_, log=print: {
        "id": "pod9", "gpu": "L40S", "gpu_id": "NVIDIA L40S", "hourly": 0.79, "url": "https://pod9-8000"})
    monkeypatch.setattr(runpod_backend, "wait_agent", lambda pod, **k: (_ for _ in ()).throw(
        runpod_backend.RunPodError("boot failed")))
    monkeypatch.setattr(gpus, "runpod_terminate", lambda p, **k: (deleted.append(p), (True, f"pod {p} terminated"))[1])
    data = tmp_path / "d.jsonl"
    data.write_text('{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}\n')
    store = JobStore(tmp_path)
    job = store.new("runpod", TrainSpec(base_model="Qwen/Qwen2.5-0.5B-Instruct", data=data))
    with pytest.raises(runpod_backend.RunPodError):
        runpod_backend.run(store, job)
    assert deleted == ["pod9"] and "GPU released" in store.log_path(job["job_id"]).read_text()
    assert "pod9" not in gpus.registry()


def test_runpod_cancel_with_a_dead_worker_terminates_from_here(monkeypatch, tmp_path):
    store = JobStore(tmp_path)
    data = tmp_path / "d.jsonl"
    data.write_text("{}\n")
    job = store.new("runpod", TrainSpec(base_model="x", data=data), state="running", pid=999999, pod="podD")
    deleted = []
    monkeypatch.setattr(gpus, "runpod_terminate", lambda p, **k: (deleted.append(p), (True, "terminated"))[1])
    runpod_backend.RunPodBackend(tmp_path).cancel(job["job_id"])
    assert deleted == ["podD"] and store.load(job["job_id"])["state"] == "cancelled"


def test_runpod_serving_wait_stops_on_cancel(monkeypatch):
    from opentrain.kernel.plugs import Endpoint

    monkeypatch.setattr(runpod_backend, "serving_key", lambda: "k")
    with progress.reporting(None, lambda: True), pytest.raises(progress.Cancelled):
        runpod_backend.wait_ready(Endpoint(base_url="https://x/v1", model="m"), timeout=60)


# ---------------------------------------------------------------- inventory and reconcile


APPS = [{"app_id": "ap-train", "description": "opentrain-train", "state": "ephemeral", "tasks": "1"},
        {"app_id": "ap-serve", "description": "opentrain-serve-qwen-qwen3-5-4b", "state": "deployed", "tasks": "0"},
        {"app_id": "ap-other", "description": "someone-elses-app", "state": "deployed", "tasks": "2"},
        {"app_id": "ap-old", "description": "opentrain-train", "state": "stopped", "tasks": "0"}]


def test_inventory_lists_only_opentrain_and_prices_it(monkeypatch, tmp_path):
    monkeypatch.setattr(gpus, "_modal_apps", lambda: APPS)
    monkeypatch.setattr(gpus, "_runpod_pods", lambda: [
        {"id": "pod1", "name": "opentrain-serve-Qwen3.5-4B", "status": "RUNNING", "cost": 0.44, "gpu": {"id": "NVIDIA L4"}},
        {"id": "pod2", "name": "my-own-pod", "status": "RUNNING", "cost": 2.0}])
    monkeypatch.setattr(gpus, "_processes", lambda: [])
    items, notes = gpus.inventory()
    ids = {i.id: i for i in items}
    assert set(ids) == {"ap-train", "ap-serve", "pod1"}
    assert ids["ap-serve"].state == "idle" and not ids["ap-serve"].billing
    assert ids["pod1"].usd_per_hour == 0.44 and ids["pod1"].kind == "serving"
    assert not notes


def test_reconcile_stops_a_training_gpu_whose_job_is_over_and_never_a_server(monkeypatch, tmp_path):
    monkeypatch.setattr(gpus, "modal_gone", lambda app_id, timeout=30.0: True)  # Modal confirms the stop
    store = JobStore(tmp_path)
    data = tmp_path / "d.jsonl"
    data.write_text("{}\n")
    done = store.new("modal", TrainSpec(base_model="x", data=data), state="succeeded")
    gpus.remember("modal", "training", "ap-train", job_id=done["job_id"], state_dir=str(tmp_path))
    apps = [dict(APPS[0]), {**APPS[1], "tasks": "1"}]
    monkeypatch.setattr(gpus, "_modal_apps", lambda: apps)
    monkeypatch.setattr(gpus, "_runpod_pods", lambda: None)
    monkeypatch.setattr(gpus, "_processes", lambda: [])
    stopped = []
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (stopped.append(a), (True, f"Modal app {a} stopped"))[1])
    lines = gpus.reconcile()
    assert stopped == ["ap-train"]
    assert any("leftover" in ln for ln in lines) and any("serving" in ln for ln in lines)


def test_reconcile_leaves_a_live_job_alone(monkeypatch, tmp_path):
    store = JobStore(tmp_path)
    data = tmp_path / "d.jsonl"
    data.write_text("{}\n")
    live = store.new("modal", TrainSpec(base_model="x", data=data), state="running", pid=os.getpid())
    gpus.remember("modal", "training", "ap-train", job_id=live["job_id"], state_dir=str(tmp_path))
    monkeypatch.setattr(gpus, "_modal_apps", lambda: [dict(APPS[0])])
    monkeypatch.setattr(gpus, "_runpod_pods", lambda: None)
    monkeypatch.setattr(gpus, "_processes", lambda: [])
    stopped = []
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (stopped.append(a), (True, "x"))[1])
    gpus.reconcile()
    assert stopped == []


def test_reconcile_forgets_what_the_provider_no_longer_has(monkeypatch):
    gpus.remember("modal", "training", "ap-gone", job_id="j", state_dir="/nowhere")
    monkeypatch.setattr(gpus, "_modal_apps", lambda: [])
    monkeypatch.setattr(gpus, "_runpod_pods", lambda: None)
    monkeypatch.setattr(gpus, "_processes", lambda: [])
    gpus.reconcile()
    assert "ap-gone" not in gpus.registry()


def test_the_command_stops_everything_listed(monkeypatch, capsys):
    monkeypatch.setattr(gpus, "modal_gone", lambda app_id, timeout=30.0: True)  # Modal confirms the stop
    monkeypatch.setattr(gpus, "_modal_apps", lambda: [{**APPS[1], "tasks": "1"}])
    monkeypatch.setattr(gpus, "_runpod_pods", lambda: [{"id": "pod1", "name": "opentrain-x", "status": "RUNNING", "cost": 1.0}])
    monkeypatch.setattr(gpus, "_processes", lambda: [])
    stopped = []
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (stopped.append(a), (True, f"Modal app {a} stopped"))[1])
    monkeypatch.setattr(gpus, "runpod_terminate", lambda p, **k: (stopped.append(p), (True, f"pod {p} terminated"))[1])
    assert gpus.cmd(types.SimpleNamespace(stop=True, json=False)) == 0
    out = capsys.readouterr().out
    assert set(stopped) == {"ap-serve", "pod1"} and "/hour" in out


def test_local_workers_are_listed_from_their_command_line():
    procs = [(41, f"{sys.executable} -m opentrain.recipes.backends.tinker_worker /p/.opentrain/jobs/tinker-1.json"),
             (42, "python -m opentrain.recipes.backends.fireworks_sampler snap qwen tok"), (43, "vim notes.md")]
    items = gpus._local_items(procs)
    assert [(i.provider, i.kind, i.id) for i in items] == [("tinker", "training", "pid:41"), ("fireworks", "sampler", "pid:42")]
    assert items[0].job_id == "tinker-1"


# ---------------------------------------------------------------- a job never ends silent about a server still up


def test_a_job_that_used_a_server_says_it_is_still_up(tmp_path):
    from opentrain.kernel.jobs import Jobs

    class P:
        state = tmp_path

        class store:  # noqa: N801
            records: dict = {}

            @classmethod
            def create(cls, kind, body):
                rid = f"job{len(cls.records)}"
                cls.records[rid] = {"id": rid, **body}
                return cls.records[rid]

            @classmethod
            def update(cls, kind, rid, patch):
                cls.records[rid].update(patch)
                return cls.records[rid]

            @classmethod
            def find(cls, kind):
                return []

            @classmethod
            def get(cls, kind, rid):
                return cls.records.get(rid)

    jobs = Jobs.__new__(Jobs)
    jobs.project, jobs.store, jobs.loop, jobs.poll = P, P.store, None, 1
    jobs.contexts, jobs.pollers, jobs.dir, jobs._closed = {}, {}, tmp_path / "jobs", False
    jobs.moved, jobs.watch_every = {}, 60.0
    jobs._notify = lambda *a, **k: None
    import threading

    done = threading.Event()

    def work(ctx):
        progress.note_server("the X server on Modal stays up 3 min")
        done.set()
        return {}

    j = jobs.start_local(None, "eval", "t", work)
    assert done.wait(5)
    for _ in range(50):
        if P.store.records[j["id"]].get("state") != "running":
            break
        import time

        time.sleep(0.05)
    assert "stays up 3 min" in (tmp_path / "jobs" / f"{j['id']}.log").read_text()


def test_the_registry_file_is_json(tmp_path):
    gpus.remember("runpod", "serving", "p", base="b")
    assert json.loads(open(os.environ["OPENTRAIN_GPUS_FILE"]).read())["p"]["base"] == "b"


# ---------------------------------------------------------------- stopping a Modal app is checked, and sticks


def test_a_modal_app_still_listed_after_stop_is_not_reported_stopped(monkeypatch):
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (True, f"Modal app {a} stopped"))
    monkeypatch.setattr(gpus, "modal_gone", lambda app_id, timeout=30.0: False)
    item = gpus.Running("modal", "training", "ap-1", "opentrain-train-x", "running")
    ok, msg = gpus.stop(item)
    assert not ok and "still listed as running" in msg


def test_modal_gone_reads_the_app_state(monkeypatch):
    listings = iter([[{"app_id": "ap-1", "description": "x", "state": "deployed"}],
                     [{"app_id": "ap-1", "description": "x", "state": "stopped"}]])
    monkeypatch.setattr(gpus, "_modal_apps", lambda: next(listings))
    monkeypatch.setattr(gpus.time, "sleep", lambda s: None)
    assert gpus.modal_gone("ap-1") is True
    monkeypatch.setattr(gpus, "_modal_apps", lambda: None)
    assert gpus.modal_gone("ap-1") is None  # could not ask: never claimed either way


def test_a_stopped_serving_app_is_never_redeployed_until_asked(monkeypatch, tmp_path):
    import json

    from opentrain.recipes.backends import modal_backend as mb

    state = tmp_path / "modal.json"
    state.write_text(json.dumps({"Qwen/Q": {"url": "https://ws--opentrain-serve-qwen-q.modal.run", "adapters": {}}}))
    monkeypatch.setenv("OPENTRAIN_MODAL_STATE", str(state))
    monkeypatch.setattr(mb, "serving_key", lambda: "k")
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (True, f"Modal app {a} stopped"))
    monkeypatch.setattr(gpus, "modal_gone", lambda app_id, timeout=30.0: True)
    deployed = []
    monkeypatch.setattr(mb, "deploy", lambda base, adapters=None, gpu=None: deployed.append(base) or "https://new--x.modal.run")
    ok, _ = gpus.stop(gpus.Running("modal", "serving", "ap-s", "opentrain-serve-qwen-q", "running"), how="test")
    assert ok and json.loads(state.read_text())["Qwen/Q"]["stopped"]
    with pytest.raises(mb.ServerStopped, match="serving_start"):
        mb.endpoint("Qwen/Q")  # a job that needs it fails, it does not bring it back
    assert deployed == []
    assert mb.serving_start("Qwen/Q").base_url == "https://new--x.modal.run/v1"  # only on request
    assert deployed == ["Qwen/Q"] and "stopped" not in json.loads(state.read_text())["Qwen/Q"]

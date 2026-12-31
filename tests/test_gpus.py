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
    monkeypatch.setattr(gpus, "modal_gone", lambda app_id, timeout=30.0: True)  # Modal confirms the stop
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
    monkeypatch.setattr(gpus, "modal_gone", lambda app_id, timeout=30.0: True)  # Modal confirms the stop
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


def test_inventory_lists_opentrains_with_its_price_and_a_strangers_app_as_such(monkeypatch, tmp_path):
    monkeypatch.setattr(gpus, "_modal_apps", lambda: APPS)
    monkeypatch.setattr(gpus, "_runpod_pods", lambda: [
        {"id": "pod1", "name": "opentrain-serve-Qwen3.5-4B", "status": "RUNNING", "cost": 0.44, "gpu": {"id": "NVIDIA L4"}},
        {"id": "pod2", "name": "my-own-pod", "status": "RUNNING", "cost": 2.0}])
    monkeypatch.setattr(gpus, "_processes", lambda: [])
    items, notes = gpus.inventory()
    ids = {i.id: i for i in items}
    assert set(ids) == {"ap-train", "ap-serve", "pod1", "ap-other"}
    assert ids["ap-other"].kind == "app" and ids["ap-other"].usd_per_hour is None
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


# ---------------------------------------------------------------- the job's release record (the Runs tab reads it)


def _held(store, tmp_path, backend="modal", **fields):
    """A running job whose worker is gone, holding a GPU OpenTrain remembers starting."""
    data = tmp_path / "d.jsonl"
    data.write_text("{}\n")
    job = store.new(backend, TrainSpec(base_model="x", data=data), state="running", pid=999999, **fields)
    rid = fields.get("modal_app") or fields.get("pod")
    gpus.remember(backend, "training", rid, job_id=job["job_id"], state_dir=str(tmp_path))
    return job


def test_modal_run_records_pending_while_it_holds_the_app_then_released(monkeypatch, tmp_path):
    seen = []
    store, job, _ = _modal_job(monkeypatch, tmp_path, [START, DONE])
    real = modal_backend.release

    def spy(st, store_, jid):
        seen.append((store_.load(jid).get("release") or {}).get("state"))
        real(st, store_, jid)

    monkeypatch.setattr(modal_backend, "release", spy)
    modal_backend.run(store, job)
    rel = store.load(job["job_id"])["release"]
    assert seen == ["pending"]  # held while it ran
    assert rel["state"] == "released" and "ap-x" in rel["evidence"] and rel["at"]


def test_modal_failed_stop_is_recorded_as_failed(monkeypatch, tmp_path):
    store, job, _ = _modal_job(monkeypatch, tmp_path, [START, DONE])
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (False, f"could not stop Modal app {a}: offline"))
    modal_backend.run(store, job)
    rel = store.load(job["job_id"])["release"]
    assert rel["state"] == "failed" and "offline" in rel["evidence"]


def test_modal_with_no_app_started_needed_no_release(tmp_path):
    store = JobStore(tmp_path)
    data = tmp_path / "d.jsonl"
    data.write_text("{}\n")
    job = store.new("modal", TrainSpec(base_model="x", data=data))
    modal_backend.release({}, store, job["job_id"])
    assert store.load(job["job_id"])["release"]["state"] == "not_needed"


def test_a_dead_worker_whose_stop_fails_stays_listed_for_reconcile(monkeypatch, tmp_path):
    """The leak this fixes: the entry used to be forgotten even when the stop failed, so nothing ever retried."""
    store = JobStore(tmp_path)
    job = _held(store, tmp_path, modal_app="ap-stuck")
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (False, f"could not stop Modal app {a}: offline"))
    st = store.status(job["job_id"])
    assert st.state == "failed" and "may still be billing" in st.detail
    assert "ap-stuck" in gpus.registry()
    assert store.load(job["job_id"])["release"]["state"] == "failed"


def test_a_dead_worker_whose_stop_works_is_released_and_forgotten(monkeypatch, tmp_path):
    store = JobStore(tmp_path)
    job = _held(store, tmp_path, modal_app="ap-ok")
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (True, f"Modal app {a} stopped"))
    monkeypatch.setattr(gpus, "modal_gone", lambda app_id, timeout=30.0: True)
    st = store.status(job["job_id"])
    assert "GPU was released" in st.detail and "ap-ok" not in gpus.registry()
    assert store.load(job["job_id"])["release"]["state"] == "released"


def test_modal_cancel_with_a_dead_worker_and_a_failed_stop_says_so(monkeypatch, tmp_path):
    store = JobStore(tmp_path)
    job = _held(store, tmp_path, modal_app="ap-c")
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (False, f"could not stop Modal app {a}: offline"))
    modal_backend.ModalBackend(tmp_path).cancel(job["job_id"])
    end = store.load(job["job_id"])
    assert end["state"] == "cancelled" and end["release"]["state"] == "failed"
    assert "may still be billing" in end["detail"] and "ap-c" in gpus.registry()


def test_runpod_cancel_with_a_dead_worker_and_a_failed_delete_stays_listed(monkeypatch, tmp_path):
    store = JobStore(tmp_path)
    job = _held(store, tmp_path, backend="runpod", pod="podF")
    monkeypatch.setattr(gpus, "runpod_terminate", lambda p, **k: (False, f"could not terminate RunPod pod {p}: HTTP 500"))
    runpod_backend.RunPodBackend(tmp_path).cancel(job["job_id"])
    end = store.load(job["job_id"])
    assert end["state"] == "cancelled" and end["release"]["state"] == "failed"
    assert "may still be billing" in end["detail"] and "podF" in gpus.registry()


def test_runpod_failure_records_the_pod_released(monkeypatch, tmp_path):
    monkeypatch.setattr(runpod_backend, "create_pod", lambda name, gpus_, log=print: {
        "id": "pod8", "gpu": "L40S", "gpu_id": "NVIDIA L40S", "hourly": 0.79, "url": "https://pod8-8000"})
    monkeypatch.setattr(runpod_backend, "wait_agent", lambda pod, **k: (_ for _ in ()).throw(
        runpod_backend.RunPodError("boot failed")))
    monkeypatch.setattr(gpus, "runpod_terminate", lambda p, **k: (True, f"RunPod pod {p} terminated"))
    data = tmp_path / "d.jsonl"
    data.write_text('{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}\n')
    store = JobStore(tmp_path)
    job = store.new("runpod", TrainSpec(base_model="Qwen/Qwen2.5-0.5B-Instruct", data=data))
    with pytest.raises(runpod_backend.RunPodError):
        runpod_backend.run(store, job)
    assert store.load(job["job_id"])["release"]["state"] == "released"


def test_release_job_never_stops_a_released_job_twice(monkeypatch):
    calls = []
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (calls.append(a), (True, "stopped"))[1])
    done = gpus.release_record("released", "Modal app ap-1 stopped")
    assert gpus.release_job({"modal_app": "ap-1", "release": done}) == done and calls == []
    assert gpus.release_job({})["state"] == "not_needed"


def test_a_later_stop_writes_released_on_the_job(monkeypatch, tmp_path):
    """`gpus --stop` or reconcile stopping a leftover marks the job's record, so the Runs tab stops warning."""
    store = JobStore(tmp_path)
    job = _held(store, tmp_path, modal_app="ap-late")
    store.update(job["job_id"], state="failed", release=gpus.release_record("failed", "could not stop: offline"))
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (True, f"Modal app {a} stopped"))
    monkeypatch.setattr(gpus, "modal_gone", lambda app_id, timeout=30.0: True)
    item = gpus.Running("modal", "training", "ap-late", "opentrain-train", "running", job_id=job["job_id"],
                        tracked=True, orphan=True)
    ok, _ = gpus.stop(item, how="stopped by reconcile")
    rel = store.load(job["job_id"])["release"]
    assert ok and rel["state"] == "released" and "reconcile" in rel["evidence"]
    assert "ap-late" not in gpus.registry()


def test_the_runs_tab_reads_the_release_written_after_the_job_ended(tmp_path):
    from opentrain.kernel.jobs import with_release
    from opentrain.web.api import job_evidence

    store = JobStore(tmp_path)
    data = tmp_path / "d.jsonl"
    data.write_text("{}\n")
    bj = store.new("modal", TrainSpec(base_model="x", data=data), state="succeeded")
    store.update(bj["job_id"], release=gpus.release_record("failed", "could not stop Modal app ap-9: offline"))
    shown = job_evidence(with_release(types.SimpleNamespace(state=tmp_path),
                                      {"id": "job_1", "state": "succeeded", "backend_job": bj["job_id"]}))
    assert shown["release"]["state"] == "failed" and "ap-9" in shown["release"]["evidence"]


def test_the_server_reconciles_again_every_pass(monkeypatch):
    """At start and then on a timer, so a stop that failed mid-session is retried without a restart."""
    import asyncio

    from opentrain.server import app as server_app

    calls = []
    monkeypatch.setenv("OPENTRAIN_GPU_RECONCILE", "1")
    monkeypatch.setattr(server_app, "GPU_RECONCILE_EVERY", 0.01)
    monkeypatch.setattr(gpus, "reconcile", lambda **k: (calls.append(1), [])[1])

    async def go():
        app = server_app.make_app(password="x")
        for handler in app.on_startup:
            await handler(app)
        while len(calls) < 3:
            await asyncio.sleep(0.01)
        for task in (app[server_app.HUB].gpus, app[server_app.HUB].bills):
            task.cancel()

    asyncio.run(asyncio.wait_for(go(), 10))
    assert len(calls) >= 3


def test_a_stop_modal_does_not_confirm_is_failed_and_stays_listed(monkeypatch, tmp_path):
    store = JobStore(tmp_path)
    job = _held(store, tmp_path, modal_app="ap-up")
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (True, f"Modal app {a} stopped"))
    monkeypatch.setattr(gpus, "modal_gone", lambda app_id, timeout=30.0: False)  # still listed as running
    store.status(job["job_id"])
    assert store.load(job["job_id"])["release"]["state"] == "failed" and "ap-up" in gpus.registry()


def test_reconcile_marks_a_job_released_when_its_gpu_went_away_on_its_own(monkeypatch, tmp_path):
    store = JobStore(tmp_path)
    job = _held(store, tmp_path, modal_app="ap-gone")
    store.update(job["job_id"], state="failed", release=gpus.release_record("failed", "could not stop: offline"))
    monkeypatch.setattr(gpus, "_modal_apps", lambda: [])  # stopped in the Modal console meanwhile
    monkeypatch.setattr(gpus, "_runpod_pods", lambda: None)
    monkeypatch.setattr(gpus, "_processes", lambda: [])
    monkeypatch.setattr(modal_backend, "configured", lambda: (True, "test"))
    gpus.reconcile()
    assert "ap-gone" not in gpus.registry()
    assert store.load(job["job_id"])["release"]["state"] == "released"


def test_reconcile_spares_a_pod_handed_to_serving_while_it_listed(monkeypatch, tmp_path):
    """The pod's job ended during the pass: the snapshot said training, the job now says it serves."""
    store = JobStore(tmp_path)
    job = _held(store, tmp_path, backend="runpod", pod="podS")
    pods = [{"id": "podS", "name": f"opentrain-{job['job_id']}", "status": "RUNNING", "gpu": {"id": "L40S"}}]

    def listing():
        store.update(job["job_id"], state="succeeded", checkpoint=f"runpod://{job['job_id']}")
        gpus.remember("runpod", "serving", "podS", name=f"opentrain-{job['job_id']}", base="x")
        return pods

    deleted = []
    monkeypatch.setattr(gpus, "_modal_apps", lambda: None)
    monkeypatch.setattr(gpus, "_runpod_pods", listing)
    monkeypatch.setattr(gpus, "_processes", lambda: [])
    monkeypatch.setattr(gpus, "runpod_terminate", lambda p, **k: (deleted.append(p), (True, "terminated"))[1])
    monkeypatch.setattr(gpus, "registry", _snapshot_first(gpus.registry))
    gpus.reconcile()
    assert deleted == [] and gpus.registry()["podS"]["kind"] == "serving"


def _snapshot_first(real):
    """registry() whose first call (inventory's snapshot) is taken before the providers are listed."""
    first = {}

    def reg():
        if not first:
            first.update(real())
            return dict(first)
        return real()
    return reg


def test_a_stop_from_outside_never_writes_a_running_jobs_file(monkeypatch, tmp_path):
    """`gpus --stop` on a live job: its worker writes the file and records its own stop."""
    store = JobStore(tmp_path)
    job = _held(store, tmp_path, modal_app="ap-live")
    store.update(job["job_id"], pid=os.getpid())  # a live worker
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (True, "stopped"))
    monkeypatch.setattr(gpus, "modal_gone", lambda app_id, timeout=30.0: True)
    gpus.stop(gpus.Running("modal", "training", "ap-live", "opentrain-train", "running", job_id=job["job_id"],
                           tracked=True))
    assert "release" not in store.load(job["job_id"])


# ---------------------------------------------------------------- races with a live job (second review)


def test_an_unconfirmed_modal_stop_stays_listed_for_reconcile_to_check(monkeypatch, tmp_path):
    store = JobStore(tmp_path)
    job = _held(store, tmp_path, modal_app="ap-unk")
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (True, f"Modal app {a} stopped"))
    monkeypatch.setattr(gpus, "modal_gone", lambda app_id, timeout=30.0: None)  # Modal could not be asked
    store.status(job["job_id"])
    rel = store.load(job["job_id"])["release"]
    assert "ap-unk" in gpus.registry()
    assert rel["state"] == "pending" and "next reconcile" in rel["evidence"]  # never "released" unconfirmed


def test_an_unconfirmed_stop_that_later_fails_shows_failed(monkeypatch, tmp_path):
    store = JobStore(tmp_path)
    job = _held(store, tmp_path, modal_app="ap-unk2")
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (True, f"Modal app {a} stopped"))
    monkeypatch.setattr(gpus, "modal_gone", lambda app_id, timeout=30.0: None)
    store.status(job["job_id"])
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (False, f"could not stop Modal app {a}: offline"))
    gpus.stop(gpus.Running("modal", "training", "ap-unk2", "opentrain-train", "running", job_id=job["job_id"],
                           tracked=True, orphan=True), how="stopped by reconcile")
    assert store.load(job["job_id"])["release"]["state"] == "failed"


def test_an_unreadable_registry_is_no_proof_of_an_outside_stop(monkeypatch, tmp_path):
    store, job, _ = _modal_job(monkeypatch, tmp_path, [START, DONE])

    def stop_fails_and_registry_breaks(a, **k):
        open(os.environ["OPENTRAIN_GPUS_FILE"], "w").write("{not json")
        return False, f"could not stop Modal app {a}: offline"

    monkeypatch.setattr(gpus, "modal_stop", stop_fails_and_registry_breaks)
    modal_backend.run(store, job)
    assert store.load(job["job_id"])["release"]["state"] == "failed"


def test_reconcile_never_forgets_a_gpu_registered_while_it_listed(monkeypatch):
    def listing():
        gpus.remember("modal", "training", "ap-new", job_id="j-new")  # a job starts mid-pass
        return []

    monkeypatch.setattr(gpus, "_modal_apps", listing)
    monkeypatch.setattr(gpus, "_runpod_pods", lambda: None)
    monkeypatch.setattr(gpus, "_processes", lambda: [])
    gpus.reconcile()
    assert "ap-new" in gpus.registry()


def test_a_stop_from_outside_writes_a_job_whose_worker_is_gone(monkeypatch, tmp_path):
    store = JobStore(tmp_path)
    job = _held(store, tmp_path, modal_app="ap-dw")  # state running, pid not alive
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (True, "stopped"))
    monkeypatch.setattr(gpus, "modal_gone", lambda app_id, timeout=30.0: True)
    gpus.stop(gpus.Running("modal", "training", "ap-dw", "opentrain-train", "running", job_id=job["job_id"],
                           tracked=True, orphan=True))
    assert store.load(job["job_id"])["release"]["state"] == "released"


def test_a_workers_failed_stop_never_overwrites_a_release_made_elsewhere(monkeypatch, tmp_path):
    store, job, _ = _modal_job(monkeypatch, tmp_path, [START, DONE])

    def stop_fails_after_someone_else_stopped_it(a, **k):
        gpus.forget(a)  # gpus --stop / reconcile confirmed it meanwhile
        store.update(job["job_id"], release=gpus.release_record("released", f"Modal app {a} stopped (reconcile)"))
        return False, f"could not stop Modal app {a}: offline"

    monkeypatch.setattr(gpus, "modal_stop", stop_fails_after_someone_else_stopped_it)
    modal_backend.run(store, job)
    assert store.load(job["job_id"])["release"]["state"] == "released"


def test_a_workers_failed_stop_after_an_outside_stop_it_could_not_record_reads_released(monkeypatch, tmp_path):
    """gpus --stop skipped the live job's file; the worker's own stop then fails: the GPU is still gone."""
    store, job, _ = _modal_job(monkeypatch, tmp_path, [START, DONE])

    def stop_fails_after_outside_stop(a, **k):
        gpus.forget(a)
        return False, f"could not stop Modal app {a}: offline"

    monkeypatch.setattr(gpus, "modal_stop", stop_fails_after_outside_stop)
    modal_backend.run(store, job)
    rel = store.load(job["job_id"])["release"]
    assert rel["state"] == "released" and "from outside" in rel["evidence"]


def test_runpod_handoff_writes_succeeded_and_its_release_together(monkeypatch, tmp_path):
    """A worker dying right after the handoff must not leave the job pending forever: one write holds both."""
    monkeypatch.setenv("OPENTRAIN_RUNPOD_ADAPTERS", str(tmp_path / "adapters"))
    monkeypatch.setattr(runpod_backend, "create_pod", lambda name, gpus_, log=print: {
        "id": "podH", "gpu": "L40S", "gpu_id": "NVIDIA L40S", "hourly": 0.79, "url": "https://podH-8000"})
    monkeypatch.setattr(runpod_backend, "wait_agent", lambda pod, **k: {})
    monkeypatch.setattr(runpod_backend, "_remember", lambda *a, **k: None)

    def agent(url, method, path, body=None, **k):
        if path.startswith("/events"):
            return {"next": 1, "events": [{"event": "done"}]}
        return b"tar" if path.startswith("/adapter") else {}

    monkeypatch.setattr(runpod_backend, "_agent", agent)
    data = tmp_path / "d.jsonl"
    data.write_text('{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}\n')
    store = JobStore(tmp_path)
    job = store.new("runpod", TrainSpec(base_model="Qwen/Qwen2.5-0.5B-Instruct", data=data))
    writes = []
    real = store.update
    monkeypatch.setattr(store, "update", lambda jid, **f: (writes.append(f), real(jid, **f))[1])
    runpod_backend.run(store, job)
    done = [w for w in writes if w.get("state") == "succeeded"]
    assert done and done[0]["release"]["state"] == "not_needed"
    assert gpus.registry()["podH"]["kind"] == "serving"


def test_a_missing_registry_is_no_proof_of_an_outside_stop(monkeypatch, tmp_path):
    store, job, _ = _modal_job(monkeypatch, tmp_path, [START, DONE])

    def stop_fails_and_registry_vanishes(a, **k):
        os.remove(os.environ["OPENTRAIN_GPUS_FILE"])
        return False, f"could not stop Modal app {a}: offline"

    monkeypatch.setattr(gpus, "modal_stop", stop_fails_and_registry_vanishes)
    modal_backend.run(store, job)
    assert store.load(job["job_id"])["release"]["state"] == "failed"


def test_a_dead_workers_cleanup_never_overwrites_a_release_made_elsewhere(monkeypatch, tmp_path):
    store = JobStore(tmp_path)
    job = _held(store, tmp_path, modal_app="ap-race")

    def stop_fails_while_reconcile_confirms(a, **k):
        store.update(job["job_id"], release=gpus.release_record("released", f"Modal app {a} stopped (reconcile)"))
        return False, f"could not stop Modal app {a}: offline"

    monkeypatch.setattr(gpus, "modal_stop", stop_fails_while_reconcile_confirms)
    st = store.status(job["job_id"])
    assert store.load(job["job_id"])["release"]["state"] == "released"
    assert "may still be billing" not in st.detail


def test_concurrent_job_updates_never_lose_each_others_fields(tmp_path):
    """The worker, the server's status check, reconcile and gpus --stop all write one job file."""
    import threading

    store = JobStore(tmp_path)
    data = tmp_path / "d.jsonl"
    data.write_text("{}\n")
    jid = store.new("modal", TrainSpec(base_model="x", data=data))["job_id"]

    def writer(key):
        for i in range(100):
            store.update(jid, **{key: i})

    threads = [threading.Thread(target=writer, args=(k,)) for k in ("a", "b", "c", "d")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert {k: store.load(jid)[k] for k in "abcd"} == {k: 99 for k in "abcd"}


def test_a_home_of_its_own_keeps_its_own_gpu_registry(tmp_path, monkeypatch):
    from opentrain.serve import gpus

    monkeypatch.delenv("OPENTRAIN_GPUS_FILE", raising=False)
    monkeypatch.setenv("OPENTRAIN_HOME", str(tmp_path / "bench-home"))
    assert gpus._path() == tmp_path / "bench-home" / "gpus.json"
    monkeypatch.delenv("OPENTRAIN_HOME")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    assert gpus._path() == tmp_path / "data" / "opentrain" / "gpus.json"  # the default home: as before


def test_modal_is_asked_through_the_cli_a_job_finds_when_this_python_has_no_modal(monkeypatch, tmp_path):
    """`modal` is an optional extra: a server without it, on a machine with Modal's CLI (NEON's, Dec 31), listed no apps,
    so no job's app was ever known, billed or stopped. A server started at login has a short PATH too."""
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "modal").write_text('#!/bin/sh\necho "$@"\n')
    (tmp_path / "bin" / "modal").chmod(0o755)
    (tmp_path / ".bash_profile").write_text(f'export PATH="{tmp_path}/bin:$PATH"\necho "Welcome back"\n')
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setattr(gpus, "find_spec", lambda name: None)
    assert gpus._modal(["app", "list"], "dev", 20).stdout.split() == ["app", "list", "-e", "dev"]

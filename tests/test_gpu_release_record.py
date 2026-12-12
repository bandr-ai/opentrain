"""A GPU's release is data on the job record (``release``: state, at, evidence), not only a log line; a stop that
failed is never forgotten. Every provider is faked: no network, no spend."""

from __future__ import annotations

import contextlib
import sys
import types

import pytest

from opentrain.kernel.plugs import TrainSpec
from opentrain.recipes.backends import JobStore, modal_backend, runpod_backend
from opentrain.serve import gpus


def _data(tmp_path):
    data = tmp_path / "d.jsonl"
    data.write_text('{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}\n')
    return data


def _dead_job(tmp_path, backend="modal", **fields):
    store = JobStore(tmp_path)
    job = store.new(backend, TrainSpec(base_model="x", data=_data(tmp_path)), state="running", pid=999999, **fields)
    return store, job


def _fail_modal(monkeypatch, calls=None):
    def stop(a, **k):
        if calls is not None:
            calls.append(a)
        return False, f"could not stop Modal app {a}: offline"

    monkeypatch.setattr(gpus, "modal_stop", stop)


# ---------------------------------------------------------------- release_job


def test_release_job_keeps_the_registry_entry_when_the_stop_failed(monkeypatch):
    gpus.remember("modal", "training", "ap-f", job_id="j1")
    _fail_modal(monkeypatch)
    rec = gpus.release_job({"job_id": "j1", "modal_app": "ap-f"})
    assert rec["state"] == "failed" and "could not stop" in rec["evidence"] and rec["at"]
    assert "ap-f" in gpus.registry()  # reconcile can still find and stop it


def test_release_job_forgets_on_success_and_releases_once(monkeypatch):
    gpus.remember("modal", "training", "ap-ok", job_id="j1")
    calls = []
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (calls.append(a), (True, f"Modal app {a} stopped"))[1])
    rec = gpus.release_job({"job_id": "j1", "modal_app": "ap-ok"})
    assert rec["state"] == "released" and "ap-ok" not in gpus.registry()
    again = gpus.release_job({"job_id": "j1", "modal_app": "ap-ok", "release": rec})
    assert again == rec and calls == ["ap-ok"]  # idempotent: not stopped twice


def test_release_job_with_nothing_held_is_not_needed():
    rec = gpus.release_job({"job_id": "j1"})
    assert rec["state"] == "not_needed" and rec["at"] is None


def test_a_serving_pod_is_not_released_by_its_training_job(monkeypatch):
    calls = []
    monkeypatch.setattr(gpus, "runpod_terminate", lambda p, **k: (calls.append(p), (True, "x"))[1])
    rec = gpus.release_job({"job_id": "j", "pod": "p1", "checkpoint": "runpod://j"})
    assert rec["state"] == "not_needed" and calls == []


# ---------------------------------------------------------------- dead workers and cancels


def test_a_dead_worker_whose_stop_failed_records_failure_on_the_job(monkeypatch, tmp_path):
    store, job = _dead_job(tmp_path, modal_app="ap-z")
    gpus.remember("modal", "training", "ap-z", job_id=job["job_id"], state_dir=str(tmp_path))
    calls = []
    _fail_modal(monkeypatch, calls)
    st = store.status(job["job_id"])
    rec = store.load(job["job_id"])["release"]
    assert st.state == "failed" and "may still be billing" in st.detail
    assert rec["state"] == "failed" and "ap-z" in gpus.registry()
    store.status(job["job_id"])
    assert calls == ["ap-z"]  # once, as the job is marked over


def test_a_dead_worker_released_records_released(monkeypatch, tmp_path):
    store, job = _dead_job(tmp_path, modal_app="ap-y")
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (True, f"Modal app {a} stopped"))
    store.status(job["job_id"])
    rec = store.load(job["job_id"])["release"]
    assert rec["state"] == "released" and "ap-y" in rec["evidence"] and isinstance(rec["at"], float)


def test_modal_cancel_records_a_failed_release_honestly(monkeypatch, tmp_path):
    store, job = _dead_job(tmp_path, modal_app="ap-dead")
    gpus.remember("modal", "training", "ap-dead", job_id=job["job_id"], state_dir=str(tmp_path))
    _fail_modal(monkeypatch)
    modal_backend.ModalBackend(tmp_path).cancel(job["job_id"])
    rec = store.load(job["job_id"])
    assert rec["state"] == "cancelled"  # nothing follows the job any more
    assert rec["release"]["state"] == "failed" and "may still be billing" in rec["detail"]
    assert "ap-dead" in gpus.registry()


def test_modal_cancel_of_a_live_worker_leaves_the_job_file_to_the_worker(monkeypatch, tmp_path):
    import os

    store = JobStore(tmp_path)
    job = store.new("modal", TrainSpec(base_model="x", data=_data(tmp_path)), state="running", pid=os.getpid(),
                    modal_app="ap-live")
    called = []
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (called.append(a), (True, "x"))[1])
    modal_backend.ModalBackend(tmp_path).cancel(job["job_id"])
    rec = store.load(job["job_id"])
    assert called == [] and rec["state"] == "running" and "release" not in rec and store.cancel_requested(job["job_id"])


def test_runpod_cancel_records_a_failed_release_honestly(monkeypatch, tmp_path):
    store, job = _dead_job(tmp_path, backend="runpod", pod="podD")
    gpus.remember("runpod", "training", "podD", job_id=job["job_id"], state_dir=str(tmp_path))
    monkeypatch.setattr(gpus, "runpod_terminate", lambda p, **k: (False, f"could not terminate RunPod pod {p}: 500"))
    runpod_backend.RunPodBackend(tmp_path).cancel(job["job_id"])
    rec = store.load(job["job_id"])
    assert rec["state"] == "cancelled" and rec["release"]["state"] == "failed" and "podD" in gpus.registry()


# ---------------------------------------------------------------- workers write it on every way out


def _modal_job(monkeypatch, tmp_path, events, *, run_raises=None):
    def remote_gen(jid, spec, rows):
        yield from events

    def run(detach=False):
        if run_raises:
            raise run_raises
        return contextlib.nullcontext()

    app = types.SimpleNamespace(app_id="ap-x", run=run)
    mod = types.SimpleNamespace(app=app, train=types.SimpleNamespace(remote_gen=remote_gen),
                                train_loop=types.SimpleNamespace(remote_gen=remote_gen))
    monkeypatch.setitem(sys.modules, "modal", types.SimpleNamespace(enable_output=contextlib.nullcontext))
    monkeypatch.setattr(modal_backend, "load_app", lambda **env: mod)
    store = JobStore(tmp_path)
    job = store.new("modal", TrainSpec(base_model="Qwen/Qwen2.5-0.5B-Instruct", data=_data(tmp_path)))
    return store, job


START = {"event": "started", "gpu": "NVIDIA L40S", "versions": {}}
DONE = {"event": "done", "adapter": "/vol/adapters/x", "seconds": 4}


def test_modal_success_writes_released(monkeypatch, tmp_path):
    store, job = _modal_job(monkeypatch, tmp_path, [START, DONE])
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (True, f"Modal app {a} stopped"))
    modal_backend.run(store, job)
    rec = store.load(job["job_id"])
    assert rec["state"] == "succeeded" and rec["release"]["state"] == "released"


def test_modal_failed_stop_writes_failed(monkeypatch, tmp_path):
    store, job = _modal_job(monkeypatch, tmp_path, [START, DONE])
    _fail_modal(monkeypatch)
    modal_backend.run(store, job)
    assert store.load(job["job_id"])["release"]["state"] == "failed"


def test_modal_app_that_never_started_is_not_needed(monkeypatch, tmp_path):
    store, job = _modal_job(monkeypatch, tmp_path, [], run_raises=RuntimeError("no quota"))
    with pytest.raises(RuntimeError):
        modal_backend.run(store, job)
    assert store.load(job["job_id"])["release"]["state"] == "not_needed"


def test_runpod_failure_writes_released(monkeypatch, tmp_path):
    monkeypatch.setattr(runpod_backend, "create_pod", lambda name, gpus_, log=print: {
        "id": "pod9", "gpu": "L40S", "gpu_id": "NVIDIA L40S", "hourly": 0.79, "url": "https://pod9-8000"})
    monkeypatch.setattr(runpod_backend, "wait_agent", lambda pod, **k: (_ for _ in ()).throw(
        runpod_backend.RunPodError("boot failed")))
    monkeypatch.setattr(gpus, "runpod_terminate", lambda p, **k: (True, f"pod {p} terminated"))
    store = JobStore(tmp_path)
    job = store.new("runpod", TrainSpec(base_model="Qwen/Qwen2.5-0.5B-Instruct", data=_data(tmp_path)))
    with pytest.raises(runpod_backend.RunPodError):
        runpod_backend.run(store, job)
    assert store.load(job["job_id"])["release"]["state"] == "released"


# ---------------------------------------------------------------- reconcile and leftovers


def test_reconcile_writes_the_release_on_the_job_it_stopped_for(monkeypatch, tmp_path):
    monkeypatch.setattr(gpus, "modal_gone", lambda app_id, timeout=30.0: True)
    store = JobStore(tmp_path)
    done = store.new("modal", TrainSpec(base_model="x", data=_data(tmp_path)), state="failed",
                     release=gpus.release_record("failed", "could not stop: offline"))
    gpus.remember("modal", "training", "ap-train", job_id=done["job_id"], state_dir=str(tmp_path))
    monkeypatch.setattr(gpus, "_modal_apps", lambda: [{"app_id": "ap-train", "description": "opentrain-train",
                                                       "state": "ephemeral", "tasks": "1"}])
    monkeypatch.setattr(gpus, "_runpod_pods", lambda: None)
    monkeypatch.setattr(gpus, "_processes", lambda: [])
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (True, f"Modal app {a} stopped"))
    gpus.reconcile()
    rec = store.load(done["job_id"])["release"]
    assert rec["state"] == "released" and "ap-train" not in gpus.registry()


def test_leftovers_are_this_projects_training_and_command_entries_only(tmp_path):
    other = tmp_path / "other"
    gpus.remember("modal", "training", "ap-1", job_id="j1", state_dir=str(tmp_path))
    gpus.remember("modal", "command", "ap-2", job_id="j2", state_dir=str(tmp_path))
    gpus.remember("modal", "serving", "ap-3", job_id="j1", state_dir=str(tmp_path))
    gpus.remember("modal", "training", "ap-4", job_id="j1", state_dir=str(other))
    gpus.remember("modal", "training", "ap-5", job_id="j9", state_dir=str(tmp_path))
    assert sorted(e["id"] for e in gpus.leftovers(tmp_path, {"j1", "j2"})) == ["ap-1", "ap-2"]


def test_the_job_record_carries_the_release_from_the_backend(tmp_path, monkeypatch):
    from opentrain.kernel.jobs import Jobs
    from opentrain.kernel.project import Project

    p = Project(tmp_path)
    sid = p.store.create("session", {"title": "t"})["id"]
    rel = gpus.release_record("failed", "could not stop Modal app ap-1: offline")
    statuses = [{"state": "failed", "detail": "died", "release": rel}]

    class Server:
        def __init__(self, *_a, **_k):
            pass

        def t_train_status(self, _bid):
            return statuses.pop(0)

    monkeypatch.setattr("opentrain.recipes.service.RunService", Server)
    j = Jobs(p)
    job = j.track_backend(sid, "b1", "fake", "train", None, 1.0)
    assert j.refresh(job["id"])
    assert j.get(job["id"])["release"] == rel


def test_a_release_written_after_the_job_ended_reaches_the_served_record(tmp_path):
    """The worker marks the job succeeded, then its ``finally`` stops the app: polling has stopped by then, so the
    served job (Runs, /api/job) reads the backend's own file instead of staying "pending"."""
    from opentrain.kernel.jobs import with_release
    from opentrain.kernel.project import Project
    from opentrain.server.routes import _chat_runs

    p = Project(tmp_path)
    sid = p.store.create("session", {"title": "t"})["id"]
    store = JobStore(p.state)
    bj = store.new("modal", TrainSpec(base_model="x", data=_data(tmp_path)), state="succeeded",
                   release=gpus.release_record("pending", "Modal app ap-1 is held by this job until it ends"))
    job = p.store.create("job", {"session_id": sid, "kind": "train", "title": "t", "state": "succeeded",
                                 "backend": "modal", "backend_job": bj["job_id"], "release": bj["release"],
                                 "time": {"created": 1, "ended": 2}})
    store.update(bj["job_id"], release=gpus.release_record("released", "Modal app ap-1 stopped"))
    got = with_release(p, p.store.get("job", job["id"]))
    assert got["release"]["state"] == "released"
    assert p.store.get("job", job["id"])["release"]["state"] == "released"  # saved, so events carry it too
    store.update(bj["job_id"], release=gpus.release_record("failed", "could not stop Modal app ap-1"))
    runs = {r["id"]: r for r in _chat_runs(p, sid)}
    assert runs[job["id"]]["release"]["state"] == "failed"
    assert with_release(p, {"id": "x", "state": "succeeded"}) == {"id": "x", "state": "succeeded"}  # no backend job

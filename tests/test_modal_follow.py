"""A Modal training job survives the laptop losing its connection: the app runs detached and the
worker follows the job's event log until it ends."""

from __future__ import annotations

import contextlib
import socket
import sys
import types

import pytest

from opentrain.kernel.plugs import TrainSpec
from opentrain.recipes.backends import JobStore, modal_backend

EVENTS = [{"event": "started", "gpu": "NVIDIA L40S", "versions": {}},
          {"event": "step", "step": 1, "total": 3, "loss": 0.5, "seconds": 1},
          {"event": "step", "step": 2, "total": 3, "loss": 0.4, "seconds": 2},
          {"event": "step", "step": 3, "total": 3, "loss": 0.3, "seconds": 3},
          {"event": "done", "adapter": "/vol/adapters/x", "seconds": 4}]


def _fake(monkeypatch, tmp_path, drop_after: int | None, final=None):
    events = list(EVENTS[:-1]) + [final or EVENTS[-1]]
    log = {f"j/{i}": ev for i, ev in enumerate(events)} | {"j/n": len(events)}
    stopped = []

    class Dict(dict):
        @staticmethod
        def from_name(name, create_if_missing=False):
            return Dict(log)

    def remote_gen(jid, spec, rows):
        for i, ev in enumerate(events):
            if drop_after is not None and i == drop_after:
                raise socket.gaierror(8, "nodename nor servname provided, or not known")
            yield ev

    app = types.SimpleNamespace(app_id="ap-test", run=lambda detach=False: contextlib.nullcontext())
    mod = types.SimpleNamespace(app=app, train=types.SimpleNamespace(remote_gen=remote_gen),
                                train_loop=types.SimpleNamespace(remote_gen=remote_gen))
    monkeypatch.setitem(sys.modules, "modal", types.SimpleNamespace(Dict=Dict, enable_output=contextlib.nullcontext))
    monkeypatch.setattr(modal_backend, "load_app", lambda **env: mod)
    monkeypatch.setattr(modal_backend, "stop_app", lambda a: (stopped.append(a), (True, f"Modal app {a} stopped"))[1])
    monkeypatch.setattr(modal_backend.time, "sleep", lambda s: None)
    data = tmp_path / "d.jsonl"
    data.write_text('{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}\n')
    store = JobStore(tmp_path)
    job = store.new("modal", TrainSpec(base_model="Qwen/Qwen2.5-0.5B-Instruct", data=data))
    job["job_id"] = "j"
    store.save(job)
    return store, job, stopped


def test_a_dropped_connection_does_not_lose_the_job(monkeypatch, tmp_path):
    store, job, stopped = _fake(monkeypatch, tmp_path, drop_after=2)
    modal_backend.run(store, job)
    got = store.load("j")
    assert got["state"] == "succeeded" and got["checkpoint"] == "modal://j" and got["progress"] == 1.0
    assert "lost the stream from Modal" in store.log_path("j").read_text()
    assert stopped and stopped[-1] == "ap-test"


def test_a_job_that_fails_after_the_drop_still_reports_why(monkeypatch, tmp_path):
    store, job, stopped = _fake(monkeypatch, tmp_path, drop_after=1, final={"event": "error", "error": "OOM"})
    with pytest.raises(modal_backend.ModalError, match="OOM"):
        modal_backend.run(store, job)
    assert stopped


def test_a_clean_run_stops_its_app(monkeypatch, tmp_path):
    store, job, stopped = _fake(monkeypatch, tmp_path, drop_after=None)
    modal_backend.run(store, job)
    assert store.load("j")["state"] == "succeeded" and stopped == ["ap-test"]


def test_a_job_far_past_its_estimate_is_never_stopped_for_money(tmp_path, monkeypatch):
    from opentrain.kernel import trainfile
    from opentrain.recipes.backends import JobStatus
    from opentrain.recipes.service import RunService

    state = tmp_path / ".opentrain"
    state.mkdir()
    srv = RunService(state, "trainer", None, trainfile.parse("trainer  modal"))
    calls = []

    class B:
        def status(self, jid):
            return JobStatus(job_id=jid, state="running", progress=0.5, cost_usd=40.0)  # 40x its estimate

        def stop_early(self, jid):
            calls.append("stop")
            return True

        def cancel(self, jid):
            calls.append("cancel")

    monkeypatch.setattr(srv, "_job_event", lambda jid: {"backend": "modal", "estimate_usd": 1.0, "reservation": "r"})
    monkeypatch.setattr("opentrain.recipes.backends.get_backend", lambda name, st: B())
    out = srv.t_train_status("j")
    assert calls == [] and "cancelled" not in out and "stopping" not in out


def test_a_person_stop_ends_at_the_next_step_keeping_the_adapter_then_cancels_if_it_runs_on(tmp_path, monkeypatch):
    """The person's Stop: first ask the job to end at its next step (adapter kept); cancel only if it is still
    running STOP_GRACE_S later."""
    from opentrain.kernel import trainfile
    from opentrain.recipes import service
    from opentrain.recipes.backends import JobStatus
    from opentrain.recipes.service import RunService

    state = tmp_path / ".opentrain"
    state.mkdir()
    srv = RunService(state, "trainer", None, trainfile.parse("trainer  modal"))
    calls, st = [], {"state": "running"}

    class B:
        def status(self, jid):
            return JobStatus(job_id=jid, state=st["state"], progress=0.5, cost_usd=1.3)

        def stop_early(self, jid):
            calls.append("stop")
            return True

        def cancel(self, jid):
            calls.append("cancel")

    monkeypatch.setattr(srv, "_job_event", lambda jid: {"backend": "modal", "estimate_usd": 1.0, "reservation": "r"})
    monkeypatch.setattr("opentrain.recipes.backends.get_backend", lambda name, s: B())
    monkeypatch.setattr(srv.ledger, "settle", lambda rid, usd: None)
    assert srv.t_train_stop("j") is True and calls == ["stop"]
    assert srv.t_train_stop("j") is False and calls == ["stop"]  # asked once: a second stop cancels instead
    srv.t_train_status("j")
    assert calls == ["stop"]  # give it its next step
    monkeypatch.setattr(service, "STOP_GRACE_S", -1)
    out = srv.t_train_status("j")
    assert calls == ["stop", "cancel"] and out["cancelled"]
    st["state"] = "cancelled"  # it did not stop at a step: the note must not claim an adapter was kept
    out = srv.t_train_status("j")
    assert "stopped by the person" in out["why"] and "nothing was kept" in out["why"]


def test_the_trainer_stops_when_asked():
    from opentrain.recipes.backends.gpu_train import _stopper

    said, flag = [], {"v": False}
    stop = _stopper(lambda: flag["v"], said.append)
    assert not stop()
    flag["v"] = True
    assert not stop()  # checked at most every 10 s
    stop_now = _stopper(lambda: True, said.append)
    assert stop_now() and stop_now.fired and "saving the adapter" in said[0]
    assert not _stopper(lambda: 1 / 0, said.append)()  # a failed lookup is not a stop




def test_the_stop_button_keeps_the_adapter_first_and_cancels_on_a_second_press(tmp_path, monkeypatch):
    from opentrain.kernel.jobs import Jobs
    from opentrain.kernel.project import Project
    from opentrain.recipes.service import RunService

    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session()["id"]
    jobs = Jobs(project, loop=None)
    j = project.store.create("job", {"session_id": sid, "kind": "train", "title": "SFT", "state": "running",
                                     "backend": "modal", "backend_job": "bj1", "run_id": "r1"})
    asked, cancelled = [], []
    monkeypatch.setattr(RunService, "__init__", lambda self, *a, **k: None)
    monkeypatch.setattr(RunService, "t_train_stop", lambda self, jid, by: asked.append(jid) or len(asked) == 1)
    monkeypatch.setattr("opentrain.recipes.backends.get_backend",
                        lambda name, state: types.SimpleNamespace(cancel=lambda jid: cancelled.append(jid)))
    got = jobs.cancel(j["id"], keep=True)
    assert asked == ["bj1"] and not cancelled and "keeping the adapter" in got["detail"]
    again = jobs.cancel(j["id"], keep=True)  # a second Stop (a double click) changes nothing: the adapter is safe
    assert asked == ["bj1"] and not cancelled and again["stopping"]
    jobs.cancel(j["id"])  # Cancel is the outright stop
    assert cancelled == ["bj1"]


def test_the_agents_stop_with_keep_false_cancels_outright_and_leaves_no_version(tmp_path, monkeypatch):
    from opentrain.kernel.jobs import Jobs
    from opentrain.kernel.project import Project
    from opentrain.recipes.service import RunService

    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session()["id"]
    jobs = Jobs(project, loop=None)
    j = project.store.create("job", {"session_id": sid, "kind": "train", "title": "SFT", "state": "running",
                                     "backend": "modal", "backend_job": "bj1", "run_id": "r1"})
    asked, cancelled = [], []
    monkeypatch.setattr(RunService, "__init__", lambda self, *a, **k: None)
    monkeypatch.setattr(RunService, "t_train_stop", lambda self, jid, by: asked.append(jid) or True)
    monkeypatch.setattr("opentrain.recipes.backends.get_backend",
                        lambda name, state: types.SimpleNamespace(cancel=lambda jid: cancelled.append(jid)))
    jobs.cancel(j["id"], by="the agent (job_stop)", keep=False)  # relaunching a broken run: no junk version
    assert asked == [] and cancelled == ["bj1"]


def test_weighted_sft_rows_go_to_opentrains_own_loop_which_reads_the_advantage(monkeypatch, tmp_path):
    # TRL's SFT trainer drops an "advantage" field: weighted transcripts (agent RL) train on the loop that uses it
    store, job, _ = _fake(monkeypatch, tmp_path, drop_after=None)
    called = []
    loaded = modal_backend.load_app

    def app(**env):
        mod = loaded(**env)
        gen = mod.train.remote_gen
        mod.train = types.SimpleNamespace(remote_gen=lambda *a: (called.append("train"), gen(*a))[1])
        mod.train_loop = types.SimpleNamespace(remote_gen=lambda *a: (called.append("train_loop"), gen(*a))[1])
        return mod

    monkeypatch.setattr(modal_backend, "load_app", app)
    data = tmp_path / "w.jsonl"
    data.write_text('{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}], '
                    '"advantage": 0.5}\n')
    store.save({**job, "spec": {**job["spec"], "data": str(data)}})
    modal_backend.run(store, store.load("j"))
    assert called == ["train_loop"]

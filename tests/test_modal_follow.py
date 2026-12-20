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


def _spawned(monkeypatch, events, outcome):
    """A fake spawned call whose events are in a fake EventLog Dict; ``outcome``: what call.get returns or raises
    once every event is in."""
    import types

    import modal.exception as me

    from opentrain.recipes.backends import modal_backend

    d: dict = {}
    monkeypatch.setattr("modal.Dict.from_name", lambda *a, **k: d)
    monkeypatch.setattr(modal_backend.time, "sleep", lambda s: None)
    pending = list(events)

    class Call:
        object_id = "fc-1"

        def get(self, timeout=None):
            if pending:  # one event lands per poll, as a running job's do
                n = d.get("j/n", 0)
                d[f"j/{n}"], d["j/n"] = pending.pop(0), n + 1
                raise me.TimeoutError()
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

    return types.SimpleNamespace(), Call()


def test_a_spawned_run_is_followed_to_its_end_through_the_event_log(monkeypatch):
    from opentrain.recipes.backends import modal_backend

    seen = []
    _, call = _spawned(monkeypatch, [{"event": "started"}, {"event": "step"}, {"event": "done"}], None)
    st = {"seen": 0}

    def handle(ev):
        st["seen"] += 1
        seen.append(ev["event"])
        return ev["event"] == "done"

    modal_backend._follow(None, "j", st, handle, lambda: False, call=call)
    assert seen == ["started", "step", "done"]


def test_a_spawned_run_that_fails_on_modal_ends_the_job_with_modals_words(monkeypatch):
    import modal.exception as me
    import pytest

    from opentrain.recipes.backends import modal_backend

    _, call = _spawned(monkeypatch, [{"event": "started"}], me.FunctionTimeoutError("took over 12h"))
    st = {"seen": 0}

    def handle(ev):
        st["seen"] += 1
        return False

    with pytest.raises(modal_backend.ModalError, match="FunctionTimeoutError: took over 12h"):
        modal_backend._follow(None, "j", st, handle, lambda: False, call=call)


def test_a_dropped_network_while_checking_the_call_is_not_a_failure(monkeypatch):
    import modal.exception as me

    from opentrain.recipes.backends import modal_backend

    assert modal_backend._call_state(type("C", (), {"get": lambda self, timeout=None: (_ for _ in ()).throw(
        me.ConnectionError("offline"))})()) == ("running", None)
    assert modal_backend._call_state(type("C", (), {"get": lambda self, timeout=None: (_ for _ in ()).throw(
        me.TimeoutError())})()) == ("running", None)
    assert modal_backend._call_state(type("C", (), {"get": lambda self, timeout=None: 7})()) == ("done", 7)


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


def test_spawned_result_recovers_a_missing_terminal_event(monkeypatch):
    _, call = _spawned(monkeypatch, [], EVENTS[-1])
    seen = []
    modal_backend._follow(None, "j", {"seen": 0}, lambda ev: not seen.append(ev), lambda: False, call)
    assert seen == [EVENTS[-1]]


def test_gap_in_event_log_does_not_hide_saved_adapter(monkeypatch):
    from unittest.mock import Mock

    monkeypatch.setattr("modal.Dict.from_name", lambda *a, **k: {"j/n": 2, "j/1": EVENTS[-1]})
    call = Mock()
    call.get.return_value = EVENTS[-1]
    seen = []
    modal_backend._follow(Mock(), "j", {"seen": 0}, lambda ev: not seen.append(ev), lambda: False, call)
    assert seen == [EVENTS[-1]]


def test_remote_deadline_is_the_time_the_room_buys_on_the_cheapest_listed_gpu():
    gpus = ["H100:2", "L40S"]
    assert modal_backend._budget_seconds(None, gpus) == ""  # no limit: only the hang limit
    # Modal picks the GPU after the limit is set: a dearer one reaches the money sooner and the guard stops it
    assert int(modal_backend._budget_seconds(1.0, gpus)) == int(1 / modal_backend.rate("L40S"))
    with pytest.raises(modal_backend.ModalError):
        modal_backend._budget_seconds(0, gpus)


def test_short_budget_leaves_time_for_training():
    from opentrain.recipes.backends.checkpoints import Deadline

    d = Deadline(300, started=0, now=lambda: 5)
    assert not d.reached() and 0 < d.left() < 300


def test_spawned_modes_share_the_deadline_and_event_writes_do_not_leave_holes(monkeypatch):
    import json

    from opentrain.recipes.frameworks import external

    for mode in ("train", "framework"):
        monkeypatch.setenv("OT_MODAL_MODE", mode)
        monkeypatch.setenv("OT_FW", json.dumps(external("trl").image()))
        monkeypatch.setenv("OT_BUDGET_SECONDS", "300")
        monkeypatch.setenv("OT_VLLM", modal_backend.SERVE_VLLM)
        app = modal_backend.load_app()
        assert app.TRAIN_TIMEOUT_S == app.LOOP_TIMEOUT_S == 300
        assert hasattr(app.train, "spawn")
        if mode == "train":
            assert hasattr(app.train_loop, "spawn")

    class Offline(dict):
        offline = True

        def __setitem__(self, k, v):
            if self.offline:
                raise ConnectionError()
            super().__setitem__(k, v)

    db = Offline()
    monkeypatch.setattr(app.modal.Dict, "from_name", lambda *a, **kw: db)
    monkeypatch.setattr(app.time, "sleep", lambda seconds: None)
    log = app.EventLog("job")
    log({"event": "started"})
    db.offline = False
    last = log(EVENTS[-1])
    assert db["job/n"] == 1 and db["job/0"] == last
    assert last["remote_at"] >= last["remote_start"]


def test_a_relaunch_follows_only_its_own_events_and_is_not_called_a_modal_restart(monkeypatch):
    """The default loop failed before training and the job is launched again on the own loop: the relaunch's
    follower never reads the failed launch's error as its own, and its container does not say Modal restarted it."""
    monkeypatch.setenv("OT_MODAL_MODE", "train")
    monkeypatch.setenv("OT_VLLM", modal_backend.SERVE_VLLM)
    app = modal_backend.load_app()
    d: dict = {}
    monkeypatch.setattr(app.modal.Dict, "from_name", lambda *a, **kw: d)
    monkeypatch.setattr("modal.Dict.from_name", lambda *a, **kw: d)
    monkeypatch.setattr(modal_backend.time, "sleep", lambda s: None)
    first = app.EventLog("j")  # launch 1: the default loop, which fails before training
    assert first.restart() is None
    first({"event": "started"})
    first({"event": "error", "error": "ImportError: unsloth_zoo"})
    again = app.EventLog("j", 2)  # the relaunch on the own loop, in the same job
    assert again.restart() is None  # OpenTrain launched it again; Modal restarted nothing
    for ev in EVENTS:
        again(ev)
    seen: list[str] = []
    st = {"seen": 0, "launch": 2}

    def handle(ev):
        st["seen"] += 1
        if ev["event"] == "error":
            raise modal_backend.ModalError(ev["error"])
        seen.append(ev["event"])
        return ev["event"] == "done"

    modal_backend._follow(None, "j", st, handle, lambda: False)
    assert seen == [e["event"] for e in EVENTS] and st["seen"] == d["j/n"]
    lost = app.EventLog("j", 2)  # Modal itself ran the relaunch's input again: that is a restart
    assert (lost.restart() or {}).get("attempt") == 2

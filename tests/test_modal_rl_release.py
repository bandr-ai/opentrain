"""Agent RL on Modal never leaves a GPU behind: an error or a cancel mid-update cancels the training job, a server the
run deployed itself is stopped unless something holds it, and the run records its release and its flat groups.
Every provider is faked: no network, no spend."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from opentrain.recipes.backends import modal_backend, modal_rl
from opentrain.serve import gpus

BASE = "Qwen/Qwen3.5-4B"


class FakeStore:
    def __init__(self):
        self.jobs: dict[str, dict] = {}

    def load(self, jid):
        return dict(self.jobs[jid])


class FakeBackend:
    """A Modal trainer whose jobs end as told: ``ends`` maps launch order to the final state (None: runs until
    cancelled)."""

    def __init__(self, ends):
        self.store, self.ends, self.cancelled, self.n = FakeStore(), list(ends), [], 0

    def launch(self, spec):
        self.n += 1
        jid = f"modal-{self.n}"
        end = self.ends.pop(0) if self.ends else "succeeded"
        self.store.jobs[jid] = {"job_id": jid, "state": end or "running", "loss": 0.5, "cost_usd": 1.0,
                                **({"release": gpus.release_record("released", f"Modal app ap-{jid} stopped")}
                                   if end else {})}
        return jid

    def cancel(self, jid):
        self.cancelled.append(jid)
        self.store.jobs[jid].update(state="cancelled",
                                    release=gpus.release_record("released", f"Modal app ap-{jid} stopped"))


@pytest.fixture
def rl(monkeypatch, tmp_path):
    from opentrain.data.tasks import Store
    from opentrain.evals import sample

    monkeypatch.setenv("OPENTRAIN_MODAL_STATE", str(tmp_path / "deployments.json"))
    ids = ["split", "easy", "hard"]
    monkeypatch.setattr(Store, "ids", lambda self: ids)
    monkeypatch.setattr(Store, "__contains__", lambda self, i: i in ids)
    monkeypatch.setattr(Store, "get", lambda self, i: i)
    monkeypatch.setattr(modal_backend, "wait_ready", lambda ep: None)
    monkeypatch.setattr(modal_rl, "rows_for", lambda scored: [{"messages": [], "advantage": 1.0}] if scored else [])
    outcome = {"easy": [True, True], "hard": [False, False], "split": [True, False]}
    monkeypatch.setattr(sample, "sample_harbor", lambda tasks, *a, **kw: [
        SimpleNamespace(task_id=t, passed=v, error=None, tokens_out=10, end_reason="done", graded=True)
        for t in tasks for v in outcome[t]])
    deployed = []

    def endpoint(base, **kw):  # deploying writes the record a real deploy does
        with modal_backend._state():
            d = modal_backend._deployments()
            d.setdefault(base, {})["url"] = "https://serve.example"
            modal_backend._save_deployments(d)
        deployed.append(base)

    monkeypatch.setattr(modal_backend, "endpoint", endpoint)
    stopped = []
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (stopped.append(a), (True, f"Modal app {a} stopped"))[1])

    def go(backend, **kw):
        monkeypatch.setattr(modal_backend, "ModalBackend", lambda state: backend)
        notes: dict = {}
        kw = {"log": lambda _: None, "k": 2, "per_step": 3, "note": lambda **f: notes.update(f), **kw}
        return modal_rl.run(tmp_path, BASE, **kw), notes

    return SimpleNamespace(go=go, stopped=stopped, tmp=tmp_path, monkeypatch=monkeypatch)


def test_a_round_records_its_flat_groups_and_the_release(rl):
    out, notes = rl.go(FakeBackend(["succeeded"]), steps=1)
    step = out["steps"][0]
    assert step["flat_tasks"] == 2 and step["tasks"] == 3
    assert step["flat_all_passed"] == 1 and step["flat_all_failed"] == 1
    assert notes["rl_steps"][0]["flat_tasks"] == 2
    assert out["release"]["state"] == "released" and notes["release"] == out["release"]
    assert rl.stopped == []  # a finished run leaves the server to scale to zero: the new version is scored on it


def test_an_error_mid_update_cancels_the_training_job_and_stops_the_server_it_deployed(rl):
    backend = FakeBackend([None])

    def boom(*a, **k):
        raise RuntimeError("lost the connection")

    rl.monkeypatch.setattr(modal_rl, "_wait", boom)
    notes: dict = {}
    with pytest.raises(RuntimeError):
        rl.monkeypatch.setattr(modal_backend, "ModalBackend", lambda state: backend)
        modal_rl.run(rl.tmp, BASE, log=lambda _: None, k=2, per_step=3, steps=1, note=lambda **f: notes.update(f))
    assert backend.cancelled == ["modal-1"]
    assert rl.stopped == [modal_backend.app_name(BASE)]
    assert notes["release"]["state"] == "released" and "server: released" in notes["release"]["evidence"]
    assert BASE not in modal_backend._deployments()  # the next approved job may deploy it again


def test_a_cancel_while_training_cancels_the_update(rl):
    backend = FakeBackend([None])
    rl.monkeypatch.setattr(modal_rl.time, "sleep", lambda s: None)
    calls = iter([False, True, True, True, True])
    out, notes = rl.go(backend, steps=2, cancelled=lambda: next(calls, True))
    assert backend.cancelled == ["modal-1"] and out["adapter"] is None
    assert "error" in out["steps"][0] and len(out["steps"]) == 1
    assert rl.stopped == [modal_backend.app_name(BASE)]  # a cancelled run: nothing here uses its server now


def test_a_server_that_was_up_before_the_run_is_never_stopped(rl):
    with modal_backend._state():
        modal_backend._save_deployments({BASE: {"url": "https://serve.example"}})
    rl.monkeypatch.setattr(modal_rl, "_wait", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    rl.monkeypatch.setattr(modal_backend, "ModalBackend", lambda state: FakeBackend([None]))
    with pytest.raises(RuntimeError):
        modal_rl.run(rl.tmp, BASE, log=lambda _: None, k=2, per_step=3, steps=1)
    assert rl.stopped == []


def test_a_server_an_eval_holds_is_left_up(rl):
    rl.monkeypatch.setattr(modal_rl, "_wait", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    rl.monkeypatch.setattr(modal_backend, "ModalBackend", lambda state: FakeBackend([None]))
    rl.monkeypatch.setattr(modal_backend, "leases", lambda app: {"job-eval": "/other/project"})
    notes: dict = {}
    with pytest.raises(RuntimeError):
        modal_rl.run(rl.tmp, BASE, log=lambda _: None, k=2, per_step=3, steps=1, note=lambda **f: notes.update(f))
    assert rl.stopped == [] and "job-eval" in notes["release"]["evidence"]


def test_a_failed_training_release_makes_the_run_release_failed():
    rec = modal_rl.release_summary([{"job_id": "a", "release": gpus.release_record("released", "ok")},
                                    {"job_id": "b", "release": gpus.release_record("failed", "offline")}], None)
    assert rec["state"] == "failed" and "job b: failed (offline)" in rec["evidence"]
    assert modal_rl.release_summary([], None)["state"] == "not_needed"
    assert modal_rl.release_summary([{"job_id": "c"}], None)["state"] == "pending"  # nothing recorded yet

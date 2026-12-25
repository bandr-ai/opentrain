"""A chat sleeps until its job's end is told to it. Whatever goes wrong on the way, it is told, and told once."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from opentrain.kernel import experiments
from opentrain.kernel.jobs import Jobs
from opentrain.kernel.project import Project

# what a scoring command that measures a rate returns (job_000XjUn1QDVgrdkr5kLVBgOBXI, 2026-12-25): no passes to count
MEASURED = {"metric": "bloat_removed", "value": 0.8195, "higher_is_better": True, "mean_score": 0.8195, "rows": 252,
            "graded": 252, "passed": None, "pass_rate": None, "errors": 0, "missing": 0, "cost_usd": 0.0}


@pytest.fixture
def env(tmp_path):
    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session()["id"]
    told: list[str] = []
    runner = SimpleNamespace(prompt=lambda s, text, **k: told.append(text))
    project.services["runner"] = runner
    jobs = Jobs(project)
    project.services["jobs"] = jobs
    yield SimpleNamespace(project=project, jobs=jobs, told=told, sid=sid, runner=runner)
    jobs.close()


def _end(env, result=None, kind="eval", summarize=lambda r: "The score is 0.8195.", fn=None):
    job = env.jobs.start_local(env.sid, kind, "score it", fn or (lambda ctx: result or MEASURED), summarize=summarize)
    until = time.time() + 10
    while time.time() < until:
        j = env.jobs.get(job["id"])
        if j["state"] != "running" and job["id"] not in env.jobs._ending:
            return j
        time.sleep(0.01)
    raise AssertionError("the job did not end")


def test_a_measured_value_reaches_the_chat(env):
    j = _end(env)
    assert j["state"] == "succeeded" and j["news"]["told"] is True
    assert len(env.told) == 1 and "The score is 0.8195." in env.told[0] and "Measured outcome" not in env.told[0]


@pytest.mark.parametrize("value", [None, "", "12", 0.8, float("nan"), True, [], {}])
@pytest.mark.parametrize("key", ["passed", "graded", "ungraded", "errors", "tasks", "attempts", "rows"])
@pytest.mark.parametrize("kind", ["eval", "sample"])
def test_no_result_breaks_the_count(kind, key, value):
    counted = {"passed": 3, "graded": 5, "ungraded": 1, "errors": 1, "tasks": 5, "attempts": 6, "rows": 6}
    job = {"kind": kind, "result": {**counted, key: value}}
    got = experiments.outcome(job)
    experiments.nothing_graded(job)
    assert got is None if key == "passed" else got["passed"] == 3


@pytest.mark.parametrize("part", ["_error_lines", "_measured_lines", "_weights_lines", "_spent_lines", "_cost_lines"])
def test_a_part_that_cannot_be_written_never_costs_the_news(env, monkeypatch, part):
    monkeypatch.setattr(env.jobs, part, lambda j: 1 / 0)
    j = _end(env)
    assert len(env.told) == 1
    assert j["id"] in env.told[0] and "succeeded" in env.told[0] and "The score is 0.8195." in env.told[0]
    assert "could not be written" in env.told[0]


def test_a_summary_or_a_result_that_cannot_be_kept_never_costs_the_news(env, monkeypatch):
    _end(env, summarize=lambda r: 1 / 0)
    assert len(env.told) == 1
    real = env.project.store.update

    def update(kind, oid, patch, **k):
        if "result" in patch:
            raise RuntimeError("cannot store this")
        return real(kind, oid, patch, **k)

    monkeypatch.setattr(env.project.store, "update", update)
    assert _end(env)["state"] == "succeeded" and len(env.told) == 2


def test_news_that_failed_is_told_later_and_only_once(env, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(env.jobs, "_notify", lambda *a: 1 / 0)
        j = _end(env)
        assert env.told == [] and j["news"]["told"] is False
        assert env.jobs.tell_owed() == []  # still broken: still owed
    assert env.jobs.tell_owed() == [j["id"]]
    assert len(env.told) == 1 and "The score is 0.8195." in env.told[0]  # with what the job had to say
    assert env.jobs.tell_owed() == [] and len(env.told) == 1


def test_a_chat_that_could_not_be_reached_is_tried_again(env, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(env.runner, "prompt", lambda *a, **k: 1 / 0)
        j = _end(env)
    assert env.jobs.tell_owed() == [j["id"]] and len(env.told) == 1


def test_the_debt_survives_a_restart(env, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(env.jobs, "_notify", lambda *a: 1 / 0)
        j = _end(env)
    old = env.project.store.create("job", {"session_id": env.sid, "kind": "eval", "title": "from before this was kept",
                                           "state": "succeeded", "time": {"created": 1, "ended": 2}})
    cut = env.project.store.create("job", {"session_id": env.sid, "kind": "eval", "title": "in the server",
                                           "state": "running", "time": {"created": 1, "started": 1}})
    again = Jobs(env.project)
    try:
        assert set(again.tell_owed()) == {j["id"], cut["id"]}
        assert len(env.told) == 2 and not any(old["id"] in t for t in env.told)
        assert any(cut["id"] in t and "the server restarted" in t for t in env.told)
        assert again.tell_owed() == []
    finally:
        again.close()


def test_a_job_stopped_quietly_stays_quiet(env):
    def work(ctx):
        env.jobs.cancel(ctx.job_id, quiet=True)
        ctx.check()

    j = _end(env, fn=work)
    assert j["state"] == "cancelled" and env.jobs.tell_owed() == [] and env.told == []


def test_a_trainers_job_is_told_even_when_what_follows_its_end_breaks(env, monkeypatch):
    from opentrain.recipes.service import RunService

    monkeypatch.setattr(RunService, "t_train_status", lambda self, jid: {"state": "succeeded", "progress": 1.0})
    job = env.project.store.create("job", {"session_id": env.sid, "kind": "train", "title": "sft", "state": "running",
                                           "backend_job": "b1", "backend": "fake",
                                           "time": {"created": time.time(), "started": time.time()}})
    with monkeypatch.context() as m:
        m.setattr(env.jobs, "_backend_ended", lambda *a: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            env.jobs.refresh(job["id"])
    assert env.jobs.refresh(job["id"]) is True and env.told == []  # ended: nobody polls it again
    assert env.jobs.tell_owed() == [job["id"]] and len(env.told) == 1


def test_the_running_server_wakes_a_chat_nobody_told(live, monkeypatch):
    """The whole path: the news breaks as the job ends, and the server's own watch wakes the sleeping agent."""
    from opentrain.kernel.loop import Runner

    monkeypatch.setattr(Runner, "DEADLINE_EVERY", 0.05)
    client = live.client(live.proj)
    sid = client.post("/api/session", {"title": "Asleep"})["id"]
    project = live.hub.project(live.proj)
    jobs, real, broken = project.services["jobs"], Jobs._notify, [True]
    monkeypatch.setattr(jobs, "_notify", lambda *a: 1 / 0 if broken else real(jobs, *a))
    job = jobs.start_local(sid, "eval", "score it", lambda ctx: MEASURED)
    news = lambda: [i for i in project.store.find("inbox", session_id=sid) if job["id"] in i["text"]]  # noqa: E731
    time.sleep(0.4)
    assert jobs.get(job["id"])["state"] == "succeeded" and news() == []
    broken.clear()
    until = time.time() + 10
    while not news() and time.time() < until:
        time.sleep(0.05)
    time.sleep(0.3)
    assert len(news()) == 1

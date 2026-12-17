"""A job that crashes the same way at every start says so within one look, with the traceback; OpenTrain stops it
only when it owns that job and nothing was trained, and never touches a sibling job."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from opentrain.kernel import failures
from opentrain.kernel.jobs import Jobs
from opentrain.kernel.project import Project


def _crash(n: int = 1, error: str = "ModuleNotFoundError: No module named 'flash_attn'") -> list[str]:
    return [
        f"container ta-{n:04d}abcd starting (pid {41000 + n})",
        "Traceback (most recent call last):",
        '  File "/root/train.py", line 3, in <module>',
        "    import flash_attn",
        error.replace("#", str(0x7F00 + n)),
        "Runner failed with exit code 1",
    ]


def test_three_identical_startup_crashes_are_a_loop_with_the_error_and_traceback():
    lines = [ln for i in range(3) for ln in _crash(i)]
    loop = failures.crash_loop(lines)
    assert loop and loop["count"] == 3
    assert loop["error"] == "ModuleNotFoundError: No module named 'flash_attn'"
    assert any('train.py", line 3' in x for x in loop["evidence"])


@pytest.mark.parametrize("lines", [
    [ln for i in range(2) for ln in _crash(i)],  # two is not yet a loop
    [*_crash(0, "KeyError: 'a'"), *_crash(1, "KeyError: 'b'"), *_crash(2, "ValueError: c")],  # different crashes
    [*_crash(0), *_crash(1), "step 1/100 loss=2.1", *_crash(2)],  # it got going between crashes
    ["step 3/40 loss=1.2", "all fine"],
])
def test_fewer_different_or_separated_crashes_are_not_a_loop(lines):
    assert failures.crash_loop(lines) is None


def test_the_same_crash_at_a_different_address_is_still_the_same_crash():
    lines = [ln for i in range(3) for ln in _crash(i, "RuntimeError: CUDA error at 0x# on device")]
    assert failures.crash_loop(lines)["count"] == 3


def test_a_chained_exception_is_one_crash_not_two():
    one = ["Traceback (most recent call last):", '  File "a.py", line 1', "KeyError: 'x'", "",
           "During handling of the above exception, another exception occurred:", "",
           "Traceback (most recent call last):", '  File "a.py", line 2', "RuntimeError: setup failed"]
    loop = failures.crash_loop(one * 3)
    assert loop and loop["count"] == 3 and loop["error"] == "RuntimeError: setup failed"


# ------------------------------------------------------------------ in a running job


@pytest.fixture
def env(tmp_path):
    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session()["id"]
    told: list[str] = []
    project.services["runner"] = SimpleNamespace(prompt=lambda s, text, **k: told.append(text))
    jobs = Jobs(project)
    jobs.watch_every = 3600  # the test looks itself
    project.services["jobs"] = jobs
    yield SimpleNamespace(project=project, jobs=jobs, sid=sid, told=told)
    jobs.close()


def _start(env, title: str, lines: list[str]) -> str:
    wrote = threading.Event()

    def fn(ctx):
        for ln in lines:
            ctx.log(ln)
        wrote.set()
        while True:
            ctx.check()
            time.sleep(0.02)

    jid = env.jobs.start_local(env.sid, "command", title, fn)["id"]
    assert wrote.wait(5)
    return jid


def _ended(env, jid, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        j = env.jobs.get(jid)
        if j["state"] in ("succeeded", "failed", "cancelled"):
            return j
        time.sleep(0.02)
    return env.jobs.get(jid)


def test_a_looping_job_is_named_and_stopped_while_its_sibling_runs_on(env):
    bad = _start(env, "sft", [ln for i in range(3) for ln in _crash(i)])
    good = _start(env, "eval", ["loading", "step 1/10 loss=1.0"])
    env.jobs._watch_local(bad)
    env.jobs._watch_local(good)
    j = _ended(env, bad)
    assert j["state"] == "cancelled" and "same startup crash 3 times" in j["error"], j
    assert "flash_attn" in j["error"] and "crash_loop" in j["warned"]
    msg = next(t for t in env.told if f"Job {bad}" in t and "crashed 3 times" in t)
    assert 'train.py", line 3' in msg and "do not relaunch it unchanged" in msg
    assert "OpenTrain is stopping it now" in msg
    sibling = env.jobs.get(good)
    assert sibling["state"] == "running" and "crash_loop" not in (sibling.get("warned") or [])
    assert not any(f"Job {good}" in t for t in env.told)
    env.jobs.cancel(good)


def test_a_job_outside_agent_owns_is_told_about_not_stopped(env):
    loop = [ln for i in range(3) for ln in _crash(i)]
    jid = _start(env, "sft", loop)
    env.project.store.update("session", env.sid, {"metadata": {"outside": True}})
    env.jobs._watch_local(jid)
    time.sleep(0.1)
    j = env.jobs.get(jid)
    assert j["state"] == "running" and "crash_loop" in j["warned"]
    warned = next(ln for ln in env.jobs.logs(jid) if "crashed 3 times" in ln)
    assert "did not stop it" in warned
    env.jobs.cancel(jid)


def test_a_backend_job_is_stopped_only_when_it_belongs_to_a_run_and_trained_nothing(env):
    s = env.project.store.get("session", env.sid)
    assert s is not None
    ours = {"session_id": env.sid, "backend_job": "b1", "backend": "modal", "run_id": "r1"}
    assert env.jobs._stoppable("j1", ours)
    assert not env.jobs._stoppable("j1", {**ours, "run_id": None})  # tracked, but not launched by a run here
    assert not env.jobs._stoppable("j1", {**ours, "session_id": None})
    assert env.jobs._crash_loop("j1", {**ours, "progress": 0.1}) is None  # it trained: a stop could lose work
    assert env.jobs._crash_loop("j1", {**ours, "steps_seen": {"last": [1.0, 5]}}) is None

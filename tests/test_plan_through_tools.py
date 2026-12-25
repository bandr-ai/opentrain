"""The plan as a person sees it while an agent works through the real tools: paid scripts stopped for running on the wrong
account, started again, named and not. Served by the app's own API, the one the board draws from."""

from __future__ import annotations

import time

from harness import NO_GRAPH


def _call(c, sid, tool, **inp):
    return c.post("/api/outside/call", {"name": tool, "input": inp, "session_id": sid})


def _job(r):
    assert not r["is_error"], r["output"]
    return r["output"].split("job ")[1].split(" ")[0]


def _paid(c, sid, title, command="sleep 60", **more):
    return _call(c, sid, "job_command", view=NO_GRAPH, title=title, command=command, cost_usd=1.0, expected_minutes=1, **more)


def _states(c, sid):
    p = c.get(f"/api/session/{sid}/plan")
    return {s["id"]: s["state"] for s in p["steps"] if not s.get("of") and not s.get("unfiled")}, [o["title"] for o in p["others"]]


def _until(c, sid, want, seconds=60):
    """A stop is asked for, then happens: wait for the board to say so."""
    end = time.time() + seconds
    while (got := _states(c, sid)) != want and time.time() < end:
        time.sleep(0.2)
    assert got == want


def test_jobs_stopped_and_started_again_are_right_on_the_plan(live):
    c = live.client(live.proj)
    r = _call(c, None, "plan_set", recipe="r", goal="Pick a model", steps=[
        {"id": "s1", "kind": "command", "label": "Screen the models", "estimate_usd": 3.5},
        {"id": "s2", "kind": "command", "label": "Score the rival", "estimate_usd": 1.0}])
    assert not r["is_error"], r["output"]
    sid = next(iter(c.get("/api/plan")))
    c.post(f"/api/session/{sid}/plan/approve", {"skip": []})
    first = _job(_paid(c, sid, "screen on the wrong account", item="s1"))
    assert _states(c, sid) == ({"s1": "running", "s2": "ready"}, [])
    _call(c, sid, "job_stop", job_id=first)
    _until(c, sid, ({"s1": "cancelled", "s2": "ready"}, []))
    again = _paid(c, sid, "screen on the right account", command="sleep 61")  # it did not say which step
    job = _job(again)
    assert f"plan file job={job}" in again["output"] and "s1 (Screen the models)" in again["output"]
    assert _states(c, sid) == ({"s1": "cancelled", "s2": "ready"}, ["screen on the right account"])
    r = _call(c, sid, "plan_file", job=job, step="s1")
    assert "which is now running" in r["output"], r["output"]
    assert _states(c, sid) == ({"s1": "running", "s2": "ready"}, [])
    free = _call(c, sid, "job_command", view=NO_GRAPH, title="install packages", command="sleep 62")
    assert "plan file" not in free["output"]  # free work nobody named is no step's: shown beside them, not asked for
    assert _states(c, sid)[1] == ["install packages"]
    for j in (job, _job(free)):
        _call(c, sid, "job_stop", job_id=j)
    _until(c, sid, ({"s1": "cancelled", "s2": "ready"}, []))

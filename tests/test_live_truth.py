"""What Live reads about a chat's jobs is the server's own record: right with no page from the agent, through a
failure, and after a restart."""

from __future__ import annotations

import os
import threading
import time

from opentrain.app import artifacts
from opentrain.kernel.jobs import Jobs
from opentrain.kernel.project import Project


def _until(fn, seconds: float = 10.0):
    end = time.time() + seconds
    while time.time() < end:
        if got := fn():
            return got
        time.sleep(0.02)
    raise AssertionError("timed out")


def test_a_running_job_says_when_it_last_moved_and_a_finished_one_does_not(live):
    project = live.hub.project(live.proj)
    client = live.client(live.proj)
    sid = client.post("/api/session", {"title": "no pages"})["id"]
    go, wrote = threading.Event(), threading.Event()

    def work(ctx):
        ctx.log("step 1")
        wrote.set()
        go.wait(10)
        raise RuntimeError("out of memory")

    job = project.services["jobs"].start_local(sid, "command", "a run", work)
    assert wrote.wait(5)
    row = next(j for j in client.get("/api/job") if j["id"] == job["id"])
    assert row["state"] == "running" and abs(time.time() - row["active_at"]) < 5
    go.set()
    row = _until(lambda: next((j for j in client.get("/api/job") if j["id"] == job["id"] and j["state"] == "failed"), None))
    assert "out of memory" in row["error"] and row["active_at"] is None
    assert client.get(f"/api/job/{job['id']}")["active_at"] is None
    assert not [a for a in artifacts.list_all(project.state) if a.get("tab") == "live"]  # the agent made nothing


def test_a_subagents_job_shows_in_the_chat_that_started_it(live):
    project = live.hub.project(live.proj)
    client = live.client(live.proj)
    sid = client.post("/api/session", {"title": "main"})["id"]
    child = project.create_session(title="helper", parent_id=sid)["id"]
    ids = {s: project.services["jobs"].start_local(s, "command", "a run", lambda ctx: None)["id"] for s in (sid, child)}
    rows = {j["id"]: j for j in client.get("/api/job")}
    assert rows[ids[child]]["session_id"] == child and rows[ids[child]]["chat_id"] == rows[ids[sid]]["chat_id"] == sid


def test_active_at_reads_what_each_kind_of_job_leaves_behind(tmp_path):
    jobs = Jobs(Project(tmp_path))
    base = {"id": "job_x", "state": "running"}
    assert jobs.active_at(base) is None  # nothing heard yet: never a made-up time
    assert jobs.active_at({**base, "moved_at": 50.0, "experiment": {"last_activity": 70.0}}) == 70.0
    jobs.dir.mkdir(parents=True, exist_ok=True)
    log = jobs.dir / "job_x.log"
    log.write_text("line\n")
    os.utime(log, (90, 90))
    assert jobs.active_at(base) == 90.0  # followed again after a restart: its log's own time
    jobs.moved["job_x"] = 120.0
    assert jobs.active_at(base) == 120.0
    assert jobs.active_at({**base, "state": "succeeded"}) is None


def test_a_job_the_restart_ended_reads_as_failed(tmp_path):
    project = Project(tmp_path)
    j = project.store.create("job", {"session_id": "s", "kind": "sample", "title": "cut", "state": "running",
                                     "time": {"created": time.time(), "started": time.time()}})
    jobs = Jobs(project)
    row = jobs.get(j["id"])
    assert row["state"] == "failed" and "restarted" in row["error"] and jobs.active_at(row) is None

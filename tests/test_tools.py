import json
import threading
import time

import pytest

from opentrain.kernel.engines.scripted import ScriptedProvider
from opentrain.kernel.state import state_dir


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))


ALLOW = [{"action": "*", "resource": "*", "effect": "allow"}]


def call(live, name, tool, args, then=None, model=None, agent=None):
    """Run one scripted turn that calls ``tool`` and return its tool part."""
    c = live.client(live.proj)
    ScriptedProvider.register(name, [[{"tool": tool, "input": args}], then or ["ok"]])
    s = c.post("/api/session", {"model": f"scripted/{name}", "permissions": ALLOW,
                                **({"agent": agent} if agent else {})})
    c.post(f"/api/session/{s['id']}/prompt", {"text": "go"})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 30})
    msgs = c.get(f"/api/session/{s['id']}/message")
    return [p for m in msgs for p in m["parts"] if p["type"] == "tool"][0]["tool"], s["id"]


def test_read_write_edit_cycle(live):
    (live.proj / "a.txt").write_text("one\ntwo\n")
    t, _ = call(live, "rw1", "edit", {"path": "a.txt", "old": "two", "new": "2"})
    assert t["state"] == "error" and "read a.txt before" in t["error"]
    c = live.client(live.proj)
    ScriptedProvider.register("rw2", [[{"tool": "read", "input": {"path": "a.txt"}}],
                                      [{"tool": "edit", "input": {"path": "a.txt", "old": "two", "new": "2"}}],
                                      [{"tool": "write", "input": {"path": "sub/b.txt", "content": "new"}}], ["done"]])
    s = c.post("/api/session", {"model": "scripted/rw2", "permissions": ALLOW})
    c.post(f"/api/session/{s['id']}/prompt", {"text": "go"})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 30})
    tools = [p["tool"] for m in c.get(f"/api/session/{s['id']}/message") for p in m["parts"] if p["type"] == "tool"]
    assert [t["state"] for t in tools] == ["completed"] * 3, tools
    assert "     1\tone" in tools[0]["output"]
    assert (live.proj / "a.txt").read_text() == "one\n2\n" and (live.proj / "sub/b.txt").read_text() == "new"


def test_sealed_paths_are_unreachable(live):
    held = live.proj / ".opentrain" / "heldout" / "t1"
    held.mkdir(parents=True)
    (held / "instruction.md").write_text("secret")
    t, _ = call(live, "seal1", "read", {"path": ".opentrain/heldout/t1/instruction.md"})
    assert t["state"] == "error" and "sealed" in t["error"]
    t, _ = call(live, "seal2", "shell", {"command": "cat .opentrain/heldout/t1/instruction.md"})
    assert t["state"] == "error" and "sealed" in t["error"]
    t, _ = call(live, "seal3", "grep", {"pattern": "secret"})
    assert "heldout" not in (t.get("output") or "")


def test_shell_runs_in_the_project_and_reports_exit(live):
    t, _ = call(live, "sh1", "shell", {"command": "pwd; exit 3", "description": "where am I"})
    assert t["state"] == "completed" and str(live.proj.resolve()) in t["output"] and "[exit code 3]" in t["output"]
    assert t["title"] == "where am I"
    t, _ = call(live, "sh2", "shell", {"command": "sleep 5", "timeout": 1})
    assert "timed out" in t["output"]


def test_glob_grep_todo_skill(live):
    (live.proj / "x.py").write_text("def hello():\n    pass\n")
    t, _ = call(live, "g1", "glob", {"pattern": "*.py"})
    assert t["output"].strip() == "x.py"
    t, _ = call(live, "g2", "grep", {"pattern": "def hello"})
    assert "x.py:1:" in t["output"]
    t, sid = call(live, "g3", "todo", {"todos": [{"content": "mine", "status": "completed"},
                                                 {"content": "train", "status": "pending"}]})
    assert t["title"] == "1 to do"
    assert live.client(live.proj).get(f"/api/session/{sid}/todo")[1]["content"] == "train"
    t, _ = call(live, "g4", "skill", {"name": "goal/coding"})
    assert t["state"] == "completed" and "goal/coding" in t["output"]
    t, _ = call(live, "g5", "skill", {"name": "train/post-train"})
    assert "Reference files" in t["output"] and "post-train/references/debug.md" in t["output"]
    names = [s["name"] for s in live.client(live.proj).get("/api/skill")]
    assert "data/mine" in names and "train/post-train" in names


def test_question_waits_for_the_user(live):
    c = live.client(live.proj)
    ScriptedProvider.register("q1", [[{"tool": "question", "input": {"questions": [
        {"question": "Which base model?", "options": ["Qwen3-8B", "Qwen3-32B"]}]}}], ["thanks"]])
    s = c.post("/api/session", {"model": "scripted/q1"})
    c.post(f"/api/session/{s['id']}/prompt", {"text": "go"})
    for _ in range(50):
        pending = c.get("/api/question")
        if pending:
            break
        time.sleep(0.05)
    assert pending[0]["questions"][0]["question"] == "Which base model?"
    c.post(f"/api/session/{s['id']}/question/{pending[0]['id']}/reply", {"answers": [["Qwen3-32B"]]})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
    t = [p["tool"] for m in c.get(f"/api/session/{s['id']}/message") for p in m["parts"] if p["type"] == "tool"][0]
    assert "A: Qwen3-32B" in t["output"]


class _Split:
    """A scripted provider with one script for the parent chat and one for its subagents (they share a model)."""
    kind = "step"

    def __init__(self, parent, child, child_delay=0.0):
        self.parent_sid = None
        self.parent = ScriptedProvider("p", parent)
        self.child = ScriptedProvider("c", child, delay=child_delay)
        self.started: list[float] = []

    async def stream(self, req):
        if self.parent_sid is None or req.session == self.parent_sid:
            async for e in self.parent.stream(req):
                yield e
        else:
            self.started.append(time.time())
            async for e in self.child.stream(req):
                yield e


def _split(name, parent, child, child_delay=0.0):
    from opentrain.kernel.engines import scripted

    sp = _Split(parent, child, child_delay)
    scripted._SCRIPTS[name] = sp
    return sp


def _parts(c, sid):
    return [p for m in c.get(f"/api/session/{sid}/message") for p in m["parts"]]


def _until(check, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        got = check()
        if got:
            return got
        time.sleep(0.05)
    raise AssertionError("timed out")


def test_subagent_runs_in_the_background_and_reports_when_it_ends(live):
    """2026-12-16: a subagent call blocked the parent for 17-46 min. It now returns at once, the parent goes on,
    and the subagent's report wakes the parent as a reminder."""
    c = live.client(live.proj)
    sp = _split("sub", [[{"tool": "subagent", "input": {"agent": "data", "prompt": "check jobs",
                                                        "description": "watch"}}],
                        ["parent goes on"], ["read the report"]],
                [["Looked around. No jobs are running."]], child_delay=0.5)
    s = c.post("/api/session", {"model": "scripted/sub", "effort": "max"})
    sp.parent_sid = s["id"]
    c.post(f"/api/session/{s['id']}/prompt", {"text": "go"})
    t = _until(lambda: next((p["tool"] for p in _parts(c, s["id"]) if p["type"] == "tool"
                             and p["tool"]["state"] == "completed"), None))
    assert "works in the background" in t["output"] and "jobs stop" in t["output"]
    children = [x for x in c.get("/api/session", children="1") if x.get("parent_id") == s["id"]]
    assert len(children) == 1 and children[0]["agent"] == "data"
    assert children[0]["effort"] == "max"  # it thinks as hard as the chat that started it
    def texts():
        return " ".join(p.get("text", "") for p in _parts(c, s["id"]) if p["type"] == "text")
    _until(lambda: "parent goes on" in texts())
    _until(lambda: "Its report" in texts())
    assert "No jobs are running." in texts() and "subagent: watch) succeeded" in texts()
    _until(lambda: "read the report" in texts())
    job = [j for j in live.hub.project(live.proj).services["jobs"].list(s["id"]) if j["kind"] == "subagent"][0]
    assert job["state"] == "succeeded" and job["subagent_session"] == children[0]["id"]
    t, _ = call(live, "sub2", "subagent", {"agent": "plan", "prompt": "x"})
    assert t["state"] == "error" and "no subagent 'plan'" in t["error"]


def test_subagents_started_in_one_reply_run_side_by_side(live):
    c = live.client(live.proj)
    go = [{"tool": "subagent", "input": {"agent": "data", "prompt": f"area {i}", "description": f"area {i}"}}
          for i in range(3)]
    sp = _split("sub3", [go, ["started three"]] + [["ok"]] * 6, [["rows written"]] * 3, child_delay=1.0)
    s = c.post("/api/session", {"model": "scripted/sub3"})
    sp.parent_sid = s["id"]
    c.post(f"/api/session/{s['id']}/prompt", {"text": "go"})
    jobs = live.hub.project(live.proj).services["jobs"]
    _until(lambda: [j for j in jobs.list(s["id"]) if j["kind"] == "subagent"
                    and j["state"] == "succeeded"].__len__() == 3)
    assert len(sp.started) == 3 and max(sp.started) - min(sp.started) < 1.0  # not one after another (1 s each)
    kids = [x for x in c.get("/api/session", children="1") if x.get("parent_id") == s["id"]]
    later = [k for k in kids if "Other subagents of the same chat" in
             " ".join(p.get("text", "") for p in _parts(c, k["id"]))]
    assert len(later) == 2  # the second and third were told what the others work on


def test_a_message_sent_while_it_works_leaves_its_subagent_working(live):
    """2026-12-16 08:14: a message sent with interrupt stopped the parent's turn and killed the subagent with
    it, 4 min of its work lost. The subagent goes on, and reports when it ends."""
    c = live.client(live.proj)
    sp = _split("subw", [[{"tool": "subagent", "input": {"agent": "data", "prompt": "slow", "description": "slow",
                                                         "wait": True}}], ["answered the message"],
                         ["after the report"]],
                [["still here, done."]], child_delay=1.5)
    s = c.post("/api/session", {"model": "scripted/subw"})
    sp.parent_sid = s["id"]
    c.post(f"/api/session/{s['id']}/prompt", {"text": "go"})
    _until(lambda: sp.started)
    c.post(f"/api/session/{s['id']}/prompt", {"text": "how is it going?", "interrupt": True})
    kid = [x for x in c.get("/api/session", children="1") if x.get("parent_id") == s["id"]][0]
    _until(lambda: "still here, done." in " ".join(p.get("text", "") for p in _parts(c, kid["id"])))
    def texts():
        return " ".join(p.get("text", "") for p in _parts(c, s["id"]) if p["type"] == "text")
    _until(lambda: "has ended. Its result" in texts() and "still here, done." in texts())


def _waits_for_stop(job):
    job.cancel_event.wait(30)
    return "stopped"


def test_stop_stops_the_chats_subagents_and_leaves_its_other_jobs(live):
    """The person's Stop: the background subagent's job is cancelled and its session stopped, without waking the
    chat; a training job goes on and is listed as still running."""
    c = live.client(live.proj)
    sp = _split("stopb", [[{"tool": "subagent", "input": {"agent": "data", "prompt": "long", "description": "long"}}],
                          ["started it"]],
                [["one", "two", "three", "four", "five"]], child_delay=2.0)
    s = c.post("/api/session", {"model": "scripted/stopb"})
    sp.parent_sid = s["id"]
    p = live.hub.project(live.proj)
    jobs, runner = p.services["jobs"], p.services["runner"]
    train = jobs.start_local(s["id"], "train", "train support", _waits_for_stop)
    c.post(f"/api/session/{s['id']}/prompt", {"text": "go"})
    sub = _until(lambda: next((j for j in jobs.list(s["id"]) if j["kind"] == "subagent"), None))
    _until(lambda: sp.started)
    got = c.post(f"/api/session/{s['id']}/interrupt", {"stop_subagents": True})
    assert got["subagents"] == 1 and [j["id"] for j in got["running"]] == [train["id"]]
    assert _until(lambda: jobs.get(sub["id"])["state"] == "cancelled")
    assert not runner.busy(jobs.get(sub["id"])["subagent_session"])
    assert jobs.get(train["id"])["state"] == "running"
    time.sleep(0.5)  # a cancelled job's result would wake the chat by now
    assert not runner.busy(s["id"]) and not runner._pending(s["id"])
    # it was told the report would reach it: its next turn reads that none will
    told = [m for m in c.get(f"/api/session/{s['id']}/message") if m["role"] == "synthetic"]
    assert len(told) == 1 and f"subagent long ({sub['id']})" in told[0]["parts"][0]["text"]
    assert "No report will come" in told[0]["parts"][0]["text"]
    jobs.cancel(train["id"], quiet=True)


def test_stop_stops_a_subagent_the_turn_waits_on(live):
    """``subagent wait=true`` (recipe design): Stop stops the child too, and no job is left following it."""
    c = live.client(live.proj)
    sp = _split("stopw", [[{"tool": "subagent", "input": {"agent": "data", "prompt": "slow", "description": "slow",
                                                          "wait": True}}], ["after"]],
                [["one", "two", "three", "four", "five"]], child_delay=2.0)
    s = c.post("/api/session", {"model": "scripted/stopw"})
    sp.parent_sid = s["id"]
    c.post(f"/api/session/{s['id']}/prompt", {"text": "go"})
    _until(lambda: sp.started)
    assert c.post(f"/api/session/{s['id']}/interrupt", {"stop_subagents": True})["subagents"] == 1
    p = live.hub.project(live.proj)
    kid = [x for x in c.get("/api/session", children="1") if x.get("parent_id") == s["id"]][0]
    assert not p.services["runner"].busy(kid["id"]) and not p.services["runner"].busy(s["id"])
    time.sleep(0.5)
    assert [j for j in p.services["jobs"].list(s["id"]) if j["kind"] == "subagent"] == []


def test_stopping_a_subagents_job_stops_the_subagent(live):
    c = live.client(live.proj)
    sp = _split("subx", [[{"tool": "subagent", "input": {"agent": "data", "prompt": "long",
                                                         "description": "long"}}], ["ok"], ["ok"]],
                [["one", "two", "three", "four", "five"]], child_delay=2.0)
    s = c.post("/api/session", {"model": "scripted/subx"})
    sp.parent_sid = s["id"]
    c.post(f"/api/session/{s['id']}/prompt", {"text": "go"})
    jobs = live.hub.project(live.proj).services["jobs"]
    job = _until(lambda: next((j for j in jobs.list(s["id"]) if j["kind"] == "subagent"), None))
    _until(lambda: sp.started)
    jobs.cancel(job["id"])
    assert _until(lambda: jobs.get(job["id"])["state"] in ("cancelled",))
    runner = live.hub.project(live.proj).services["runner"]
    assert not runner.busy(job["subagent_session"] if "subagent_session" in job else jobs.get(job["id"])["subagent_session"])


def test_a_subagent_cut_at_its_call_limit_hands_the_decision_back():
    from opentrain.kernel.tools.general import _report

    class P:
        def messages(self, sid):
            return [{"role": "assistant", "error": "Stopped: this turn reached the agent's limit of 120 model calls "
                                                   "in one turn.",
                     "parts": [{"type": "text", "text": "Reading the source."}, {"type": "tool"},
                               {"type": "text", "text": "Batch 5 is in: 137 rows so far."}]}]

    out = _report(P(), "ses_k")
    assert out.startswith("Batch 5 is in: 137 rows so far.") and "Reading the source" not in out
    assert "call subagent with session_id=ses_k" in out


def test_a_fourth_running_subagent_states_how_many_run(live):
    """Never refused: starting the fourth, the result states how many run and how many calls each may make."""
    c = live.client(live.proj)
    sp = _split("sub5", [[{"tool": "subagent", "input": {"agent": "data", "prompt": "more", "description": "e"}}],
                         ["ok"], ["ok"]], [["done"]])
    s = c.post("/api/session", {"model": "scripted/sub5"})
    sp.parent_sid = s["id"]
    p = live.hub.project(live.proj)
    for i in range(3):
        p.store.create("job", {"session_id": s["id"], "kind": "subagent", "title": f"area {i}", "state": "running",
                               "time": {"created": time.time()}})
    c.post(f"/api/session/{s['id']}/prompt", {"text": "go"})
    t = _until(lambda: next((p["tool"] for p in _parts(c, s["id"]) if p["type"] == "tool"
                             and p["tool"]["state"] == "completed"), None))
    assert "Started subagent" in t["output"]
    calls = max(a.steps for a in p.services["agents"].subagents())  # the most any subagent may make
    assert (f"4 subagents are now running in this chat (each can make up to {calls} model calls).") in t["output"]
    assert "needed?" not in t["output"]
    started = [j for j in p.services["jobs"].list(s["id"]) if j["kind"] == "subagent" and j.get("subagent_session")]
    assert len(started) == 1
    _until(lambda: p.services["jobs"].get(started[0]["id"])["state"] == "succeeded")


def test_a_follow_up_to_a_subagent_nothing_follows_still_reports(live):
    """A busy subagent with no job following it (after a server restart, or prompted in the app) only got the
    follow-up queued, and its report never reached the parent. A job follows it now."""
    c = live.client(live.proj)
    sp = _split("subf", [[{"tool": "subagent", "input": {"agent": "data", "prompt": "and this too",
                                                         "session_id": "KID", "description": "rows"}}],
                         ["parent goes on"], ["read the report"]],
                [["first part"], ["follow-up done."]], child_delay=1.5)
    s = c.post("/api/session", {"model": "scripted/subf"})
    sp.parent_sid = s["id"]
    p = live.hub.project(live.proj)
    kid = p.create_session(title="rows", agent="data", model=p.session(s["id"])["model"], parent_id=s["id"])
    sp.parent.turns[0][0]["input"]["session_id"] = kid["id"]
    c.post(f"/api/session/{kid['id']}/prompt", {"text": "work"})  # prompted in the app: no job follows it
    _until(lambda: sp.started)
    c.post(f"/api/session/{s['id']}/prompt", {"text": "go"})
    t = _until(lambda: next((p["tool"] for p in _parts(c, s["id"]) if p["type"] == "tool"
                             and p["tool"]["state"] == "completed"), None))
    assert "No job was following it" in t["output"]
    job = [j for j in p.services["jobs"].list(s["id"]) if j["kind"] == "subagent"][0]
    assert job["subagent_session"] == kid["id"]

    def texts():
        return " ".join(p.get("text", "") for p in _parts(c, s["id"]) if p["type"] == "text")
    _until(lambda: "Its report" in texts() and "follow-up done." in texts())


def test_a_subagent_job_with_nothing_sent_fails(live, monkeypatch):
    from opentrain.kernel.tool import ToolContext
    from opentrain.kernel.tools import general

    monkeypatch.setattr(general, "FOLLOW_START", 0.2)
    c = live.client(live.proj)
    s = c.post("/api/session", {"model": "scripted/none"})
    p = live.hub.project(live.proj)
    kid = p.create_session(title="rows", agent="data", parent_id=s["id"])
    ctx = ToolContext(p, s["id"], "", "c1", p.services["agents"].get("train"))
    job, _send = general._follow(ctx, kid, "data", "rows")  # send never called
    jobs = p.services["jobs"]
    done = _until(lambda: jobs.get(job["id"])["state"] in ("failed", "succeeded") and jobs.get(job["id"]))
    assert done["state"] == "failed" and "nothing was sent to subagent" in done["error"]


def test_stopping_the_parent_stays_a_stop_when_its_subagent_cannot_be_followed(live, monkeypatch):
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools import general

    def refuse(*a, **k):
        raise ToolError("Not started: failed twice")

    monkeypatch.setattr(general, "_follow", refuse)
    c = live.client(live.proj)
    sp = _split("subc", [[{"tool": "subagent", "input": {"agent": "data", "prompt": "slow", "description": "slow",
                                                         "wait": True}}], ["after"]],
                [["done."]], child_delay=1.5)
    s = c.post("/api/session", {"model": "scripted/subc"})
    sp.parent_sid = s["id"]
    c.post(f"/api/session/{s['id']}/prompt", {"text": "go"})
    _until(lambda: sp.started)
    c.post(f"/api/session/{s['id']}/interrupt", {})
    t = _until(lambda: next((p["tool"] for p in _parts(c, s["id"]) if p["type"] == "tool"
                             and p["tool"]["state"] != "running"), None))
    assert t["state"] == "error" and t["error"] == "interrupted"
    kid = [x for x in c.get("/api/session", children="1") if x.get("parent_id") == s["id"]][0]
    _until(lambda: not live.hub.project(live.proj).services["runner"].busy(kid["id"]))


def test_a_subagent_cut_by_a_restart_is_handed_back_to_its_chat(live):
    from opentrain.kernel.jobs import Jobs

    c = live.client(live.proj)
    s = c.post("/api/session", {"model": "scripted/none"})
    p = live.hub.project(live.proj)
    kid = p.create_session(title="rows", agent="data", parent_id=s["id"])
    p.store.create("job", {"session_id": s["id"], "kind": "subagent", "title": "rows", "state": "running",
                           "subagent_session": kid["id"], "time": {"created": time.time()}})
    Jobs(p)  # what a server start does with the jobs it finds running
    told = [i for i in p.store.find("inbox", session_id=s["id"]) if i["status"] == "pending"]
    assert told and f"session_id={kid['id']}" in told[-1]["text"] and "server restart" in told[-1]["text"]


def test_status_init_and_versions(live):
    t, _ = call(live, "st1", "status", {})
    st = json.loads(t["output"])
    assert st["trainfile"].startswith("none") and st["coding_tasks"] == {"training": 0, "heldout": 0}
    assert st["datasets"] == []
    t, _ = call(live, "st2", "init", {"goal": "cost", "heldout": "25%"})
    assert t["state"] == "completed"
    text = (live.proj / "Trainfile").read_text()
    assert "goal            cost" in text and "budget" not in text and "sealed          25%" in text
    st = json.loads(call(live, "st3", "status", {})[0]["output"])
    assert "goal" not in st["policy"] and st["policy"]["heldout"] == 0.25 and st["chat_goal"] is None
    t, _ = call(live, "st4", "init", {})
    assert t["state"] == "error"
    assert json.loads(call(live, "st5", "versions", {})[0]["output"])["versions"] == []


def test_task_show_refuses_heldout(live):
    held = state_dir(live.proj) / "heldout" / "secret-task"
    held.mkdir(parents=True)
    (held / "task.toml").write_text("")
    t, _ = call(live, "ts1", "task_show", {"task_id": "secret-task"})
    assert t["state"] == "error" and "held out" in t["error"]


def test_a_local_job_reports_back_into_the_session(live):
    p = live.hub.project(live.proj)
    c = live.client(live.proj)
    ScriptedProvider.register("job1", [["waiting for the job"], ["saw the result"]])
    s = c.post("/api/session", {"model": "scripted/job1"})
    c.post(f"/api/session/{s['id']}/prompt", {"text": "go"})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
    gate = threading.Event()

    def work(job):
        job.progress(0.5, "halfway")
        gate.wait(5)
        return {"n": 3}

    j = p.services["jobs"].start_local(s["id"], "mine", "test job", work, summarize=lambda r: f"made {r['n']} tasks")
    time.sleep(0.2)
    assert c.get(f"/api/job/{j['id']}")["detail"] == "halfway"
    gate.set()
    for _ in range(100):
        if c.get(f"/api/job/{j['id']}")["state"] == "succeeded" and not p.services["runner"].busy(s["id"]) \
                and len(c.get(f"/api/session/{s['id']}/message")) >= 4:
            break
        time.sleep(0.05)
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
    msgs = c.get(f"/api/session/{s['id']}/message")
    syn = [m for m in msgs if m["role"] == "synthetic"]
    assert syn and "made 3 tasks" in syn[0]["parts"][0]["text"]
    assert msgs[-1]["parts"][0]["text"].strip() == "saw the result"

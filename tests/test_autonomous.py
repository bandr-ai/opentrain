"""Autonomous mode: OpenTrain makes the person's calls itself and carries the work to the end."""

from __future__ import annotations

import pytest
from test_engine_loop import _run
from test_engine_loop import _tools as _register

from opentrain.kernel.engines.scripted import ScriptedProvider

AUTO = {"metadata": {"autonomous": True}}


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))


def _session(live, name, turns, **body):
    c = live.client(live.proj)
    ScriptedProvider.register(name, turns)
    return c, c.post("/api/session", {"model": f"scripted/{name}", "agent": "train", **body})


def _tools(c, sid):
    c.post(f"/api/session/{sid}/wait", {"timeout": 20})
    return [p["tool"] for m in c.get(f"/api/session/{sid}/message") for p in m["parts"] if p["type"] == "tool"]


def _synthetic(c, sid):
    return [m["parts"][0]["text"] for m in c.get(f"/api/session/{sid}/message") if m["role"] == "synthetic"]


STEP = {"kind": "train", "label": "SFT", "estimate_usd": 1}


def test_a_plan_set_in_autonomous_mode_is_approved_at_once(live):
    c, s = _session(live, "a1", [[{"tool": "plan_set", "input": {"recipe": "sft", "steps": [STEP]}}], ["done"]],
                    **AUTO)
    _run(c, s["id"], "go")
    t = _tools(c, s["id"])[0]
    assert t["state"] == "completed" and "approved automatically" in t["output"]
    plan = c.get(f"/api/session/{s['id']}/plan")
    assert plan["approved"]


def test_without_the_mode_a_plan_waits(live):
    c, s = _session(live, "a2", [[{"tool": "plan_set", "input": {"recipe": "sft", "steps": [STEP]}}], ["done"]])
    _run(c, s["id"], "go")
    assert not c.get(f"/api/session/{s['id']}/plan")["approved"]


def test_asks_steps_and_questions_never_wait(live, asking):
    c, s = _session(live, "a3", [[{"tool": "shell", "input": {"command": "echo hi"}},
                                  {"tool": "propose", "input": {"title": "Train", "needs": ["job.start"],
                                                                "cost_usd": 2}},
                                  {"tool": "question", "input": {"questions": [
                                      {"question": "Which?", "options": ["a", "b"], "recommended": "b"}]}}],
                                 ["done"]], **AUTO)
    _run(c, s["id"], "go")
    shell, prop, q = _tools(c, s["id"])[:3]
    assert shell["state"] == "completed" and "hi" in shell["output"]
    assert prop["state"] == "completed" and "Approved" in prop["output"]
    assert q["state"] == "completed" and "A: b" in q["output"] and "Autonomous mode" in q["output"]
    assert c.get("/api/permission") == [] and c.get("/api/proposal") == [] and c.get("/api/question") == []


def test_a_deny_rule_still_denies(live, monkeypatch):
    import json

    monkeypatch.setenv("OPENTRAIN_CONFIG_CONTENT", json.dumps({"permissions": {"shell": "deny"}}))
    c, s = _session(live, "a4", [[{"tool": "shell", "input": {"command": "echo hi"}}], ["done"]], **AUTO)
    _run(c, s["id"], "go")
    tools = _tools(c, s["id"])
    assert not tools or tools[0]["state"] == "error"


def test_a_pages_go_ahead_is_chosen_for_the_person(live):
    page = {"kind": "plan", "title": "Plan", "blocks": [{"type": "text", "text": "x"}],
            "decision": {"question": "Run it?", "options": ["Run it", "Not now"],
                         "approves": {"needs": ["spend"], "cost_usd": 1}}}
    c, s = _session(live, "a5", [[{"tool": "artifact_make", "input": page}], ["done"]], **AUTO)
    _run(c, s["id"], "go")
    t = _tools(c, s["id"])[0]
    assert t["state"] == "completed" and "chosen automatically" in t["output"]
    assert t["output"].count("Run it") >= 1


def test_a_stop_mid_plan_or_a_question_in_text_gets_pushed_on(live):
    from opentrain.kernel.plan import approve, set_plan

    c, s = _session(live, "a6", [["Should I start training now?"], ["I'll do it later."], ["unused"]] + [["x"]] * 8,
                    **AUTO)
    p, _ = _register(live, live.proj)
    set_plan(p, s["id"], "sft", [STEP])
    approve(p, s["id"])
    _run(c, s["id"], "go")
    nudges = _synthetic(c, s["id"])
    assert nudges and all("Autonomous mode is on" in n for n in nudges)
    # pushed on once; its answer in words ("I'll do it later") is a decision, not a pause to push past again
    assert len(nudges) == 1


def test_an_agent_that_keeps_asking_nobody_gets_one_push_a_turn(live):
    """What its question says is never read: a reply in words only to the push ends the turn."""
    from opentrain.kernel.plan import approve, set_plan

    c, s = _session(live, "a6q", [["Should I start training now?"]] * 12, **AUTO)
    p, _ = _register(live, live.proj)
    set_plan(p, s["id"], "sft", [STEP])
    approve(p, s["id"])
    _run(c, s["id"], "go")
    assert len(_synthetic(c, s["id"])) == 1


def test_a_finished_run_with_plan_steps_left_is_reminded_once_not_six_times(live):
    """2026-12-08 (rl_ask): six "Autonomous mode is on" reminders after the final answer, each answered
    "The work is finished." One reminder, answered in words, ends it."""
    from opentrain.kernel.plan import approve, set_plan

    c, s = _session(live, "a6f", [["Shipped v2; the last step is not needed."]] + [["The work is finished."]] * 8,
                    **AUTO)
    p, _ = _register(live, live.proj)
    set_plan(p, s["id"], "sft", [STEP, {**STEP, "label": "RL if SFT falls short"}])
    approve(p, s["id"])
    _run(c, s["id"], "go")
    assert len(_synthetic(c, s["id"])) == 1
    assert len(ScriptedProvider.named("a6f").requests) == 2


def test_finished_work_is_left_alone(live):
    c, s = _session(live, "a7", [["All done: shipped."], ["unused"]], **AUTO)
    _run(c, s["id"], "go")
    assert _synthetic(c, s["id"]) == []
    assert len(ScriptedProvider.named("a7").requests) == 1


def test_turning_the_mode_on_settles_a_waiting_plan_and_carries_on(live):
    from opentrain.kernel import autonomy
    from opentrain.kernel.plan import set_plan

    c, s = _session(live, "a8", [["Here is the plan; approve it to start."], ["Starting step 1."], ["x"]] * 3)
    p, _ = _register(live, live.proj)
    set_plan(p, s["id"], "sft", [STEP])
    _run(c, s["id"], "what happens next")
    assert not c.get(f"/api/session/{s['id']}/plan")["approved"]
    out = c.post(f"/api/session/{s['id']}/autonomous", {"on": True})
    assert out["settled"]["plan"] == 1 and out.get("resumed")
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
    assert c.get(f"/api/session/{s['id']}/plan")["approved"]
    assert c.get(f"/api/session/{s['id']}")["metadata"]["autonomous"] is True
    # the agent is told, the chat shows no message for it: the switch is the person's word
    told = [m for m in c.get(f"/api/session/{s['id']}/message")
            if any(autonomy.TURNED_ON in (x.get("text") or "") for x in m["parts"])]
    assert len(told) == 1 and told[0]["role"] == "synthetic" and told[0]["hidden"]
    assert autonomy.TURNED_ON in str(ScriptedProvider.named("a8").requests[-1].messages)
    off = c.post(f"/api/session/{s['id']}/autonomous", {"on": False})
    assert off["session"]["metadata"]["autonomous"] is False
    # what autonomous mode approved and did not run goes back to the person
    assert off["plan_reopened"] and not c.get(f"/api/session/{s['id']}/plan")["approved"]


def test_subagents_follow_their_parents_mode(live):
    from opentrain.kernel import autonomy

    c, s = _session(live, "a9", [["x"]], **AUTO)
    p = live.hub.project(live.proj)
    child = p.create_session(title="sub", agent="train", parent_id=s["id"])
    assert autonomy.is_on(p, child["id"])


def test_a_subagents_report_is_its_last_word(live):
    """NEON's data helper (Dec 31) wrote a 5,656-character report, was pushed twice to carry on with the chat's plan, and
    its two short replies were handed back in the report's place."""
    from opentrain.kernel.plan import approve, set_plan
    from opentrain.kernel.tools.general import _report

    c, s = _session(live, "a9r", [["The full report: 214 rows, 9 bad."], ["Nothing more to do."]], **AUTO)
    p = live.hub.project(live.proj)
    set_plan(p, s["id"], "sft", [STEP])
    approve(p, s["id"])
    child = p.create_session(title="sub", agent="data", parent_id=s["id"], model=s["model"])
    _run(c, child["id"], "check the rows")
    assert _synthetic(c, child["id"]) == []
    assert _report(p, child["id"]).startswith("The full report")


def test_a_closing_question_gets_one_push_a_turn_never_six(live):
    """2026-12-10 audit: "Shipped v2. Anything else you want me to try?" got six reminders a turn. No phrase list
    tells an offer from a question: one push, and the reply in words to it ends the turn."""
    c, s = _session(live, "a10", [["Shipped v2. Anything else you want me to try?"]] * 20, **AUTO)
    _run(c, s["id"], "go")
    _run(c, s["id"], "and now?")
    assert len(_synthetic(c, s["id"])) == 2
    assert len(ScriptedProvider.named("a10").requests) == 4


def test_stopping_a_job_does_not_end_an_autonomous_run(live):
    """A stuck run stopped with `job_stop` is a step of the work: the plan's steps left still get a push."""
    from opentrain.kernel.plan import approve, set_plan
    from opentrain.kernel.tool import Tool, schema

    c, s = _session(live, "a10s", [[{"tool": "job_stop", "input": {"job_id": "j1"}}],
                                   ["Stopped it; relaunching with a lower learning rate."], ["ok"]], **AUTO)
    p, _ = _register(live, live.proj)
    p.services["tools"].add(Tool("job_stop", "Stop.", schema({"job_id": {"type": "string"}}, ["job_id"]),
                                 lambda ctx, job_id: {"stopped": job_id}))
    set_plan(p, s["id"], "sft", [STEP])
    approve(p, s["id"])
    _run(c, s["id"], "go")
    said = _synthetic(c, s["id"])
    assert len(said) == 1 and "Autonomous mode is on" in said[0] and "say so in one line" not in said[0]


def _fake_promote(live):
    from opentrain.kernel.tool import Tool, schema

    p = live.hub.project(live.proj)
    p.services["tools"].add(Tool("dataset_promote", "Gate.", schema({"version": {"type": "string"}}, ["version"]),
                                 lambda ctx, version: {"promote": True, "version": version}))
    return p


def test_a_ship_ends_the_run_even_with_plan_steps_left(live):
    from opentrain.kernel.plan import approve, set_plan

    c, s = _session(live, "a11", [[{"tool": "dataset_promote", "input": {"version": "v2"}}],
                                  ["Shipped v2. Should I also run the RL step?"]] + [["x?"]] * 10, **AUTO)
    p = _fake_promote(live)
    set_plan(p, s["id"], "sft", [STEP, {**STEP, "label": "RL if SFT falls short"}])
    approve(p, s["id"])
    _run(c, s["id"], "go")
    assert _synthetic(c, s["id"]) == []
    assert len(ScriptedProvider.named("a11").requests) == 2


def test_reminders_are_capped_per_chat_not_per_turn(live):
    from opentrain.kernel.plan import approve, set_plan

    c, s = _session(live, "a12", [["Should I start training now?"]] * 40, **AUTO)
    p, _ = _register(live, live.proj)
    set_plan(p, s["id"], "sft", [STEP])
    approve(p, s["id"])
    _run(c, s["id"], "go")
    _run(c, s["id"], "go on")
    _run(c, s["id"], "go on")
    assert 2 <= len(_synthetic(c, s["id"])) <= 6



def test_a_plan_with_no_steps_left_ends_the_run(live):
    from opentrain.kernel.plan import approve, set_plan

    c, s = _session(live, "a14", [["SFT was enough. Should I also try RL?"]] * 10, **AUTO)
    p, _ = _register(live, live.proj)
    plan = set_plan(p, s["id"], "sft", [STEP])
    approve(p, s["id"], skip=[st["id"] for st in plan["steps"]])  # every step dropped: nothing left to run
    _run(c, s["id"], "go")
    assert _synthetic(c, s["id"]) == []


def test_a_timed_run_keeps_working_past_finished_work_and_rests_when_replies_carry_none(live):
    from opentrain.kernel import autonomy

    turns = [["All done: shipped."], [{"tool": "shell", "input": {"command": "echo more"}}],
             ["done"], ["done"], ["done"], ["done"], ["unused"]]
    c, s = _session(live, "t1", turns, metadata={"autonomous": True, "auto_minutes": 60})
    _run(c, s["id"], "go")
    said = _synthetic(c, s["id"])
    assert len(said) == 4 and all(t.startswith(autonomy.KEEP_GOING) for t in said)
    assert not any(w in t for t in said for w in ("minute", "hour", " left"))  # never the clock
    # three replies in a row with no work in them end the turn, not the run: the watch wakes it after a pause
    assert len(ScriptedProvider.named("t1").requests) == 6
    assert c.get(f"/api/session/{s['id']}")["metadata"]["auto_until"] > 0
    said = autonomy.system(live.hub.project(live.proj), s["id"])
    assert "you get no countdown" in said and "You have until" not in said and "date -u" not in said


def test_the_final_report_is_given_the_ledgers_spend_not_the_chat_models_tokens(live):
    """rageprompt, Dec 26: the chat ran on a plan, so its tokens cost $0.00, and the final report was told "$0.00 in this
    chat" with $19.80 of jobs on the ledger. A cut job was still open, at its estimate."""
    import asyncio
    import time

    from opentrain.kernel.spend import ACCRUED, BILLED, Ledger

    c, s = _session(live, "t2b", [["Final report."], ["unused"]],
                    metadata={"autonomous": True, "auto_minutes": 60, "auto_until": time.time() + 3600, "run_id": "r1"})
    p = live.hub.project(live.proj)
    led = Ledger(p.state)
    led.settle(led.reserve(20.0, "trained", "r1"), 18.70, BILLED)
    led.settle(led.reserve(3.0, "just ended", "r1"), 1.10, ACCRUED)
    led.reserve(3.50, "cut off", "r1")
    led.settle(led.reserve(40.0, "another chat's", "r2"), 40.0, BILLED)
    p.store.update("session", s["id"], {"metadata": {"auto_until": time.time() - 1}})
    asyncio.run_coroutine_threadsafe(p.services["runner"].sweep_deadlines(), p.services["runner"].loop).result(20)
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
    texts = _synthetic(c, s["id"]) + [m["parts"][0]["text"] for m in c.get(f"/api/session/{s['id']}/message")
                                      if m["role"] == "user"]
    spent = next(ln for t in texts for ln in t.splitlines() if ln.startswith("**Spent:**"))
    assert spent == ("**Spent:** $19.80 on finished work (GPU $19.80, API $0.00): billed $18.70, measured $0.00, accrued "
                     "(not yet billed) $1.10; $3.50 more is work not settled yet, at its estimate or what it has cost so far. That is what "
                     "the spend record has for this chat; its chat model's own tokens are not in it")


def test_when_the_time_is_up_the_work_is_cut_off_and_reported(live, monkeypatch):
    import asyncio
    import time

    c, s = _session(live, "t2", [["Final report: SFT got 0.7."], ["unused"]],
                    metadata={"autonomous": True, "auto_minutes": 60, "auto_until": time.time() + 3600})
    p = live.hub.project(live.proj)
    runner, jobs = p.services["runner"], p.services["jobs"]
    cancelled = []
    monkeypatch.setattr(jobs, "list", lambda sid=None, active=False: [{"id": "j1", "kind": "train", "title": "SFT"}]
                        if sid == s["id"] and active and not cancelled else [])
    monkeypatch.setattr(jobs, "cancel", lambda jid, **kw: cancelled.append((jid, kw)))
    p.store.update("session", s["id"], {"metadata": {"auto_until": time.time() - 1}})  # the time runs out
    # the watch (every DEADLINE_EVERY seconds) or this round, whichever comes first, cuts it off
    asyncio.run_coroutine_threadsafe(runner.sweep_deadlines(), runner.loop).result(20)
    # the GPU job is stopped, keeping what it trained
    assert cancelled == [("j1", {"by": "the time limit", "keep": True, "quiet": True})]
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
    said = _synthetic(c, s["id"]) + [m["parts"][0]["text"] for m in c.get(f"/api/session/{s['id']}/message")
                                     if m["role"] == "user"]
    assert any("time is up" in t and "SFT" in t for t in said)
    msgs = c.get(f"/api/session/{s['id']}/message")
    assert msgs[-1]["role"] == "assistant" and "Final report" in msgs[-1]["parts"][-1]["text"]
    reqs = ScriptedProvider.named("t2").requests
    assert len(reqs) == 1 and reqs[0].tool_choice == "none"  # the report turn has no tools
    meta = c.get(f"/api/session/{s['id']}")["metadata"]
    assert meta["autonomous"] is False and meta["auto_cut"] and "auto_reporting" not in meta
    assert asyncio.run_coroutine_threadsafe(runner.sweep_deadlines(), runner.loop).result(20) == []
    # the report comes in a fixed shape, and its message is marked as the run's report card
    assert any("**Best:**" in t and "**Targets:**" in t and "**Spent:** $" in t for t in said)
    assert any("**Scores:** UNVERIFIED: no frozen test" in t for t in said)  # filled from the eval record
    card = msgs[-1].get("auto_report")
    assert card["minutes"] == 60 and card["scores"]["verified"] is False and card["scores"]["tests"] == []
    # turned on again, the run starts over and can be cut off again
    again = c.post(f"/api/session/{s['id']}/autonomous", {"on": True, "minutes": 30})["session"]["metadata"]
    assert again["autonomous"] and "auto_cut" not in again


def test_no_tool_runs_once_the_time_is_up(live):
    import time

    c, s = _session(live, "t5", [[{"tool": "shell", "input": {"command": "echo late"}}], ["ok"]],
                    metadata={"autonomous": True, "auto_minutes": 60, "auto_until": time.time() - 1})
    _run(c, s["id"], "go")
    t = _tools(c, s["id"])[0]
    assert t["state"] == "error" and "late" not in str(t.get("output") or "")


def test_the_time_limit_is_set_and_cleared_from_the_switch(live):
    import time

    c, s = _session(live, "t3", [["x"]])
    on = c.post(f"/api/session/{s['id']}/autonomous", {"on": True, "minutes": 240})
    meta = on["session"]["metadata"]
    assert meta["autonomous"] and meta["auto_minutes"] == 240
    assert "auto_until" not in meta  # nothing has run yet: the clock starts with the first message
    _run(c, s["id"], "go")
    meta = c.get(f"/api/session/{s['id']}")["metadata"]
    assert abs(meta["auto_until"] - (time.time() + 240 * 60)) < 60
    done = c.post(f"/api/session/{s['id']}/autonomous", {"on": True, "minutes": None})["session"]["metadata"]
    assert "auto_minutes" not in done and "auto_until" not in done
    kept = c.post(f"/api/session/{s['id']}/autonomous", {"on": True, "minutes": 60})
    again = c.post(f"/api/session/{s['id']}/autonomous", {"on": True})["session"]["metadata"]
    assert again["auto_until"] == kept["session"]["metadata"]["auto_until"]


def test_after_an_extension_the_agent_is_told_the_runs_length_from_its_start(tmp_path, monkeypatch):
    """Four hours, then two more an hour before the end, was told as "2 hours, counted from its start"."""
    import time

    from opentrain.kernel import autonomy
    from opentrain.kernel.project import Project

    p, now = Project(tmp_path), [1_800_000_000.0]
    monkeypatch.setattr(time, "time", lambda: now[0])
    sid = p.create_session()["id"]
    said = lambda: autonomy.system(p, sid).split("The person gave this run ")[1].split(" to reach")[0]  # noqa: E731
    autonomy.set_mode(p, sid, True, 240)  # before the first message: the clock starts with the first step
    now[0] += 600
    assert said() == "4 hours, counted from its start,"
    p.store.create("message", {"session_id": sid, "role": "user"})
    now[0] += 3 * 3600
    until = autonomy.set_mode(p, sid, True, 120)["session"]["metadata"]["auto_until"]
    assert said() == "5 hours, counted from its start," and until == now[0] + 2 * 3600
    now[0] += 1800
    autonomy.set_mode(p, sid, True, 120)  # and once more
    assert said() == "330 minutes, counted from its start,"
    autonomy.set_mode(p, sid, False)
    autonomy.set_mode(p, sid, True, 60)  # turned off and on: a run of its own
    assert said() == "1 hour, counted from its start,"


def test_without_a_time_limit_finished_work_is_still_left_alone(live):
    c, s = _session(live, "t4", [["All done: shipped."], ["unused"]], metadata={"autonomous": True})
    _run(c, s["id"], "go")
    assert _synthetic(c, s["id"]) == []


def test_subagents_get_the_chats_clock_and_stop_with_it(live):
    """The recipe, framework, data and check subagents are told, as their chat is, that the run has a time limit
    OpenTrain ends (never the end time), and none of them runs a tool once it is up."""
    import time

    from opentrain.kernel import autonomy
    from opentrain.kernel.context import system_prompt

    until = time.time() + 3600
    c, s = _session(live, "t6", [["x"]], metadata={"autonomous": True, "auto_minutes": 60, "auto_until": until})
    p = live.hub.project(live.proj)
    child = p.create_session(title="sub", agent="recipe", parent_id=s["id"])
    agent = p.services["agents"].get("recipe")
    end = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(until))
    prompt = system_prompt(p, agent, None, child["id"])
    assert "you get no countdown" in prompt and end not in prompt
    runner = p.services["runner"]
    assert not runner._out_of_time(child["id"])
    p.store.update("session", s["id"], {"metadata": {"auto_until": time.time() - 1}})
    assert autonomy.time_left(p, child["id"]) == 0 and runner._out_of_time(child["id"])


def test_a_finished_plan_with_research_items_open_gets_encouraged_then_ends_with_the_work_list(live):
    """The plan's steps are done but the work list has items with no outcome: an encouraging reminder (at most
    two), never a block; then the run ends and the work list shows as the record has it."""
    from opentrain.kernel import worklist
    from opentrain.kernel.plan import approve, set_plan

    c, s = _session(live, "a20", [["Trained the pick; done."]] * 6, **AUTO)
    p, _ = _register(live, live.proj)
    plan = set_plan(p, s["id"], "sft", [STEP])
    approve(p, s["id"], skip=[st["id"] for st in plan["steps"]])
    worklist.build(p, s["id"], {"id": "r", "training": {"method": "sft"},
                                "options": [{"choice": "data", "values": ["a", "b"]}]})
    _run(c, s["id"], "go")
    nudges = _synthetic(c, s["id"])
    assert len(nudges) == 2 and all(n.startswith("Run still open: $0.00 spent, no spend limit") for n in nudges)
    assert all("record why" not in n.lower() for n in nudges)
    notes = [m["parts"][0]["text"] for m in c.get(f"/api/session/{s['id']}/message") if m.get("agent") == "system"]
    assert notes and "w2 Try data: b (instead of a): not done" in notes[-1]


def _told(c, sid):
    from opentrain.kernel import autonomy

    return [t for t in _synthetic(c, sid) if autonomy.TURNED_ON in t]


def test_turning_the_mode_on_mid_reply_tells_the_agent_it_is_the_go_ahead(live):
    """Dec 25: the person said "no GPU runs without approval", then turned the mode on while the agent was replying.
    Nothing reached it, and it kept asking for a go until they typed "ive turned on autoresearch"."""
    import time

    from opentrain.kernel import autonomy

    c, s = _session(live, "a-mid", [])
    ScriptedProvider.register("a-mid", [["I wait for your go."]] + [["Launching."]] * 8, delay=1.0)
    c.post(f"/api/session/{s['id']}/prompt", {"text": "No additional GPU runs without approval"})
    time.sleep(0.3)
    c.post(f"/api/session/{s['id']}/autonomous", {"on": True})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
    assert len(_told(c, s["id"])) == 1
    seen = str(ScriptedProvider.named("a-mid").requests[-1].messages)
    assert autonomy.TURNED_ON in seen and "also where they earlier asked you to wait for their OK" in seen


def test_turning_the_mode_off_before_the_agent_reads_on_drops_it(live):
    import time

    c, s = _session(live, "a-flip", [])
    ScriptedProvider.register("a-flip", [["I wait for your go."]] + [["ok"]] * 8, delay=1.0)
    c.post(f"/api/session/{s['id']}/prompt", {"text": "how is it going"})
    time.sleep(0.3)
    c.post(f"/api/session/{s['id']}/autonomous", {"on": True})
    c.post(f"/api/session/{s['id']}/autonomous", {"on": False})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
    assert not _told(c, s["id"])


def test_the_go_ahead_runs_a_turn_even_after_many_turns_without_the_person(live):
    """A chat on job updates gathers turns the person did not start; the queued go-ahead must not hit that limit."""
    import time

    from opentrain.kernel.idle import IDLE_TURNS

    c, s = _session(live, "a-idle", [])
    prov = ScriptedProvider.register("a-idle", [["I wait for your OK before GPUs."]] * 10, delay=1.0)
    p = live.hub.project(live.proj)
    p.store.update("session", s["id"], {"metadata": {"idle_turns": IDLE_TURNS - 1}})
    p.services["runner"].prompt(s["id"], "Job j1 is at step 40 of 100.", delivery="queue", synthetic=True)
    time.sleep(0.3)
    c.post(f"/api/session/{s['id']}/autonomous", {"on": True})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
    assert len(_told(c, s["id"])) == 1 and len(prov.requests) == 2

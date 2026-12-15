"""Approve once, clearly; never be surprised by spend, uploads or what goes live; never be asked twice.

- spend, upload, promote and serve ask by default (code, not the agent's front matter); the approved plan step a
  job runs under settles its asks, within its estimate;
- a step with no price is asked once, with the real price, and then carries it, so later steps still run;
- publishing weights and going live need a step that names them, or a card;
- each approved proposal keeps its own grant;
- dataset jobs complete their plan steps, and which eval step a job takes is structural;
- a restart wakes what was queued; promotes and grader edits count as progress.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from opentrain.kernel import plan
from opentrain.kernel.permission import Permissions, evaluate


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("OPENTRAIN_CONFIG_CONTENT", raising=False)


def _project(tmp_path):
    from opentrain.kernel.project import Project

    project = Project(tmp_path, state=tmp_path / "state")
    return project, project.create_session()["id"]


def _approved(project, sid, steps):
    plan.set_plan(project, sid, "r", steps)
    plan.approve(project, sid)


def test_money_data_and_what_is_live_ask_even_when_the_agent_allows_everything(tmp_path, monkeypatch):
    project, sid = _project(tmp_path)
    agent = SimpleNamespace(name="train", permissions=[{"action": "*", "resource": "*", "effect": "allow"}])
    rules = Permissions(project).rules(agent)
    for action in ("spend", "upload", "promote", "serve"):
        assert evaluate(rules, action, "anything") == "ask", action
    assert evaluate(rules, "shell", "ls") == "allow"
    import json

    monkeypatch.setenv("OPENTRAIN_CONFIG_CONTENT", json.dumps({"permissions": {"spend": "allow"}}))
    assert evaluate(Permissions(project).rules(agent), "spend", "$1") == "allow"  # the person's own config may


def test_the_plan_step_covers_its_jobs_asks_within_its_estimate(tmp_path):
    project, sid = _project(tmp_path)
    _approved(project, sid, [{"kind": "train", "label": "SFT", "estimate_usd": 5.0}])
    step = plan.require(project, sid, "train")
    assert plan.covers(project, sid, "upload", {}, step)["ok"]  # training rows to the person's own trainer
    assert plan.covers(project, sid, "spend", {"usd": 6.0}, step)["ok"]
    over = plan.covers(project, sid, "spend", {"usd": 20.0}, step)
    assert not over["ok"] and "$5.00" in over["why"] and "$20.00" in over["why"] and over["reprice"] == step
    # a quick look outside any step: inside the plan's room ($5 x 1.5 + $0.05, less the $5 SFT not yet run)
    assert plan.covers(project, sid, "spend", {"usd": 1.0}, None)["ok"]
    assert not plan.covers(project, sid, "spend", {"usd": 3.0}, None)["ok"]
    assert not plan.covers(project, sid, "spend", {"usd": None}, None)["ok"]
    assert plan.show(project, sid)["steps"][0]["sends"].startswith("the training rows go to your trainer")


def test_an_unpriced_step_asks_once_with_the_real_price_and_later_steps_still_run(tmp_path):
    project, sid = _project(tmp_path)
    _approved(project, sid, [{"kind": "eval", "label": "Score the base", "estimate_usd": 0.5},
                             {"kind": "train", "label": "SFT", "priced_after": "s1"},
                             {"kind": "eval", "label": "Score SFT", "estimate_usd": 0.5}])
    assert plan.show(project, sid)["steps"][1]["unpriced"]
    step = plan.require(project, sid, "train")
    ask = plan.covers(project, sid, "spend", {"usd": 4.0}, step)
    assert not ask["ok"] and "no price" in ask["why"] and "priced after s1" in ask["why"]
    plan.reprice(project, sid, step, 4.0)  # the person said yes on the card
    assert plan.covers(project, sid, "spend", {"usd": 4.0}, step)["ok"]  # asked once: not again
    job = project.store.create("job", {"session_id": sid, "kind": "train", "state": "succeeded", "cost_usd": 4.2})
    plan.link(project, sid, step, job["id"])
    assert plan.show(project, sid)["estimate_usd"] == 5.0
    assert plan.require(project, sid, "eval", about="version") == "s3"  # no second approval mid-run


def test_publishing_and_going_live_need_a_step_that_names_them(tmp_path):
    project, sid = _project(tmp_path)
    _approved(project, sid, [{"kind": "train", "label": "SFT", "estimate_usd": 1.0,
                              "approves": ["promote", "publish me/model"]}])
    assert plan.covers(project, sid, "promote", {})["ok"]
    assert not plan.covers(project, sid, "serve", {})["ok"]
    assert plan.covers(project, sid, "upload", {"publish": "me/model", "public": False})["ok"]
    assert not plan.covers(project, sid, "upload", {"publish": "me/model", "public": True})["ok"]  # public: asks
    assert not plan.covers(project, sid, "upload", {"publish": "me/other"})["ok"]
    with pytest.raises(plan.PlanError, match="approves"):
        plan.set_plan(project, sid, "r", [{"kind": "train", "label": "x", "approves": ["anything"]}])


def test_an_upload_to_hugging_face_asks_with_a_card_that_says_where_and_how_public(tmp_path):
    from opentrain.kernel.tools.train import tools

    export = next(t for t in tools() if t.name == "export")
    (action, resource, meta), = [p for p in export.permission({"push_to": "me/m", "version": "v2", "public": True})
                                 if p[0] == "upload"]
    assert "me/m" in resource and "PUBLIC" in resource
    assert meta == {"what": "v2's LoRA adapter", "publish": "me/m", "public": True}


def test_autonomous_mode_never_publishes_weights_on_its_own(tmp_path):
    from opentrain.kernel.permission import PermissionRejected

    project, sid = _project(tmp_path)
    project.store.update("session", sid, {"metadata": {"autonomous": True, "unattended": True}})
    plan.set_plan(project, sid, "r", [{"kind": "train", "label": "SFT", "estimate_usd": 1.0,
                                       "approves": ["publish public me/model"]}])
    plan.approve(project, sid, by="autonomous")  # the plan approved itself: it does not cover going public
    assert not plan.covers(project, sid, "upload", {"publish": "me/model", "public": True})["ok"]
    agent = SimpleNamespace(name="train", permissions=[{"action": "*", "resource": "*", "effect": "allow"}])
    ctx = SimpleNamespace(session_id=sid, agent=agent, message_id="m", call_id="c", plan_step=None)
    with pytest.raises(PermissionRejected, match="even in autonomous mode"):
        asyncio.run(Permissions(project).assert_allowed(ctx, "upload", ["me/model (PUBLIC)"], metadata=
                                                        {"publish": "me/model", "public": True}))
    plan.approve(project, sid, by="person")  # no-op once approved: the record keeps who approved it


def test_each_approved_proposal_keeps_its_own_grant(tmp_path):
    from opentrain.kernel.proposals import Proposals

    project, sid = _project(tmp_path)
    props = Proposals(project)
    project.services["proposals"] = props
    props.grant(sid, ["spend", "job.start"], 1.0, source="prp_aaaaaa111111", kinds=["eval"])
    props.grant(sid, ["spend", "job.start"], 2.0, source="prp_bbbbbb222222", kinds=["train"])
    assert plan.require(project, sid, "eval") == "p111111"
    assert plan.require(project, sid, "train") == "p222222"  # the first approval was not replaced
    assert props.granted(sid, "spend", {"usd": 2.5})  # fits the second
    again = Proposals(project)  # a restart keeps both
    assert len(again.live(sid)) == 2


def test_which_eval_step_a_job_takes_is_structural_not_its_label(tmp_path):
    project, sid = _project(tmp_path)
    _approved(project, sid, [{"kind": "eval", "label": "Score Qwen before training", "estimate_usd": 1.0},
                             {"kind": "train", "label": "SFT", "estimate_usd": 2.0},
                             {"kind": "eval", "label": "Compare with the base", "estimate_usd": 1.0}])
    steps = plan.show(project, sid)["steps"]
    assert [s.get("about") for s in steps] == ["base", None, "version"]
    assert plan.require(project, sid, "eval", about="base") == "s1"
    assert plan.require(project, sid, "eval", about="version") == "s3"


def test_a_free_dataset_eval_completes_its_planned_step(tmp_path):
    project, sid = _project(tmp_path)
    _approved(project, sid, [{"kind": "eval", "label": "Score the base", "estimate_usd": 0.0}])
    assert plan.attach(project, sid, "eval", "base") == "s1"
    assert plan.attach(project, sid, "eval", "version") == ""  # nothing fits: free work needs no step
    job = project.store.create("job", {"session_id": sid, "kind": "eval", "state": "succeeded"})
    plan.link(project, sid, "s1", job["id"])
    assert plan.show(project, sid)["steps"][0]["state"] == "succeeded"
    assert plan.attach(project, sid, "eval", "base") == ""


def test_a_restart_wakes_chats_with_queued_work(tmp_path, monkeypatch):
    from opentrain.kernel.loop import Runner

    project, sid = _project(tmp_path)
    other = project.create_session()["id"]
    project.store.create("inbox", {"session_id": sid, "text": "job ended", "delivery": "queue", "status": "pending",
                                   "synthetic": True, "files": [], "time": {"created": time.time()}})
    project.store.update("session", other, {"status": "busy", "metadata": {"autonomous": True}})
    woken = []
    monkeypatch.setattr(Runner, "wake", lambda self, s: woken.append(s))
    loop = asyncio.new_event_loop()
    try:
        runner = Runner(project, loop)
        loop.run_until_complete(asyncio.wrap_future(runner.resumed, loop=loop))
    finally:
        loop.close()
    assert sorted(woken) == sorted([sid, other])
    told = [i for i in project.store.find("inbox", session_id=other) if i["status"] == "pending"]
    assert told and "restarted" in told[0]["text"]


def test_a_promote_or_a_grader_edit_is_progress(tmp_path):
    from opentrain.kernel.loop import Runner
    from opentrain.kernel.tool import Registry
    from opentrain.kernel.tools import register_all

    project, sid = _project(tmp_path)
    project.services["tools"] = Registry()
    register_all(project)
    r = Runner(project)
    before = r._progress_mark(sid)
    for name in ("dataset_promote", "dataset_edit"):
        project.store.create("part", {"session_id": sid, "message_id": "m", "type": "tool",
                                      "tool": {"name": name, "state": "completed"}})
        assert r._progress_mark(sid) != before
        before = r._progress_mark(sid)
    project.store.create("part", {"session_id": sid, "message_id": "m", "type": "tool",
                                  "tool": {"name": "dataset_show", "state": "completed"}})
    assert r._progress_mark(sid) == before  # a read changes nothing


def _autonomous_sft(tmp_path, **meta):
    project, sid = _project(tmp_path)
    _approved(project, sid, [{"kind": "train", "label": "SFT", "estimate_usd": 5.0}])
    project.store.update("session", sid, {"metadata": {"autonomous": True, **meta}})
    agent = SimpleNamespace(name="train", permissions=[{"action": "*", "resource": "*", "effect": "allow"}])
    ctx = SimpleNamespace(session_id=sid, agent=agent, message_id="m", call_id="c",
                          plan_step=plan.require(project, sid, "train"))
    return project, sid, ctx


def test_autonomous_mode_never_raises_a_step_price_on_its_own(tmp_path):
    from opentrain.kernel import autonomy

    project, sid, ctx = _autonomous_sft(tmp_path)
    perms = project.services["permissions"] = Permissions(project)

    async def run():
        ask = asyncio.ensure_future(perms.assert_allowed(ctx, "spend", ["$500 training"], metadata={"usd": 500.0}))
        for _ in range(50):
            await asyncio.sleep(0)
            if perms.pending(sid):
                break
        card, = perms.pending(sid)
        assert card["metadata"]["person_only"] and "$5.00" in card["metadata"]["why"]
        assert autonomy.settle_waiting(project, sid)["permissions"] == 0  # autonomous mode leaves it to the person
        await asyncio.sleep(0)
        assert not ask.done()  # it waits for the person, not for autonomous mode
        ask.cancel()

    asyncio.run(run())
    assert plan.show(project, sid)["steps"][0]["estimate_usd"] == 5.0  # the plan's price did not move


def test_an_unattended_run_refuses_a_price_over_its_step(tmp_path):
    from opentrain.kernel.permission import PermissionRejected

    project, sid, ctx = _autonomous_sft(tmp_path, unattended=True, auto_approve=["*"])
    with pytest.raises(PermissionRejected, match="nobody is here"):
        asyncio.run(Permissions(project).assert_allowed(ctx, "spend", ["$500"], metadata={"usd": 500.0}))
    asyncio.run(Permissions(project).assert_allowed(ctx, "spend", ["$6"], metadata={"usd": 6.0}))  # within the step
    assert plan.show(project, sid)["steps"][0]["estimate_usd"] == 5.0


def _publish(project, sid, perms=None):
    agent = SimpleNamespace(name="train", permissions=[{"action": "*", "resource": "*", "effect": "allow"}])
    ctx = SimpleNamespace(session_id=sid, agent=agent, message_id="m", call_id="c", plan_step=None)
    return (perms or Permissions(project)).assert_allowed(ctx, "upload", ["me/model (PUBLIC)"],
                                                          metadata={"publish": "me/model", "public": True})


def test_a_plan_approved_in_words_or_a_saved_always_lets_weights_publish(tmp_path):
    project, sid = _project(tmp_path)
    plan.set_plan(project, sid, "r", [{"kind": "train", "label": "SFT", "estimate_usd": 1.0,
                                       "approves": ["publish public me/model"]}])
    m = project.store.create("message", {"session_id": sid, "role": "user", "time": {"created": time.time() + 5}})
    project.store.create("part", {"session_id": sid, "message_id": m["id"], "type": "text", "text": "yes go"})
    assert plan.approve_from_reply(project, sid, "yes go")["approved"]
    assert plan.covers(project, sid, "upload", {"publish": "me/model", "public": True})["ok"]
    project2, sid2 = _project(tmp_path / "b")  # no plan names it, but the person once answered "Always"
    project2.store.create("approval", {"action": "upload", "resource": "me/model (PUBLIC)", "effect": "allow"})
    asyncio.run(asyncio.wait_for(_publish(project2, sid2), 5))


def test_autonomous_mode_asks_the_person_before_publishing_and_never_answers_itself(tmp_path):
    from opentrain.kernel import autonomy

    project, sid = _project(tmp_path)
    project.store.update("session", sid, {"metadata": {"autonomous": True}})
    perms = project.services["permissions"] = Permissions(project)

    async def run():
        ask = asyncio.ensure_future(_publish(project, sid, perms))
        for _ in range(50):
            await asyncio.sleep(0)
            if perms.pending(sid):
                break
        card, = perms.pending(sid)
        assert card["metadata"]["person_only"]
        assert autonomy.settle_waiting(project, sid)["permissions"] == 0
        perms.reply(card["id"], "once")  # the person's yes publishes
        await asyncio.wait_for(ask, 5)

    asyncio.run(run())


def test_a_step_approved_with_no_price_says_what_caps_it_and_its_cost_counts(tmp_path):
    project, sid = _project(tmp_path)
    _approved(project, sid, [{"kind": "train", "label": "SFT", "priced_after": "s0"},
                             {"kind": "eval", "label": "Score SFT", "estimate_usd": 0.5}])
    step = plan.require(project, sid, "train")
    ask = plan.covers(project, sid, "spend", {"usd": None}, step)
    assert not ask["ok"] and "no GPU budget is set, so nothing caps what it spends" in ask["why"]
    (tmp_path / "Trainfile").write_text((tmp_path / "Trainfile").read_text() + "\nbudget $10 a week\n"
                                        if (tmp_path / "Trainfile").exists() else "budget $10 a week\n")
    assert "stops its GPU time" in plan.covers(project, sid, "spend", {"usd": None}, step)["why"]
    plan.reprice(project, sid, step, None)  # the person said yes: an open price
    job = project.store.create("job", {"session_id": sid, "kind": "train", "state": "succeeded", "cost_usd": 50.0})
    plan.link(project, sid, step, job["id"])
    assert plan._counted_spend(plan.show(project, sid)) == 50.0  # what it spent leaves the plan no room
    assert not plan.covers(project, sid, "spend", {"usd": 1.0}, None)["ok"]

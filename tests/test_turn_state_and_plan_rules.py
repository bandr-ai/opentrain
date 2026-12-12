"""The live state line is stored on the message that starts a turn, and a plan carries its goal and the decision
rule of each step."""

from __future__ import annotations

import pytest

from opentrain.kernel.plan import PlanError, set_plan, show
from opentrain.kernel.project import Project
from opentrain.kernel.turn_state import MARK, pin, turn_state


def test_state_line_is_stored_once_on_the_message_that_starts_the_turn(tmp_path):
    p = Project(tmp_path)
    sid = p.store.create("session", {"title": "t"})["id"]
    first = p.store.create("message", {"session_id": sid, "role": "user"})
    pin(p, sid, "[Now: 1]")
    pin(p, sid, "[Now: 2]")  # a turn that started without a new message keeps the line it was given
    assert p.store.get("message", first["id"])["state"] == "[Now: 1]"
    second = p.store.create("message", {"session_id": sid, "role": "synthetic"})
    pin(p, sid, "[Now: 3]")
    assert p.store.get("message", first["id"])["state"] == "[Now: 1]"  # never rewritten: the cache holds
    assert p.store.get("message", second["id"])["state"] == "[Now: 3]"


def test_state_line_reads_the_project(tmp_path):
    p = Project(tmp_path)
    s = p.store.create("session", {"title": "t"})
    line = turn_state(p, s["id"])
    assert line.startswith(MARK) and line.endswith("]") and "UTC" in line


def test_plan_keeps_goal_change_and_each_steps_decision_rule(tmp_path):
    p = Project(tmp_path)
    sid = p.store.create("session", {"title": "t"})["id"]
    rules = [{"if": "beats base outside noise", "next": "promote"}, {"if": "within noise", "next": "mine more tasks"}]
    set_plan(p, sid, "sft", [{"kind": "eval", "label": "Score the base", "estimate_usd": 1},
                             {"kind": "train", "label": "SFT", "estimate_usd": 2, "then": rules}],
             goal="A 4B coding model for my repos, judged on my sealed tasks.", change="first plan")
    plan = show(p, sid)
    assert plan["goal"].startswith("A 4B coding model") and plan["change"] == "first plan"
    assert plan["steps"][1]["then"] == rules and plan["steps"][0]["then"] == []
    set_plan(p, sid, "sft", [{"kind": "train", "label": "SFT"}])
    assert show(p, sid)["goal"].startswith("A 4B coding model")  # a revision without a goal keeps it
    with pytest.raises(PlanError, match="then"):
        set_plan(p, sid, "sft", [{"kind": "train", "label": "SFT", "then": [{"if": "x"}]}])


def test_plan_keeps_its_choice_and_what_is_unresolved_per_revision(tmp_path):
    p = Project(tmp_path)
    sid = p.store.create("session", {"title": "t"})["id"]
    choice = {"alternative": "GEPA prompt first: cheaper, but the person named SFT", "requested": True,
              "revisit_if": "the base already passes 80%"}
    set_plan(p, sid, "sft", [{"kind": "eval", "label": "Score the base", "estimate_usd": 1},
                             {"kind": "train", "label": "SFT on H100", "estimate_usd": 3,
                              "choice": {"alternative": "L40S: $1 cheaper, misses the 40 min deadline"}}],
             goal="SFT a 4B model on my tickets.", choice=choice, unresolved=["whether 9 rows need hidden context"])
    plan = show(p, sid)
    assert plan["choice"] == choice and plan["unresolved"] == ["whether 9 rows need hidden context"]
    assert plan["steps"][1]["choice"] == {"alternative": "L40S: $1 cheaper, misses the 40 min deadline"}
    assert "choice" not in plan["steps"][0]
    from opentrain.app import artifacts
    from opentrain.kernel.plan import approve, choice_lines

    lines = choice_lines(p.store.find("plan", session_id=sid)[0])
    assert lines[0].startswith("Asked for by the person") and any(x.startswith("Revisit if:") for x in lines)
    assert any(x.startswith("SFT on H100: instead: L40S") for x in lines) and lines[-1].startswith("Unresolved:")
    approve(p, sid)
    plan = show(p, sid)
    assert plan["approvals"][0]["choice"] == choice  # the reason as approved is kept with the approval
    page = artifacts.latest(p.state, plan["artifact_id"])
    assert "Revisit if: the base already passes 80%" in page["blocks"][0]["text"]
    set_plan(p, sid, "sft", [{"kind": "train", "label": "SFT"}])
    plan = show(p, sid)
    assert plan["choice"] == {} and plan["unresolved"] == []  # a choice belongs to the revision that made it
    assert plan["approvals"][0]["choice"] == choice  # and the earlier reason is never rewritten


def test_plan_choice_is_checked_lightly(tmp_path):
    p = Project(tmp_path)
    sid = p.store.create("session", {"title": "t"})["id"]
    step = [{"kind": "train", "label": "SFT"}]
    with pytest.raises(PlanError, match="choice"):
        set_plan(p, sid, "sft", step, choice={"why": "x"})
    with pytest.raises(PlanError, match="requested"):
        set_plan(p, sid, "sft", step, choice={"requested": "yes"})
    with pytest.raises(PlanError, match="step 1: choice"):
        set_plan(p, sid, "sft", [{**step[0], "choice": "L40S"}])
    with pytest.raises(PlanError, match="unresolved"):
        set_plan(p, sid, "sft", step, unresolved=["a"] * 6)
    set_plan(p, sid, "sft", step, choice={"alternative": "  ", "requested": False})
    assert show(p, sid)["choice"] == {"requested": False}  # blank parts are left out

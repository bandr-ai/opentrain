"""The live state line rides on the turn's first user message, and a plan carries its goal and the decision
rule of each step."""

from __future__ import annotations

import pytest

from opentrain.kernel.plan import PlanError, set_plan, show
from opentrain.kernel.project import Project
from opentrain.kernel.turn_state import MARK, turn_state, user_turns, with_turn_state


def _user(text):
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def test_state_line_is_added_to_a_copy_and_stays_on_the_turns_message():
    history = [_user("first"), {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}, _user("go")]
    at = user_turns(history)
    out = with_turn_state(history, "[Now: x]", at)
    assert out[-1]["content"][-1]["text"] == "[Now: x]" and history[-1]["content"] == [{"type": "text", "text": "go"}]
    steered = [*history, _user("also this")]  # the person writes mid-turn: the line does not move
    out = with_turn_state(steered, "[Now: x]", at)
    assert out[2]["content"][-1]["text"] == "[Now: x]" and out[3] == _user("also this")
    assert with_turn_state(history[:1], "[Now: x]", 5)[0]["content"][-1]["text"] == "[Now: x]"  # compacted
    assert with_turn_state(history, "", at) is history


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

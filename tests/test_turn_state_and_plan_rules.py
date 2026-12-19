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


def test_state_line_counts_running_jobs_past_the_five_it_names(tmp_path):
    from types import SimpleNamespace

    p = Project(tmp_path)
    sid = p.store.create("session", {"title": "t"})["id"]
    jobs = [{"id": f"job_{i}", "title": f"run {i}", "time": {}} for i in range(7)]
    p.services["jobs"] = SimpleNamespace(list=lambda s, active=False: jobs)
    line = turn_state(p, sid)
    assert "run 4" in line and "run 5" not in line and "and 2 more" in line  # none dropped without a count
    jobs[5:] = []
    assert "more" not in turn_state(p, sid)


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


def test_a_rule_written_as_one_sentence_is_kept_not_refused(tmp_path):
    """Agents wrote `then` as a sentence in 4 of 41 real plan sets and were refused; the plan keeps it as said."""
    p = Project(tmp_path)
    sid = p.store.create("session", {"title": "t"})["id"]
    said = "Beats base beyond chance: offer to ship. Within noise or worse: eval doctor, one change."
    set_plan(p, sid, "sft", [{"kind": "train", "label": "SFT", "estimate_usd": 2, "then": said}])
    assert show(p, sid)["steps"][0]["then"] == [{"if": "when it ends", "next": said}]

"""Research leads without holding training back, and an early end sees what it leaves.

A run waited 80 minutes on a second research round with its training ready: the recipe now files after the
first round and the lead's follow-ups revise it later. Runs ended with research's options untried and money
left: `plan end` still ends the run, and its answer lists both as facts."""

from __future__ import annotations

import asyncio
import types

import pytest
from test_recipe_design import _filing
from test_worklist import RECIPE, _project

from opentrain.kernel import worklist

pytestmark = pytest.mark.no_recipe


def _fake_team(ctx, reviews):
    """A lead whose reviews are ``reviews`` in order, and researchers that find nothing."""
    seen, left = [], list(reviews)

    async def fake(c, agent, text, description="", session_id=None):
        seen.append((agent, description, text))
        meta = {"research_plan": [{"question": "q1", "goal": "g"}], "research_found": {"findings": []}}
        if description.startswith("recipe: research review"):
            meta["research_review"] = left.pop(0)
        sid = ctx.project.store.create("session", {"title": agent, "metadata": meta})["id"]
        return types.SimpleNamespace(metadata={"session_id": sid}, output="")

    return fake, seen


def _research(ctx, monkeypatch, reviews):
    from opentrain.kernel.tools import general
    from opentrain.kernel.tools import recipe_design as RD

    fake, seen = _fake_team(ctx, reviews)

    async def no_search(*a, **k):
        return []

    monkeypatch.setattr(general, "_subagent", fake)
    monkeypatch.setattr(RD, "first_search", no_search)
    return RD, seen, asyncio.run(RD.research(ctx, ctx.session_id, [], {}, ["Improve the model."]))


def test_the_recipe_files_from_the_first_round_and_follow_ups_run_after(tmp_path, monkeypatch):
    ctx = _filing(tmp_path)
    ask = {"question": "which mix", "known": "k", "missing": "m", "affects": "the data"}
    RD, seen, (lines, later) = _research(ctx, monkeypatch, [
        {"follow_ups": [ask], "summary": "first look"}, {"follow_ups": [], "summary": "settled"}])
    assert later is not None and any("first look" in x for x in lines)
    first = [d for _, d, _ in seen]
    assert first.count("recipe: research review 1") == 1 and "recipe: research review 2" not in first
    assert not any(d.startswith("recipe: research 2.") for d in first)  # no follow-up ran before the recipe
    review_brief = next(t for _, d, t in seen if d == "recipe: research review 1")
    assert "follow-ups run after" in review_brief
    more = asyncio.run(later(ctx))
    after = [d for _, d, _ in seen]
    assert "recipe: research 2.1" in after and "recipe: research review 2" in after
    assert any("settled" in x for x in more)


def test_no_follow_ups_means_nothing_runs_later(tmp_path, monkeypatch):
    ctx = _filing(tmp_path)
    _, _, (lines, later) = _research(ctx, monkeypatch, [{"follow_ups": [], "summary": "done"}])
    assert later is None and any("done" in x for x in lines)


def test_follow_ups_report_their_findings_and_never_file_over_the_recipe(tmp_path, monkeypatch):
    """The run may already train on the first recipe: a filing would replace its recipe, work list and model, so
    the follow-ups only report, and the agent running the work decides."""
    from opentrain.kernel.tools import general
    from opentrain.kernel.tools import recipe_design as RD

    ctx = _filing(tmp_path)
    called = []

    async def any_agent(*a, **k):
        called.append(a)
        raise AssertionError("no recipe agent runs for follow-ups")

    async def later(c):
        return ["ToolACE parsed from the original release beats the pre-parsed copy."]

    monkeypatch.setattr(general, "_subagent", any_agent)
    out = asyncio.run(RD.follow_up(ctx, later))
    assert "unchanged" in out.output and "pre-parsed copy" in out.output
    assert "say what and why" not in out.output  # what to do with the findings is the agent's call
    assert not called and not (RD._meta(ctx, ctx.session_id).get("recipe_design"))


def test_follow_up_research_is_not_a_design_already_running(tmp_path):
    """A new `recipe design` while follow-ups run is a new design, not "already running"."""
    from opentrain.kernel.tools import recipe_design as RD

    ctx = _filing(tmp_path)
    jobs = types.SimpleNamespace(list=lambda chat, active=True: [{"id": "job_f", "research_follow_up": True}])
    ctx.project.services["jobs"] = jobs
    assert RD._running_design(ctx, ctx.session_id) is None


def test_plan_end_ends_the_run_and_lists_what_research_proposed_that_has_no_outcome(tmp_path):
    from opentrain.kernel.tools.train import what_is_left

    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    left = what_is_left(p, "ses_a")
    titles = " ".join(left["not_tried"])
    assert "org/other" in titles and "Main plan" in titles
    assert SHIP not in titles  # the ship step is the delivery, not an idea left untried
    out = worklist.end(p, "ses_a", "nothing left worth running")
    assert out["reason"] == "nothing left worth running" and worklist.ended(p, "ses_a")


SHIP = worklist.SHIP_TITLE


def test_an_end_with_no_work_list_still_ends_and_lists_nothing(tmp_path):
    from opentrain.kernel.tools.train import what_is_left

    p = _project(tmp_path)
    assert "not_tried" not in what_is_left(p, "ses_a")
    assert worklist.end(p, "ses_a", "the base already meets their bar")["reason"]


def test_the_long_list_of_leads_goes_to_the_lead_and_not_to_every_researcher(tmp_path, monkeypatch):
    from opentrain.kernel.tools import general
    from opentrain.kernel.tools import recipe_design as RD

    ctx = _filing(tmp_path)
    fake, seen = _fake_team(ctx, [{"follow_ups": [], "summary": "done"}])

    async def found(*a, **k):
        return ["What a first search found:", "- First (https://a.example/1)", RD.MORE_LEADS, "- github: a clone"]

    monkeypatch.setattr(general, "_subagent", fake)
    monkeypatch.setattr(RD, "first_search", found)
    asyncio.run(RD.research(ctx, ctx.session_id, [], {}, ["Improve the model."]))
    text = {d: t for _, d, t in seen}
    assert "- github: a clone" in text["recipe: research plan"]
    assert "https://a.example/1" in text["recipe: research 1.1"] and "a clone" not in text["recipe: research 1.1"]

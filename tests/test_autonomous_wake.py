"""After the plan's steps are done, an autonomous run is woken while improvement work is open and there is room:
what the wake-up says, when it goes on, and what ends it."""

from __future__ import annotations

import json

import pytest
from test_autonomous import AUTO, STEP, _session, _synthetic
from test_engine_loop import _run
from test_engine_loop import _tools as _register

from opentrain.kernel import autonomy, worklist


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))


RECIPE = {"id": "r", "training": {"method": "sft"}, "options": [{"choice": "data", "values": ["a", "b"]}]}
def _ship(p, sid):
    """The ship step the work list adds to every recipe (kind ``final``)."""
    return next(i for i in worklist.record(p, sid)["items"] if i.get("kind") == "final")


def _done_plan(live, name, turns, shipped=False, done=None):
    """A chat whose approved plan has every step dropped, with a work list; its ship step is open unless
    ``shipped`` (then it is skipped with a sentence, so only the other items are open)."""
    from opentrain.kernel.plan import approve, set_plan

    c, s = _session(live, name, turns, **AUTO)
    p, _ = _register(live, live.proj)
    plan = set_plan(p, s["id"], "sft", [STEP], **({"brief": {"done": done}} if done else {}))
    approve(p, s["id"], skip=[st["id"] for st in plan["steps"]])
    worklist.build(p, s["id"], RECIPE)
    if shipped:
        worklist.update(p, s["id"], _ship(p, s["id"])["id"], "not_run", reason="the pilot is the final model here")
    return c, s, p


def _room(monkeypatch, limit=None, left=None, spent=2.75):
    monkeypatch.setattr(worklist, "room", lambda project, sid: {
        "usd_limit": limit, "usd_left": left, "spent": spent, "seconds_left": None, "seconds_total": None})


def test_the_wake_up_leads_with_spend_and_room_then_the_ship_step_and_the_next_things_to_try(live, monkeypatch):
    _room(monkeypatch, limit=15.0, left=12.25)
    c, s, p = _done_plan(live, "w1", [["Trained the pick; done."]] * 6)
    _run(c, s["id"], "go")
    said = _synthetic(c, s["id"])
    assert said and said[0].startswith("Not finished: $2.75 spent, $12.25 of the $15.00 limit left.")
    first = said[0]
    ship = _ship(p, s["id"])["id"]
    assert first.index(f"Ship step open: {ship}") < first.index("Next to try:") and "w2 Try data: b" in first
    assert "record why" not in first.lower() and "lean toward" not in first.lower()


def test_with_a_limit_it_keeps_waking_while_there_is_room_and_hands_over_when_there_is_none(live, monkeypatch):
    _room(monkeypatch, limit=15.0, left=12.25)
    turns = [["Trained."], [{"tool": "echo", "input": {"text": "pilot"}}], ["Piloted."],
             [{"tool": "echo", "input": {"text": "more"}}], ["Done."], ["Done."], ["unused"]]
    c, s, _ = _done_plan(live, "w2", turns, shipped=True)
    _run(c, s["id"], "go")
    # work between wake-ups keeps it going; two in a row answered with words only end it
    assert len(_synthetic(c, s["id"])) == 4

    _room(monkeypatch, limit=15.0, left=0.5)
    c, s, p = _done_plan(live, "w3", [["Trained."]] * 4, shipped=True)
    _run(c, s["id"], "go")
    assert _synthetic(c, s["id"]) == []
    assert "budget is nearly spent" in worklist.record(p, s["id"])["handed_over"]["label"]


def test_with_no_limit_a_flat_last_step_ends_it_but_leaves_the_ship_step(live, monkeypatch):
    _room(monkeypatch)
    flat = {"gain": 0.004, "beyond": False, "interval": (-0.02, 0.03), "level": 0.9, "dataset": "qa",
            "eval": "eval_2", "against": "eval_1"}
    monkeypatch.setattr(autonomy, "last_gain", lambda project, sid: flat)
    c, s, _ = _done_plan(live, "w4", [["Trained."]] * 4, shipped=True)
    _run(c, s["id"], "go")
    assert _synthetic(c, s["id"]) == []  # nothing gained beyond noise: the next things to try do not keep it going

    c, s, p = _done_plan(live, "w5", [["Trained."]] * 4)
    _run(c, s["id"], "go")
    said = _synthetic(c, s["id"])
    assert said and "no spend limit; the last step gained +0.004 on qa (within noise)" in said[0]
    assert f"Ship step open: {_ship(p, s['id'])['id']}" in said[0] and "Next to try" not in said[0]


def test_saying_nothing_worth_trying_remains_or_the_person_saying_stop_ends_it(live, monkeypatch):
    _room(monkeypatch)
    c, s, _ = _done_plan(live, "w6", [["Trained."], ["Nothing worth trying remains: three sizes scored the same."],
                                      ["unused"]])
    _run(c, s["id"], "go")
    assert len(_synthetic(c, s["id"])) == 1

    c, s, _ = _done_plan(live, "w7", [["Trained."]] * 4)
    _run(c, s["id"], "ok, stop now")
    assert _synthetic(c, s["id"]) == []


def test_the_agents_own_rule_unmet_is_sent_back_with_the_room_left(live, monkeypatch):
    _room(monkeypatch, limit=15.0, left=10.0)
    c, s, p = _done_plan(live, "w8", [["Trained."]] * 4, done="at least 80% on the test")
    rec = worklist.record(p, s["id"])  # every item has an outcome: only the rule keeps it going
    p.store.update("work", rec["id"], {"items": [{**i, "status": "not_run"} for i in rec["items"]]})
    d = p.state / "evals"
    d.mkdir(parents=True, exist_ok=True)
    (d / "eval_1.json").write_text(json.dumps({"id": "eval_1", "dataset": "qa", "target": "m", "split": "heldout",
                                               "session_id": s["id"], "summary": {"mean_score": 0.71}, "rows": []}))
    _run(c, s["id"], "go")
    said = _synthetic(c, s["id"])
    assert said and "Your own rule isn't met: at least 80% on the test (recorded best 0.710 against 0.800" in said[0]
    assert "missed by the record" in autonomy.targets(p, s["id"])


def test_a_rule_that_names_no_score_is_not_read_as_one(live):
    from opentrain.kernel.plan import set_plan

    c, s = _session(live, "w10", [["x"]], **AUTO)
    p, _ = _register(live, live.proj)
    set_plan(p, s["id"], "sft", [STEP], brief={"done": "under 50 ms per call, over 2 GB fine"})
    assert autonomy.target_check(p, s["id"]) is None


def test_the_work_nudge_text_names_items_and_next_once():
    items = [{"id": "w2", "kind": "option", "title": "Try lr: 1e-4"},
             {"id": "w9", "kind": "final", "title": "Ship step: train the winner on all the data"}]
    text = autonomy.work_nudge(items, "$1.00 spent, no spend limit", buys="$9 buys ~20 runs.",
                               next_up=[{"title": "Try lr: 1e-4"}, {"title": "Bigger model"}])
    assert text.startswith("Not finished: $1.00 spent, no spend limit. $9 buys ~20 runs. Ship step open: w9")
    assert text.count("Try lr: 1e-4") == 1 and "Bigger model" in text


def test_the_final_reports_scores_carry_the_recorded_interval(monkeypatch):
    from opentrain.evals import datasets, frozen

    rows = lambda scores: [{"id": f"r{i}", "score": x} for i, x in enumerate(scores)]  # noqa: E731
    recs = {"e_pick": {"id": "e_pick", "rows": rows([1] * 18 + [0] * 2)},
            "e_base": {"id": "e_base", "rows": rows([1] * 8 + [0] * 12)}}
    monkeypatch.setattr(frozen, "report", lambda state, sid: {"tests": [{"id": "t1", "final": {
        "scored": True, "pick": "v2", "scores": {"v2": {"eval": "e_pick", "mean_score": 0.9},
                                                  "base": {"eval": "e_base", "mean_score": 0.4}}}}]})
    monkeypatch.setattr(frozen, "report_line", lambda state, sid: "t1: v2 (pick) 0.900; base 0.400")
    monkeypatch.setattr(datasets, "get", lambda state, eid: recs[eid])
    project = type("P", (), {"state": None})()
    line = autonomy.scores(project, "s")
    assert "v2 vs base on t1: +0.500 (90% interval" in line and "beyond noise" in line
    assert "a gain you call real goes with its interval" in line

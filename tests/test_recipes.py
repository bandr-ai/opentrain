"""Each chat is a run with its own data recipe and training recipe; pages live in the chat's tabs."""

from __future__ import annotations

from opentrain.app import artifacts as art
from opentrain.kernel.project import Project
from opentrain.recipes import recipe as recipes


def _chat(tmp_path):
    p = Project(tmp_path)
    return p, p.store.create("session", {"title": "run"})["id"], p.store.create("session", {"title": "other"})["id"]


def test_intent_and_what_was_used_sit_side_by_side_per_chat(tmp_path):
    p, a, b = _chat(tmp_path)
    recipes.intend(p, a, "data", {"name": "shortest passes", "why": "teach the short way", "aim": 200})
    recipes.used(p, a, "data", {"examples": 203, "from_traces": 176})
    recipes.intend(p, a, "training", {"name": "SFT then keep-what-passes", "method": "sft"})
    r = recipes.get(p, a)
    assert r["data"]["name"] == "shortest passes" and r["data"]["used"]["examples"] == 203
    assert r["training"]["method"] == "sft" and [h["by"] for h in r["history"]] == ["agent", "tool", "agent"]
    assert recipes.get(p, b) == {"data": {}, "training": {}, "history": []}  # another chat, another run


def test_a_subagent_writes_its_parents_recipes(tmp_path):
    p, a, _ = _chat(tmp_path)
    child = p.store.create("session", {"title": "helper", "parent_id": a})["id"]
    recipes.used(p, child, "training", {"method": "sft", "epochs": 1})
    assert recipes.get(p, a)["training"]["used"]["epochs"] == 1


def test_recording_what_was_used_never_breaks_the_tool(tmp_path):
    p, _, _ = _chat(tmp_path)
    recipes.used(p, "ses_gone", "data", {"examples": 1})  # no such chat: nothing recorded, nothing raised
    recipes.used(p, None, "data", {"examples": 1})


def test_a_page_with_a_tab_updates_in_place_per_chat(tmp_path):
    state = tmp_path / ".opentrain"
    blocks = [{"type": "text", "text": "x"}]
    one = art.save(state, kind="data_view", title="Data", blocks=blocks, session_id="ses_a", tab="data")
    two = art.save(state, kind="data_view", title="Data, rebuilt", blocks=blocks, session_id="ses_a", tab="data")
    assert two["id"] == one["id"] and two["version"] == 2 and two["tab"] == "data"
    other = art.save(state, kind="data_view", title="Data", blocks=blocks, session_id="ses_b", tab="data")
    assert other["id"] != one["id"]  # another chat keeps its own
    loose = art.save(state, kind="data_view", title="Loose", blocks=blocks, session_id="ses_a")
    assert loose["id"] == one["id"] and loose["tab"] == "data"  # no tab given: the kind's tab, same page
    assert {a["id"]: a.get("tab") for a in art.list_all(state)}[one["id"]] == "data"
    import pytest

    with pytest.raises(art.ArtifactError, match="tab is one of"):
        art.save(state, kind="data_view", title="x", blocks=blocks, session_id="ses_a", tab="elsewhere")


def test_a_message_typed_in_the_chat_answers_the_open_decision_on_its_pages(tmp_path):
    from opentrain.app import artifacts as art

    state = tmp_path / ".opentrain"
    blocks = [{"type": "text", "text": "x"}]
    ask = {"question": "Run Grok on the hard tasks?", "options": ["Go", "Not yet"],
           "approves": {"needs": ["spend"], "cost_usd": 5}}
    mine = art.save(state, kind="run_plan", title="Plan", blocks=blocks, session_id="ses_a", decision=ask)
    theirs = art.save(state, kind="run_plan", title="Plan", blocks=blocks, session_id="ses_b", decision=ask)
    assert art.answer_in_words(state, "ses_a", "how's it going?") == []  # a question answers nothing
    assert art.answer_in_words(state, "ses_a", "what is running") == []
    assert art.answer_in_words(state, "ses_a", "not until the key works") == [mine["id"]]
    d = art.get(state, mine["id"])["decision"]
    assert d["chosen"] == art.IN_WORDS and d["note"] == "not until the key works"
    assert art.approval(art.get(state, mine["id"])) is None  # their words approve nothing
    assert not art.get(state, theirs["id"])["decision"].get("chosen")
    assert art.answer_in_words(state, "ses_a", "again") == []

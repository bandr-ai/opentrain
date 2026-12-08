"""Each chat is a run: its own training set and pages; shared tasks and history stay shared."""

from __future__ import annotations

from types import SimpleNamespace

from opentrain.app import artifacts
from opentrain.kernel.runspace import forget_run, training_set
from opentrain.kernel.tools import artifacts as page_tools


def test_two_chats_build_separate_training_sets(tmp_path):
    a, _ = training_set(tmp_path, "run-a")
    b, _ = training_set(tmp_path, "run-b")
    assert a != b and a.parent.name == "run-a" and b.parent.name == "run-b"
    assert training_set(tmp_path, None)[0] == tmp_path / "data" / "train.jsonl"  # the command line, as before


def _ctx(state, sid):
    sessions = {"ses_a": {"id": "ses_a"}, "ses_b": {"id": "ses_b"}}
    return SimpleNamespace(session_id=sid, project=SimpleNamespace(state=state, session=lambda s: sessions.get(s)))


def _plan(state, sid):
    return artifacts.save(state, kind="recipe_plan", title="Plan", blocks=[{"type": "text", "text": "x"}],
                          decision={"question": "Run this plan?", "options": ["Run it", "Not now"]}, session_id=sid)


def test_a_decision_in_one_chat_never_approves_another(tmp_path, monkeypatch):
    monkeypatch.setattr(page_tools, "_state", lambda ctx: ctx.project.state)
    plan = _plan(tmp_path, "ses_a")
    artifacts.decide(tmp_path, plan["id"], "Run it")
    seen = page_tools.artifact_show(_ctx(tmp_path, "ses_b"), plan["id"])
    assert seen["decided"] is None and "another chat" in seen["note"]
    assert page_tools.artifact_show(_ctx(tmp_path, "ses_a"), plan["id"])["decided"]["chosen"] == "Run it"
    assert [a["id"] for a in page_tools.artifacts_list(_ctx(tmp_path, "ses_b"))["artifacts"]] == []
    # writing to another chat's page id makes this chat its own page instead
    mine = artifacts.save(tmp_path, kind="recipe_plan", title="Mine", blocks=[{"type": "text", "text": "y"}],
                          id=plan["id"], session_id="ses_b")
    assert mine["id"] != plan["id"] and artifacts.latest(tmp_path, plan["id"])["title"] == "Plan"


def test_deleting_a_chat_removes_its_pages_and_drafts_only(tmp_path):
    _plan(tmp_path, "ses_a")
    card = artifacts.save(tmp_path, kind="data_card", title="Data", blocks=[{"type": "text", "text": "z"}])
    data, _ = training_set(tmp_path, "run-a")
    data.parent.mkdir(parents=True)
    data.write_text("{}\n")
    gone = forget_run(tmp_path, "run-a", "ses_a")
    assert gone == {"pages": 1, "drafts": 1} and not data.parent.exists()
    assert [a["id"] for a in artifacts.list_all(tmp_path)] == [card["id"]]

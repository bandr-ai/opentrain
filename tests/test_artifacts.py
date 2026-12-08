"""Artifacts: versioned pages of blocks; a few ask the person one decision; two built from the project's data."""

from __future__ import annotations

import json

import pytest

from opentrain.app import artifacts as A


def test_an_artifact_is_versioned_and_decided(tmp_path):
    a = A.save(tmp_path, kind="recipe_plan", title="Plan", blocks=[{"type": "text", "text": "SFT then RL"}, {"type": "stats", "items": [{"label": "tasks", "value": 6}]}],
               decision={"question": "Run it?", "options": ["Run", "Change it"]})
    assert a["id"] == "recipe-plan-1" and a["version"] == 1
    b = A.save(tmp_path, kind="recipe_plan", id=a["id"], title="Plan v2", blocks=[{"type": "text", "text": "SFT only"}, {"type": "stats", "items": [{"label": "tasks", "value": 6}]}],
               decision={"question": "Run it?", "options": ["Run", "Change it"]})
    assert b["version"] == 2 and A.get(tmp_path, a["id"], 1)["title"] == "Plan"
    d = A.decide(tmp_path, a["id"], "Run", "go")
    assert d["decision"]["chosen"] == "Run" and A.get(tmp_path, a["id"])["decision"]["note"] == "go"
    with pytest.raises(A.ArtifactError, match="choose one of"):
        A.decide(tmp_path, a["id"], "Maybe")
    assert [x["id"] for x in A.list_all(tmp_path)] == ["recipe-plan-1"]


def test_any_new_kind_works_and_bad_input_says_why(tmp_path):
    a = A.save(tmp_path, kind="data_fix", title="Drop the AWS sessions?",
               blocks=[{"type": "list", "items": ["12 sessions"]}, {"type": "stats", "items": [{"label": "tasks", "value": 6}]}])
    assert a["kind"] == "data_fix"
    for blocks, msg in (([], "non-empty"), ([{"type": "pie"}], "type must be"), ([{"type": "table"}], "needs")):
        with pytest.raises(A.ArtifactError, match=msg):
            A.save(tmp_path, kind="x", title="t", blocks=blocks)
    with pytest.raises(A.ArtifactError, match="no artifact"):
        A.save(tmp_path, kind="x", title="t", blocks=[{"type": "text", "text": "x"}, {"type": "stats", "items": [{"label": "tasks", "value": 6}]}], links=["nope"])
    with pytest.raises(A.ArtifactError, match="is a data_fix"):
        A.save(tmp_path, kind="other", id=a["id"], title="t", blocks=[{"type": "text", "text": "x"}, {"type": "stats", "items": [{"label": "tasks", "value": 6}]}])


def _traces(state):
    d = state / "traces"
    d.mkdir(parents=True)
    idx = [{"trace": f"t{i}", "agent": "codex" if i % 2 else "claude-code", "repo": "/r/app" if i < 3 else None,
            "edits": 1 if i < 4 else 0} for i in range(6)]
    call = {"function": {"name": "bash", "arguments": json.dumps({"command": "pytest -q"})}}
    ex = [{"messages": [{"role": "user", "content": f"fix {i}"}, {"role": "assistant", "tool_calls": [call]}],
           "meta": {"outcome": {"ended_well": i != 0, "pushback": i == 0}}} for i in range(4)]
    for name, rows in (("index", idx), ("examples", ex), ("moments", [{"kind": "pushback"}])):
        (d / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_the_data_card_shows_what_is_trained_and_why_some_is_left_out(tmp_path):
    with pytest.raises(A.ArtifactError, match="no traces imported"):
        A.data_card(tmp_path)
    _traces(tmp_path)
    a = A.data_card(tmp_path)
    stats = {i["label"]: i["value"] for i in a["blocks"][0]["items"]}
    assert stats["sessions read"] == 6 and stats["requests to learn from"] == 3
    assert "of 4" in a["blocks"][0]["items"][1]["note"]  # one request ended badly and is left out
    assert a["decision"] is None  # it shows; the agent carries on to building the training set
    assert A.data_card(tmp_path)["version"] == 2  # refreshing keeps one card, versioned


def test_a_plan_draws_as_a_flow(tmp_path):
    flow = {"type": "flow", "steps": [{"label": "Score the base", "cost": "~$0.40", "state": "done"},
                                      {"label": "Train", "time": "20 min"}]}
    a = A.save(tmp_path, kind="plan", title="Plan", blocks=[flow])
    from opentrain.app.artifact_page import page
    html = page(a)
    assert 'class="flow"' in html and "Score the base" in html and "~$0.40" in html
    # words are the agent's call: a text-only page is still a page
    A.save(tmp_path, kind="plan", title="Plan", blocks=[{"type": "text", "text": "word " * 200}])


def test_the_agent_has_the_artifact_tools():
    from opentrain.kernel.tools import artifacts

    names = {t.name for t in artifacts.tools()}
    assert names == {"data_card", "eval_comparison", "artifact_make", "artifacts", "artifact_show"}


def test_the_data_card_sorts_themes_into_training_and_rules(tmp_path):
    _traces(tmp_path)
    (tmp_path / "traces" / "themes.json").write_text(json.dumps([
        {"name": "does more than asked", "count": 7, "trainable": True, "fix": "corrected continuations",
         "evidence": ["t1:0"]},
        {"name": "adds a co-author trailer", "count": 3, "trainable": False, "fix": "a commit rule"}]))
    t = next(b for b in A.data_card(tmp_path)["blocks"] if b.get("title", "").startswith("What went wrong"))
    assert [i["tone"] for i in t["items"]] == ["info", "warn"]  # training fixes the first; a setting the second
    assert "setting" in t["items"][1]["note"]


def test_themes_keep_their_classification_and_count_sessions_not_moments(tmp_path):
    import types

    from opentrain.kernel.tools import coding

    ctx = types.SimpleNamespace(project=types.SimpleNamespace(state=tmp_path))
    coding.themes_set(ctx, [{"name": "trailer", "trainable": False, "evidence": ["t1:0", "t1:2", "t1:5"]},
                            {"name": "scope", "evidence": ["t1:0", "t2:1"]}])
    saved = {t["name"]: t for t in json.loads((tmp_path / "traces" / "themes.json").read_text())}
    assert saved["trailer"]["trainable"] is False and saved["trailer"]["sessions"] == 1
    assert saved["scope"]["trainable"] is True and saved["scope"]["sessions"] == 2


def test_a_chats_page_always_lands_in_one_of_its_tabs_and_updates_in_place(tmp_path):
    from opentrain.app import artifacts as art

    blocks = [{"type": "text", "text": "hi"}]
    a = art.save(tmp_path, kind="eval_summary", title="Scores", blocks=blocks, session_id="s1")
    assert a["tab"] == "metrics"
    b = art.save(tmp_path, kind="eval_summary", title="Scores again", blocks=blocks, session_id="s1")
    assert b["id"] == a["id"] and b["version"] == 2  # same kind, same chat: a new version, not a new page
    assert art.save(tmp_path, kind="data_fix", title="Fix", blocks=blocks, session_id="s1")["tab"] == "data"
    assert art.save(tmp_path, kind="training_story", title="Run", blocks=blocks, session_id="s1")["tab"] == "runs"
    assert art.save(tmp_path, kind="next_steps", title="Next", blocks=blocks, session_id="s1")["tab"] == "live"
    other = art.save(tmp_path, kind="eval_summary", title="Theirs", blocks=blocks, session_id="s2")
    assert other["id"] != a["id"]  # another chat gets its own page
    assert "tab" not in art.save(tmp_path, kind="note", title="Project page", blocks=blocks)

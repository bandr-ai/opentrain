"""Designing the recipe: the recipe agent finds datasets and papers within a budget, then compares them with the
recipes that already exist, files one checked recipe that lands on the Live tab and in the library, cannot spend, and the chat's
data and training recipe come from it."""

from __future__ import annotations

import json

import pytest

from opentrain.kernel.engines.scripted import ScriptedProvider
from opentrain.recipes import design as D
from opentrain.recipes import library as L
from opentrain.recipes import research as R

RECIPE = {
    "goal": "a text to speech model for support calls",
    "kind": "other",
    "base_model": "Qwen/Qwen3.5-4B",
    "datasets": [{"name": "LibriTTS-R", "url": "https://huggingface.co/datasets/mythicinfinity/libritts_r",
                  "license": "cc-by-4.0", "size": "585 hours", "use": "train"},
                 {"name": "support clips", "url": "https://huggingface.co/datasets/example/support",
                  "license": "unknown", "size": "2 hours", "use": "eval"}],
    "data_steps": ["drop clips under 1 second", "trim silence", "mix 70/30 public and own"],
    "training": {"method": "custom", "settings": {"lr": 1e-4, "epochs": 2}, "why": "the paper fine-tuned this way."},
    "how": "fine-tune with the model's own training script through run command",
    "sources": [{"claim": "lr 1e-4, 2 epochs", "url": "https://arxiv.org/abs/2501.00001"}],
    "eval": "held-out support clips: word error rate and a listening score",
    "alternatives": [{"option": "train from scratch", "why_not": "far beyond the budget"}],
    "gaps": "no source measured support-call audio",
}


# ------------------------------------------------------------------ the recipe


def test_a_recipe_ties_every_choice_to_a_source_and_renders_the_same_everywhere():
    r = D.check(RECIPE)
    assert r.method == "custom" and r.id.startswith("a-text-to-speech-model")
    text = D.render(r)
    assert "## Datasets" in text and "[LibriTTS-R](https://" in text and "lr 1e-4, 2 epochs: https://" in text
    assert "**Not confirmed:**" in text
    p = D.page(r)
    assert p["kind"] == "recipe_design" and "2 datasets" in p["summary"]
    assert any(b.get("title") == "Sources" for b in p["blocks"])
    assert D.check(r.public()).id == r.id  # what is saved checks again as the same recipe


@pytest.mark.parametrize("bad, why", [
    ({"datasets": []}, "datasets"),
    ({"datasets": [{**RECIPE["datasets"][0], "url": "libritts"}]}, "url"),
    ({"datasets": [{**RECIPE["datasets"][0], "license": ""}]}, "license"),
    ({"training": {"method": "magic", "why": "x"}}, "training.method"),
    ({"how": ""}, "how"),
    ({"sources": []}, "sources"),
    ({"eval": ""}, "eval"),
])
def test_a_recipe_without_links_sources_or_an_eval_is_refused(bad, why):
    with pytest.raises(D.RecipeError, match=why):
        D.check({**RECIPE, **bad})


def test_a_built_in_method_needs_no_how_and_a_reused_recipe_is_named():
    r = D.check({**RECIPE, "how": "", "training": {"method": "sft", "why": "measured here"},
                 "starts_from": "library:old-1", "sources": [{"claim": "the whole recipe", "url": "library:old-1"}]})
    assert r.method == "sft" and r.starts_from == "library:old-1"
    with pytest.raises(D.RecipeError, match="starts_from"):
        D.check({**RECIPE, "starts_from": "my old one"})


# ------------------------------------------------------------------ existing recipes


def test_measured_runs_moved_with_their_rules():
    assert L.measured("label", "Qwen/Qwen2.5-0.5B-Instruct")["measured"]
    m = L.measured("label", "Qwen/Qwen3.5-4B")
    assert not m["measured"] and any("76%" in n for n in m["nearby"])
    assert not L.measured("coding", "Qwen/Qwen3.5-4B")["measured"]


def test_saved_recipes_are_found_again_for_a_similar_goal():
    r = D.check(RECIPE).public()
    L.save(r)
    have = L.existing("speech model for support calls", "other", "Qwen/Qwen3.5-4B")
    assert [s["id"] for s in have["saved"]] == [r["id"]]
    assert not L.existing("classify invoices into five labels", "label", "Qwen/Qwen3.5-4B")["saved"]


def test_a_scored_run_records_its_gain_against_the_recipe_it_trained_from():
    from opentrain.recipes import ledger

    r = D.check(RECIPE).public()
    L.save(r)
    assert L.existing(RECIPE["goal"], "other", "Qwen/Qwen3.5-4B")["saved"][0]["result"] == "not run yet"
    p = ledger._home_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"at": 1, "design": r["id"], "delta": 0.12, "ci": [0.02, 0.2], "baseline": "base"}) + "\n")
    got = L.existing(RECIPE["goal"], "other", "Qwen/Qwen3.5-4B")["saved"][0]["result"]
    assert got.startswith("+0.120 vs base") and "95% CI" in got


def test_the_page_shows_one_recipe_never_a_menu():
    p = D.page(D.check(RECIPE))
    assert not any(b.get("title") == "Also looked at" for b in p["blocks"])
    assert D.check(RECIPE).public()["alternatives"]  # what lost is kept in the saved recipe


# ------------------------------------------------------------------ the reading budget


def test_budget_warns_then_refuses_and_never_reads_the_same_thing_twice():
    b = R.Budget()
    args = {"paper": "2501.00001", "sections": None}
    assert b.refuse("paper_read", args) is None
    assert b.charge("paper_read", args, 100) == ""
    assert "already read" in b.refuse("paper_read", args)
    notes = [b.charge("research_search", {"queries": [f"q{i}"]}, 10) for i in range(b.MAX_CALLS)]
    assert any("quarter" in n for n in notes) and any("10%" in n for n in notes)
    assert "recipe file" in b.refuse("page_read", {"url": "https://x"})
    assert R.Budget.load({"research_budget": b.dump()}).calls == b.calls


# ------------------------------------------------------------------ the recipe agent end to end


ALLOW = [{"action": "*", "resource": "*", "effect": "allow"}]


def test_recipe_agent_searches_data_and_papers_then_compares_with_existing_and_files_the_chats_recipe(live, monkeypatch):
    from opentrain.data import datasets as dsm

    searched, read, found = [], [], []
    monkeypatch.setattr(R, "search", lambda qs, sources, n, since: searched.append(qs) or
                        {"papers": [{"title": "Fine-tuning TTS", "id": "2501.00001", "tldr": "lr 1e-4."}],
                         "practice": [], "unavailable": []})
    monkeypatch.setattr(R, "read", lambda paper, sections: read.append((paper, sections)) or
                        {"title": "Fine-tuning TTS", "sections": {"method": "lr 1e-4, 2 epochs."}})
    monkeypatch.setattr(dsm, "search_hf", lambda qs, limit, errors=None, **kw: found.append(qs) or [])
    monkeypatch.setattr(dsm, "search_kaggle", lambda qs, limit, **kw: [])
    c = live.client(live.proj)
    ScriptedProvider.register("rd", [
        # the main agent hands the goal over
        [{"tool": "recipe_design", "input": {"goal": RECIPE["goal"]}}],
        # the recipe agent, in its own session
        [{"tool": "recipe_library", "input": {}}],  # existing recipes before any search: refused
        [{"tool": "dataset_search", "input": {"queries": ["tts speech dataset", "call center audio"]}}],
        [{"tool": "research_search", "input": {"queries": ["fine-tune tts small data"]}}],
        [{"tool": "paper_read", "input": {"paper": "2501.00001", "sections": ["method"]}}],
        [{"tool": "paper_read", "input": {"paper": "2501.00001", "sections": ["method"]}}],  # the same read twice
        [{"tool": "recipe_library", "input": {}}],  # now: compare with what exists
        [{"tool": "job_start", "input": {}}],  # a spend tool: not its to use
        [{"tool": "recipe_file", "input": {**RECIPE, "eval": ""}}],  # refused: fix it
        [{"tool": "recipe_file", "input": RECIPE}],
        ["Trains on LibriTTS-R plus support clips, custom fine-tune. Least certain: support-call audio."],
        # back in the main agent
        ["The recipe: LibriTTS-R plus support clips, fine-tuned at lr 1e-4 for 2 epochs."],
    ])
    s = c.post("/api/session", {"model": "scripted/rd", "permissions": ALLOW})
    c.post(f"/api/session/{s['id']}/prompt", {"text": "design the recipe"})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 30})

    parent = [p["tool"] for m in c.get(f"/api/session/{s['id']}/message") for p in m["parts"] if p["type"] == "tool"]
    assert parent[0]["name"] == "recipe_design" and parent[0]["state"] == "completed", parent[0]
    out = json.loads(parent[0]["output"])
    assert out["recipe"]["method"] == "custom" and out["recipe"]["datasets"][0]["name"] == "LibriTTS-R"

    child = next(x for x in c.get("/api/session", children="1") if x.get("parent_id") == s["id"])
    assert child["agent"] == "recipe"
    tools = [p["tool"] for m in c.get(f"/api/session/{child['id']}/message") for p in m["parts"]
             if p["type"] == "tool"]
    by = [(t["name"], t["state"]) for t in tools]
    assert by[0] == ("recipe_library", "error") and "search first" in tools[0]["error"]
    assert by[1:4] == [("dataset_search", "completed"), ("research_search", "completed"),
                       ("paper_read", "completed")], by
    assert by[4] == ("paper_read", "error") and "already read" in tools[4]["error"]
    assert by[5] == ("recipe_library", "completed")
    assert by[6] == ("job_start", "error")
    assert by[7] == ("recipe_file", "error") and "eval" in tools[7]["error"]
    assert by[8] == ("recipe_file", "completed")
    assert len(read) == 1 and searched and found

    brief = c.get(f"/api/session/{child['id']}/message")[0]["parts"][0]["text"]
    assert brief.startswith("Recipe brief") and "Search datasets and papers first" in brief
    assert "library:" not in brief and "Past runs" not in brief  # existing recipes come after the search

    pages = [a for a in c.get("/api/artifacts") if a.get("kind") == "recipe_design"]
    assert len(pages) == 1 and pages[0]["session_id"] == s["id"] and pages[0]["tab"] == "live"
    assert [r["goal"] for r in L.saved()] == [RECIPE["goal"]]  # in the library for the next goal like it

    # the chat's data and training recipe now come from the design
    rec = (c.get(f"/api/session/{s['id']}").get("metadata") or {})["recipes"]
    assert rec["training"]["method"] == "custom" and rec["training"]["design"] == out["recipe"]["id"]
    assert rec["data"]["steps"] == RECIPE["data_steps"]


def test_only_the_recipe_agent_files_a_recipe(live):
    c = live.client(live.proj)
    ScriptedProvider.register("rd2", [[{"tool": "recipe_file", "input": RECIPE}], ["ok"]])
    s = c.post("/api/session", {"model": "scripted/rd2", "permissions": ALLOW})
    c.post(f"/api/session/{s['id']}/prompt", {"text": "go"})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
    t = [p["tool"] for m in c.get(f"/api/session/{s['id']}/message") for p in m["parts"] if p["type"] == "tool"][0]
    assert t["state"] == "error" and "only the recipe agent" in t["error"]


def test_the_recipe_agent_can_only_read_and_file():
    import tempfile
    from pathlib import Path

    from opentrain.kernel.agent import Agents

    class P:
        def __init__(self, d):
            self.directory = d

    a = Agents(P(Path(tempfile.mkdtemp()))).find("recipe")
    assert a is not None and a.subagent and not a.primary and a.steps <= 40
    allowed = {r["action"] for r in a.permissions if r["effect"] == "allow"}
    assert allowed == {"recipe_library", "dataset_search", "dataset_peek", "research_search", "paper_read",
                       "page_read", "recipe_file", "todo"}
    assert {"action": "*", "resource": "*", "effect": "deny"} in a.permissions


def test_only_a_run_with_the_recipes_method_is_credited_to_it():
    from opentrain.kernel.tools.data import design_credit

    planned = {"method": "sft", "design": "tts-support-abc123"}
    assert design_credit(planned, "sft") == "tts-support-abc123"
    assert design_credit(planned, "prompt") is None  # the prompt rung's gain is not the SFT recipe's
    assert design_credit(planned, "rl") is None
    assert design_credit({"method": "sft"}, "sft") is None  # no designed recipe in this chat


def test_every_model_is_credited_to_the_recipe_its_chat_had_when_it_was_made(tmp_path, monkeypatch):
    """However a model was made (a training job, a prompt, an import) and however many recipes the chat designed."""
    import types
    from datetime import UTC, datetime

    from opentrain.kernel.project import Project
    from opentrain.kernel.tools.data import design_of
    from opentrain.recipes import recipe as rc

    p = Project(tmp_path)
    chat = p.store.create("session", {"title": "run"})["id"]
    for at, name, method in [(100.0, "a", "sft"), (300.0, "b", "sft"), (500.0, "c", "prompt")]:  # A failed, then B, C
        monkeypatch.setattr(rc.time, "time", lambda at=at: at)
        rc.intend(p, chat, "training", {"name": name, "method": method, "design": f"recipe-{name}"})
    v = types.SimpleNamespace(created_at=None)

    def job(started, **kw):
        return {"session_id": chat, "time": {"started": started}, **kw}

    assert design_of(p, v, job(200), "sft", None) == "recipe-a"  # trained under A, scored after B was designed
    assert design_of(p, v, job(400), "sft", None) == "recipe-b"
    assert design_of(p, v, job(400), "rl", None) is None  # another method tried in the same chat
    assert design_of(p, v, job(400, smoke=True), "sft", None) is None
    assert design_of(p, v, job(50), "sft", None) is None  # made before any recipe was designed
    made = types.SimpleNamespace(created_at=datetime.fromtimestamp(600, UTC).isoformat())
    assert design_of(p, made, {}, "prompt", chat) == "recipe-c"  # a prompt version: no job, its creation time
    assert design_of(p, made, {}, "sft", chat) is None
    monkeypatch.setattr(rc.time, "time", lambda: 700.0)
    rc.intend(p, chat, "training", {"name": "tts", "method": "custom", "design": "recipe-tts"})
    imported = types.SimpleNamespace(created_at=datetime.fromtimestamp(800, UTC).isoformat())
    assert design_of(p, imported, {}, "custom", chat) == "recipe-tts"  # trained by its own script, then imported

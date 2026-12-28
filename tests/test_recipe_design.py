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
    assert p["kind"] == "recipe_design" and p["title"] == "A text to speech model for support calls"
    assert p["summary"].startswith("Custom training of") and "LibriTTS-R (585 hours)" in p["summary"]
    assert "word error rate" in p["summary"]
    html = "".join(b.get("html", "") for b in p["blocks"])
    assert ">1. Data<" in html and ">2. Training<" in html and ">3. Eval<" in html
    assert "<summary>Sources <span>" in html and "learning rate</dt><dd>1e-4" in html
    assert D.check(r.public()).id == r.id  # what is saved checks again as the same recipe


@pytest.mark.parametrize("bad, why", [
    ({"datasets": []}, "datasets"),
    ({"datasets": [{**RECIPE["datasets"][0], "url": "libritts"}]}, "url"),
    ({"datasets": [{**RECIPE["datasets"][0], "name": ""}]}, "name"),
    ({"training": {"method": "magic", "why": "x"}}, "training.method"),
    ({"how": ""}, "how"),
    ({"sources": []}, "sources"),
    ({"eval": ""}, "eval"),
])
def test_a_recipe_without_links_sources_or_an_eval_is_refused(bad, why):
    with pytest.raises(D.RecipeError, match=why):
        D.check({**RECIPE, **bad})


def test_a_bad_link_is_refused_showing_each_form_as_it_is_written():
    bad = {**RECIPE, "datasets": [{**RECIPE["datasets"][0], "url": "default:the person's sessions"}]}
    with pytest.raises(D.RecipeError) as e:
        D.check(bad)
    said = str(e.value)
    assert "project:<name>" in said and "library:<id>" in said and "https://…" in said
    assert "default:" not in said.split("one of:")[1]  # a dataset is real data: no default: form offered


def test_a_built_in_method_needs_no_how_and_a_reused_recipe_is_named():
    r = D.check({**RECIPE, "how": "", "training": {"method": "sft", "why": "measured here"}, "data_steps": [],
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


def test_the_page_shows_the_recommended_recipe_then_what_else_was_considered():
    r = D.check(RECIPE)
    p = D.page(r)
    folds = p["blocks"][-1]["html"]
    assert "Also considered <span>1</span>" in folds and "train from scratch" in folds and "far beyond the budget" in folds
    assert "## Also considered" in D.render(r)  # the chat's text and the page say the same


def test_a_redesign_is_another_recipe_and_never_inherits_a_result():
    a = D.check(RECIPE)
    b = D.check({**RECIPE, "training": {**RECIPE["training"], "settings": {"lr": 5e-5, "epochs": 2}}})
    c = D.check({**RECIPE, "why_changes_nothing": True, "gaps": "other words, same recipe"})
    assert a.id != b.id and a.id == c.id and a.id.startswith("a-text-to-speech")


def test_built_in_methods_keep_data_steps_as_notes_and_run_the_data_recipe():
    sft = {**RECIPE, "how": "", "training": {"method": "sft", "why": "x"}}
    r = D.check(sft)  # words are not run, and not refused: they show as notes
    assert r.data_steps and "## How the data is made" in D.render(r)
    r = D.check({**sft, "data_steps": [], "data_recipe": {"filters": ["dedup", "min_chars:20"], "mix": {"a": 1}}})
    assert r.data_recipe["filters"] == ["dedup", "min_chars:20"] and "min_chars:20" in D.render(r)
    with pytest.raises(D.RecipeError, match="data_recipe"):
        D.check({**sft, "data_steps": [], "data_recipe": {"filters": ["edits_only"]}})  # a coding filter on a dataset


# ------------------------------------------------------------------ the reads


def test_reads_have_no_limit_and_the_same_read_twice_is_refused():
    b = R.Budget()
    args = {"paper": "2501.00001", "sections": None}
    assert b.refuse("paper_read", args) is None
    assert b.charge("paper_read", args, 100) == ""
    assert "already read" in b.refuse("paper_read", args)
    notes = [b.charge("research_search", {"queries": [f"q{i}"]}, 50_000) for i in range(200)]
    assert not any(notes) and b.refuse("page_read", {"url": "https://x"}) is None  # 200 reads, 10M characters
    assert R.Budget.load({"research_budget": b.dump()}).calls == b.calls


# ------------------------------------------------------------------ the recipe agent end to end


ALLOW = [{"action": "*", "resource": "*", "effect": "allow"}]


def _designed(live, name, args, text, child):
    """A chat whose main agent calls `recipe design` with ``args`` and ends its turn; the design runs as a job
    (``child``: the recipe agent's script) and its report wakes the chat. Returns the chat, the design's job when it
    has ended, and the main agent's recipe_design call."""
    from test_tools import _split, _until

    c = live.client(live.proj)
    sp = _split(name, [[{"tool": "recipe_design", "input": args}], ["started the research"], ["The recipe."]],
                child)
    s = c.post("/api/session", {"model": f"scripted/{name}", "permissions": ALLOW})
    sp.parent_sid = s["id"]
    c.post(f"/api/session/{s['id']}/prompt", {"text": text})
    jobs = live.hub.project(live.proj).services["jobs"]
    job = _until(lambda: next((j for j in jobs.list(s["id"]) if j.get("recipe_design")
                               and j["state"] in ("succeeded", "failed", "cancelled")), None))
    _until(lambda: any(job["id"] in (p.get("text") or "") for m in c.get(f"/api/session/{s['id']}/message")
                       if m["role"] == "synthetic" for p in m["parts"]))  # its report reached the chat
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 30})
    tools = [p["tool"] for m in c.get(f"/api/session/{s['id']}/message") for p in m["parts"] if p["type"] == "tool"]
    return s, job, tools[0]


def test_recipe_agent_searches_compares_and_files_a_recipe_whose_every_source_it_saw(live, monkeypatch):
    from opentrain.data import datasets as dsm

    searched, read, found, peeked = [], [], [], []
    monkeypatch.setattr(R, "search", lambda qs, sources, n, since: searched.append(qs) or
                        {"papers": [{"title": "Fine-tuning TTS", "arxiv": "2501.00001", "tldr": "lr 1e-4."}],
                         "practice": [], "unavailable": []})
    monkeypatch.setattr(R, "read", lambda paper, sections: read.append((paper, sections)) or
                        {"title": "Fine-tuning TTS", "sections": {"method": "lr 1e-4, 2 epochs."}})
    monkeypatch.setattr(dsm, "search_hf", lambda qs, limit, errors=None, **kw: found.append(qs) or [])
    monkeypatch.setattr(dsm, "search_kaggle", lambda qs, limit, **kw: [])
    monkeypatch.setattr(dsm, "peek_hf", lambda hf, **kw: peeked.append(hf) or {"id": hf, "license": "cc-by-4.0"})
    made_up = {**RECIPE, "sources": [*RECIPE["sources"], {"claim": "warmup 10%", "url": "https://blog.example/tts"}]}
    c = live.client(live.proj)
    s, job, parent = _designed(live, "rd", {"goal": RECIPE["goal"], "asked_for": ["design the recipe"]}, "design the recipe", [
        # the recipe agent, in its own session
        [{"tool": "recipe_library", "input": {}}],  # what exists: open whenever it helps
        [{"tool": "dataset_search", "input": {"queries": ["tts speech dataset", "call center audio"]}}],
        [{"tool": "dataset_peek", "input": {"hf": "mythicinfinity/libritts_r"}}],
        [{"tool": "dataset_peek", "input": {"hf": "example/support"}}],
        [{"tool": "research_search", "input": {"queries": ["fine-tune tts small data"]}}],
        [{"tool": "paper_read", "input": {"paper": "2501.00001", "sections": ["method"]}}],
        [{"tool": "paper_read", "input": {"paper": "2501.00001", "sections": ["method"]}}],  # the same read twice
        [{"tool": "job_start", "input": {}}],  # a spend tool: not its to use
        [{"tool": "recipe_file", "input": {**RECIPE, "eval": ""}}],  # refused: fix it
        [{"tool": "recipe_file", "input": made_up}],  # refused: a source it never saw
        [{"tool": "recipe_file", "input": {**RECIPE, "model_why": {  # no model picked yet: the recipe chooses it
            "why": "the paper fine-tuned a 4B model on this data", "url": "https://arxiv.org/abs/2501.00001"}}}],
        ["Recommended: LibriTTS-R plus support clips, custom fine-tune. Also considered: from scratch (budget)."],
    ])
    assert parent["name"] == "recipe_design" and parent["state"] == "completed", parent
    assert job["state"] == "succeeded", job
    out = json.loads(job["result"])  # what the chat is told when the job ends
    assert out["recipe"]["method"] == "custom" and out["recipe"]["datasets"][0]["name"] == "LibriTTS-R"
    assert "considered" in out["next"] and "compare" not in out
    told = [p["text"] for m in c.get(f"/api/session/{s['id']}/message") if m["role"] == "synthetic"
            for p in m["parts"] if p["type"] == "text"]
    assert any(job["id"] in t and "LibriTTS-R" in t for t in told), told  # the report woke the chat

    child = next(x for x in c.get("/api/session", children="1") if x.get("parent_id") == s["id"])
    assert child["agent"] == "recipe"
    tools = [p["tool"] for m in c.get(f"/api/session/{child['id']}/message") for p in m["parts"]
             if p["type"] == "tool"]
    by = [(t["name"], t["state"]) for t in tools]
    assert by[:6] == [("recipe_library", "completed"), ("dataset_search", "completed"),
                      ("dataset_peek", "completed"), ("dataset_peek", "completed"),
                      ("research_search", "completed"), ("paper_read", "completed")], by
    assert by[6] == ("paper_read", "error") and "already read" in tools[6]["error"]
    assert by[7] == ("job_start", "error")
    assert by[8] == ("recipe_file", "error") and "eval" in tools[8]["error"]
    assert by[9] == ("recipe_file", "error") and "https://blog.example/tts was not returned" in tools[9]["error"]
    assert by[10] == ("recipe_file", "completed")
    assert len(read) == 1 and searched and found and peeked

    brief = c.get(f"/api/session/{child['id']}/message")[0]["parts"][0]["text"]
    assert brief.startswith("Recipe brief") and "Known already" in brief and "task kind" in brief
    assert "library:" not in brief  # counts of what exists, never a recipe to copy

    pages = [a for a in c.get("/api/artifacts") if a.get("kind") == "recipe_design"]
    assert len(pages) == 1 and pages[0]["session_id"] == s["id"] and pages[0]["tab"] == "live"
    assert [r["goal"] for r in L.saved() if not r.get("shipped")] == [RECIPE["goal"]]  # in the library for the next goal like it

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
    assert a is not None and a.subagent and not a.primary and a.steps >= 200  # no research cap: the runaway guard
    allowed = {r["action"] for r in a.permissions if r["effect"] == "allow"}
    assert allowed == {"*_help", "recipe_library", "chat_read", "dataset_search", "dataset_peek", "datasets", "data_sample",
                       "read", "glob", "grep", "research_search", "research_price", "paper_read", "page_read", "model_search",
                       "recipe_file", "request_lock", "todo"}  # it reads the person's files; it writes nothing of theirs
    assert not allowed & {"write", "edit", "shell", "dataset_import"}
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


def test_training_uses_the_designed_method_and_settings_not_the_tested_defaults():
    from opentrain.kernel.tools.data import with_design

    tested = {"method": "sft", "epochs": 3, "learning_rate": 2e-4, "lora_rank": 16, "extra": {"max_tokens": 4096},
              "why": "the tested default"}
    designed = {"method": "sft", "design": "tts-abc", "why": "the paper fine-tuned this way",
                "settings": {"lr": "1e-4", "epochs": 2, "max_tokens": 2048, "warmup": "10%"}}
    r = with_design(tested, designed)
    assert (r["learning_rate"], r["epochs"], r["lora_rank"]) == (1e-4, 2, 16)
    assert r["extra"]["max_tokens"] == 2048 and r["from_design"] == "tts-abc"
    assert r["design_unused"] == ["warmup"]  # never passed to a trainer that has no place for it
    assert r["why"].startswith("the recipe tts-abc: the paper")
    assert with_design(tested, {**designed, "method": "rl"}) is tested  # a design for another method changes nothing


def _raw(c, path, **query):
    import urllib.request

    with urllib.request.urlopen(urllib.request.Request(c._url(path, query), headers=c.headers), timeout=20) as r:
        return r.read().decode()


def test_the_recipes_page_lists_every_designed_recipe_with_its_result_and_lineage(live):
    from opentrain.kernel.project import Project
    from opentrain.recipes import ledger

    state = Project(live.proj).state

    a = D.check(RECIPE).public()
    b = D.check({**RECIPE, "training": {**RECIPE["training"], "settings": {"lr": 5e-5}}, "replaces": a["id"]}).public()
    L.save({**a, "project": "tts-app", "state": "/elsewhere"})
    L.save({**b, "project": "proj", "state": str(state), "page": "page-1"})
    ledger.record(state, {"version": "v1", "dataset": "calls", "task_kind": "other", "method": "custom",
                                       "baseline": "base", "delta": 0.12, "ci": [0.05, 0.2], "design": a["id"]})
    c = live.client(live.proj)
    got = {r["id"]: r for r in c.get("/api/recipes")["designed"]}
    assert got[a["id"]]["result"].startswith("+0.120 vs base") and got[a["id"]]["replaced_by"] == b["id"]
    assert got[b["id"]]["result"] is None and got[b["id"]]["replaces"] == a["id"]  # never inherits A's gain
    assert got[b["id"]]["here"] and not got[a["id"]]["here"] and got[a["id"]]["project"] == "tts-app"
    assert c.get("/api/recipes")["data"] and c.get("/api/recipes")["methods"]  # the built-ins stay


def test_a_saved_recipe_downloads_as_markdown_or_json_without_where_it_was_kept(live):
    r = D.check(RECIPE).public()
    L.save({**r, "state": "/secret/path", "page": "p1"})
    c = live.client(live.proj)
    md = _raw(c, f"/api/recipes/{r['id']}/export")
    assert md.startswith("# a text to speech model") and "## Also considered" in md
    js = json.loads(_raw(c, f"/api/recipes/{r['id']}/export", format="json"))
    assert js["id"] == r["id"] and "state" not in js and "page" not in js


# ------------------------------------------------------------------ what a user hit (the bug hunt)


def _chat(tmp_path, agent="recipe"):
    import types

    from opentrain.kernel.project import Project

    p = Project(tmp_path)
    sid = p.store.create("session", {"title": "run"})["id"]
    return types.SimpleNamespace(project=p, session_id=sid, agent=types.SimpleNamespace(name=agent))


def test_a_redesign_replaces_the_recipe_that_runs_and_keeps_the_old_one_on_record(tmp_path):
    from opentrain.recipes import recipe as rc

    ctx = _chat(tmp_path)
    p, sid = ctx.project, ctx.session_id
    rc.intend(p, sid, "training", {"method": "sft", "settings": {"lr": 2e-4, "epochs": 5, "lora_rank": 64},
                                   "design": "a"}, replace=True)
    rc.intend(p, sid, "data", {"recipe": {"filters": ["dedup", "min_chars:200"], "mix": {"x": 1}}, "design": "a"},
              replace=True)
    rc.used(p, sid, "training", {"job": "j1"})
    rc.intend(p, sid, "training", {"method": "sft", "settings": {"lr": 5e-5}, "design": "b"}, replace=True)
    rc.intend(p, sid, "data", {"recipe": {}, "design": "b"}, replace=True)
    now = rc.get(p, sid)
    assert now["training"] == {"method": "sft", "settings": {"lr": 5e-5}, "design": "b"}  # nothing of A, not used
    assert not now["data"].get("recipe")  # A's filters and mix are gone
    assert [h["change"].get("design") for h in now["history"] if h["part"] == "training" and h.get("replace")] == ["a", "b"]


def test_every_run_is_scored_as_the_recipe_it_actually_ran(tmp_path):
    """Design SFT, run it, switch to RL, tweak a setting, pass one on the call, set the same data recipe again."""
    from opentrain.kernel.tools.data import credit_id, recipe_changes, run_credit
    from opentrain.recipes import recipe as rc
    from opentrain.recipes.data.recipe import DataRecipe

    ctx = _chat(tmp_path)
    p, sid = ctx.project, ctx.session_id
    r = D.check({**RECIPE, "data_steps": [], "how": "", "data_recipe": {"filters": ["dedup"]},
                 "training": {"method": "sft", "settings": {"lr": 1e-4, "epochs": 2, "lora_rank": 32}, "why": "w"}})
    pub = r.public()
    rc.write_meta(p, sid, {"recipe_design": {"recipe": pub, "page": "pg", "at": 1}})
    rc.intend(p, sid, "data", {"recipe": r.data_recipe, "design": r.id}, replace=True)
    rc.intend(p, sid, "training", {"method": "sft", "settings": r.settings, "design": r.id}, replace=True)

    assert run_credit(ctx, "sft") == (r.id, {})  # the design as filed
    rc.used(p, sid, "training", {"job": "j1"})  # a run happened
    assert run_credit(ctx, "sft", {"learning_rate": 5e-5})[0] != r.id  # a call override is a variant, not the design

    rc.intend(p, sid, "training", {"method": "rl"})  # it fell short: try RL
    rl, changes = run_credit(ctx, "rl")
    assert changes == {"method": "rl"} and rl == credit_id(pub, {"method": "rl"})  # same change, same name anywhere
    assert "settings" not in rc.get(p, sid)["training"]  # SFT's learning rate never trains RL

    rc.intend(p, sid, "training", {"method": "sft"})
    rc.intend(p, sid, "training", {"settings": {"epochs": 3}})  # one setting tweaked
    assert rc.get(p, sid)["training"]["settings"] == {"epochs": 3}  # (the switch away dropped the rest)
    rc.intend(p, sid, "training", {"settings": {"lr": 1e-4, "lora_rank": 32}})
    assert rc.get(p, sid)["training"]["settings"] == {"epochs": 3, "lr": 1e-4, "lora_rank": 32}  # merged, not replaced
    assert run_credit(ctx, "sft")[1] == {"epochs": 3}

    same = DataRecipe.parse(r.data_recipe, "dataset").to_dict()  # set again as the tool stores it
    assert "data_recipe" not in recipe_changes(pub, "sft", r.settings, same)


def test_reads_at_once_each_count_and_each_link_is_remembered(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from opentrain.kernel.tools import research as T

    ctx = _chat(tmp_path)
    urls = [f"https://example.com/post-{i}" for i in range(8)]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda u: T._budgeted(ctx, "page_read", {"url": u}, lambda u=u: {"url": u, "text": "x"}), urls))
    seen = set(T.seen_by(ctx)["links"])
    assert {R.link_key(u) for u in urls} <= seen
    meta = ctx.project.session(ctx.session_id)["metadata"]
    assert R.Budget.load(meta).calls == 8


def test_the_persons_own_data_a_link_they_gave_and_listed_runs_are_sources_made_up_ones_are_not(tmp_path):
    from opentrain.data.datasets import Datasets
    from opentrain.kernel.tools import recipe_design as RD
    from opentrain.kernel.tools.research import note_links

    ctx = _chat(tmp_path)
    Datasets(ctx.project.state).add("tickets", [{"prompt": "q", "completion": "a"}] * 3, heldout=0.0)
    _said(ctx, "日本語のサポート返信モデル、データは https://huggingface.co/datasets/acme/private だけ")
    note_links(ctx, {}, None, None, ["run:tickets/sft/Qwen3.5-4B", "measured:support tickets to 4 labels: 42% to 96%"])

    def recipe(urls):
        return D.check({**RECIPE, "datasets": [{"name": "d", "url": u, "license": "theirs", "size": "3 rows"}
                                               for u in urls], "data_steps": [],
                        "training": {"method": "sft", "why": "w"}, "how": "",
                        "sources": [{"claim": "c", "url": "said:日本語のサポート返信モデル"}]})

    ok = recipe(["project:tickets", "https://huggingface.co/datasets/acme/private", "run:tickets/sft/Qwen3.5-4B",
                 "measured:support tickets to 4 labels"])
    assert RD.unsourced(ctx, ok, ctx.session_id) == []
    bad = recipe(["project:emails", "run:made/up", "measured:a run nobody listed", "https://example.com/never-seen"])
    assert len(RD.unsourced(ctx, bad, ctx.session_id)) == 4


def test_a_mix_names_only_data_here_or_a_listed_dataset_by_its_import_name(tmp_path):
    from opentrain.kernel.tools import recipe_design as RD

    ctx = _chat(tmp_path)

    def recipe(mix, name="libritts-r"):
        return D.check({**RECIPE, "data_steps": [], "how": "", "training": {"method": "sft", "why": "w"},
                        "datasets": [{**RECIPE["datasets"][0], "name": name}],
                        "data_recipe": {"mix": mix}})

    assert RD.unmixable(ctx, recipe({"libritts-r": 1.0})) == []
    assert RD.unmixable(ctx, recipe({"nowhere": 1.0}))
    fixed = recipe({"LibriTTS-R": 1.0}, "LibriTTS-R")  # not a name a dataset is imported under: given one
    assert fixed.datasets[0].name == "libritts-r" and RD.unmixable(ctx, fixed) == []


def test_a_recipe_trains_the_chat_model_and_another_model_is_only_a_suggestion():
    r = D.check({**RECIPE, "suggest_model": {"model": "Qwen/Qwen3.5-9B", "why": "4B too small for this",
                                             "url": "https://arxiv.org/abs/2501.00001"}})
    text = D.render(r)
    assert "**Trains:** Qwen/Qwen3.5-4B" in text and "Suggested model:** Qwen/Qwen3.5-9B" in text
    assert "nothing switches" in text


def test_a_dataset_run_mixes_in_the_persons_agent_sessions_as_rows(tmp_path):
    from opentrain.data.datasets import Datasets

    ds = Datasets(tmp_path)
    ds.add("tickets", [{"prompt": f"q{i}", "completion": f"a{i}"} for i in range(4)], heldout=0.0)
    (tmp_path / "traces").mkdir()
    session = {"messages": [{"role": "user", "content": "fix the test"}, {"role": "assistant", "content": "done"}],
               "tools": [{"name": "bash"}]}
    (tmp_path / "traces" / "examples.jsonl").write_text(json.dumps(session) + "\n")
    ds.training_file("tickets", tmp_path / "out.jsonl", {"mix": {"tickets": 1, "traces": 1}})
    rows = [json.loads(x) for x in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert any(r.get("tools") for r in rows) and any(not r.get("tools") for r in rows)  # both, the session with its tools


@pytest.mark.parametrize("scaffold", ["pi", "opentrain"])
def test_real_agent_sessions_pass_the_format_filter_and_are_mixed_in(tmp_path, scaffold):
    """A session as traces_sft writes it: replies that only call tools (no text), several tool results in a
    row when the agent called tools at once, content as parts in the pi format. None of it is out of order."""
    from datetime import UTC, datetime

    from opentrain.data.datasets import Datasets
    from opentrain.data.traces import Step, ToolUse, Trace
    from opentrain.recipes.data.traces_sft import examples

    t0 = datetime(2026, 11, 20, 10, 0, tzinfo=UTC)

    def tool(i, kind, name, out, **a):
        return ToolUse(id=f"t{i}", name=name, kind=kind, args=a, output=out)

    rows = []
    for i in range(3):
        steps = [Step("user", f"fix pager {i}"),
                 Step("agent", "", [tool(1, "read", "Read", "x", path="/repo/a.py"),
                                    tool(2, "read", "Read", "y", path="/repo/b.py")]),
                 Step("agent", "", [tool(3, "edit", "Edit", "ok", path="/repo/a.py", old="x", new="z")]),
                 Step("agent", "Fixed.")]
        trace = Trace(trace_id=f"tr{i}", agent="claude-code", path="/x.jsonl", cwd="/repo", started_at=t0,
                      ended_at=t0, steps=steps)
        good, _ = examples(trace, scaffold=scaffold) if scaffold != "pi" else examples(trace)
        rows += good
    assert rows
    from opentrain.recipes.data.recipe import fmt

    kept, _ = fmt([("traces", r) for r in rows], None, {})
    assert len(kept) == len(rows)
    ds = Datasets(tmp_path)
    ds.add("qa", [{"prompt": f"q{i}", "answer": f"a{i}"} for i in range(40)], heldout=0.0)
    (tmp_path / "traces").mkdir()
    (tmp_path / "traces" / "examples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    m = ds.training_file("qa", tmp_path / "out.jsonl", {"filters": ["dedup", "decontaminate", "format"],
                                                        "mix": {"qa": 0.5, "traces": 0.5}})
    assert m["sources"].get("traces") == len(rows)


def test_the_format_filter_still_drops_a_tool_result_nothing_asked_for_and_an_empty_reply():
    from opentrain.recipes.data.recipe import fmt

    user = {"role": "user", "content": "go"}
    stray = {"messages": [user, {"role": "tool", "tool_call_id": "t1", "content": "out"},
                          {"role": "assistant", "content": "done"}]}
    empty = {"messages": [user, {"role": "assistant", "content": ""}]}
    called = {"messages": [user, {"role": "assistant", "content": "", "tool_calls": [{"id": "t1"}]},
                           {"role": "tool", "tool_call_id": "t1", "content": ""},
                           {"role": "assistant", "content": "done"}]}
    kept, _ = fmt([("a", stray), ("b", empty), ("c", called)], None, {})
    assert [s for s, _ in kept] == ["c"]


def test_filing_the_same_recipe_from_another_project_keeps_the_first(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "library_dir", lambda: tmp_path / "lib")
    r = {"id": "tts-1234abcd", "goal": "tts", "training": {"method": "sft"}}
    L.save({**r, "project": "one", "state": "/a", "page": "p1"})
    L.save({**r, "project": "two", "state": "/b", "page": "p2"})
    row = L.listing("/a")[0]
    assert row["here"] and row["page"] == "p1" and row["projects"] == ["one", "two"]


def test_a_pasted_link_ends_at_punctuation_in_any_script():
    from opentrain.kernel.tools.recipe_design import _links

    got = _links("データは https://huggingface.co/datasets/acme/private。これだけ \"https://x.example/a\"")
    assert got == {R.link_key("https://huggingface.co/datasets/acme/private"), R.link_key("https://x.example/a")}


def test_run_train_takes_the_designed_settings_as_its_own_arguments():
    from opentrain.kernel.tools.data import designed_args

    top, rest = designed_args({"method": "rl", "settings": {"lr": "1e-5", "epochs": 2, "warmup": 10}})
    assert top == {"learning_rate": 1e-5, "epochs": 2} and rest == ["warmup"]


def test_an_older_recipe_opens_its_page_as_it_was_filed_and_a_variant_its_own_version(tmp_path, monkeypatch):
    from opentrain.kernel.tools.recipe_design import show_variant
    from opentrain.recipes import recipe as rc

    monkeypatch.setattr(L, "library_dir", lambda: tmp_path / "lib")
    ctx = _chat(tmp_path)
    r = D.check(RECIPE)
    L.save({**r.public(), "page": "pg", "version": 1, "state": str(ctx.project.state), "project": "x"})
    rc.write_meta(ctx.project, ctx.session_id, {"recipe_design": {"recipe": r.public(), "page": "pg", "version": 1}})
    show_variant(ctx, r.id + "-v1", {"epochs": 3})
    row = L.listing(ctx.project.state)[0]
    assert row["version"] == 1  # "Read it" opens the page as this recipe was filed, not what it shows now
    v = row["variants"][0]
    assert v["page"] and v["version"] >= 1


def test_a_changed_setting_is_shown_with_its_new_value(tmp_path):
    """`recipe_changes` stores a setting flat ({"epochs": 3}); the page read only {"settings": {...}}, so it showed
    the old value, labelled "epochs changed"."""
    from opentrain.kernel.tools.data import changed_settings, recipe_changes, with_settings
    from opentrain.kernel.tools.recipe_design import _change_words

    r = D.check({**RECIPE, "data_steps": [], "how": "", "training": {**RECIPE["training"], "method": "sft"}})  # lr 1e-4, epochs 2
    changes = recipe_changes(r.public(), "sft", {"lr": 1e-4, "epochs": 3}, r.public().get("data_recipe"))
    assert changes == {"epochs": 3}
    assert _change_words(r, changes) == ["epochs 2 → 3"]
    assert with_settings(r.settings, changed_settings(changes)) == {"lr": 1e-4, "epochs": 3}
    assert with_settings({"lr": 1e-4}, {"learning_rate": 5e-5}) == {"learning_rate": 5e-5}  # one key per setting
    assert _change_words(r, {"method": "rl", "learning_rate": 1e-5}) == ["method sft → rl", "learning rate 1e-05"]
    assert _change_words(r, {"settings": {"epochs": 4}}) == ["epochs 2 → 4"]  # an older record's shape


def test_past_runs_say_which_model_they_trained(tmp_path, monkeypatch):
    """The ledger keeps the model as base_model; the library looked for "model", so runs on a 4B and a 32B model
    looked the same."""
    row = {"method": "sft", "delta": 0.1, "base_model": "Qwen/Qwen3.5-4B", "model_b": 4.0, "dataset": "gsm"}
    got = L._brief_run(row)
    assert got["base_model"] == "Qwen/Qwen3.5-4B" and got["model_b"] == 4.0
    assert got["cite"] == "run:gsm/sft/Qwen/Qwen3.5-4B"


def test_every_problem_in_a_recipe_is_listed_in_one_refusal_and_long_text_is_none():
    long = "x " * 400
    with pytest.raises(D.RecipeError) as e:
        D.check({**RECIPE, "gaps": long, "eval": "", "how": long, "training": {"method": "magic", "why": "x"},
                 "sources": [{"claim": "c", "url": "my notes from last week"}]})
    said = str(e.value)
    assert "eval" in said and "training.method" in said and "https://…" in said
    assert "gaps is" not in said and "how is" not in said and "too long" not in said
    assert said.count(";") >= 2
    r = D.check({**RECIPE, "gaps": long, "how": long})
    assert r.gaps == long.strip()


def test_a_said_quote_is_only_checked_for_being_their_words(tmp_path):
    """What the words meant is the recipe agent's to read; the server only checks the person wrote them."""
    from opentrain.kernel.tools import recipe_design as RD

    ctx = _chat(tmp_path)
    _said(ctx, "train qwen 180B on my repo")
    heard = RD.person_messages(ctx, ctx.session_id)
    assert RD.quoted(heard, "qwen 180B") and RD.quoted(heard, "Qwen 180b")
    assert not RD.quoted(heard, "a 27B model is enough") and not RD.quoted(heard, "  ")
    assert not RD.quoted(["reuse SFT checkpoints"], "use SFT")  # whole words
    assert not RD.quoted(["use SFT", "on Qwen"], "use SFT on Qwen")  # one message, not two pieced together


def _filing(tmp_path):
    from opentrain.kernel.tools.research import note_links

    ctx = _chat(tmp_path)
    note_links(ctx, {"urls": ["https://arxiv.org/abs/2501.00001", "https://huggingface.co/datasets/example/support",
                              "https://huggingface.co/datasets/mythicinfinity/libritts_r",
                              "https://huggingface.co/Qwen/Qwen3.8-Flash-Next"]})
    return ctx


def _said(ctx, words, role="user"):
    """A message in the chat as the runner stores it: role ``user`` is what the person typed."""
    msg = ctx.project.store.create("message", {"session_id": ctx.session_id, "role": role})
    ctx.project.store.create("part", {"session_id": ctx.session_id, "message_id": msg["id"], "type": "text",
                                      "text": words})


def _trains(ctx):
    from opentrain.kernel import trainfile

    return trainfile.for_chat(ctx.project, ctx.session_id).base_model


def test_a_model_an_earlier_recipe_chose_is_replaced_by_the_one_the_person_asks_for_next(tmp_path):
    """2026-12-15: the first recipe chose Qwen3.8-27B; the person then said "lets post train qwen 180B"; the next
    recipe was designed for Qwen3.8-Flash-Next and filed as 27B, because filing took the first recipe's pick for
    the person's."""
    from opentrain.kernel.tools import recipe_design as RD

    ctx = _filing(tmp_path)
    why = {"why": "the paper fine-tuned it", "url": "https://arxiv.org/abs/2501.00001"}
    RD.recipe_file(ctx, **{**RECIPE, "base_model": "Qwen/Qwen3.8-27B", "model_why": why})
    assert _trains(ctx) == "Qwen/Qwen3.8-27B"
    _said(ctx, "lets move on to bigger models, lets post train qwen 180B")
    out = RD.recipe_file(ctx, **{**RECIPE, "base_model": "Qwen/Qwen3.8-Flash-Next", "model_why": {
        "why": "the person asked for the 180B Qwen", "url": "https://huggingface.co/Qwen/Qwen3.8-Flash-Next"}}).output
    assert _trains(ctx) == "Qwen/Qwen3.8-Flash-Next" and "**Trains:** Qwen/Qwen3.8-Flash-Next" in out
    assert "suggestion" not in out


def test_a_model_the_agent_picked_is_a_guess_the_recipe_replaces(tmp_path):
    """2026-12-17, a run: a price check refused without a model, so the main agent set Qwen3-1.7B
    seconds in, and the recipe could only suggest another. A model the person never named is the agent's guess:
    the recipe chooses from the evidence and its choice trains."""
    from opentrain.kernel.tools import recipe_design as RD
    from opentrain.kernel.tools.train import trainer_set

    ctx = _filing(tmp_path)
    _said(ctx, "i want a small fast model that tags my invoices")
    trainer_set(ctx, base_model="Qwen/Qwen3.5-4B")  # the agent's guess: the person named no model
    assert RD._picked_by_recipe(ctx)
    text, _ = RD.brief(ctx, "tag my invoices")
    assert "a guess, not a choice" in text
    out = RD.recipe_file(ctx, **{**RECIPE, "base_model": "Qwen/Qwen3.5-9B", "model_why": {
        "why": "the paper used 9B", "url": "https://arxiv.org/abs/2501.00001"}}).output
    assert _trains(ctx) == "Qwen/Qwen3.5-9B" and "suggestion" not in out


def test_a_model_the_person_picked_stays_and_another_is_a_suggestion(tmp_path):
    from opentrain.kernel.tools import recipe_design as RD
    from opentrain.kernel.tools.train import trainer_set

    ctx = _filing(tmp_path)
    _said(ctx, "train Qwen/Qwen3.5-4B on my support tickets")
    trainer_set(ctx, base_model="Qwen/Qwen3.5-4B", said="train Qwen/Qwen3.5-4B")  # the person's pick, quoted
    out = RD.recipe_file(ctx, **{**RECIPE, "base_model": "Qwen/Qwen3.5-9B", "model_why": {
        "why": "the paper used 9B", "url": "https://arxiv.org/abs/2501.00001"}}).output
    assert _trains(ctx) == "Qwen/Qwen3.5-4B" and "Suggested model:** Qwen/Qwen3.5-9B" in out
    assert "`recipe trainer base_model=<id>`" in out
    _said(ctx, "I tried a 9B model last month. Keep using the 4B.")  # review of #173: no words switch it
    RD.recipe_file(ctx, **{**RECIPE, "base_model": "Qwen/Qwen3.5-9B",
                           "model_why": {"why": "they asked", "url": "said:I tried a 9B model last month"}})
    assert _trains(ctx) == "Qwen/Qwen3.5-4B"
    trainer_set(ctx, base_model="Qwen/Qwen3.5-9B")  # the main agent switches it when they want it
    assert _trains(ctx) == "Qwen/Qwen3.5-9B"


# ------------------------------------------------------------------ whose words the recipe keeps


LIB_ASK = ("I use acmelib 2.4 a lot. Train me a small model that understands this version and can help me "
           "write code with it and debug it. Run it on Modal.")
LIB_GOAL = ("a small model that knows acmelib 2.4 and helps write and debug code with it on Modal; a teacher "
            "writes synthetic examples, SFT on Qwen3.5-4B, a judge grades")  # the agent's plan appended
LIB_RECIPE = {**RECIPE, "goal": "an acmelib 2.4 coding helper", "how": "", "data_steps": [],
              "training": {"method": "sft", "why": "demonstrations of the task"},
              "model_why": {"why": "small enough to serve cheaply", "url": "default:a small model"}}


def test_a_library_request_keeps_the_persons_words_and_the_agents_plan_stays_an_idea(live, monkeypatch):
    """The main agent appended a teacher, SFT and a judge to the goal; the goal was stored as the person's
    words, so the recipe filed "you said:" for a method they never named."""
    from opentrain.data import datasets as dsm

    monkeypatch.setattr(dsm, "peek_hf", lambda hf, **kw: {"id": hf, "license": "cc-by-4.0"})
    agents_quote = {**LIB_RECIPE, "sources": [{"claim": "SFT", "url": "said:SFT on Qwen3.5-4B"}]}
    persons_quote = {**LIB_RECIPE, "sources": [{"claim": "acmelib 2.4, on Modal", "url": "said:acmelib 2.4"},
                                               {"claim": "SFT", "url": "default:sft"}]}
    c = live.client(live.proj)
    s, _, _ = _designed(live, "lib", {"goal": LIB_GOAL, "asked_for": [
        "Train me a small model that understands this version"]}, LIB_ASK, [
        [{"tool": "dataset_peek", "input": {"hf": "mythicinfinity/libritts_r"}}],
        [{"tool": "dataset_peek", "input": {"hf": "example/support"}}],
        [{"tool": "recipe_file", "input": agents_quote}],
        [{"tool": "recipe_file", "input": persons_quote}],
        ["Recommended: SFT."],
    ])

    child = next(x for x in c.get("/api/session", children="1") if x.get("parent_id") == s["id"])
    msgs = c.get(f"/api/session/{child['id']}/message")
    brief = msgs[0]["parts"][0]["text"]
    heard = [line for line in brief.splitlines() if line[:1].isdigit() and line[1:3] == ". "]
    assert heard == ["1. " + LIB_ASK]  # version, use and Modal as they wrote them; nothing of the plan
    assert "Goal summary (the main agent's reading of the request" in brief  # its plan, labelled as its reading
    files = [p["tool"] for m in msgs for p in m["parts"] if p["type"] == "tool" and p["tool"]["name"] == "recipe_file"]
    assert files[0]["state"] == "error"
    assert "said:SFT on Qwen3.5-4B is not in any message the person wrote" in files[0]["error"]
    assert files[1]["state"] == "completed"


def test_a_method_the_person_typed_is_their_choice_and_the_data_and_eval_stay_open(tmp_path):
    from opentrain.kernel.tools import recipe_design as RD
    from opentrain.recipes.recipe import get

    ctx = _filing(tmp_path)
    _said(ctx, LIB_ASK + " Use SFT.")
    text, _ = RD.brief(ctx, LIB_GOAL)
    assert "Use SFT." in text
    sourced = {**LIB_RECIPE, "sources": [{"claim": "SFT", "url": "said:use SFT"},
                                         {"claim": "lr 1e-4", "url": "https://arxiv.org/abs/2501.00001"}]}
    RD.recipe_file(ctx, **sourced)  # data and eval are the recipe's, sourced by what it saw
    assert get(ctx.project, ctx.session_id)["training"]["method"] == "sft"


def test_only_what_the_person_typed_backs_said_never_the_agent_a_report_or_an_old_record(tmp_path):
    from opentrain.kernel.tools import recipe_design as RD

    ctx = _chat(tmp_path)
    _said(ctx, "use SFT", role="assistant")
    _said(ctx, "use SFT", role="synthetic")  # a job's or subagent's report delivered into the chat
    _said(ctx, "use SFT", role="compaction")
    meta = ctx.project.session(ctx.session_id).get("metadata") or {}
    ctx.project.store.update("session", ctx.session_id, {"metadata": {**meta, "recipe_said": "use SFT"}})
    assert RD.person_messages(ctx, ctx.session_id) == []
    assert not RD.quoted(RD.person_messages(ctx, ctx.session_id), "use SFT")


def test_the_apps_own_words_around_a_click_never_back_said(live):
    """#173 review: a plan approval is stored as a user message, so "Dropped: Distil from a 70B teacher" backed
    `said:Distil from a 70B teacher`. A click keeps only the option the person picked and what they typed with it; a command keeps their line."""
    import types

    from opentrain.kernel.tools import recipe_design as RD

    ScriptedProvider.register("clicks", [["ok"]] * 4)
    c = live.client(live.proj)
    sid = c.post("/api/session", {"model": "scripted/clicks"})["id"]
    (live.proj / ".opentrain" / "commands").mkdir(parents=True)
    (live.proj / ".opentrain" / "commands" / "review.md").write_text("Review $ARGUMENTS against the plan.\n")
    sent = [("prompt", {"text": "make a support reply model, only our data"}),
            ("prompt", {"text": "Plan approved. Dropped: Distil from a 70B teacher. Run the approved steps.",
                        "decided": True, "said": ""}),
            ("prompt", {"text": "Use RL with a 70B judge? No. keep it small (decided on Plan, #/a/x)",
                        "decided": True, "said": "No. keep it small"}),
            ("command", {"name": "review", "arguments": "the data"})]
    for route, body in sent:
        c.post(f"/api/session/{sid}/{route}", body)
        c.post(f"/api/session/{sid}/wait", {"timeout": 20})
    heard = RD.person_messages(types.SimpleNamespace(project=live.hub.project(live.proj)), sid)
    assert heard == ["make a support reply model, only our data", "No. keep it small", "/review the data"]
    assert not RD.quoted(heard, "Distil from a 70B teacher") and not RD.quoted(heard, "RL with a 70B judge")


def test_a_plan_step_the_person_approved_backs_approved_and_a_dropped_one_backs_nothing(live):
    """A plan approval backed nothing: its message is the app's words (``said: ""``). The steps it kept are sent
    apart and back `approved:`; a step the person dropped backs neither `approved:` nor `said:`."""
    import types

    ScriptedProvider.register("approve", [["ok"]])
    c = live.client(live.proj)
    sid = c.post("/api/session", {"model": "scripted/approve"})["id"]
    from opentrain.kernel.plan import set_plan

    set_plan(live.hub.project(live.proj), sid, "sft", [
        {"kind": "command", "label": "Build the support set"}, {"kind": "train", "label": "Train SFT on Qwen3.5-4B"},
        {"kind": "train", "label": "Distil from a 70B teacher"}])
    c.post(f"/api/session/{sid}/plan/approve", {"skip": ["s3"]})
    c.post(f"/api/session/{sid}/wait", {"timeout": 20})
    from opentrain.kernel.tools import recipe_design as RD

    ctx = types.SimpleNamespace(project=live.hub.project(live.proj), session_id=sid,
                                agent=types.SimpleNamespace(name="recipe"))
    r = D.check({**RECIPE, "sources": [{"claim": "SFT", "url": "approved:train SFT"},
                                       {"claim": "a teacher", "url": "approved:Distil from a 70B teacher"},
                                       {"claim": "a teacher", "url": "said:Distil from a 70B teacher"}]})
    assert [m.split(" ", 1)[0] for m in RD.unsourced(ctx, r, sid) if m.startswith("sources")] == \
        ["sources[1]", "sources[2]"]
    assert D._source("approved:train SFT") == "you approved: \u201ctrain SFT\u201d (plan)"


def test_an_older_client_with_only_a_goal_plans_from_it_and_nothing_in_it_is_the_persons(tmp_path):
    from opentrain.kernel.tools import recipe_design as RD

    ctx = _filing(tmp_path)
    text, facts = RD.brief(ctx, LIB_GOAL)
    assert facts["goal"] == LIB_GOAL and f"interpretation, not their choice): {LIB_GOAL}" in text
    assert "The person's own words: none in this chat" in text
    r = D.check({**LIB_RECIPE, "sources": [{"claim": "SFT", "url": "said:SFT on Qwen3.5-4B"}]})
    assert RD.unsourced(ctx, r, ctx.session_id) == [
        "sources[0] said:SFT on Qwen3.5-4B is not in any message the person wrote"]


def test_the_brief_shows_every_message_and_says_which_it_leaves_out(tmp_path):
    """#173 review: the brief kept the first and the last nine, so "only our data" in message 2 was gone after 11
    short messages, unsaid. Every message fits now; past the budget, the middle's short and older ones go first."""
    from opentrain.kernel.tools import recipe_design as RD

    ctx = _chat(tmp_path)
    _said(ctx, "a support reply model")
    _said(ctx, "only our data, no public datasets")
    for i in range(9):
        _said(ctx, f"ok continue {i}")
    text, _ = RD.brief(ctx, "a goal")
    assert "2. only our data, no public datasets" in text and "11. ok continue 8" in text and "not shown" not in text

    ctx = _chat(tmp_path / "long")
    for i in range(8):  # six clipped to HEARD_CHARS: just past the budget
        _said(ctx, "ok" if i in (2, 5) else f"message {i} " + "x" * RD.HEARD_CHARS)
    lines = [line for line in RD.brief(ctx, "a goal")[0].splitlines() if "message" in line[:12]]
    assert [line[:16] for line in lines] == ["1. message 0 xxx", "(messages 2–3 no", "4. message 3 xxx",
                                             "5. message 4 xxx", "(message 6 not s", "7. message 6 xxx",
                                             "8. message 7 xxx"]


def test_the_recipe_agent_reads_every_message_the_brief_left_out_in_full(tmp_path):
    from opentrain.kernel.tools import recipe_design as RD

    ctx = _chat(tmp_path)
    for i in range(8):
        _said(ctx, "ok" if i in (2, 5) else f"message {i} " + "x" * RD.HEARD_CHARS)
    assert "(messages 2–3 not shown; read with `recipe chat offset=2`)" in RD.brief(ctx, "a goal")[0]
    page = RD.chat_read(ctx, offset=2, limit=2)
    assert page["messages"] == [{"n": 2, "text": "message 1 " + "x" * RD.HEARD_CHARS}, {"n": 3, "text": "ok"}]
    assert page["of"] == 8 and page["next_offset"] == 4 and page["approved"] == []
    assert "next_offset" not in RD.chat_read(ctx, offset=7)


def test_a_message_that_repeats_a_sealed_task_never_reaches_the_recipe_agent(tmp_path, monkeypatch):
    """Review of #173: the arguments were checked against sealed tasks, the person's messages in the brief were not."""
    import asyncio

    from opentrain.kernel.tool import ToolResult
    from opentrain.kernel.tools import general
    from opentrain.kernel.tools import recipe_design as RD

    sealed = "Fix the retry loop in fetch_batch so that a timeout after three attempts raises QuotaError"
    monkeypatch.setattr(RD, "_sealed_texts", lambda ctx: [sealed])
    seen = []

    async def subagent(ctx, agent, text, **kw):
        seen.append(text)
        return ToolResult("notes", title="", metadata={})

    monkeypatch.setattr(general, "_subagent", subagent)
    ctx = _chat(tmp_path)
    _said(ctx, "train a coding helper")
    _said(ctx, "make sure it can do this: " + sealed)
    asyncio.run(RD.design(ctx, goal="a coding helper", asked_for=["a coding helper"]))
    assert seen and "QuotaError" not in seen[0] and RD.WITHHELD in seen[0] and "train a coding helper" in seen[0]


def test_the_recipe_agent_researches_the_questions_that_could_change_the_experiment():
    from importlib.resources import files

    text = (files("opentrain") / "agents" / "recipe.md").read_text()
    assert "2 to 4 short queries" not in text and "3 or 4 queries" not in text
    assert "Identify the uncertainties that could change" in text  # main's research text, as it was
    assert "Stop\nwhen the remaining uncertainty" not in text and "steps: 40" not in text
    assert "question → finding and source → decision or remaining" in text
    assert "Only their verified words lock a choice" in text and "The summary decides nothing" in text


def test_a_suggested_model_tells_the_main_agent_how_to_switch_to_it(tmp_path, monkeypatch):
    """The recipe never switches the person's model: the main agent reads the suggestion and switches it when they
    asked for that model."""
    import asyncio
    import json

    from opentrain.kernel.tool import ToolResult
    from opentrain.kernel.tools import general
    from opentrain.kernel.tools import recipe_design as RD
    from opentrain.kernel.tools.train import trainer_set

    ctx = _filing(tmp_path)
    _said(ctx, "use qwen3.5-4b for this")
    trainer_set(ctx, base_model="Qwen/Qwen3.5-4B", said="use qwen3.5-4b")

    async def subagent(c, agent, text, **kw):
        RD.recipe_file(ctx, **{**RECIPE, "base_model": "Qwen/Qwen3.5-9B", "model_why": {
            "why": "the paper used 9B", "url": "https://arxiv.org/abs/2501.00001"}})
        return ToolResult("filed", title="", metadata={})

    monkeypatch.setattr(general, "_subagent", subagent)
    out = asyncio.run(RD.design(ctx, goal="a support helper", asked_for=["use qwen3.5-4b"])).output
    assert _trains(ctx) == "Qwen/Qwen3.5-4B"
    assert "`recipe trainer base_model=Qwen/Qwen3.5-9B`" in json.loads(out)["next"]


def test_the_terms_in_the_persons_words_are_looked_up_and_only_named_quotes_become_requests(tmp_path, monkeypatch):
    """The recipe agent read "a small fast invoice tagger" with what it already knew and built a classifier: a term
    newer than its training never looked unknown to it, so it never searched it, even when told to. The code takes
    every phrase of theirs, keeps the ones models on the Hub are tagged with, and lists them first in the brief, as
    information (filing never needs them). Only the quotes an agent names go on the request record."""
    import asyncio

    from opentrain.kernel import requirements as REQ
    from opentrain.kernel.tool import ToolResult
    from opentrain.kernel.tools import general
    from opentrain.kernel.tools import recipe_design as RD

    asked = ["i want a small fast invoice tagger for my accounting agent"]
    phrases = RD.candidates(asked)
    assert "invoice tagger" in phrases and "accounting agent" in phrases and "for my" not in " | ".join(phrases)
    assert "system one" in RD.candidates(["a small fast system one model"])  # a number word can be part of a term
    plain = RD.candidates(["my chats n tasks, coding hints"])
    assert not RD._dictionary() or not {"chats", "tasks", "coding", "hints"} & set(plain)  # plain words, not terms
    tagged = {"invoice-tagger": ["org/d1", "org/agent-x"], "accounting-agent": ["org/only-one"]}
    monkeypatch.setattr(RD, "_tagged", lambda p: [{"id": i, "url": f"https://huggingface.co/{i}"}
                                                   for i in tagged.get(p.replace(" ", "-"), [])])
    seen = []

    async def subagent(ctx, agent, text, **kw):
        seen.append(text)
        return ToolResult("No recipe was filed.")

    monkeypatch.setattr(general, "_subagent", subagent)
    ctx = _filing(tmp_path)
    _said(ctx, "i want a small fast invoice tagger for my accounting agent. train it on modal")
    # their reading, not their words: left out with a note, never a refusal; nothing named, nothing requested
    res = asyncio.run(RD.design(ctx, goal="a classifier", asked_for=["a small fast classifier"]))
    assert "not in their messages word for word: left out" in res.output
    assert REQ.entries(ctx.project, ctx.session_id) == []
    # their own sentences are still searched: the term lookup runs on them without any quote named
    assert '- "invoice tagger": org/d1 (https://huggingface.co/org/d1)' in seen[0]
    seen.clear()
    asyncio.run(RD.design(ctx, goal="a classifier", asked_for=asked))
    assert [e["quote"] for e in REQ.entries(ctx.project, ctx.session_id)] == asked
    text = seen[0]
    assert '- "invoice tagger": org/d1 (https://huggingface.co/org/d1)' in text and "org/only-one" not in text
    assert text.index("Terms in their own words") < text.index("Goal summary")


def test_another_kind_than_their_words_name_is_filed_and_shown_beside_their_words_never_refused(tmp_path):
    """Filing refused until the agent explained every phrase that is also a Hub tag (`meant`) and justified any other
    kind with a web page (`asked_for.url`), with a baseline and `keep`. The record stays; the refusals are gone."""
    from opentrain.kernel import requirements as REQ
    from opentrain.kernel.tools import recipe_design as RD
    from opentrain.kernel.tools.research import note_links

    ctx = _filing(tmp_path)
    _said(ctx, "i want a small fast invoice tagger for my accounting agent")
    q = REQ.lock(ctx.project, ctx.session_id, "i want a small fast invoice tagger for my accounting agent", by="main")
    note_links(ctx, {}, {"url": "https://huggingface.co/org/d1"}, opened=True)
    note_links(ctx, {}, {"url": "https://arxiv.org/abs/2501.00002"}, opened=True)
    named = {**RECIPE, "base_model": "Qwen/Qwen3.5-9B",
             "model_why": {"why": "the paper used 9B", "url": "https://arxiv.org/abs/2501.00001"}}
    RD.recipe_file(ctx, **named)  # no meant, asked_for, baseline or keep: filed
    instead = {"what": "an invoice tagger", "main": False, "instead": "a keyword classifier: it would cost less",
               "quotes": [q["id"]]}
    out = RD.recipe_file(ctx, **{**named, "asked_for": instead,
                                 "meant": {"term": "invoice tagger", "means": "a model that tags invoices"},
                                 "alternatives": [{"option": "a 4B invoice tagger", "why_not": "slower, I expect"},
                                                  {"option": "d1", "why_not": "gated: https://huggingface.co/org/d1"},
                                                  {"option": "2B", "why_not": "too weak in 2501.00002"}]}).output
    assert "**Against their words:**" in out and "invoice tagger" in out  # the swap is shown beside the quote
    assert "slower, I expect (expected, not shown by a source)" in out
    assert "gated: https://huggingface.co/org/d1 (shown by a source)" in out
    assert "too weak in 2501.00002 (shown by a source)" in out
    # a filing that names no quote id answers none, even when its term is in the quote word for word
    RD.recipe_file(ctx, **{**named, "asked_for": {"what": "a tagger", "main": True},
                           "meant": {"term": "invoice tagger", "means": "x"}})
    RD.recipe_file(ctx, **{**named, "asked_for": {"what": "a tagger", "main": True}})
    built = REQ.entries(ctx.project, ctx.session_id)[0]["built"]
    assert len(built) == 1 and built[0]["as_asked"] is False  # only the filing that named the quote's id


def test_a_map_holds_only_what_was_opened_and_a_later_design_starts_from_it(tmp_path, monkeypatch):
    """Asked how everyone builds a thing, the chat agent answered from search titles (Skydive chat, 2026-12-24).
    The explorer's map refuses an approach with no opened link, reaches the chat as a table with its links, and is
    in the brief of a recipe designed later in that chat."""
    import asyncio

    from opentrain.kernel.tool import ToolError, ToolResult
    from opentrain.kernel.tools import general
    from opentrain.kernel.tools import recipe_design as RD
    from opentrain.kernel.tools.research import note_links

    ctx = _chat(tmp_path)
    _said(ctx, "how are people building a small fast invoice tagger")
    a = {"approach": "invoice tagger", "model": "a 2B model, LoRA on 40k invoices", "how": "scores each option in one pass",
         "evidence": ["https://huggingface.co/org/d1"], "measured": "matched tagging | APIs"}
    b = {"approach": "generative selector", "how": "SFT to write the ids", "evidence": "https://arxiv.org/abs/2501.00001"}
    briefs, asked = [], []

    async def first(ctx, words, terms, search=None):
        asked.extend(words)
        return ["- a lead (https://a.example/1)"]

    async def subagent(c, agent, text, **kw):
        briefs.append((agent, text))
        if agent == "explore":
            mine = type("C", (), {**vars(c), "agent": type("A", (), {"name": "explore"})()})()
            with pytest.raises(ToolError, match="only links you opened"):
                RD.explore_file(mine, approaches=[a, b])
            note_links(mine, {"seen": "https://a.example/1 https://a.example/2"}, {"url": "https://huggingface.co/org/d1"}, opened=True)
            note_links(mine, {}, {"paper": "2501.00001"}, opened=True)
            with pytest.raises(ToolError, match="not opened: https://a.example/2"):  # one opened link vouched for it
                RD.explore_file(mine, approaches=[{**a, "evidence": [*a["evidence"], "https://a.example/2"]}, b])
            with monkeypatch.context() as mp:
                mp.setattr(RD, "_sealed_texts", lambda c: ["the task says it scores each option in one pass"])
                with pytest.raises(ToolError, match="sealed task"):
                    RD.explore_file(mine, approaches=[a, b])
            RD.explore_file(mine, approaches=[a, b], unsettled="latency on a laptop")
        return ToolResult("notes", title="", metadata={})

    monkeypatch.setattr(general, "_subagent", subagent)
    monkeypatch.setattr(RD, "first_search", first)
    out = asyncio.run(RD.map_field(ctx, "who trained a small invoice tagger")).output
    assert asked[0] == "who trained a small invoice tagger" and "https://a.example/1" in briefs[0][1]
    assert "how are people building a small fast invoice tagger" in briefs[0][1]
    row = next(x for x in out.splitlines() if "invoice tagger" in x)
    assert "LoRA on 40k invoices" in row and "matched tagging \\| APIs" in row and "https://huggingface.co/org/d1" in row
    assert "Not settled: latency on a laptop" in out and "saw 4 links and opened 2" in out
    asyncio.run(RD.design(ctx, goal="a classifier"))
    who, brief = briefs[-1]
    assert who == "recipe" and "- invoice tagger: scores each option in one pass Model: a 2B model" in brief
    assert "Unsettled: latency on a laptop" in brief
    assert "for \u201cwho trained a small invoice tagger\u201d" in brief  # what it was about is said, not guessed
    _said(ctx, "here is my log. " + "error at step nine. " * 9000)

    async def again(c, agent, text, **kw):
        mine = type("C", (), {**vars(c), "agent": type("A", (), {"name": "explore"})()})()
        RD.explore_file(mine, approaches=[a, b])
        return ToolResult("notes", title="", metadata={})

    monkeypatch.setattr(general, "_subagent", again)
    asyncio.run(RD.map_field(ctx))  # no question: what they pasted is not copied into every later brief
    lines = RD._map_lines(RD._meta(ctx, ctx.session_id)["recipe_map"])
    assert len("".join(lines)) < 2000 and "None" not in lines[0]


def test_a_map_of_nothing_is_not_started(tmp_path):
    import asyncio

    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools import recipe_design as RD

    ctx = _chat(tmp_path, "outside")
    ctx.project.services["jobs"] = type("J", (), {"list": lambda *a, **k: []})()
    with pytest.raises(ToolError, match="give question"):
        asyncio.run(RD.field_map(ctx))


def test_a_shipped_recipe_is_found_by_the_terms_in_the_persons_words():
    from opentrain.recipes import library as L

    hit = L.existing("i want a small fast decision model that picks the best 2 results", "ranking", "")["saved"]
    jev = next(r for r in hit if r["id"] == "jev-decision-model")
    assert "option-letter logits" in jev["how"] and jev["source"].endswith("recipes/jev")
    assert "79.1%" in jev["result"]
    assert not any(r["id"] == "jev-decision-model"
                   for r in L.existing("transcribe speech with technical words", "speech", "")["saved"])


def test_the_handoff_says_a_custom_method_runs_as_a_script_not_through_run_dataset():
    from opentrain.kernel.tools.recipe_design import _runs_with

    said = _runs_with("sft")
    assert said.startswith("`run recipe` runs it end to end") and "`run dataset` trains alone" in said
    for method in ("custom", "dpo", None):  # run dataset refuses these: saying it trains them sent designs to SFT
        said = _runs_with(method)
        assert "`run command`" in said and "only the built-in methods" in said


def test_the_prompt_ranks_no_method_and_holds_no_verbs_first_rule():
    from opentrain.kernel import prompt
    from opentrain.ot import VERBS

    for line in ("simplest first", "verbs first", "only when the person asks"):
        assert line not in prompt.DEFAULT, line
    assert "advice you plan the ladder with" not in VERBS["recipe"][0]


def test_one_opened_rule_for_findings_the_map_and_the_recipe():
    from opentrain.kernel.tools.recipe_design import was_opened

    pool = {"github.com/acme/tool/blob/main/readme.md", "arxiv:2501.00001"}
    assert was_opened("https://github.com/acme/tool", pool)  # a page inside the repo was read
    assert was_opened("https://arxiv.org/pdf/2501.00001", pool)
    assert not was_opened("https://github.com/acme/other", pool) and not was_opened("", pool)


def test_a_researchers_findings_take_claim_and_link_and_a_repo_whose_page_was_read(tmp_path):
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.recipe_design import findings_file
    from opentrain.kernel.tools.research import note_links

    ctx = _chat(tmp_path, agent="researcher")
    note_links(ctx, {}, {"url": "https://github.com/acme/tool/blob/main/README.md"}, opened=True)
    out = findings_file(ctx, findings=[{"claim": "it trains rerankers", "link": "https://github.com/acme/tool",
                                        "quote": "train a classifier"}])
    assert out.output.startswith("Filed 1 findings")
    with pytest.raises(ToolError, match="was not opened"):
        findings_file(ctx, findings=[{"finding": "x", "url": "https://github.com/acme/other"}])


def test_a_dataset_a_researcher_peeked_counts_as_opened_and_backs_a_finding(tmp_path, monkeypatch):
    """`data peek` is async; the wrapper that records reads marked a peek as opened only for sync tools, so a
    researcher's finding from a peeked dataset was refused and told to open it with `data peek`."""
    import asyncio

    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools import data
    from opentrain.kernel.tools import recipe_design as RD
    from opentrain.kernel.tools.research import RESEARCHER_AGENT, noting

    monkeypatch.setattr("opentrain.data.datasets.peek_hf", lambda *a, **kw: {"rows": []})
    ctx = _chat(tmp_path, agent=RESEARCHER_AGENT)
    finding = [{"finding": "4k labelled tickets", "url": "https://huggingface.co/datasets/example/support"}]
    with pytest.raises(ToolError, match="was not opened"):
        RD.findings_file(ctx, findings=finding)
    asyncio.run(noting(data.dataset_peek)(ctx, hf="example/support"))
    assert "Filed 1 findings" in RD.findings_file(ctx, findings=finding).output


def test_a_slow_first_search_batch_keeps_the_batches_that_came_back(tmp_path, monkeypatch):
    """The first search waited for every batch at once and, when one was slow, threw away the ones that had
    already answered, so the research started from no leads."""
    import asyncio
    import time

    from opentrain.kernel.tools import recipe_design as RD

    monkeypatch.setattr(RD, "FIRST_WAIT", 0.3)

    def search(qs):
        if qs == ["speech tagger model"]:
            time.sleep(1.5)
        return {"papers": [{"title": "A paper on " + qs[0], "url": "https://arxiv.org/abs/2501.00001"}]}

    ctx = _chat(tmp_path)
    out = asyncio.run(RD.first_search(ctx, ["pick the right tool for each step"], {"speech tagger": []}, search))
    assert "- A paper on pick the right tool for each step (https://arxiv.org/abs/2501.00001)" in out
    assert out[-1] == "The first search got no answer within 0.3 s for: speech tagger model."


def test_the_first_search_hands_the_lead_every_lead_it_found(tmp_path):
    import asyncio

    from opentrain.kernel.tools import recipe_design as RD

    found = {"practice": [{"title": "First", "url": "https://a.example/1"}],
             "more_leads": {"github": ["A local clone (42283 stars) https://github.com/o/clone"]}}
    out = asyncio.run(RD.first_search(_chat(tmp_path), ["tag each invoice"], {}, lambda qs: found))
    assert out[-1] == "- github: A local clone (42283 stars) https://github.com/o/clone"



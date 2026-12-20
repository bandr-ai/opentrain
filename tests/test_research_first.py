"""Research is a required step that never blocks: nothing that trains or is priced runs before `recipe design`
has started its research, and everything does once it has (it runs in the background). The recipe agent sees the person's own files, and cites them before they are imported."""

import asyncio

import pytest
from test_recipe_design import RECIPE, _chat, _filing, _said

from opentrain.kernel.tool import ToolError

pytestmark = pytest.mark.no_recipe


def _pick(ctx, model="Qwen/Qwen3.5-4B"):
    from opentrain.kernel.tools.train import trainer_set

    trainer_set(ctx, base_model=model)


def test_a_model_without_a_recipe_still_waits_for_the_recipe(tmp_path):
    from opentrain.kernel.tools import recipe_design as RD
    from opentrain.kernel.tools.train import has_recipe, need_model

    ctx = _filing(tmp_path)
    _pick(ctx)  # the agent set a model before any research
    with pytest.raises(ToolError, match="no recipe yet: `recipe design` first"):
        need_model(ctx)
    RD.recipe_file(ctx, **{**RECIPE, "model_why": {"why": "the paper fine-tuned it",
                                                   "url": "https://arxiv.org/abs/2501.00001"}})
    assert has_recipe(ctx.project, ctx.session_id)
    assert need_model(ctx).base_model == "Qwen/Qwen3.5-4B"


def test_only_steps_that_measure_the_unchanged_base_run_before_the_recipe(tmp_path):
    """A script can train too: a `command` step waits like `train` does, unless it is planned about the base
    model, a measurement (its baseline, a sampling check), which runs while the research does."""
    from opentrain.kernel.plan import KINDS
    from opentrain.kernel.tools.train import needs_recipe_first, plan_set

    ctx = _chat(tmp_path, agent="train")
    for kind in set(KINDS) - {"eval", "sample_base"}:
        assert "after research starts" in needs_recipe_first(ctx, [kind]), kind
        assert "about: base" in needs_recipe_first(ctx, [{"kind": kind}]), kind  # says what can run now
    assert needs_recipe_first(ctx, ["eval", "sample_base"]) is None
    assert needs_recipe_first(ctx, [{"kind": "command", "about": "base", "label": "baseline script"}]) is None
    with pytest.raises(ToolError, match=r"Not planned: command \(their train.py\) comes after research starts"):
        plan_set(ctx, "r", [{"kind": "eval", "label": "base"}, {"kind": "command", "label": "their train.py"}])
    for kind in ("train", "ladder", "prompt", "sample_version", "teach"):
        with pytest.raises(ToolError, match="after research starts"):
            plan_set(ctx, "r", [{"kind": kind, "about": "base", "label": "x"}])  # about base never makes it one
    out = plan_set(ctx, "r", [{"kind": "command", "about": "base", "label": "Baseline: my eval script",
                               "estimate_usd": 0.15}, {"kind": "sample_base", "label": "Sampling yield"}])
    assert [s["kind"] for s in out["steps"]] == ["command", "sample_base"]


def test_a_measurement_runs_before_the_recipe_and_a_training_job_still_waits(tmp_path):
    from opentrain.kernel import plan
    from opentrain.kernel.tools.train import _plan_step, plan_set

    ctx = _chat(tmp_path, agent="train")
    plan_set(ctx, "r", [{"kind": "command", "about": "base", "label": "Baseline", "estimate_usd": 0.15}])
    plan.approve(ctx.project, ctx.session_id)
    assert _plan_step(ctx, "command") == "s1"  # the baseline runs now, while research does
    with pytest.raises(ToolError, match="after research starts"):  # a step taken some other way never trains early
        rec = plan._record(ctx.project, ctx.session_id)
        ctx.project.store.update("plan", rec["id"], {"steps": [*rec["steps"], {
            "id": "s2", "kind": "train", "label": "SFT", "estimate_usd": 1.0, "skipped": False, "then": []}]})
        _plan_step(ctx, "train")


def test_the_plan_gate_says_what_can_run_before_the_recipe(tmp_path):
    from opentrain.kernel.tools.train import _plan_step

    ctx = _chat(tmp_path, agent="train")
    with pytest.raises(ToolError, match="Not run \\(plan gate\\).*command step with about: base"):
        _plan_step(ctx, "command")


def test_propose_never_starts_training_before_the_recipe(tmp_path):
    from opentrain.kernel.proposals import propose_tool

    ctx = _chat(tmp_path, agent="train")
    ctx.project.services["proposals"] = object()  # never reached: the refusal comes first
    for kw in ({"kind": "train"}, {"stage": "train"}):
        with pytest.raises(ToolError, match="Not proposed"):
            asyncio.run(propose_tool(ctx, "Train it", cost_usd=1.0, **kw))


def test_the_recipe_agent_sees_the_persons_files_and_cites_a_folder_not_imported(tmp_path):
    from opentrain.kernel.tools import recipe_design as RD

    ctx = _filing(tmp_path)
    (tmp_path / "chats").mkdir()
    (tmp_path / "chats" / "a.jsonl").write_text('{"role": "user", "text": "hello"}\n')
    (tmp_path / "notes.md").write_text("what i want")
    text, _ = RD.brief(ctx, "a model that answers like our support team")
    assert "project:<path>" in text and "public data is unsearched" not in text
    assert RD.local_path(ctx, "chats/") and not RD.local_path(ctx, "../elsewhere") and not RD.local_path(ctx, "nope/")
    mine = {"name": "chats", "url": "project:chats/", "license": "theirs", "size": "1 file", "use": "train"}
    out = RD.recipe_file(ctx, **{**RECIPE, "datasets": [mine], "data_recipe": {},
                                 "sources": [*RECIPE["sources"], {"claim": "their chats", "url": "project:chats/"}],
                                 "model_why": {"why": "the paper fine-tuned it",
                                               "url": "https://arxiv.org/abs/2501.00001"}}).output
    assert "Filed" in out


def test_a_model_is_the_persons_only_with_their_quoted_words(tmp_path):
    """No name match decides what they meant: "don't use qwen3.5-4b" names the model and chooses nothing. The
    agent that read them passes their words as said; the server only checks the words are theirs."""
    from opentrain.kernel.tools import recipe_design as RD
    from opentrain.kernel.tools.train import trainer_set

    ctx = _filing(tmp_path)
    _said(ctx, "don't use qwen3.5-4b, it was too slow")
    trainer_set(ctx, base_model="Qwen/Qwen3.5-4B")  # the agent's pick, with no words of theirs: open
    assert RD._picked_by_recipe(ctx)
    _said(ctx, "the assistant said Qwen3-1.7B", role="assistant")
    with pytest.raises(ToolError, match="not in any message the person wrote"):
        trainer_set(ctx, base_model="Qwen/Qwen3-1.7B", said="Qwen3-1.7B")
    _said(ctx, "ok post train qwen3.5 9b on my modal")
    trainer_set(ctx, base_model="Qwen/Qwen3.5-9B", said="post train qwen3.5 9b")
    assert not RD._picked_by_recipe(ctx)
    trainer_set(ctx, train_gpu="H100")  # only the GPU changes: still theirs
    assert not RD._picked_by_recipe(ctx)


def test_a_recipe_that_quotes_the_persons_choice_fixes_the_model(tmp_path):
    from opentrain.kernel.tools import recipe_design as RD

    ctx = _filing(tmp_path)
    _said(ctx, "train qwen3.5 4b on this")
    RD.recipe_file(ctx, **{**RECIPE, "base_model": "Qwen/Qwen3.5-4B",
                           "model_why": {"why": "they chose it", "url": "said:train qwen3.5 4b"}})
    assert not RD._picked_by_recipe(ctx)


def test_an_import_that_drops_most_rows_as_duplicates_says_so_and_a_wrong_one_can_be_deleted(tmp_path):
    """Rows that are the same whole row (same question, same answer) are kept once on import: the import says how
    many it dropped and why, and a dataset imported wrong can be deleted."""
    import json

    from opentrain.kernel.tools.data import dataset_edit, dataset_import

    ctx = _chat(tmp_path, agent="train")

    async def ask(*a, **kw):  # the person allows the read
        return None

    ctx.ask = ask
    rows = [{"task": f"t{t}", "attempt": a, "passed": a == 0} for t in range(3) for a in range(8)]
    (tmp_path / "attempts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = asyncio.run(dataset_import(ctx, "attempts", path=str(tmp_path / "attempts.jsonl"), input_key="task",
                                     output_key="passed", heldout=0))
    # 3 tasks x 8 attempts, each answer True or False: 6 distinct rows, 18 the same whole row again
    assert out["duplicates"] == 18 and out["added_train"] == 6
    assert "18 the same whole row" in out["dropped"] and "input_template" in out["dropped"]
    assert dataset_edit(ctx, "attempts", delete=True) == {"deleted": "attempts"}
    from opentrain.data.datasets import Datasets

    assert not Datasets(ctx.project.state).exists("attempts")


def test_model_search_can_ask_for_rerankers_and_says_they_train_custom(monkeypatch, tmp_path):
    """Model search can ask for other kinds of model than language models, and says they train custom."""
    from opentrain.kernel.tools.train import model_search
    from opentrain.recipes import models

    asked = []

    def fetch(url, timeout=15):
        asked.append(url)
        if "text-ranking" in url:
            return [{"id": "BAAI/bge-reranker-v2-m3", "pipeline_tag": "text-ranking", "downloads": 9, "tags": [],
                     "safetensors": {"total": 568_000_000}}]
        return []

    monkeypatch.setattr(models, "_fetch", fetch)
    out = model_search(_chat(tmp_path, agent="recipe"), query="reranker", kind="ranking", trainer="modal")
    assert any("pipeline_tag=text-ranking" in u for u in asked)
    assert not any("pipeline_tag=text-generation" in u for u in asked)
    (row,) = out["models"]
    assert row["id"] == "BAAI/bge-reranker-v2-m3" and row["trains"] == "custom" and "custom recipe" in out["note"]
    with pytest.raises(ToolError, match="kind is one of"):
        model_search(_chat(tmp_path, agent="recipe"), kind="robots")


def test_a_github_link_is_read_at_the_version_it_names():
    """A file, a folder or a release on GitHub is read at the ref the link names."""
    from opentrain.recipes import research as R

    def get(url, timeout=20):
        assert url == "https://raw.githubusercontent.com/example-org/lib/v2.4.0/lib/core/config.py"
        return b"class Config:\n    max_length: int = 1024\n"

    def get_json(url):
        if url.endswith("/releases/tags/v2.4.0"):
            return {"name": "v2.4.0", "published_at": "2026-11-02T00:00:00Z", "body": "Fix loss scaling"}
        assert "/contents/lib/core?ref=v2.4.0" in url
        return [{"type": "file", "path": "lib/core/config.py"}]

    text, via = R.read_page("https://github.com/example-org/lib/blob/v2.4.0/lib/core/config.py", get, get_json)
    assert "max_length" in text and via == "github-raw"
    text, via = R.read_page("https://github.com/example-org/lib/releases/tag/v2.4.0", get, get_json)
    assert "Fix loss scaling" in text and via == "github-api"
    text, _ = R.read_page("https://github.com/example-org/lib/tree/v2.4.0/lib/core", get, get_json)
    assert "config.py" in text and "at v2.4.0" in text


def test_a_page_that_loads_by_script_is_read_again_through_a_reader():
    from opentrain.recipes import research as R

    prose = " ".join(["The model ranks passages for a query and returns the best ones quickly."] * 6)

    def get(url, timeout=20):
        if url.startswith("https://r.jina.ai/"):
            return prose.encode()
        return b"<html><body><div id=app></div></body></html>"

    text, via = R.read_page("https://example.com/blog/rerankers", get, lambda u: {})
    assert via == "jina-reader" and "ranks passages" in text


def test_a_paper_read_with_no_matching_section_gives_the_abstract_and_outline():
    """A paper with no section matching the ask still gives its abstract and outline."""
    from opentrain.recipes import research as R

    page = ('<title>A paper</title><h2 class="ltx_title ltx_title_section">Abstract</h2><p>The method is '
            'fast.</p><h2 class="ltx_title ltx_title_section">4 Experiments</h2><p>Results.</p>')
    out = R.read("2406.15657", ["latency"], get=lambda url, timeout=30: page.encode())
    assert out["sections"] is None and "outline" in out and "ask again" in out["next"]


def test_a_project_path_in_the_mix_is_told_to_be_named(monkeypatch):
    """A project:<path> in the mix is where a dataset comes from, not its name: the refusal says to name it."""
    from types import SimpleNamespace

    from opentrain.kernel.tools import recipe_design as rd

    r = SimpleNamespace(data_recipe={"mix": {"project:chats/": 1.0}}, kind="answer",
                        datasets=[SimpleNamespace(name="project:chats/")])
    monkeypatch.setattr(rd, "project_data", lambda ctx: set())
    out = rd.unmixable(None, r)
    assert out and "not its name" in out[0] and "'chats'" in out[0]


def test_a_price_waits_for_the_recipe(tmp_path):
    from opentrain.kernel.tools.train import train_estimate

    ctx = _filing(tmp_path)
    _pick(ctx)  # a model alone prices nothing: the recipe picks the data and the method the price is for
    with pytest.raises(ToolError, match="no recipe yet"):
        train_estimate(ctx)


def test_training_data_a_teacher_or_a_build_makes_waits_for_the_recipe(tmp_path):
    """Research comes before paid training data: building the set, labelling or generating training rows with a
    teacher wait for the recipe at any size; evaluation rows (heldout=1) do not."""
    from opentrain.kernel.tools import data
    from opentrain.kernel.tools.train import data_build

    ctx = _chat(tmp_path, agent="train")
    with pytest.raises(ToolError, match="labelling training rows with a teacher comes after research starts"):
        data.dataset_label(ctx, "d", limit=1)
    with pytest.raises(ToolError, match="building the training set comes after research starts"):
        data_build(ctx)
    with pytest.raises(ToolError, match="generating training rows with a teacher comes after research starts"):
        data.dataset_generate(ctx, "d", "write questions about the product", limit=1)
    with pytest.raises(Exception) as got:
        data.dataset_generate(ctx, "d", "write questions about the product", heldout=1.0)
    assert "after research starts" not in str(got.value)  # evaluation rows come first: past the gate


def test_naming_a_design_in_recipe_set_does_not_open_the_gate(tmp_path):
    from opentrain.kernel.tools.train import has_recipe, recipe_set

    ctx = _chat(tmp_path, agent="train")
    with pytest.raises(ToolError, match="design is set by `recipe design` only"):
        recipe_set(ctx, training={"design": "made-up"})
    assert not has_recipe(ctx.project, ctx.session_id)

def test_research_asked_for_as_research_goes_to_the_team_not_to_the_agents_own_searches(tmp_path, monkeypatch):
    """The main agent searching by itself in a chat with no recipe is told a recommendation comes from `recipe design`
    (the lead, researchers and review); nothing is refused. Once a recipe is filed, or for the research team's own
    reads, the note is not there."""
    from opentrain.kernel import prompt
    from opentrain.kernel.tools import research as T
    from opentrain.kernel.tools import train

    monkeypatch.setattr(T.R, "search", lambda *a, **k: {"results": []})
    monkeypatch.setattr(T.R, "read_page", lambda url: ("a model card", "hf-raw-card"))
    main = _chat(tmp_path, agent="train")
    assert "recipe design" in T.research_search(main, ["speech model fine-tuning"])["research_team"]
    assert "recipe design" in T.page_read(main, "https://huggingface.co/example/model")["research_team"]
    assert "research_team" not in T.research_search(_chat(tmp_path, agent="researcher"), ["speech model"])
    monkeypatch.setattr(train, "has_recipe", lambda project, sid: True)
    assert "research_team" not in T.research_search(main, ["an error it has not seen"])
    assert '"Research X", "how should I train X"**: `recipe design`' in prompt.DEFAULT


def test_research_lead_and_researchers_read_the_task_files_goal_and_observations(tmp_path, monkeypatch):
    """The lead once said "I haven't read BRIEF.md" and researched a whole public benchmark: the person's files
    that describe the task, and the main agent's goal and observations, reach every research brief."""
    import types

    from opentrain.kernel.tools import general
    from opentrain.kernel.tools import recipe_design as RD

    ctx = _filing(tmp_path)
    (tmp_path / "BRIEF.md").write_text("Score: mean over three slices: single, multiple, parallel calls.")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "rules.txt").write_text("Only the base checkpoint may be shipped.")
    (tmp_path / "rows.jsonl").write_text('{"x": 1}\n')  # data, not a description
    (tmp_path / "huge.md").write_text("x" * (RD.TEXT_BYTES + 1))
    _said(ctx, "Read BRIEF.md and docs/rules.txt. Improve the model.")
    seen = []

    async def fake(c, agent, text, description="", session_id=None):
        seen.append((agent, text))
        sid = ctx.project.store.create("session", {"title": agent, "metadata": {
            "research_plan": [{"question": "q1", "goal": "g"}, {"question": "q2", "goal": "g"}],
            "research_found": {"findings": []}}})["id"]
        return types.SimpleNamespace(metadata={"session_id": sid}, output="")

    async def no_search(*a, **k):
        return []

    monkeypatch.setattr(general, "_subagent", fake)
    monkeypatch.setattr(RD, "first_search", no_search)
    asyncio.run(RD.research(ctx, ctx.session_id, [], {}, ["Improve the model."], goal="call tools on live requests",
                            observations="dev has 42 rows"))
    briefs = [t for a, t in seen if a in ("lead", "researcher") and not t.startswith("Review brief")]  # the review
    # continues the lead's own session, which already holds its brief
    assert {a for a, _ in seen} >= {"lead", "researcher"} and len(briefs) >= 3
    for t in briefs:
        assert "single, multiple, parallel" in t and "Only the base checkpoint" in t and "project:docs/rules.txt" in t
        assert "call tools on live requests" in t and "dev has 42 rows" in t
        assert '{"x": 1}' not in t and "x" * 100 not in t
    text, _ = RD.brief(ctx, "call tools")
    assert "project:BRIEF.md" in text and "single, multiple, parallel" in text


def test_the_recipe_steers_to_measured_numbers_and_the_shipped_model_trains_on_its_own_dev_rows():
    """Unmeasured beliefs cut data (a finding's 50-100 hours cut to fit a budget nobody priced; 100K+ public rows
    dismissed as too slow), and a measurement split was shipped untrained: the skills say to measure and to train
    the shipped model on what the run held out only to choose."""
    from pathlib import Path

    import opentrain

    agents = Path(opentrain.__file__).parent / "agents"
    recipe = " ".join((agents / "recipe.md").read_text().split())
    lead = " ".join((agents / "lead.md").read_text().split())
    for rule in ("never call it free", "a subset fits any time limit", "as many as it takes to tell the formats apart",
                 "Do not state which token ends a training target", "goes back into training for the model it ships",
                 "(`heldout=1` datasets, sealed rows) never trains", "keep the finding's amount as an option"):
        assert rule in recipe, rule
    assert "price` before cutting scope for cost" in lead and "Scope first" in lead


def test_promote_says_the_shipped_version_trains_on_the_runs_own_dev_rows():
    from opentrain.kernel.tools.data import tools

    promote = next(t for t in tools() if t.name == "dataset_promote")
    assert "trained on everything you held out only to choose the recipe" in promote.description


# ------------------------------------------------------------------ research runs beside the work, never before it


def test_the_gate_opens_once_research_has_started_and_stays_shut_without_it(tmp_path):
    """GPUs sat idle 5-30 minutes a run while `recipe design` held the turn and every training step was refused.
    The gate now opens when research starts, not when it files; with no research started it stays shut, and a
    research job that failed or was stopped counts as not started."""
    from opentrain.kernel.tools.train import after_recipe, need_model, needs_recipe_first, research_open
    from opentrain.recipes.recipe import write_meta

    ctx = _filing(tmp_path)
    p, sid = ctx.project, ctx.session_id
    assert not research_open(p, sid) and "after research starts" in needs_recipe_first(ctx, ["train"])
    assert "returns at once" in needs_recipe_first(ctx, ["train"])  # it says to start research, not to wait
    with pytest.raises(ToolError, match="after research starts"):
        after_recipe(ctx, "building the training set")
    with pytest.raises(ToolError, match="no recipe yet"):
        need_model(ctx)
    job = p.store.create("job", {"session_id": sid, "kind": "subagent", "title": "recipe: x", "state": "running",
                                 "recipe_design": True})
    write_meta(p, sid, {"recipe_research": {"started_at": 1.0, "job": job["id"]}}, keys=("recipe_research",))
    assert research_open(p, sid) and needs_recipe_first(ctx, ["train", "teach"]) is None
    after_recipe(ctx, "building the training set")  # data can be built while research runs
    with pytest.raises(ToolError, match="no model chosen yet.*recipe trainer base_model="):
        need_model(ctx)  # the recipe picks the model when it files; the agent may pick one to start now
    _pick(ctx)
    assert need_model(ctx).base_model == "Qwen/Qwen3.5-4B"
    p.store.update("job", job["id"], {"state": "succeeded"})
    assert research_open(p, sid)  # it ended with its report: research happened
    for state in ("failed", "cancelled"):
        p.store.update("job", job["id"], {"state": state})
        assert not research_open(p, sid), state  # start it again


def _design_chat(live, name, parent, child, child_delay=0.0):
    from test_tools import _split

    c = live.client(live.proj)
    sp = _split(name, parent, child, child_delay=child_delay)
    s = c.post("/api/session", {"model": f"scripted/{name}",
                                "permissions": [{"action": "*", "resource": "*", "effect": "allow"}]})
    sp.parent_sid = s["id"]
    c.post(f"/api/session/{s['id']}/prompt", {"text": "train a support helper"})
    p = live.hub.project(live.proj)
    return c, s, sp, p, p.services["jobs"], p.services["runner"]


def _calls(c, sid, name="recipe_design"):
    return [p["tool"] for m in c.get(f"/api/session/{sid}/message") for p in m["parts"]
            if p["type"] == "tool" and p["tool"]["name"] == name]


def test_recipe_design_returns_at_once_and_its_result_wakes_the_chat(live):
    """The design runs as a job: the turn goes on while the recipe agent works, the gate is open meanwhile, and the
    design's result (here: no recipe filed) reaches the chat as a reminder."""
    from test_tools import _until

    from opentrain.kernel.tools.train import research_open

    c, s, sp, p, jobs, runner = _design_chat(
        live, "rdbg", [[{"tool": "recipe_design", "input": {"goal": "a support helper"}}], ["carrying on"],
                       ["noted"]],
        [["one", "two", "three"]], child_delay=1.0)
    job = _until(lambda: next((j for j in jobs.list(s["id"]) if j.get("recipe_design")), None))
    call = _until(lambda: next((t for t in _calls(c, s["id"]) if t["state"] == "completed"), None))
    assert f"Research started as job {job['id']}" in call["output"] and "do not poll" in call["output"]
    assert jobs.get(job["id"])["state"] == "running" and sp.started  # it returned while the recipe agent works
    meta = c.get(f"/api/session/{s['id']}")["metadata"]
    assert meta["recipe_research"]["job"] == job["id"] and research_open(p, s["id"])
    assert _until(lambda: jobs.get(job["id"])["state"] == "succeeded")
    told = _until(lambda: [pt["text"] for m in c.get(f"/api/session/{s['id']}/message") if m["role"] == "synthetic"
                           for pt in m["parts"] if job["id"] in (pt.get("text") or "")])
    assert "No recipe was filed" in told[0]


def test_a_second_design_while_one_runs_returns_the_running_one(live):
    from test_tools import _until

    c, s, sp, p, jobs, runner = _design_chat(
        live, "rdtwo", [[{"tool": "recipe_design", "input": {"goal": "a support helper"}}],
                        [{"tool": "recipe_design", "input": {"goal": "a support helper, again"}}], ["ok"], ["ok"]],
        [["one", "two", "three", "four"]], child_delay=1.0)
    calls = _until(lambda: [t for t in _calls(c, s["id"]) if t["state"] == "completed"][1:] and _calls(c, s["id"]))
    job = next(j for j in jobs.list(s["id"]) if j.get("recipe_design"))
    assert "already running" in calls[1]["output"] and job["id"] in calls[1]["output"]
    assert len([j for j in jobs.list(s["id"]) if j.get("recipe_design")]) == 1
    jobs.cancel(job["id"], quiet=True)


def test_stop_stops_a_background_recipe_design_and_its_subagents(live):
    """The person's Stop cancels the design's job without waking the chat, stops the subagent it runs, and leaves
    no job following that subagent."""
    from test_tools import _until

    c, s, sp, p, jobs, runner = _design_chat(
        live, "rdstop", [[{"tool": "recipe_design", "input": {"goal": "a support helper"}}], ["carrying on"]],
        [["one", "two", "three", "four", "five"]], child_delay=2.0)
    job = _until(lambda: next((j for j in jobs.list(s["id"]) if j.get("recipe_design")), None))
    _until(lambda: sp.started)
    _until(lambda: not runner.busy(s["id"]))
    got = c.post(f"/api/session/{s['id']}/interrupt", {"stop_subagents": True})
    assert got["subagents"] >= 1
    assert _until(lambda: jobs.get(job["id"])["state"] == "cancelled")
    kids = [x for x in c.get("/api/session", children="1") if x.get("parent_id") == s["id"]]
    assert kids and not any(runner.busy(k["id"]) for k in kids)
    import time

    time.sleep(1.0)  # a job left following its subagent, or a design going on, would show by now
    assert [j for j in jobs.list(s["id"]) if j["kind"] == "subagent" and j["id"] != job["id"]] == []
    assert len([x for x in c.get("/api/session", children="1") if x.get("parent_id") == s["id"]]) == len(kids)
    assert not runner.busy(s["id"])

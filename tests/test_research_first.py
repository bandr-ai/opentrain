"""Research comes first: `recipe design` runs in the background, and until it files a recipe a plan that trains and
every job that trains are held, and the agent is told to wait for it rather than answer from its own reading. Only the
person's own words go without it. The recipe agent sees the person's own files, and cites them before they are
imported."""

import asyncio
import time
import types

import pytest
from test_recipe_design import RECIPE, _chat, _filing, _said

from opentrain.kernel.tool import ToolError

pytestmark = pytest.mark.no_recipe


def _pick(ctx, model="Qwen/Qwen3.5-4B"):
    from opentrain.kernel.tools.train import trainer_set

    trainer_set(ctx, base_model=model)


def test_a_model_set_before_any_recipe_trains_and_only_no_model_refuses(tmp_path):
    """Whether a recipe is filed is a fact, never a refusal: the one thing that refuses is having no model."""
    from opentrain.kernel.tools.train import has_recipe, need_model

    ctx = _filing(tmp_path)
    with pytest.raises(ToolError, match="no base model is chosen"):
        need_model(ctx)
    _pick(ctx)  # the agent set a model before any research
    assert not has_recipe(ctx.project, ctx.session_id)
    assert need_model(ctx).base_model == "Qwen/Qwen3.5-4B"


STEPS = [{"kind": "eval", "label": "base"},
         {"kind": "command", "label": "their train.py", "implements": ["method"], "estimate_usd": 0.5},
         {"kind": "train", "label": "SFT", "estimate_usd": 1.0}]


def _design(ctx, state="running", **extra):
    """A `recipe design` job of the chat, as `background` records one."""
    return ctx.project.store.create("job", {"session_id": ctx.session_id, "kind": "subagent", "title": "recipe: x",
                                            "state": state, "recipe_design": True,
                                            "time": {"created": time.time(), "started": time.time() - 240}, **extra})


def test_a_plan_that_trains_waits_for_the_research_and_one_that_only_measures_does_not(tmp_path):
    """2026-12-24: a pretraining plan was set from one search and no paper opened, approved and run; the research
    was started three days later. A plan that trains is now held until a recipe is filed, and says how to get one."""
    from opentrain.kernel.tools.train import plan_set

    ctx = _chat(tmp_path, agent="train")
    with pytest.raises(ToolError, match="comes after OpenTrain's research. Start `recipe design`") as held:
        plan_set(ctx, "r", STEPS)
    assert "end your turn" in str(held.value) and "no recommendation of your own" in str(held.value)
    assert "plan" not in (ctx.project.session(ctx.session_id).get("metadata") or {})
    for kind in ("teach", "ladder", "prompt", "rewrite", "sample_version"):  # each trains or builds for it
        with pytest.raises(ToolError, match="research"):
            plan_set(ctx, "r", [{"kind": kind, "label": kind, "estimate_usd": 1.0}])
    with pytest.raises(ToolError, match="research"):  # a script that trains
        plan_set(ctx, "r", [{"kind": "command", "label": "SFT", "method": "sft", "estimate_usd": 1.0}])
    out = plan_set(ctx, "r", [{"kind": "eval", "label": "score the base"},  # it only measures, on their own harness too
                              {"kind": "command", "label": "the base on their harness", "estimate_usd": 0.5}])
    assert out["recipe"] == "no recipe is filed for this chat yet; no `recipe design` is running"


def test_while_research_runs_the_hold_says_how_far_it_is_and_to_wait(tmp_path):
    from opentrain.kernel.tools.train import plan_set

    ctx = _chat(tmp_path, agent="train")
    job = _design(ctx, research={"said": "3 researchers are reading", "questions": [
        {"id": "1.1", "state": "done"}, {"id": "1.2", "state": "working"}, {"id": "1.3", "state": "failed"}]})
    with pytest.raises(ToolError) as held:
        plan_set(ctx, "r", STEPS)
    said = str(held.value)
    assert f"running as job {job['id']}" in said and "3 researchers are reading, 2 of 3 questions answered" in said
    assert "4 min so far" in said and "end your turn" in said and "`recipe skip`" in said


@pytest.mark.parametrize("state,error,said", [("failed", "the server restarted during the job", "failed: the server restarted"),
                                              ("cancelled", "cancelled by the person", "was stopped (cancelled by the person)"),
                                              ("succeeded", None, "filed no recipe")])
def test_a_design_that_ended_without_a_recipe_holds_and_says_what_happened(tmp_path, state, error, said):
    from opentrain.kernel.tools.train import research_hold

    ctx = _chat(tmp_path, agent="train")
    job = _design(ctx, state=state, error=error)
    why = research_hold(ctx.project, ctx.session_id, "a plan that trains")
    assert f"(job {job['id']}) {said}" in why and "Start `recipe design` again" in why
    assert "ask the person whether to go without it" in why


def test_a_plan_approved_before_its_research_waits_at_its_training_step(tmp_path):
    """A chat planned before this hold (its plan approved, no research): its training waits at the step, scoring
    the base does not."""
    from opentrain.kernel import plan
    from opentrain.kernel.tools.train import _plan_step, plan_set, research_hold

    ctx = _chat(tmp_path, agent="train")
    skip = types.SimpleNamespace(project=ctx.project, session_id=ctx.session_id)
    ctx.project.store.update("session", ctx.session_id, {"metadata": {"research_skipped": {"quote": "x"}}})
    plan_set(ctx, "r", STEPS)  # set while research was not asked for
    plan.approve(ctx.project, ctx.session_id)
    ctx.project.store.update("session", ctx.session_id, {"metadata": {"research_skipped": None}})
    assert research_hold(skip.project, skip.session_id, "x")
    assert _plan_step(ctx, "eval") == "s1"
    for kind in ("train", "command"):
        with pytest.raises(ToolError, match=f"this {kind} job comes after OpenTrain's research"):
            _plan_step(ctx, kind)


def test_a_free_training_run_waits_for_the_research_and_a_helper_script_does_not(tmp_path):
    """2026-12-24: Model A trained on the person's laptop for free, before any research: a free job with a training
    method is held too. A helper script (no method, named for no training step) is not."""
    from opentrain.kernel.tools.command import job_command

    ctx = _chat(tmp_path, agent="train")
    with pytest.raises(ToolError, match=r"a training run \(sft\) comes after OpenTrain's research"):
        job_command(ctx, "Model A", command="python train.py", method="sft")
    try:
        job_command(ctx, "count rows", command="wc -l data.jsonl")
    except Exception as exc:  # noqa: BLE001 - this test has no job runner; any other reason is fine
        assert "research" not in str(exc), str(exc)


def test_only_the_persons_words_go_without_the_research(tmp_path):
    from opentrain.kernel.tools.train import plan_set, recipe_skip, research_hold

    ctx = _chat(tmp_path, agent="train")
    cancelled = []
    ctx.project.services["jobs"] = types.SimpleNamespace(cancel=lambda jid, **k: cancelled.append((jid, k)))
    job = _design(ctx)
    _said(ctx, "the assistant can skip research", role="assistant")
    with pytest.raises(ToolError, match="not the person's words"):
        recipe_skip(ctx, "skip research")
    _said(ctx, "no research needed, just train it on my data")
    out = recipe_skip(ctx, "no research needed")
    assert out["skipped"] and "nothing was researched" in out["note"]
    assert cancelled == [(job["id"], {"by": "the person (go without research)", "quiet": True})]
    assert research_hold(ctx.project, ctx.session_id, "x") is None
    assert plan_set(ctx, "r", STEPS)["steps"]


def test_with_nobody_to_ask_the_agent_may_go_on_once_a_design_failed(tmp_path):
    """Autonomous mode: designs that keep failing would be started again for ever, since only the person could skip."""
    from opentrain.kernel.tools.train import recipe_skip, research_hold

    ctx = _chat(tmp_path, agent="train")
    with pytest.raises(ToolError, match="not the person's words"):
        recipe_skip(ctx)
    ctx.project.store.update("session", ctx.session_id, {"metadata": {"autonomous": {"at": time.time()}}})
    with pytest.raises(ToolError, match="not the person's words"):  # nothing was tried yet
        recipe_skip(ctx)
    _design(ctx, state="failed", error="no search answered")
    job = _design(ctx)
    with pytest.raises(ToolError, match="not the person's words"):  # one still runs
        recipe_skip(ctx)
    ctx.project.store.update("job", job["id"], {"state": "failed", "error": "no search answered"})
    why = research_hold(ctx.project, ctx.session_id, "a plan that trains")
    assert "2 ended without one so far" in why and "no search answered" in why and "nobody is here to ask" in why
    assert "quote" not in recipe_skip(ctx) and research_hold(ctx.project, ctx.session_id, "x") is None


def test_an_outside_agents_chat_is_never_held(tmp_path):
    """`opentrain bridge`: OpenTrain never sees that person's messages, so it cannot hold their work for an answer
    only they could give."""
    from opentrain.kernel.tools.train import research_hold

    ctx = _chat(tmp_path, agent="outside")
    ctx.project.store.update("session", ctx.session_id, {"metadata": {"outside": True}})
    assert research_hold(ctx.project, ctx.session_id, "a plan that trains") is None


def test_while_the_team_reads_the_main_agent_does_not_research_or_write_up_on_its_own(tmp_path, monkeypatch):
    """2026-12-27: with the research running, the main agent read four papers itself, wrote "my own write-up" in
    Live and recommended from it, a minute after the team started. Its own reads and Live pages now wait; the
    team's reads, a page this machine serves and pages on data, scores and runs do not."""
    from opentrain.kernel.tools import artifacts as A
    from opentrain.kernel.tools import research as T

    monkeypatch.setattr(T.R, "search", lambda *a, **k: {"results": []})
    monkeypatch.setattr(T.R, "read", lambda *a, **k: {"title": "a paper"})
    monkeypatch.setattr(T.R, "read_page", lambda url, **k: ("a page", "hf-raw-card"))
    main = _chat(tmp_path, agent="train")
    _design(main)
    _said(main, "start from https://huggingface.co/datasets/acme/journeys, please.")
    _said(main, "the agent says https://example.com/x", role="assistant")
    for read in (lambda: T.research_search(main, ["semantic ids"]), lambda: T.paper_read(main, "arxiv:2510.07784"),
                 lambda: T.page_read(main, "https://example.com/x"),
                 lambda: T.page_read(main, "https://arxiv.org/abs/2510.07784"),
                 lambda: T.page_read(main, "https://huggingface.co/x/y/raw/main/config.json", local=True)):
        with pytest.raises(ToolError, match="research team is reading for this chat now"):
            read()
    assert T.page_read(main, "http://127.0.0.1:7487/api/health", local=True)["text"] == "a page"
    assert T.page_read(main, "https://huggingface.co/datasets/acme/journeys")["text"] == "a page"  # they gave the link
    for tab in (None, "data"):
        with pytest.raises(ToolError, match="Not made: OpenTrain's research team"):
            A.artifact_make(main, kind="research_summary", title="Which approach", tab=tab,
                            blocks=[{"type": "text", "text": "x"}])
    assert A.artifact_make(main, kind="system_map", title="How it fits", blocks=[{"type": "text", "text": "x"}])
    child = main.project.store.create("session", {"title": "find data", "parent_id": main.session_id})
    finder = types.SimpleNamespace(project=main.project, session_id=child["id"], agent=types.SimpleNamespace(name="data"))
    T.research_search(finder, ["shopping journeys"])  # a subagent does what it was started for
    assert A.artifact_make(main, kind="data_journeys", title="Journeys", blocks=[{"type": "text", "text": "x"}])
    researcher = types.SimpleNamespace(project=main.project, session_id=main.session_id,
                                       agent=types.SimpleNamespace(name="researcher"))
    T.research_search(researcher, ["semantic ids"])  # the team's own reads go on


def test_the_design_records_how_far_it_is_on_its_job(tmp_path):
    """The chat showed the research as a finished step while it ran for 15 minutes: the job now carries its phase,
    each question and what its researcher last did, which the app shows."""
    from opentrain.kernel.tools import recipe_design as RD

    ctx = _chat(tmp_path, agent="train")
    job = _design(ctx)
    bg = types.SimpleNamespace(project=ctx.project, design_job=job["id"])
    RD.stage(bg, "reading", "2 researchers are reading",
             questions=[{"id": "1.1", "question": "q1", "state": "working"}, {"id": "1.2", "question": "q2", "state": "working"}])
    RD._seen_step(bg, "recipe: research 1.2", "ses_r2", {"tool": {"name": "paper_read", "title": "arxiv:2510.07784"}})
    RD._seen_step(bg, "recipe: research 1.2", "ses_r2", {"tool": {"name": "findings_file", "title": ""}})
    RD.answered(bg, "1.1", "done")
    RD._seen_step(bg, "recipe: design", "ses_rc", {"tool": {"name": "dataset_search", "title": "journeys"}})
    r = ctx.project.store.get("job", job["id"])["research"]
    assert r["phase"] == "reading" and r["said"] == "2 researchers are reading" and r["reads"] == 2
    assert r["questions"][0]["state"] == "done"
    assert r["questions"][1] == {"id": "1.2", "question": "q2", "state": "working", "session": "ses_r2",
                                 "last": "findings_file", "reads": 1}
    assert r["recipe"] == {"session": "ses_rc", "last": "dataset_search: journeys"}
    RD.stage(types.SimpleNamespace(project=ctx.project), "x", "y")  # a job with no design (a map): nothing recorded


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


def test_training_data_a_teacher_or_a_build_makes_does_not_wait_for_the_recipe(tmp_path):
    """Building the set, labelling or generating training rows with a teacher are open before a recipe files:
    whatever else they refuse for, it is never that no recipe is filed."""
    from opentrain.kernel.tools import data
    from opentrain.kernel.tools.train import data_build

    ctx = _chat(tmp_path, agent="train")
    for call in (lambda: data.dataset_label(ctx, "d", limit=1), lambda: data_build(ctx),
                 lambda: data.dataset_generate(ctx, "d", "write questions about the product", limit=1)):
        try:
            call()
        except Exception as exc:  # noqa: BLE001 - another reason (no dataset "d") is fine
            assert "after the recipe" not in str(exc) and "no recipe" not in str(exc), str(exc)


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
    assert '"Research X", "how should I train X", a plan, which model, method or data**: `recipe design`' in prompt.DEFAULT
    assert "never your own reading beside it" in prompt.DEFAULT and "Plans and training wait for its recipe" in prompt.DEFAULT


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


def test_the_recipe_steers_to_measured_numbers_and_no_rule_drops_data_or_forces_a_retrain():
    """Unmeasured beliefs cut data (a finding's 50-100 hours cut to fit a budget nobody priced; 100K+ public rows
    dismissed as too slow). Two rules then decided what a measurement should have: a licence dropped a dataset from
    training and eval (round 10 search-picks lost its web half, 0.854 to 0.789, unseen), and a full retrain on the
    dev rows ran whatever it cost (dictation: $5, 70 min). Both are options with a price."""
    from pathlib import Path

    import opentrain

    agents = Path(opentrain.__file__).parent / "agents"
    recipe = " ".join((agents / "recipe.md").read_text().split())
    lead = " ".join((agents / "lead.md").read_text().split())
    for rule in ("never call it free", "a subset fits any time limit", "as many as it takes to tell the formats apart",
                 "Do not state which token ends a training target", "not for its size, its licence,",
                 "Put it in `options` with its price and the rows it adds",
                 "(`heldout=1` datasets, sealed rows) never trains", "keep the finding's amount as an option"):
        assert rule in recipe, rule
    assert "price` before cutting scope for cost" in lead and "Scope first" in lead


def test_promote_orders_no_retrain_and_says_what_never_trains():
    from opentrain.kernel.tools.data import tools

    promote = next(t for t in tools() if t.name == "dataset_promote")
    assert "sealed rows never train" in promote.description and "The version you ship is trained" not in promote.description


# ------------------------------------------------------------------ research runs beside the work, never before it


def test_a_running_design_is_stated_and_a_model_can_be_picked_meanwhile(tmp_path):
    from opentrain.kernel.tools.train import has_recipe, need_model, recipe_state

    ctx = _filing(tmp_path)
    p, sid = ctx.project, ctx.session_id
    job = _design(ctx)
    assert not has_recipe(p, sid)
    assert recipe_state(ctx) == f"no recipe is filed for this chat yet; `recipe design` is running as job {job['id']}"
    _pick(ctx)
    assert need_model(ctx).base_model == "Qwen/Qwen3.5-4B"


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

    c, s, sp, p, jobs, runner = _design_chat(
        live, "rdbg", [[{"tool": "recipe_design", "input": {"goal": "a support helper"}}], ["carrying on"],
                       ["noted"]],
        [["one", "two", "three"]], child_delay=1.0)
    job = _until(lambda: next((j for j in jobs.list(s["id"]) if j.get("recipe_design")), None))
    call = _until(lambda: next((t for t in _calls(c, s["id"]) if t["state"] == "completed"), None))
    assert f"OpenTrain's research started as job {job['id']}" in call["output"]
    assert "Plans and training are held until it is filed" in call["output"] and "end your turn" in call["output"]
    assert "stays open meanwhile" not in call["output"]
    assert jobs.get(job["id"])["state"] == "running"  # it returned while the recipe agent works
    assert _until(lambda: sp.started)
    assert _until(lambda: jobs.get(job["id"])["state"] == "succeeded")
    r = jobs.get(job["id"])["research"]  # what the app shows while it runs
    assert r["phase"] == "designing" and r["said"].startswith("the recipe agent")
    told = _until(lambda: [pt["text"] for m in c.get(f"/api/session/{s['id']}/message") if m["role"] == "synthetic"
                           for pt in m["parts"] if job["id"] in (pt.get("text") or "")])
    assert "No recipe was filed" in told[0]


def test_a_map_runs_beside_the_chat_and_a_second_call_returns_the_running_one(live, monkeypatch):
    from test_tools import _until

    from opentrain.kernel.tools import recipe_design as RD

    async def no_search(*a, **k):  # the first search asks the web
        return []

    monkeypatch.setattr(RD, "first_search", no_search)
    c, s, sp, p, jobs, runner = _design_chat(
        live, "mapbg", [[{"tool": "field_map", "input": {"question": "how do people build this"}}],
                        [{"tool": "field_map", "input": {}}], ["answering meanwhile"], ["noted"]],
        [["one", "two", "three"]], child_delay=1.0)
    job = _until(lambda: next((j for j in jobs.list(s["id"]) if j.get("field_map")), None))
    done = lambda: [t for t in _calls(c, s["id"], "field_map") if t["state"] == "completed"]  # noqa: E731
    first, second = _until(lambda: done() if len(done()) == 2 else None)
    assert f"The map started as job {job['id']}" in first["output"] and f"already running for this chat as job {job['id']}" in second["output"]
    assert _until(lambda: jobs.get(job["id"])["state"] == "succeeded")
    told = _until(lambda: [pt["text"] for m in c.get(f"/api/session/{s['id']}/message") if m["role"] == "synthetic"
                           for pt in m["parts"] if job["id"] in (pt.get("text") or "")])
    assert "No map was filed" in told[0]


MAPPED = {"recipe_map": {"at": 1.0, "approaches": [{"approach": "Distil a big model", "how": "its answers", "evidence": ["https://a.example/x"]}]}}


@pytest.mark.parametrize("when", ["running", "started after", "stuck", "filed during the research"])
def test_a_design_uses_the_map_that_was_still_running(live, monkeypatch, when):
    """A design started beside a map did its own research without it, and the map came too late for the recipe."""
    import asyncio

    from test_tools import _until

    from opentrain.kernel.tool import ToolResult
    from opentrain.kernel.tools import recipe_design as RD
    from opentrain.recipes.recipe import write_meta

    briefs, real = [], RD.brief

    async def map_field(ctx, question=""):
        await asyncio.sleep(30 if when == "stuck" else 1.5)
        write_meta(ctx.project, RD._chat(ctx), MAPPED, keys=("recipe_map",))
        return ToolResult("the table")

    async def research(ctx, chat, *a):
        write_meta(ctx.project, chat, MAPPED, keys=("recipe_map",))
        return ["found"]

    monkeypatch.setattr(RD, "map_field", map_field)
    monkeypatch.setattr(RD, "brief", lambda *a: briefs.append("\n".join(a[4])) or real(*a))
    if when == "stuck":
        monkeypatch.setattr(RD, "MAP_WAIT", 1.0)
    calls = [[{"tool": "field_map", "input": {"question": "how do people build this"}}]]
    design = [{"tool": "recipe_design", "input": {"goal": "a support helper"}}]
    if when == "started after":  # in the agent's next step, while the terms are looked up
        async def meaning(asked, find=None):
            await asyncio.sleep(1)
            return [], {}

        monkeypatch.setattr(RD, "meaning", meaning)
        calls, design = [design], calls[0]
    if when == "filed during the research":
        calls = []
        monkeypatch.setattr(RD, "_map_running", lambda *a: None)
        real_design = RD.design

        async def with_an_old_map(ctx, *a):
            write_meta(ctx.project, RD._chat(ctx), {"recipe_map": {"at": 0.5, "approaches": [
                {"approach": "An older map", "how": "x", "evidence": ["https://a.example/old"]}]}}, keys=("recipe_map",))
            return await real_design(ctx, *a)

        monkeypatch.setattr(RD, "design", with_an_old_map)
        monkeypatch.setattr(RD, "research_on", lambda: True)
        monkeypatch.setattr(RD, "research", research)
    c, s, sp, p, jobs, runner = _design_chat(
        live, "map" + when[:5], [*calls, design, *[["ok"]] * 4], [["done"]])
    call = _until(lambda: next((t for t in _calls(c, s["id"]) if t["state"] == "completed"), None))
    assert ("for map job" in call["output"]) == (when in ("running", "stuck"))
    assert _until(lambda: briefs)
    assert ("Distil a big model" in briefs[0]) == (when != "stuck")
    for j in jobs.list(s["id"], active=True):
        jobs.cancel(j["id"], quiet=True)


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

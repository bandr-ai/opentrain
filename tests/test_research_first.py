"""Research is a required step: nothing that trains, is priced or picks the model runs before `recipe design`
files a recipe. The recipe agent sees the person's own files, and cites them before they are imported.

2026-12-17: across six research-only replays, the main agent picked a model seconds in because a price check
refused without one, plans and training had no recipe check, and the recipe agent could not open the person's
chats, so writing and explainer recipes were refused for citing a folder that was not imported."""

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


def test_every_paid_plan_step_but_an_eval_waits_for_the_recipe(tmp_path):
    """A script can train too: a `command` step waits like `train` does, so no paid step skips research."""
    from opentrain.kernel.plan import KINDS
    from opentrain.kernel.tools.train import needs_recipe_first, plan_set

    ctx = _chat(tmp_path, agent="train")
    for kind in set(KINDS) - {"eval"}:
        assert "after the recipe" in needs_recipe_first(ctx, [kind]), kind
    assert needs_recipe_first(ctx, ["eval"]) is None
    with pytest.raises(ToolError, match="Not planned: command comes after the recipe"):
        plan_set(ctx, "r", [{"kind": "eval", "label": "base"}, {"kind": "command", "label": "their train.py"}])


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
    (tmp_path / "chats" / "a.jsonl").write_text('{"role": "user", "text": "bro"}\n')
    (tmp_path / "notes.md").write_text("what i want")
    text, _ = RD.brief(ctx, "a model that writes like me")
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
    """2026-12-17, 0/8 replay: 8 attempts per task imported with input_key=task kept 40 of 320 rows, silently; the
    agent then marked the bad dataset "SUPERSEDED. Do not use" because nothing could remove it."""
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
    assert out["duplicates"] == 21 and "input_template" in out["warning"]
    assert dataset_edit(ctx, "attempts", delete=True) == {"deleted": "attempts"}
    from opentrain.data.datasets import Datasets

    assert not Datasets(ctx.project.state).exists("attempts")


def test_model_search_can_ask_for_rerankers_and_says_they_train_custom(monkeypatch, tmp_path):
    """Every replay searched one model family by name and only language models could come back: a reranker for
    "pick the best 2 results, on every search" was never a candidate."""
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
    """02-trl replay: the v1.18.2 release page came back empty and the repo at that tag was never opened."""
    from opentrain.recipes import research as R

    def get(url, timeout=20):
        assert url == "https://raw.githubusercontent.com/huggingface/trl/v1.18.2/trl/trainer/sft_config.py"
        return b"class SFTConfig:\n    max_length: int = 1024\n"

    def get_json(url):
        if url.endswith("/releases/tags/v1.18.2"):
            return {"name": "v1.18.2", "published_at": "2026-11-02T00:00:00Z", "body": "Fix GRPO loss scaling"}
        assert "/contents/trl/trainer?ref=v1.18.2" in url
        return [{"type": "file", "path": "trl/trainer/sft_config.py"}]

    text, via = R.read_page("https://github.com/huggingface/trl/blob/v1.18.2/trl/trainer/sft_config.py", get, get_json)
    assert "max_length" in text and via == "github-raw"
    text, via = R.read_page("https://github.com/huggingface/trl/releases/tag/v1.18.2", get, get_json)
    assert "Fix GRPO loss scaling" in text and via == "github-api"
    text, _ = R.read_page("https://github.com/huggingface/trl/tree/v1.18.2/trl/trainer", get, get_json)
    assert "sft_config.py" in text and "at v1.18.2" in text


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
    """Decision-model replay: FIRST came back with sections null; the agent moved on without its abstract."""
    from opentrain.recipes import research as R

    page = ('<title>FIRST</title><h2 class="ltx_title ltx_title_section">Abstract</h2><p>Single token decoding makes '
            'listwise reranking fast.</p><h2 class="ltx_title ltx_title_section">4 Experiments</h2><p>Results.</p>')
    out = R.read("2406.15657", ["latency"], get=lambda url, timeout=30: page.encode())
    assert out["sections"] is None and "outline" in out and "ask again" in out["next"]


def test_a_project_path_in_the_mix_is_told_to_be_named(monkeypatch):
    """2026-12-17 replay: explainer and zero-hints filed mix 'project:chats/' and were refused as a bad name."""
    from types import SimpleNamespace

    from opentrain.kernel.tools import recipe_design as rd

    r = SimpleNamespace(data_recipe={"mix": {"project:chats/": 1.0}}, kind="answer",
                        datasets=[SimpleNamespace(name="project:chats/")])
    monkeypatch.setattr(rd, "project_data", lambda ctx: set())
    out = rd.unmixable(None, r)
    assert out and "not its name" in out[0] and "'chats'" in out[0]


def test_estimate_is_provisional_before_a_recipe_and_does_not_unlock_training(tmp_path):
    from opentrain.kernel.tools.train import need_model, train_estimate

    ctx = _filing(tmp_path)
    _pick(ctx)
    assert train_estimate(ctx)["provisional"]
    with pytest.raises(ToolError, match="no recipe"):
        need_model(ctx)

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


def test_a_plan_that_trains_waits_for_the_recipe_and_an_eval_does_not(tmp_path):
    from opentrain.kernel.tools.train import needs_recipe_first, plan_set

    ctx = _chat(tmp_path, agent="train")
    for kind in ("train", "ladder", "prompt", "teach", "sample_base"):
        assert "comes after the recipe" in needs_recipe_first(ctx, [kind]), kind
    assert needs_recipe_first(ctx, ["eval", "serve", "command", "rewrite", "sample_frontier"]) is None
    with pytest.raises(ToolError, match="Not planned: train comes after the recipe"):
        plan_set(ctx, "r", [{"kind": "eval", "label": "base"}, {"kind": "train", "label": "sft"}])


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
    files = RD.local_files(ctx)
    assert files["chats/"].startswith("folder, 1 files") and files["notes.md"].startswith("file, ")
    text, _ = RD.brief(ctx, "a model that writes like me")
    assert "project:chats/" in text and "public data is unsearched" not in text
    assert RD.local_path(ctx, "chats/") and not RD.local_path(ctx, "../elsewhere") and not RD.local_path(ctx, "nope/")
    mine = {"name": "chats", "url": "project:chats/", "license": "theirs", "size": "1 file", "use": "train"}
    out = RD.recipe_file(ctx, **{**RECIPE, "datasets": [mine], "data_recipe": {},
                                 "sources": [*RECIPE["sources"], {"claim": "their chats", "url": "project:chats/"}],
                                 "model_why": {"why": "the paper fine-tuned it",
                                               "url": "https://arxiv.org/abs/2501.00001"}}).output
    assert "Filed" in out


def test_a_person_named_model_is_theirs_in_any_spelling(tmp_path):
    from opentrain.kernel.tools import recipe_design as RD

    ctx = _filing(tmp_path)
    _said(ctx, "post train qwen3.5 4b on my modal")
    assert RD.person_named(ctx, "Qwen/Qwen3.5-4B")
    assert not RD.person_named(ctx, "Qwen/Qwen3.5-9B")
    _said(ctx, "the assistant said Qwen3-1.7B", role="assistant")  # only the person's words count
    assert not RD.person_named(ctx, "Qwen/Qwen3-1.7B")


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

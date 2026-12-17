"""Facts the server attaches so the agent can judge its own work: how much an eval overlaps the training set, how a
launch differs from the filed design, and a look at the data for the recipe agent. None of them blocks anything."""

from __future__ import annotations

import asyncio
import json
import types

import pytest

from opentrain.data.datasets import Datasets
from opentrain.recipes import design as D

WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec "
         "romeo sierra tango uniform victor whiskey xray yankee zulu").split()


def _prompt(i: int) -> str:
    """A distinct prompt per i: no two share a 6-word run."""
    return " ".join(f"{WORDS[(i * 7 + k) % len(WORDS)]}{i}" for k in range(14))


def _chat(tmp_path, agent="train"):
    from opentrain.kernel.project import Project

    p = Project(tmp_path)
    sid = p.store.create("session", {"title": "run"})["id"]
    return types.SimpleNamespace(project=p, session_id=sid, agent=types.SimpleNamespace(name=agent))


def _training_file(ctx, prompts):
    from opentrain.kernel.runspace import training_set

    path, manifest = training_set(ctx.project.state, None)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"messages": [{"role": "user", "content": p},
                                                     {"role": "assistant", "content": "ok"}]}) + "\n"
                            for p in prompts))
    manifest.write_text(json.dumps({"dataset": "docs"}))
    return path


# ------------------------------------------------------------------ overlap


def test_an_eval_counts_exact_and_near_copies_of_training_prompts(tmp_path):
    from opentrain.evals.overlap import overlap, said

    ctx = _chat(tmp_path)
    path = _training_file(ctx, [_prompt(i) for i in range(10)])
    near = _prompt(3) + " and one more clause"
    ov = overlap(["  " + _prompt(1).upper() + " ", near, _prompt(50), _prompt(51)], path, "the training set")
    assert {k: ov[k] for k in ("rows", "of", "exact", "near")} == {"rows": 2, "of": 4, "exact": 1, "near": 1}
    assert ov["against"].startswith("the training set ")
    assert "2 of the 4 rows overlap" in said(ov) and "not a score on unseen inputs" in said(ov)

    none = overlap([_prompt(50), _prompt(51)], path)
    assert (none["rows"], none["exact"], none["near"]) == (0, 0, 0) and "None of the 2 rows" in said(none)


def test_no_training_set_means_no_overlap_field(tmp_path):
    from opentrain.evals.overlap import for_eval, overlap, said

    ctx = _chat(tmp_path)
    Datasets(ctx.project.state).add("ev", [{"prompt": _prompt(i), "completion": "x"} for i in range(5)], heldout=0)
    rows = Datasets(ctx.project.state).rows("ev")
    rec = {"id": "e1", "dataset": "ev", "split": "train", "rows": [{"id": r["id"]} for r in rows]}
    missing = ctx.project.state / "data" / "train.jsonl"
    assert overlap([_prompt(1)], missing) is None and for_eval(ctx.project.state, rec, missing) is None
    assert "overlap" not in rec and said(None) == ""


def test_a_finished_eval_records_its_overlap_with_the_chats_training_set(tmp_path):
    from opentrain.evals.overlap import for_eval

    ctx = _chat(tmp_path)
    ds = Datasets(ctx.project.state)
    ds.add("ev", [{"prompt": _prompt(i), "completion": "x"} for i in range(8)], heldout=0.5)
    path = _training_file(ctx, [_prompt(i) for i in range(4)])
    held = {r["id"] for r in ds.heldout_rows("ev")}
    rec = {"id": "e1", "dataset": "ev", "split": "heldout", "rows": [{"id": i} for i in held]}
    ov = for_eval(ctx.project.state, rec, path)
    want = sum(1 for r in ds.heldout_rows("ev") if r["messages"][0]["content"] in {_prompt(i) for i in range(4)})
    assert ov["of"] == len(held) and ov["exact"] == want and rec["overlap"] == ov
    assert ov["against"].startswith("training set from docs ")


def test_only_a_version_trained_on_a_frozen_set_is_compared_and_with_that_set(tmp_path):
    """#174 review: every eval was compared with the chat's current training set, so a base model's score was
    called "not a score on unseen inputs", and a version with the set built after it trained."""
    from opentrain.evals.overlap import for_eval, trained_on
    from opentrain.evals.registry import Registry
    from opentrain.kernel.record import RunRecord

    ctx = _chat(tmp_path)
    state = ctx.project.state
    _training_file(ctx, [_prompt(i) for i in range(8)])  # the chat's set now: not what the version saw
    frozen = state / "data" / "runs" / "r-abc" / "train.jsonl"
    frozen.parent.mkdir(parents=True)
    frozen.write_text("".join(json.dumps({"messages": [{"role": "user", "content": _prompt(i)}]}) + "\n"
                              for i in range(2)))
    run = RunRecord(state).open("test", {})
    run.add("job", job_id="j1", data_snapshot={"data": str(frozen), "data_sha256": "d" * 64})
    reg = Registry(state)
    trained = reg.add(run_id=run.run_id, base_model="Qwen/Qwen3-4B", backend="modal", checkpoint="modal://j1")
    prompt = reg.add(run_id=run.run_id, base_model="Qwen/Qwen3-4B", backend="prompt", checkpoint="base")
    untracked = reg.add(run_id=None, base_model="Qwen/Qwen3-4B", backend="modal", checkpoint="modal://j0")
    assert trained_on(state, trained.version) == frozen
    assert trained_on(state, f"version:{trained.version}") == frozen
    for model in ("modal/Qwen/Qwen3-4B", prompt.version, untracked.version, "v99"):
        assert trained_on(state, model) is None, model

    Datasets(state).add("ev", [{"prompt": _prompt(i), "completion": "x"} for i in range(8)], heldout=0)
    rec = {"id": "e1", "dataset": "ev", "split": "train", "rows": [{"id": r["id"]} for r in Datasets(state).rows("ev")]}
    assert for_eval(state, rec, frozen)["exact"] == 2  # the 2 it trained on, not the 8 in the chat's set now


# ------------------------------------------------------------------ launch vs design


def _filed(ctx, **over):
    from opentrain.recipes import recipe as rc

    r = D.check({**_RECIPE, **over})
    pub = r.public()
    rc.write_meta(ctx.project, ctx.session_id, {"recipe_design": {"recipe": pub, "page": "pg", "at": 1}})
    rc.intend(ctx.project, ctx.session_id, "data", {"recipe": r.data_recipe, "design": r.id}, replace=True)
    return pub


_RECIPE = {
    "goal": "answer questions about a library", "kind": "dataset", "base_model": "Qwen/Qwen3.5-4B",
    "datasets": [{"name": "ev", "url": "https://huggingface.co/datasets/example/ev", "license": "mit",
                  "size": "8 rows", "use": "eval"}],
    "data_recipe": {"filters": ["dedup"]},
    "training": {"method": "sft", "settings": {"lr": 1e-4, "epochs": 2, "lora_rank": 32}, "why": "w"},
    "sources": [{"claim": "lr 1e-4, 2 epochs", "url": "https://arxiv.org/abs/2501.00001"}],
    "eval": "held-out questions, a judge scores each answer against the docs",
    "alternatives": [{"option": "rl", "why_not": "no reward yet"}], "gaps": "none measured",
}


def test_a_launch_says_how_it_differs_from_the_filed_design(tmp_path):
    from opentrain.kernel.tools.data import differs_from_design

    ctx = _chat(tmp_path)
    ds = Datasets(ctx.project.state)
    ds.add("ev", [{"prompt": _prompt(i), "completion": "x"} for i in range(8)], heldout=0.5)
    ds.update_meta("ev", grader={"type": "exact"})
    _filed(ctx)
    out = differs_from_design(ctx, "rl", "Qwen/Qwen3-8B", {}, None)
    assert "base model: Qwen/Qwen3.5-4B in the design, Qwen/Qwen3-8B in the run" in out
    assert "method: sft in the design, rl in the run" in out
    assert not any("grade" in line for line in out)  # the eval is shown as facts, never guessed from words
    from opentrain.kernel.tools.data import eval_against_design

    said = eval_against_design(ctx, None)
    assert said == ('the design\'s eval is "held-out questions, a judge scores each answer against the docs"; '
                    "ev grades with exact")
    assert "epochs: 2 in the design, 3 in the run" in differs_from_design(ctx, "sft", "Qwen/Qwen3.5-4B",
                                                                          {"epochs": 3}, None)


def test_a_launch_of_the_design_itself_or_with_nothing_filed_says_nothing(tmp_path):
    from opentrain.kernel.tools.data import differs_from_design

    ctx = _chat(tmp_path)
    assert differs_from_design(ctx, "rl", "Qwen/Qwen3-8B", {"epochs": 9}, None) == []
    Datasets(ctx.project.state).add("ev", [{"prompt": _prompt(i), "completion": "x"} for i in range(4)])
    _filed(ctx)
    assert differs_from_design(ctx, "sft", "Qwen/Qwen3.5-4B", {"learning_rate": 1e-4, "epochs": None}, None) == []


# ------------------------------------------------------------------ the recipe agent sees the data


def test_a_sample_is_spread_across_the_set_clipped_and_never_held_out(tmp_path):
    from opentrain.kernel.tools.data import data_sample

    ctx = _chat(tmp_path, agent="recipe")
    ds = Datasets(ctx.project.state)
    ds.add("ev", [{"prompt": _prompt(i) + " x" * 900, "completion": str(i)} for i in range(40)], heldout=0.3)
    out = data_sample(ctx, "ev", n=4)
    train = ds.rows("ev")
    assert out["rows"] == len(train) and out["positions"] == [0, round((len(train) - 1) / 3),
                                                             round(2 * (len(train) - 1) / 3), len(train) - 1]
    assert not {e["id"] for e in out["examples"]} & {r["id"] for r in ds.heldout_rows("ev")}
    assert all(len(m["content"]) <= 1201 for e in out["examples"] for m in e["messages"])

    from opentrain.kernel.tool import ToolError

    with pytest.raises(ToolError, match="no training set"):
        data_sample(ctx)
    _training_file(ctx, [_prompt(i) for i in range(3)])
    assert data_sample(ctx, n=6)["positions"] == [0, 1, 2]


def test_the_recipe_agent_may_sample_data_and_rows_still_never_reach_a_search(tmp_path):
    from opentrain.data.tasks import HeldoutStore
    from opentrain.kernel.agent import Agents
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.research import research_search

    ctx = _chat(tmp_path, agent="recipe")
    a = Agents(ctx.project).find("recipe")
    allowed = {r["action"] for r in a.permissions if r["effect"] == "allow"}
    assert {"datasets", "data_sample"} <= allowed
    assert not allowed & {"traces", "trace_show", "dataset_grade", "dataset_eval", "dataset_import", "subagent"}

    task = HeldoutStore(ctx.project.state).folder("t1")
    task.mkdir(parents=True)
    (task / "task.toml").write_text("")
    (task / "instruction.md").write_text("Please fix the flaky retry in the payments webhook handler so it stops")
    with pytest.raises(ToolError, match="sealed task"):
        research_search(ctx, ["fix the flaky retry in the payments webhook handler"])



def test_a_row_the_recipe_agent_read_never_leaves_in_a_search(tmp_path):
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.data import data_sample, dataset_search
    from opentrain.kernel.tools.research import research_search

    ctx = _chat(tmp_path, agent="recipe")
    row = "our billing service retries the stripe webhook three times then drops the invoice silently"
    Datasets(ctx.project.state).add("mine", [{"prompt": row, "completion": "fix it"}] * 4)
    data_sample(ctx, "mine")
    with pytest.raises(ToolError, match="the person's data"):
        research_search(ctx, ["retries the stripe webhook three times then drops"])
    with pytest.raises(ToolError, match="the person's data"):
        asyncio.run(dataset_search(ctx, query="retries the stripe webhook three times then drops the invoice"))


def test_every_row_of_a_long_sample_and_the_persons_own_words_stay_here(tmp_path):
    """#173/#174 review: one sample of 12 rows stores 72 texts and the check kept the last 60, so the first rows
    could leave; the person's own messages were never checked; page_read, dataset_peek and model_search sent their
    arguments out unchecked."""
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.data import dataset_peek
    from opentrain.kernel.tools.research import leaves, page_read, research_search, rows_seen
    from opentrain.kernel.tools.train import model_search

    ctx = _chat(tmp_path, agent="recipe")
    texts = [" ".join(f"w{i}x{k}" for k in range(12)) for i in range(72)]
    rows_seen(ctx, texts)
    assert leaves(ctx, [texts[0]]) and leaves(ctx, [texts[-1]])
    msg = ctx.project.store.create("message", {"session_id": ctx.session_id, "role": "user"})
    ctx.project.store.create("part", {"session_id": ctx.session_id, "message_id": msg["id"], "type": "text",
                                      "text": "our repo bandr-payments has a bug in reconcile_ledger_v2 for Contoso"})
    with pytest.raises(ToolError, match="the person's own words"):
        research_search(ctx, ["bug in reconcile_ledger_v2 for Contoso"])
    with pytest.raises(ToolError, match="the person's own words"):
        page_read(ctx, "https://www.google.com/search?q=bug+in+reconcile_ledger_v2+for+Contoso")
    with pytest.raises(ToolError, match="the person's data"):
        asyncio.run(dataset_peek(ctx, hf="a/b", query=texts[3]))
    with pytest.raises(ToolError, match="the person's data"):
        model_search(ctx, query=texts[5])
    assert leaves(types.SimpleNamespace(**{**vars(ctx), "agent": types.SimpleNamespace(name="train")}),
                  ["bug in reconcile_ledger_v2 for Contoso"]) is None  # the main agent works with the person

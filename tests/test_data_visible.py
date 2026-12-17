"""Data steps say what they did and never quietly decide what the data is worth; a model can be judged on any
dataset's held-out rows, as long as it never trained on them. Shapes, not one task: a shared instruction around
short requests, classifiers with short labels, free-form answers, several answers to one prompt."""

from __future__ import annotations

import json

import pytest

from opentrain.data import datasets as dsm
from opentrain.evals import datasets as evals
from opentrain.kernel.complete import Completion
from opentrain.recipes.data.recipe import DATASET_FILTERS, DataRecipe, apply, labels

INSTRUCTION = ("Route the customer's message to one intent. Reply with exactly one label from this list: "
               + ", ".join(f"intent_{i}_{'x' * (i % 7)}" for i in range(80)) + ". No other words.")


def row(prompt: str, answer: str | None, rid: str) -> tuple[str, dict]:
    msgs = [{"role": "user", "content": prompt}] + ([{"role": "assistant", "content": answer}] if answer else [])
    return ("qa", {"id": rid, "messages": msgs})


def run(filters, rows):
    return apply(DataRecipe.parse({"filters": filters}, "dataset"), rows, {"name": "qa"})


def requests(n: int) -> list[str]:
    topics = ["card", "refund", "transfer", "pin", "fee", "limit", "app", "cash", "rate", "account"]
    verbs = ["where is", "why was", "how do I change", "can you explain", "what happened to"]
    return [f"{verbs[i % 5]} my {topics[i % 10]} number {i} from {['monday', 'june', 'paris'][i % 3]}"
            for i in range(n)]


# ---------------------------------------------------------------------- near duplicates


def test_near_dedup_judges_each_prompt_on_its_own_words_not_the_shared_instruction():
    rows = [row(f"{INSTRUCTION}\n\nMessage: {r}", f"intent_{i % 4}", f"r{i}") for i, r in enumerate(requests(60))]
    kept, report = run(["near_dedup:0.9"], rows)
    assert len(kept) == 60, report["steps"]  # was 1: the long instruction made every pair look the same
    assert "template the rows share" in report["steps"][1]["why"]
    # a real near copy behind the same instruction still goes
    copy = row(f"{INSTRUCTION}\n\nMessage: {requests(1)[0]} please", "intent_0", "copy")
    kept, report = run(["near_dedup:0.6"], [*rows, copy])
    assert [ex["id"] for _, ex in kept].count("copy") == 0 and report["steps"][1]["dropped"] == 1


def test_a_prompt_that_is_all_template_is_left_to_exact_dedup():
    rows = [row(f"{INSTRUCTION}\n\nMessage: {r}", f"intent_{i % 4}", f"r{i}") for i, r in enumerate(requests(20))]
    bare = [row(INSTRUCTION, f"answer {i}", f"t{i}") for i in range(3)]  # nothing of their own beyond it
    kept, _ = run(["near_dedup:0.9"], [*rows, *bare])
    assert {"t0", "t1", "t2"} <= {ex["id"] for _, ex in kept}


def test_near_dedup_still_means_one_row_per_prompt():
    """Judged on the prompt alone, by design: several answers to one prompt thin to one, which is why it is a
    choice the recipe makes."""
    rows = [row(f"what is the {w} of the order {i}", f"answer {j}", f"p{i}{j}")
            for i, w in enumerate(["state", "total", "owner", "date", "size", "price"]) for j in range(3)]
    kept, _ = run(["near_dedup:0.9"], rows)
    assert len(kept) == 6


def test_the_default_recipe_keeps_near_duplicates():
    """Several answers to a prompt, paraphrases on purpose: a choice for the recipe, not a default."""
    assert "near_dedup" not in " ".join(DATASET_FILTERS)
    assert DATASET_FILTERS == ["dedup", "decontaminate", "format"]


# ---------------------------------------------------------------------- short labels


def test_min_chars_keeps_a_short_label_and_still_drops_a_cut_off_reply():
    rows = [row(r, ("age_limit" if i % 10 == 0 else f"intent_{i % 5}_long_name"), f"c{i}")
            for i, r in enumerate(requests(50))]
    rows.append(row("a lone message", "x", "junk"))  # one row's one-character answer is not a label
    kept, report = run(["min_chars:10"], rows)
    ids = {ex["id"] for _, ex in kept}
    assert {f"c{i}" for i in range(0, 50, 10)} <= ids and "junk" not in ids
    assert "age_limit" in report["steps"][1]["why"]


def test_free_form_answers_have_no_labels():
    rows = [row(r, f"a reply of its own, number {i}", f"f{i}") for i, r in enumerate(requests(40))]
    rows += [row("thanks", "ok", "ok1"), row("thank you", "ok", "ok2")]
    assert labels(rows) == set()
    kept, _ = run(["min_chars:5"], rows)
    assert {"ok1", "ok2"}.isdisjoint(ex["id"] for _, ex in kept)  # a short reply in chat data is still short


def test_yes_no_is_labels():
    rows = [row(r, "yes" if i % 3 else "no", f"y{i}") for i, r in enumerate(requests(30))]
    assert labels(rows) == {"yes", "no"}
    kept, _ = run(["min_chars:10"], rows)
    assert len(kept) == 30


# ---------------------------------------------------------------------- warnings


def test_a_step_that_takes_most_rows_is_named_and_nothing_is_refused():
    rows = [row(r, f"intent_{i % 3}", f"w{i}") for i, r in enumerate(requests(40))]
    kept, report = run(["max_chars:60"], rows)  # a cap far too low for these rows
    assert len(kept) < 10
    w = report["warnings"]
    assert any(x.startswith("max_chars:60 took") and "of the 40 rows it got" in x for x in w)
    assert any(f"{len(kept)} of 40 rows are left" in x for x in w)


def test_a_label_a_step_takes_out_whole_is_named():
    long = [row(r + " " + "detail " * 30, "refund_status", f"l{i}") for i, r in enumerate(requests(4))]
    short = [row(r, "yes" if i % 2 else "no", f"s{i}") for i, r in enumerate(requests(36))]
    _, report = run(["max_chars:200"], [*long, *short])  # the cap catches only the long requests
    step = report["steps"][1]
    assert step["dropped"] == 4 and step["labels_lost_names"] == ["refund_status"]
    assert any("every row of 1 answer" in x and "refund_status" in x for x in report["warnings"])


def test_a_clean_recipe_has_no_warnings():
    rows = [row(r, f"intent_{i % 3}", f"k{i}") for i, r in enumerate(requests(40))]
    _, report = run(list(DATASET_FILTERS), rows)
    assert "warnings" not in report


def test_warnings_reach_the_training_set_manifest(tmp_path):
    ds = dsm.Datasets(tmp_path)
    ds.add("bank", [{"prompt": f"{INSTRUCTION}\n\nMessage: {r}", "completion": f"intent_{i % 4}"}
                    for i, r in enumerate(requests(60))]
           + [{"prompt": r, "completion": f"intent_{i % 4}"} for i, r in enumerate(requests(70)[60:])], heldout=0.0)
    m = ds.training_file("bank", tmp_path / "train.jsonl", {"filters": ["dedup", "max_chars:300"]})
    assert m["examples"] == 10
    assert m["warnings"] and m["warnings"][0].startswith("max_chars:300 took 60 of the 70")


# ---------------------------------------------------------------------- judged on another dataset


def _model(monkeypatch, right):
    def complete(target, messages, **kw):
        n = int(messages[-1]["content"].split()[-1])
        return Completion("done" if right(n) else "nope", 0.1)

    monkeypatch.setattr(evals, "complete", complete)


def _train_and_dev(tmp_path):
    ds = dsm.Datasets(tmp_path)
    ds.add("train", [{"prompt": f"do {i}", "completion": "done"} for i in range(100, 140)], heldout=0.0)
    ds.add("dev", [{"prompt": f"say {i}", "completion": "done"} for i in range(40)], heldout=1.0)
    for n in ("train", "dev"):
        ds.update_meta(n, grader={"type": "exact"})
    return ds


def test_an_eval_with_no_held_out_rows_names_where_they_are(tmp_path):
    _train_and_dev(tmp_path)
    with pytest.raises(evals.DatasetError) as e:
        evals.run(tmp_path, tmp_path, "train", "base")
    said = str(e.value)
    assert "train has no held-out rows" in said and "dev (40 held-out rows)" in said and "on=" in said


def _versions(tmp_path):
    from opentrain.evals.registry import Registry

    reg = Registry(tmp_path)
    v = reg.update(reg.add(run_id=None, base_model="m", backend="fake", checkpoint="fake://y").version,
                   dataset="train")
    return reg, v


def _trained_file(tmp_path, prompts):
    f = tmp_path / "frozen.jsonl"
    f.write_text("".join(json.dumps({"messages": [{"role": "user", "content": p},
                                                  {"role": "assistant", "content": "done"}]}) + "\n"
                         for p in prompts))
    return f


def test_the_gate_judges_on_a_separate_eval_set_it_never_trained_on(tmp_path, monkeypatch):
    from opentrain.kernel.tools import data as D

    _train_and_dev(tmp_path)
    reg, v = _versions(tmp_path)
    clean = _trained_file(tmp_path, [f"do {i}" for i in range(100, 140)])
    monkeypatch.setattr(D, "trained_on", lambda state, ver: [clean])
    _model(monkeypatch, lambda n: n < 10)
    evals.run(tmp_path, tmp_path, "dev", "base")
    _model(monkeypatch, lambda n: n < 34)
    evals.run(tmp_path, tmp_path, "dev", v.version)
    assert D.judging_set(tmp_path, v, None)[0] == "dev"  # the one other dataset it was evaluated on
    d = D.gate_and_promote(tmp_path, v, "base", on="dev")
    assert d["promote"] and d["judged_on"] == "dev"
    assert reg.current().version == v.version


def test_the_gate_refuses_an_eval_set_the_model_trained_on(tmp_path, monkeypatch):
    from opentrain.kernel.tools import data as D

    _train_and_dev(tmp_path)
    _, v = _versions(tmp_path)
    leaked = _trained_file(tmp_path, [f"do {i}" for i in range(100, 140)] + [f"say {i}" for i in range(5)])
    monkeypatch.setattr(D, "trained_on", lambda state, ver: [leaked])
    d = D.gate_and_promote(tmp_path, v, "base", on="dev")
    assert not d["promote"] and "5 of dev's held-out rows appear in what" in d["reasons"][0]
    assert not any(f"say {i}" in json.dumps(d) for i in range(5))  # counted, never named


def test_the_gate_refuses_when_the_training_data_cannot_be_found(tmp_path, monkeypatch):
    from opentrain.kernel.tools import data as D

    _train_and_dev(tmp_path)
    _, v = _versions(tmp_path)
    monkeypatch.setattr(D, "trained_on", lambda state, ver: None)
    d = D.gate_and_promote(tmp_path, v, "base", on="dev")
    assert not d["promote"] and "cannot be found" in d["reasons"][0]


def test_judging_set_asks_when_several_eval_sets_could_judge(tmp_path, monkeypatch):
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools import data as D

    ds = _train_and_dev(tmp_path)
    ds.add("dev2", [{"prompt": f"say {i}", "completion": "done"} for i in range(40, 80)], heldout=1.0)
    ds.update_meta("dev2", grader={"type": "exact"})
    _, v = _versions(tmp_path)
    _model(monkeypatch, lambda n: True)
    with pytest.raises(ToolError, match="train has no held-out rows"):
        D.judging_set(tmp_path, v, None)  # evaluated nowhere yet: the ways on are named
    evals.run(tmp_path, tmp_path, "dev", v.version)
    evals.run(tmp_path, tmp_path, "dev2", v.version)
    with pytest.raises(ToolError, match="say which.*on=<dataset>"):
        D.judging_set(tmp_path, v, None)
    assert D.judging_set(tmp_path, v, "dev2") == ("dev2", "")


# ---------------------------------------------------------------------- what the agent sees


def _call(c, tool, **inp):
    r = c.post("/api/outside/call", {"name": tool, "input": inp})
    assert not r["is_error"], r["output"]
    out = r["output"]
    return json.loads(out) if out.lstrip().startswith(("{", "[")) else out


def test_the_agent_sees_the_warning_before_paying_and_first_when_it_trains(live, monkeypatch):
    """The Distill shape: a long label list in every row, a recipe that near-dedups and caps answers by length.
    The free estimate and the training result both lead with what the recipe did; the job still starts."""
    monkeypatch.setenv("OPENTRAIN_FAKE_BACKEND", "1")
    (live.proj / "Trainfile").write_text("trainer      fake\nbase model   Qwen/Qwen2.5-0.5B-Instruct\n")
    c = live.client(live.proj)
    c.post("/api/outside/call", {"name": "trainer_set", "input": {"base_model": "Qwen/Qwen2.5-0.5B-Instruct"}})
    rows = [{"question": f"{INSTRUCTION}\n\nMessage: {r}" + (" and more detail" * 40 if i % 3 else ""),
             "answer": "age_limit" if i % 10 == 0 else f"intent_{i % 4}_name"} for i, r in enumerate(requests(80))]
    cap = max(len(json.dumps([{"role": "user", "content": f"{INSTRUCTION}\n\nMessage: {r}"},
                              {"role": "assistant", "content": "intent_0_name"}])) for r in requests(80)) + 20
    c.post("/api/dataset/bank/upload", {"filename": "bank.jsonl", "content": "".join(json.dumps(r) + "\n" for r in rows)})
    c.patch("/api/dataset/bank", {"grader": {"type": "exact"}})
    _call(c, "recipe_set", data={"name": "strict", "recipe": {"filters": ["dedup", "near_dedup:0.9", f"max_chars:{cap}",
                                                                          "format"]}})
    plan = _call(c, "dataset_recipe", name="bank", method="sft")
    warned = plan["cost"].get("data_warnings") or []
    assert any(w.startswith(f"max_chars:{cap} took") for w in warned), plan["cost"]
    assert not any(w.startswith("near_dedup") for w in warned)  # the shared label list no longer reads as a copy

    from opentrain.kernel.tool import ToolResult
    from opentrain.kernel.tools import train as train_tools

    async def launched(ctx, *a, **kw):
        job = ctx.project.store.create("job", {"session_id": ctx.session_id, "kind": "train", "title": "sft",
                                               "state": "running"})
        return ToolResult("Started.", metadata={"job_id": job["id"]})

    monkeypatch.setattr(train_tools, "job_start", launched)
    r = c.post("/api/outside/call", {"name": "dataset_train", "input": {"name": "bank", "method": "sft"}})
    assert not r["is_error"], r["output"]
    assert r["output"].startswith(f"Check the data first: max_chars:{cap} took") and "Started." in r["output"]

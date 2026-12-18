"""A dataset's data recipe: each step (dedup, near dedup, decontaminate, format, grader, teacher, rejection,
mix) drops what it names and says so; the recipe declared with `recipe set` is the one training uses and is
recorded on the job, the version and the ledger; held-out rows only ever show up as counts."""

from __future__ import annotations

import json
import time

import pytest

from opentrain.data import datasets as dsm
from opentrain.evals import datasets as evals
from opentrain.evals import graders
from opentrain.kernel.engines.scripted import ScriptedProvider
from opentrain.recipes.data.recipe import DATASET_FILTERS, DataRecipe, apply, preset_of


def words(seed: int, n: int = 40) -> str:
    return " ".join(f"w{seed}_{j}" for j in range(n))


def row(prompt: str, answer: str | None = "ok", rid: str | None = None) -> tuple[str, dict]:
    msgs = [{"role": "user", "content": prompt}] + ([{"role": "assistant", "content": answer}] if answer else [])
    return ("qa", {"id": rid or prompt[:12], "messages": msgs})


def build(ds: dsm.Datasets, tmp_path, name: str, recipe=None, grade=None):
    out = tmp_path / "train.jsonl"
    m = ds.training_file(name, out, recipe, grade=grade, directory=tmp_path)
    return m, [json.loads(ln)["messages"] for ln in out.read_text().splitlines()]


def exact(spec=None):
    """The dataset's grader as the recipe's grading steps call it."""
    def g(r, answer, reference):
        try:
            return graders.grade(spec or {"type": "exact"}, "", answer, reference).passed
        except graders.GraderError:
            return None
    return g


# ---------------------------------------------------------------------- steps


def test_near_dedup_drops_a_reworded_copy_and_keeps_distinct_prompts():
    base = words(1, 60)
    rows = [row(base, rid="a"), row(base.replace("w1_30", "changed"), rid="b"), row(words(2, 60), rid="c"),
            row("What is 3 + 4?", rid="d"), row("What is 3 + 5?", rid="e")]
    kept, report = apply(DataRecipe.parse({"filters": ["near_dedup:0.8"]}, "dataset"), rows, {"name": "qa"})
    assert [ex["id"] for _, ex in kept] == ["a", "c", "d", "e"]
    step = report["steps"][1]
    assert step["dropped"] == 1 and step["examples"] == ["b"] and "similar" in step["why"]
    again, _ = apply(DataRecipe.parse({"filters": ["near_dedup:0.8"]}, "dataset"), rows, {"name": "qa"})
    assert [ex["id"] for _, ex in again] == ["a", "c", "d", "e"]  # the same rows every run
    with pytest.raises(ValueError, match="threshold"):
        apply(DataRecipe.parse({"filters": ["near_dedup:2"]}, "dataset"), rows)


def test_format_and_length_checks():
    rows = [row("fine", "an answer", rid="ok"), row("  ", "x", rid="empty"), row("echo me", "echo me", rid="echo"),
            ("qa", {"id": "order", "messages": [{"role": "assistant", "content": "a"}, {"role": "user", "content": "q"}]}),
            row("unlabelled", None, rid="later"), row("short", "a", rid="short")]
    kept, report = apply(DataRecipe.parse({"filters": ["format", "min_chars:2"]}, "dataset"), rows, {"name": "qa"})
    assert [ex["id"] for _, ex in kept] == ["ok", "later"]  # a row with no answer yet is not a format error
    assert [(s["step"], s["dropped"]) for s in report["steps"][1:]] == [("format", 3), ("min_chars:2", 1)]
    assert set(report["steps"][1]["examples"]) == {"empty", "echo", "order"}


def test_kinds_keep_their_own_filters_and_presets():
    with pytest.raises(ValueError, match="unknown filter 'edits_only' for dataset"):
        DataRecipe.parse({"filters": ["edits_only"]}, "dataset")
    with pytest.raises(ValueError, match="unknown filter 'grader' for coding"):
        DataRecipe.parse({"filters": ["grader"]})
    assert DataRecipe.parse(None, "dataset").filters == DATASET_FILTERS
    assert DataRecipe.parse({"mix": {"qa": 1, "faq": 2}}, "dataset").mix == {"qa": 1.0, "faq": 2.0}
    assert preset_of(DataRecipe.parse({"preset": "graded"}, "dataset").hash()) == "graded"
    assert preset_of(DataRecipe.parse({"preset": "cleaned"}).hash()) == "cleaned"  # coding hashes unchanged


def test_decontaminate_removes_training_rows_near_held_out_ones_and_names_none_of_them(tmp_path):
    ds = dsm.Datasets(tmp_path)
    ds.add("c", [{"prompt": words(i), "completion": "x"} for i in range(30)], heldout=0.4)
    held = ds.heldout_rows("c")
    # training rows that copy a held-out prompt with a few words changed: the add-time dedup misses them
    twins = [{"prompt": dsm.prompt_text(h).replace("_5 ", "_five "), "completion": "y"} for h in held[:3]]
    ds.add("c", twins, heldout=0.0)
    n_train = len(ds.rows("c"))
    m, msgs = build(ds, tmp_path, "c")
    step = next(s for s in m["recipe_steps"] if s["step"] == "decontaminate")
    assert step["dropped"] == 3 and len(msgs) == n_train - 3
    assert evals.contamination(tmp_path, "c", tmp_path / "train.jsonl") == []  # the training gate's check passes
    said = json.dumps(m)
    assert not any(h["id"] in said for h in held)  # counts only: no held-out id anywhere in the manifest
    assert set(step["examples"]) <= {r["id"] for r in ds.rows("c")}


def test_a_shared_instruction_in_every_prompt_is_not_contamination(tmp_path):
    ds = dsm.Datasets(tmp_path)
    instruction = ("Solve the following grade school math problem step by step and give the final answer "
                   "after four hash marks at the end of your reply. ")
    ds.add("t", [{"prompt": instruction + words(i, 30), "completion": "x"} for i in range(40)], heldout=0.4)
    held = ds.heldout_rows("t")
    ds.add("t", [{"prompt": dsm.prompt_text(held[0]) + " Show your work.", "completion": "y"}], heldout=0.0)
    n_train = len(ds.rows("t"))
    m, msgs = build(ds, tmp_path, "t")
    step = next(s for s in m["recipe_steps"] if s["step"] == "decontaminate")
    assert step["dropped"] == 1 and len(msgs) == n_train - 1  # only the real copy, not every row sharing the template
    assert evals.contamination(tmp_path, "t", tmp_path / "train.jsonl") == []


def test_a_held_out_answer_copied_into_many_training_rows_is_still_a_leak(tmp_path):
    ds = dsm.Datasets(tmp_path)
    ds.add("r", [{"prompt": words(i), "completion": words(1000 + i)} for i in range(20)], heldout=0.5)
    held = ds.heldout_rows("r")[0]
    copied = dsm.reference_of(held)  # a distinctive held-out answer, repeated as ten training answers
    ds.add("r", [{"prompt": words(500 + i), "completion": copied} for i in range(10)], heldout=0.0)
    m, msgs = build(ds, tmp_path, "r")
    step = next(s for s in m["recipe_steps"] if s["step"] == "decontaminate")
    assert step["dropped"] == 10 and not any(copied in json.dumps(x) for x in msgs)
    assert evals.contamination(tmp_path, "r", tmp_path / "train.jsonl") == []


def test_an_answer_format_the_references_share_is_not_contamination(tmp_path):
    """Every reference opened with the same long format line, so every training answer written in that format
    covered most of each held-out reference and the whole training set was dropped. The format is learned from
    the held-out references alone and subtracted, in the recipe step and the gate's check alike."""
    fmt = "Let me work through this carefully. " + words(777, 30) + " so the final answer is"
    ds = dsm.Datasets(tmp_path)
    ds.add("f", [{"prompt": words(i), "completion": f"{fmt} {words(1000 + i, 6)}"} for i in range(30)], heldout=0.4)
    n_train = len(ds.rows("f"))
    m, msgs = build(ds, tmp_path, "f")
    step = next(s for s in m["recipe_steps"] if s["step"] == "decontaminate")
    assert step["dropped"] == 0 and len(msgs) == n_train
    assert evals.contamination(tmp_path, "f", tmp_path / "train.jsonl") == []


def test_a_row_sharing_one_phrase_with_a_held_out_reference_stays_and_its_copy_goes():
    ref = words(9, 40)
    phrase = " ".join(ref.split()[10:23])  # one 13-word run of the reference, nothing more
    rows = [row("first question", ref, rid="copy"), row("second question", f"as they say, {phrase}.", rid="phrase"),
            row("third question", "unrelated", rid="other")]
    kept, report = apply(DataRecipe.parse({"filters": ["decontaminate"]}, "dataset"), rows,
                         {"name": "qa", "heldout": [("a held-out question nobody asked", ref)]})
    assert [ex["id"] for _, ex in kept] == ["phrase", "other"]
    assert report["steps"][1]["dropped"] == 1


def test_a_held_out_prompt_copied_into_many_training_rows_is_not_learned_as_the_template(tmp_path):
    """Ten training copies of one held-out prompt once made it common enough to read as boilerplate, so the
    check subtracted it and passed. Each distinct text now counts once."""
    from opentrain.kernel.integrity import boilerplate

    ds = dsm.Datasets(tmp_path)
    ds.add("p", [{"prompt": words(i), "completion": "x"} for i in range(20)], heldout=0.5)
    held = ds.heldout_rows("p")[0]
    prompt = dsm.prompt_text(held)
    f = tmp_path / "train.jsonl"
    rows = [{"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": f"a{i}"}]}
            for i in range(10)]
    rows += [{"messages": [{"role": "user", "content": words(500 + i)}, {"role": "assistant", "content": "b"}]}
             for i in range(10)]
    f.write_text("\n".join(json.dumps(r) for r in rows))
    assert [x["what"] for x in evals.contamination(tmp_path, "p", f)] == ["prompt"]
    assert not boilerplate([prompt] * 11 + [words(500 + i) for i in range(19)])


def test_training_rows_wrapping_one_held_out_prompt_in_their_own_words_are_leaks(tmp_path):
    """Six training rows each wrapping the same held-out prompt in different words once made it the template (in
    five or more distinct prompts), so none was dropped and the gate passed them. Training-side text is a template
    only when two or more held-out prompts have it too."""
    ds = dsm.Datasets(tmp_path)
    ds.add("w", [{"prompt": words(i), "completion": "x"} for i in range(20)], heldout=0.5)
    prompt = dsm.prompt_text(ds.heldout_rows("w")[0])
    wraps = ["Please answer: {}", "{} Thanks!", "Quick one.\n{}", "Context first. {} Be brief.", "Q: {}", "{} (again)"]
    ds.add("w", [{"prompt": w.format(prompt), "completion": "y"} for w in wraps], heldout=0.0)
    f = tmp_path / "leaky.jsonl"
    f.write_text("".join(json.dumps({"messages": r["messages"]}) + "\n" for r in ds.rows("w")))
    assert evals.contamination(tmp_path, "w", f)  # the gate sees them
    m, msgs = build(ds, tmp_path, "w")
    step = next(s for s in m["recipe_steps"] if s["step"] == "decontaminate")
    assert step["dropped"] == 6 and not any(prompt in json.dumps(x) for x in msgs)


def test_a_build_decontamination_calls_clean_passes_the_gates_own_check(tmp_path):
    """The step learned the prompts' template from every row it got, the gate from the rows the file holds: an
    instruction in two held-out prompts and three training rows was template to the step and, once it dropped the
    one copy, not to the gate, which then found both held-out prompts covered. The step sheds to the gate's measure,
    learned again from the rows left, and checks again after the mix."""
    ds = dsm.Datasets(tmp_path)
    instruction = words(900, 30)
    ds.add("g", [{"prompt": f"{instruction} {words(i, 14)}", "completion": f"answer {i}"} for i in range(2)]
           + [{"prompt": words(50 + i), "completion": "z"} for i in range(3)], heldout=1.0)
    copy = dsm.prompt_text(ds.heldout_rows("g")[0]) + " thanks"
    ds.add("g", [{"prompt": copy, "completion": "y"}]
           + [{"prompt": f"{instruction} {words(200 + i, 14)}", "completion": "y"} for i in range(2)]
           + [{"prompt": words(300 + i), "completion": "y"} for i in range(10)], heldout=0.0)
    m, msgs = build(ds, tmp_path, "g")
    assert m["overlap_check"]["dropped"] == 3 and len(msgs) == 10
    assert evals.contamination(tmp_path, "g", tmp_path / "train.jsonl") == []


def test_rows_the_mix_leaves_are_checked_again_by_the_gates_measure():
    """Three training rows carried an instruction two held-out prompts share: template before the mix, but the mix
    kept one of them, and in what was left the instruction was no longer template, so it covered both held-out
    prompts. The rows the mix leaves are checked again."""
    from opentrain.kernel.integrity import leaks

    instruction = words(900, 30)
    heldout = [(f"{instruction} {words(i, 14)}", "") for i in range(2)] + [(words(50 + i), "") for i in range(3)]
    rows = [("a", {"id": f"a{i}", "messages": row(words(300 + i))[1]["messages"]}) for i in range(10)]
    rows += [("b", {"id": f"b{i}", "messages": row(f"{instruction} {words(200 + i, 14)}")[1]["messages"]})
             for i in range(3)]
    recipe = DataRecipe.parse({"filters": ["decontaminate"], "mix": {"a": 0.9, "b": 0.1}}, "dataset")
    kept, report = apply(recipe, rows, {"name": "a", "heldout": heldout})
    assert [s["step"] for s in report["steps"]] == ["in", "decontaminate", "mix", "decontaminate"]
    assert report["steps"][1]["dropped"] == 0 and report["overlap_check"]["dropped"] == 1
    assert leaks(heldout, [ex["messages"] for _, ex in kept]) == []


def test_a_short_held_out_prompt_takes_out_its_training_twin(tmp_path):
    ds = dsm.Datasets(tmp_path)
    ds.add("s", [{"prompt": f"capital of country {i}?", "completion": "x"} for i in range(20)], heldout=0.5)
    h = ds.heldout_rows("s")[0]
    # the same question under a system prompt and different spacing is still the held-out prompt
    rows = [row("other question", rid="keep"), ("s", {"id": "twin", "messages": [
        {"role": "system", "content": "be brief"}, {"role": "user", "content": "  " + dsm.prompt_text(h).upper()},
        {"role": "assistant", "content": "x"}]})]
    kept, report = apply(DataRecipe.parse({"filters": ["decontaminate"]}, "dataset"), rows,
                         {"name": "s", "heldout": [(dsm.prompt_text(h), "x")]})
    assert [ex["id"] for _, ex in kept] == ["keep"] and h["id"] not in json.dumps(report)


def test_grader_and_teacher_steps_check_answers_against_the_original_reference(tmp_path):
    ds = dsm.Datasets(tmp_path)
    ds.add("t", [{"prompt": f"question {i}", "completion": "4"} for i in range(6)] +
           [{"prompt": f"open {i}"} for i in range(2)], heldout=0.0)
    ids = {dsm.prompt_text(r): r["id"] for r in ds.rows("t")}
    ds.label("t", ids["question 0"], "5", by="fake/teacher", how="teacher")  # the teacher got it wrong
    ds.label("t", ids["question 1"], "4", by="fake/teacher", how="teacher")  # and this one right
    ds.label("t", ids["open 0"], "anything", by="fake/teacher", how="teacher")  # no reference to check against
    m, msgs = build(ds, tmp_path, "t", {"filters": ["teacher"]}, grade=exact())
    step = next(s for s in m["recipe_steps"] if s["step"] == "teacher")
    assert step["dropped"] == 2 and set(step["examples"]) == {ids["question 0"], ids["open 0"]}
    assert sorted(x[-1]["content"] for x in msgs) == ["4"] * 5  # four untouched rows and the right teacher answer
    # the grader step: every current answer against the reference the row came with
    m, msgs = build(ds, tmp_path, "t", {"filters": ["grader"]}, grade=exact())
    step = next(s for s in m["recipe_steps"] if s["step"] == "grader")
    assert step["examples"] == [ids["question 0"]] and "could not be graded" in step["why"]  # open 0: no reference
    with pytest.raises(dsm.DatasetError, match="grader"):
        build(ds, tmp_path, "t", {"filters": ["grader"]})  # grading steps need the grader


def test_rejection_keeps_the_sampled_answers_that_pass(tmp_path):
    ds = dsm.Datasets(tmp_path)
    ds.add("r", [{"prompt": f"say {i}"} for i in range(6)], heldout=0.0)
    ds.update_meta("r", grader={"type": "regex", "pattern": "done"})
    rows = ds.rows("r")
    ScriptedProvider.register("good", [])  # answers "done" to everything
    ScriptedProvider.register("bad", [["nope"]] * 6)
    good = evals.run(tmp_path, tmp_path, "r", "scripted/good", split="train", ids=[r["id"] for r in rows[:2]])
    bad = evals.run(tmp_path, tmp_path, "r", "scripted/bad", split="train", ids=[r["id"] for r in rows[:4]])
    m, msgs = build(ds, tmp_path, "r", {"filters": [f"rejection:{good['id']},{bad['id']}"]})
    rej = next(s for s in m["recipe_steps"] if s["step"].startswith("rejection"))
    assert rej["dropped"] == 4 and rej["added"] == 2  # 2 rows sampled with no pass; 2 replaced by their pass
    assert [x[-1]["content"].strip() for x in msgs] == ["done", "done"]
    assert m["rows"] == [f"{rows[0]['id']}~1", f"{rows[1]['id']}~1"]
    lab = next(s for s in m["recipe_steps"] if s["step"] == "labelled")
    assert lab["dropped"] == 2  # never sampled and never labelled: nothing to train on
    held = evals.run(tmp_path, tmp_path, "r", "scripted/good", split="heldout") if ds.heldout_ids("r") else None
    assert held is None
    with pytest.raises(dsm.DatasetError, match="no eval"):
        build(ds, tmp_path, "r", {"filters": ["rejection:nope"]})


def test_rejection_does_not_trust_a_verdict_graded_against_an_older_reference_or_grader(tmp_path):
    ds = dsm.Datasets(tmp_path)
    ds.add("r", [{"prompt": f"say {i}", "completion": "done"} for i in range(2)], heldout=0.0)
    ds.update_meta("r", grader={"type": "exact"})
    first, other = (r["id"] for r in ds.rows("r"))
    ScriptedProvider.register("good", [])  # answers "done" to everything
    e = evals.run(tmp_path, tmp_path, "r", "scripted/good", split="train")
    assert all(x["passed"] for x in e["rows"])
    ds.label("r", first, "corrected answer")
    recipe = {"filters": [f"rejection:{e['id']}"]}
    # a local grader grades the sample again against the reference the row has now: "done" fails it
    m, msgs = build(ds, tmp_path, "r", recipe, grade=exact())
    assert m["rows"] == [f"{other}~1"] and [x[-1]["content"] for x in msgs] == ["done"]
    # with no grader to hand the stale sample is not used: the row keeps its corrected reference
    m, msgs = build(ds, tmp_path, "r", recipe)
    rej = next(s for s in m["recipe_steps"] if s["step"].startswith("rejection"))
    assert "1 sampled answers not used: graded against an older reference or grader" in rej["why"]
    assert sorted(x[-1]["content"] for x in msgs) == ["corrected answer", "done"]
    # a changed grader makes every verdict stale
    ds.update_meta("r", grader={"type": "contains"})
    m, msgs = build(ds, tmp_path, "r", recipe)
    rej = next(s for s in m["recipe_steps"] if s["step"].startswith("rejection"))
    assert "2 sampled answers not used" in rej["why"] and sorted(m["rows"]) == sorted([first, other])


def current(spec, directory):
    """The dataset's grader as it is now, run from the project."""
    def g(r, answer, reference):
        return graders.grade(spec, "", answer, reference, directory=directory).passed
    return g


def test_rejection_does_not_trust_a_verdict_when_a_python_grader_is_edited_in_place(tmp_path):
    ds = dsm.Datasets(tmp_path)
    ds.add("r", [{"prompt": "say it", "completion": "gold"}], heldout=0.0)
    spec = {"type": "python", "path": "reward.py", "threshold": 0.7}
    ds.update_meta("r", grader=spec)
    (tmp_path / "reward.py").write_text("def reward(prompt, answer, reference):\n    return 1.0, ''\n")
    ScriptedProvider.register("s", [["sample-answer"]])
    e = evals.run(tmp_path, tmp_path, "r", "scripted/s", split="train")
    assert e["rows"][0]["passed"] is True
    recipe = {"filters": [f"rejection:{e['id']}"]}
    _, msgs = build(ds, tmp_path, "r", recipe, grade=current(spec, tmp_path))
    assert [x[-1]["content"] for x in msgs] == ["sample-answer"]
    # the same file, rewritten to fail everything: the saved pass is stale and the sample is graded again
    (tmp_path / "reward.py").write_text("def reward(prompt, answer, reference):\n    return 0.0, 'no'\n")
    with pytest.raises(dsm.DatasetError, match=r"rejection:\S+ dropped 1"):  # no sample passes the grader now
        build(ds, tmp_path, "r", recipe, grade=current(spec, tmp_path))
    # with no grader to hand the stale sample is not used: the row keeps its reference
    _, msgs = build(ds, tmp_path, "r", recipe)
    assert [x[-1]["content"] for x in msgs] == ["gold"]


def test_an_eval_whose_grader_code_changes_while_it_runs_saves_no_verdicts(tmp_path, monkeypatch):
    ds = dsm.Datasets(tmp_path)
    ds.add("r", [{"prompt": "say it", "completion": "gold"}], heldout=0.0)
    ds.update_meta("r", grader={"type": "python", "path": "reward.py", "threshold": 0.7})
    (tmp_path / "reward.py").write_text("def reward(prompt, answer, reference):\n    return 1.0, ''\n")
    real = evals.grade

    def grade_then_edit(*a, **k):  # the person rewrites the grader right after a row is graded, mid-eval
        g = real(*a, **k)
        (tmp_path / "reward.py").write_text("def reward(prompt, answer, reference):\n    return 0.0, 'no'\n")
        return g

    monkeypatch.setattr(evals, "grade", grade_then_edit)
    ScriptedProvider.register("s", [["sample-answer"]])
    with pytest.raises(dsm.DatasetError, match="grader code changed while this eval ran"):
        evals.run(tmp_path, tmp_path, "r", "scripted/s", split="train")
    assert evals.list_evals(tmp_path, "r") == []  # no verdict is saved under the new code's fingerprint


def test_rejection_does_not_trust_a_verdict_when_a_command_graders_dependency_changes(tmp_path):
    ds = dsm.Datasets(tmp_path)
    ds.add("r", [{"prompt": "say it", "completion": "gold"}], heldout=0.0)
    spec = {"type": "command", "command": "python check.py", "exit_code": True}  # passes by its exit code
    ds.update_meta("r", grader=spec)
    (tmp_path / "check.py").write_text("import rules\nrules.main()\n")
    (tmp_path / "rules.py").write_text("def main():\n    pass\n")
    ScriptedProvider.register("s", [["sample-answer"]])
    e = evals.run(tmp_path, tmp_path, "r", "scripted/s", split="train")
    assert e["rows"][0]["passed"] is True
    recipe = {"filters": [f"rejection:{e['id']}"]}
    _, msgs = build(ds, tmp_path, "r", recipe)
    assert [x[-1]["content"] for x in msgs] == ["sample-answer"]
    # the module the command's script imports changes; the command itself does not
    (tmp_path / "rules.py").write_text("def main():\n    raise SystemExit(1)\n")
    m, msgs = build(ds, tmp_path, "r", recipe)
    rej = next(s for s in m["recipe_steps"] if s["step"].startswith("rejection"))
    assert "1 sampled answers not used" in rej["why"] and [x[-1]["content"] for x in msgs] == ["gold"]


def test_rejection_treats_an_eval_saved_without_a_grader_fingerprint_as_stale(tmp_path):
    ds = dsm.Datasets(tmp_path)
    ds.add("r", [{"prompt": "say it", "completion": "done"}], heldout=0.0)
    ds.update_meta("r", grader={"type": "regex", "pattern": "done"})
    ScriptedProvider.register("s", [["done, said differently"]])
    e = evals.run(tmp_path, tmp_path, "r", "scripted/s", split="train")
    path = next(p for p in tmp_path.rglob(f"{e['id']}*.json"))
    rec = json.loads(path.read_text())
    del rec["grader_fingerprint"]  # as older versions saved it
    path.write_text(json.dumps(rec))
    recipe = {"filters": [f"rejection:{e['id']}"]}
    _, msgs = build(ds, tmp_path, "r", recipe)  # nothing to grade it with: not used
    assert [x[-1]["content"] for x in msgs] == ["done"]
    _, msgs = build(ds, tmp_path, "r", recipe, grade=current({"type": "regex", "pattern": "done"}, tmp_path))
    assert [x[-1]["content"] for x in msgs] == ["done, said differently"]  # graded again, and it passes


def test_the_mix_draws_from_several_datasets_by_weight_with_a_seed(tmp_path):
    ds = dsm.Datasets(tmp_path)
    ds.add("a", [{"prompt": f"alpha {i}", "completion": "x"} for i in range(40)], heldout=0.0)
    ds.add("b", [{"prompt": f"beta {i}", "completion": "y"} for i in range(100)], heldout=0.0, system="be b")
    recipe = {"filters": ["dedup"], "mix": {"a": 0.8, "b": 0.2}, "seed": 3}
    m, msgs = build(ds, tmp_path, "a", recipe)
    assert m["sources"] == {"a": 40, "b": 10} and m["examples"] == 50
    assert sum(x[0] == {"role": "system", "content": "be b"} for x in msgs) == 10  # each dataset's own system
    assert sum(i.startswith("b/") for i in m["rows"]) == 10  # another dataset's rows are named with it
    assert build(ds, tmp_path, "a", recipe)[0]["rows"] == m["rows"]  # seeded: the same draw
    assert build(ds, tmp_path, "a", {**recipe, "seed": 4})[0]["rows"] != m["rows"]
    with pytest.raises(dsm.DatasetError, match="not a dataset"):
        build(ds, tmp_path, "a", {"mix": {"a": 1, "nope": 1}})


# ---------------------------------------------------------------------- teacher provenance


def test_labelling_keeps_the_original_reference_and_who_labelled_when(tmp_path):
    ds = dsm.Datasets(tmp_path)
    ds.add("p", [{"prompt": "q1", "completion": "orig"}, {"prompt": "q2"}], heldout=0.0)
    a, b = ds.rows("p")
    t0 = time.time()
    ds.label("p", a["id"], "teacher says", by="openai/big", how="teacher")
    ds.label("p", a["id"], "fixed by hand", by="agent", how="edit")
    ds.label("p", b["id"], "fresh", by="openai/big", how="teacher")
    a, b = ds.rows("p")
    assert a["original_reference"] == "orig" and dsm.reference_of(a) == "fixed by hand"
    assert [(x["by"], x["how"]) for x in a["labels"]] == [("openai/big", "teacher"), ("agent", "edit")]
    assert all(x["at"] >= t0 for x in a["labels"])
    assert b["original_reference"] is None and b["labels"][0]["by"] == "openai/big"


# ---------------------------------------------------------------------- declared, used, recorded


def _call(c, tool, **inp):
    r = c.post("/api/outside/call", {"name": tool, "input": inp})
    assert not r["is_error"], r["output"]
    out = r["output"]
    return json.loads(out) if out.lstrip().startswith(("{", "[")) else out


def test_the_declared_data_recipe_is_the_one_training_uses_and_it_is_recorded(live, monkeypatch):
    monkeypatch.setenv("OPENTRAIN_FAKE_BACKEND", "1")
    (live.proj / "Trainfile").write_text("trainer      fake\nbase model   Qwen/Qwen2.5-0.5B-Instruct\n")
    c = live.client(live.proj)
    c.post("/api/outside/call", {"name": "trainer_set", "input": {"base_model": "Qwen/Qwen2.5-0.5B-Instruct"}})  # each chat picks its model
    rows = [{"question": words(i), "answer": f"a{i}"} for i in range(60)]
    rows += [{"question": words(i) + " again", "answer": f"a{i}"} for i in range(5)]  # near copies
    c.post("/api/dataset/cook/upload", {"filename": "cook.jsonl", "content": "".join(json.dumps(r) + "\n" for r in rows)})
    c.patch("/api/dataset/cook", {"grader": {"type": "exact"}})
    from opentrain.kernel.state import state_dir

    state = state_dir(live.proj)
    held_ids = dsm.Datasets(state).heldout_ids("cook")
    assert held_ids

    declared = _call(c, "recipe_set", data={"name": "clean, near copies out", "recipe": {
        "filters": ["dedup", "near_dedup:0.8", "decontaminate", "format"], "seed": 1}})
    want = DataRecipe.parse({"filters": ["dedup", "near_dedup:0.8", "decontaminate", "format"], "seed": 1},
                            "dataset").hash()
    assert declared["data"]["recipe_hash"] == want
    plan = _call(c, "dataset_recipe", name="cook", method="sft")
    assert plan["data_recipe"]["hash"] == want and plan["data_recipe"]["from"] == "declared"

    from opentrain.kernel.tool import ToolResult
    from opentrain.kernel.tools import train as train_tools

    async def launched(ctx, *a, **kw):  # the launch itself is not under test: the plan and the trainer are
        job = ctx.project.store.create("job", {"session_id": ctx.session_id, "kind": "train", "title": "sft",
                                               "state": "running"})
        return ToolResult("Started.", metadata={"job_id": job["id"]})

    monkeypatch.setattr(train_tools, "job_start", launched)
    r = c.post("/api/outside/call", {"name": "dataset_train", "input": {"name": "cook", "method": "sft"}})
    assert not r["is_error"], r["output"]
    assert f"data recipe {want}, declared" in r["output"]
    assert not any(i in r["output"] for i in held_ids)
    job = next(j for j in c.get("/api/job") if j.get("dataset") == "cook")
    assert job["recipe_hash"] == want and job["data_recipe"]["from"] == "declared"
    assert not any(i in json.dumps(job) for i in held_ids)
    from opentrain.kernel.runspace import manifests

    m = json.loads(next(p for p in manifests(state) if "cook" in p.read_text()).read_text())
    assert m["recipe_hash"] == want and m["recipe"] == declared["data"]["recipe"]
    near = next(s for s in m["recipe_steps"] if s["step"] == "near_dedup:0.8")
    train = {dsm.prompt_text(x) for x in dsm.Datasets(state).rows("cook")}
    pairs = sum(words(i) in train and words(i) + " again" in train for i in range(5))
    assert pairs and near["dropped"] == pairs  # a near copy both of whose rows are in training
    assert not any(i in json.dumps(m) for i in held_ids)


def test_a_bad_declared_recipe_is_refused_when_declared():
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.train import recipe_set

    with pytest.raises(ToolError, match="unknown filter"):
        recipe_set(None, data={"recipe": {"filters": ["shuffle"]}})


def test_the_version_and_the_ledger_carry_the_data_recipe_hash(tmp_path):
    from opentrain.evals.registry import Registry
    from opentrain.recipes.ledger import record, scoreboard

    reg = Registry(tmp_path)
    v = reg.add(run_id=None, base_model="b", backend="fake", checkpoint="fake://1")
    assert v.recipe_hash is None  # versions made before the field still load
    assert reg.update(v.version, dataset="d", recipe_hash="abc123def456").recipe_hash == "abc123def456"
    record(tmp_path, {"version": v.version, "dataset": "d", "baseline": "base", "delta": 0.1, "ci": [0, 0.2],
                      "recipe_hash": "abc123def456"})
    assert scoreboard(tmp_path)["d"]["runs"][0]["recipe_hash"] == "abc123def456"


def test_a_finished_dataset_training_job_puts_its_data_recipe_hash_on_the_version(tmp_path, monkeypatch):
    from opentrain.evals.registry import Registry
    from opentrain.kernel.jobs import Jobs
    from opentrain.kernel.project import Project

    p = Project(tmp_path)

    class Runner:
        def prompt(self, *a, **k):
            pass

    class Server:
        def __init__(self, *_a, **_k):
            pass

        def t_train_status(self, _bid):
            return {"state": "succeeded", "version": "v1", "detail": "done"}

    p.services["runner"] = Runner()
    monkeypatch.setattr("opentrain.recipes.service.RunService", Server)
    sid = p.store.create("session", {"title": "t"})["id"]
    Registry(p.state).add(run_id=None, base_model="b", backend="fake", checkpoint="fake://1")
    j = Jobs(p)
    job = j.track_backend(sid, "b1", "fake", "train", None, 1.0)
    p.store.update("job", job["id"], {"dataset": "d", "recipe_hash": "abc123def456"})
    assert j.refresh(job["id"])
    v = Registry(p.state).get("v1")
    assert (v.dataset, v.recipe_hash) == ("d", "abc123def456")


def test_a_contaminated_training_set_is_refused_without_naming_held_out_rows(tmp_path, monkeypatch):
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools import data as tools

    ds = dsm.Datasets(tmp_path)
    ds.add("c", [{"prompt": words(i), "completion": "x"} for i in range(20)], heldout=0.5)
    held = ds.heldout_rows("c")
    ds.add("c", [{"prompt": dsm.prompt_text(h) + " please", "completion": "x"} for h in held], heldout=0.0)

    class Run:
        run_id = "r1"

    class Ctx:
        class project:
            state = directory = tmp_path
        session_id = None

    monkeypatch.setattr("opentrain.kernel.tools.train._server", lambda ctx: type("S", (), {"run": Run})())
    monkeypatch.setattr(tools, "data_recipe_for", lambda ctx: (DataRecipe.parse({"filters": ["dedup"]}, "dataset"),
                                                               "declared"))
    with pytest.raises(ToolError) as e:
        tools.build_training_set(Ctx, "c")
    assert "decontaminate" in str(e.value) and not any(h["id"] in str(e.value) for h in held)
    monkeypatch.setattr(tools, "data_recipe_for", lambda ctx: (DataRecipe.parse(None, "dataset"), "default"))
    m = tools.build_training_set(Ctx, "c")  # the default recipe removes them instead
    assert next(s for s in m["recipe_steps"] if s["step"] == "decontaminate")["dropped"] == len(held)


# ---------------------------------------------------------------------- finding data


def test_search_asks_every_source_at_once_and_ranks_one_list_with_format_and_sample(monkeypatch):
    import asyncio

    from opentrain.data import datasets
    from opentrain.kernel.tools import data

    def slow(result):
        def search(*a, **k):
            time.sleep(0.4)
            return result
        return search

    monkeypatch.setattr(datasets, "search_hf", slow([
        {"id": "a/support-replies", "relevance": 1.0, "license": "mit", "size": "1K<n<10K", "downloads": 10},
        {"id": "b/support-prefs", "relevance": 1.0, "license": "cc-by-4.0", "size": "10K<n<100K", "downloads": 900},
        {"id": "c/unrelated", "relevance": 0.25, "license": "mit", "downloads": 10_000}]))
    monkeypatch.setattr(datasets, "search_kaggle", slow([
        {"id": "k/support-tickets", "title": "Support tickets", "bytes": 3 * 1024 * 1024, "license": "CC0",
         "downloads": 50}]))
    rows = {"a/support-replies": {"ticket": "my order is late", "reply": "sorry, here is the tracking"},
            "b/support-prefs": {"chosen": "Human: hi\n\nAssistant: hello", "rejected": "Human: hi\n\nAssistant: no"}}

    def first_row(d, fetch):
        if d not in rows:
            raise datasets.DatasetError("no viewable rows")
        return rows[d]

    monkeypatch.setattr(datasets, "_first_row", first_row)
    t0 = time.time()
    out = asyncio.run(data.dataset_search(None, query="support replies", limit=4))
    assert time.time() - t0 < 0.75  # both sources side by side, not one after the other
    c = out["candidates"]
    assert c[0]["id"] == "a/support-replies"  # as relevant, and it imports as prompt and answer
    assert c[0]["format"] == {"match": "prompt+answer", "importable": True,
                              "columns": {"prompt": "ticket", "answer": "reply"}}
    assert c[0]["sample"]["ticket"] == "my order is late" and c[0]["license"] == "mit"
    prefs = next(x for x in c if x["id"] == "b/support-prefs")
    assert prefs["format"]["match"] == "preference" and not prefs["format"]["importable"]
    kg = next(x for x in c if x["source"] == "kaggle")
    assert kg["size"] == "3.0 MB" and kg["relevance"] > 0 and kg["license"] == "CC0"
    assert c[-1]["id"] == "c/unrelated"  # downloads do not outrank relevance


def test_a_row_with_tools_but_no_answer_is_not_labelled():
    """Any row with a tools key counted as labelled, so a function-calling row from Hugging Face with only a
    prompt got into training. An agent session ends in its work, so it still counts."""
    from opentrain.data.datasets import answered

    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}]
    asked = {"messages": [{"role": "user", "content": "weather in Pune?"}], "tools": tools}
    called = {"messages": [*asked["messages"], {"role": "assistant", "content": "",
              "tool_calls": [{"function": {"name": "get_weather", "arguments": "{}"}}]}], "tools": tools}
    session = {"messages": [*called["messages"], {"role": "tool", "content": "31C"}], "tools": tools}
    assert not answered(asked) and answered(called) and answered(session)
    assert not answered({"messages": [*session["messages"], {"role": "user", "content": "and tomorrow?"}]})

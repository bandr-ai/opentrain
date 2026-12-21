"""Data steps say what they did and never quietly decide what the data is worth; a model can be judged on any
dataset's held-out rows, as long as it never trained on them. Shapes, not one task: a shared instruction around
short requests, classifiers with short labels, free-form answers, several answers to one prompt."""

from __future__ import annotations

import json
from pathlib import Path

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


def test_several_templates_each_in_a_small_share_are_all_template():
    """Six task instructions, each on about a sixth of the rows: every one is template, not content."""
    heads = [f"Task {t}: " + " ".join(f"rule{t}_{j}" for j in range(60)) for t in range(6)]
    rows = [row(f"{heads[i % 6]}\n\nInput: {r}", f"out {i}", f"m{i}") for i, r in enumerate(requests(300))]
    kept, _ = run(["near_dedup:0.9"], rows)
    assert len(kept) == 300


def test_a_prompt_that_is_all_template_is_compared_whole():
    rows = [row(f"{INSTRUCTION}\n\nMessage: {r}", f"intent_{i % 4}", f"r{i}") for i, r in enumerate(requests(20))]
    bare = [row(INSTRUCTION, f"answer {i}", f"t{i}") for i in range(3)]  # the same bare prompt three times
    kept, _ = run(["near_dedup:0.9"], [*rows, *bare])
    ids = {ex["id"] for _, ex in kept}
    assert len({"t0", "t1", "t2"} & ids) == 1 and {f"r{i}" for i in range(20)} <= ids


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


def test_min_chars_does_what_it_is_told_and_names_a_label_it_takes_out_whole():
    rows = [row(r, ("age_limit" if i % 10 == 0 else f"intent_{i % 5}_long_name"), f"c{i}")
            for i, r in enumerate(requests(50))]
    kept, report = run(["min_chars:10"], rows)
    assert not {f"c{i}" for i in range(0, 50, 10)} & {ex["id"] for _, ex in kept}  # as asked
    assert report["steps"][1]["labels_lost_names"] == ["age_limit"]
    assert any("every row of 1 answer" in w and "age_limit" in w for w in report["warnings"])


def test_free_form_answers_have_no_labels():
    rows = [row(r, f"a reply of its own, number {i}", f"f{i}") for i, r in enumerate(requests(40))]
    rows += [row("thanks", "ok", "ok1"), row("thank you", "ok", "ok2")]
    assert labels(rows) == set()
    _, report = run(["min_chars:5"], rows)
    assert "labels_lost" not in report["steps"][1]  # a short reply in chat data is not a class


def test_yes_no_is_labels():
    rows = [row(r, "yes" if i % 3 else "no", f"y{i}") for i, r in enumerate(requests(30))]
    assert labels(rows) == {"yes", "no"}


def test_a_step_that_rewrites_rows_is_not_said_to_take_them():
    """rejection writes sampled answers in place of the rows it got: 40 in and 80 out is no loss."""
    from opentrain.recipes.data import recipe as R

    rows = [row(r, "yes" if i % 2 else "no", f"j{i}") for i, r in enumerate(requests(40))]

    def twice(rs, arg, ctx):
        return [(s, {**ex, "id": f"{ex['id']}~{k}", "messages": [*ex["messages"][:-1],
                                                                {"role": "assistant", "content": "Yes."}]})
                for s, ex in rs for k in range(2)], "sampled answers that pass"

    R.FILTERS["twice_test"] = twice
    try:
        _, report = apply(R.DataRecipe(filters=["twice_test"]), rows, {"name": "qa"})
    finally:
        del R.FILTERS["twice_test"]
    assert "warnings" not in report, report.get("warnings")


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


MESSAGES = [  # real-looking requests, all different: what a person's own evaluation set holds
    "I was charged twice for the same coffee this morning, can you reverse one?",
    "Why has my transfer to my sister in Spain not arrived after three days?",
    "My new card still has not come in the post and I ordered it two weeks ago",
    "How do I change the PIN on my card without going to a cash machine",
    "Is there a fee for sending money abroad in a currency other than euros",
    "The exchange rate on my last payment in Tokyo looks wrong to me",
    "I want to close my account and move what is left to another bank",
    "Can a sixteen year old open an account here or do they need a parent",
    "My top up from yesterday is still pending, when will it show",
    "Someone I do not know made a payment with my card last night",
]


def _launched(tmp_path, dataset, run=None, job="j1", resume_from=None, prompts=None):
    """A real training set, frozen for a job the way a launch freezes it, and the launch event that records it."""
    from opentrain.kernel.record import RunRecord
    from opentrain.recipes.service import _freeze_training_data

    out, man = tmp_path / f"{job}.jsonl", tmp_path / f"{job}.json"
    if prompts is None:
        m = dsm.Datasets(tmp_path).training_file(dataset, out)
    else:
        out.write_text("".join(json.dumps({"messages": [{"role": "user", "content": p},
                                                        {"role": "assistant", "content": "done"}]}) + "\n"
                               for p in prompts))
        m = {"examples": len(prompts)}
    man.write_text(json.dumps(m))
    run = run or RunRecord(tmp_path).open("test", {})
    _, snap = _freeze_training_data(tmp_path, out, man, run.run_id)
    extra = {"resume_from": resume_from} if resume_from else {}
    run.add("job", job_id=job, backend="fake", state="launched", data_snapshot=snap,
            spec={"extra": str(extra)})
    return run


def _version(tmp_path, run, job="j1"):
    from opentrain.evals.registry import Registry

    reg = Registry(tmp_path)
    return reg, reg.add(run_id=run.run_id, base_model="m", backend="fake", checkpoint=f"fake://{job}",
                        dataset="train", training_job_id=job)


def _wrapped(ds, n, prompts, heldout):
    head = "Route the message to one intent. Labels: " + ", ".join(f"intent_{k}" for k in range(40)) + "."
    ds.add(n, [{"prompt": f"{head}\n\nMessage: {p}", "completion": "done"} for p in prompts], heldout=heldout)
    ds.update_meta(n, grader={"type": "exact"})


def test_a_verbatim_multi_line_copy_of_the_eval_set_is_found():
    """The review's case: the same templated, multi-line rows as training and as the evaluation set."""
    import tempfile
    from pathlib import Path

    from opentrain.kernel.tools import data as D

    tmp_path = Path(tempfile.mkdtemp())
    ds = dsm.Datasets(tmp_path)
    _wrapped(ds, "train", MESSAGES, 0.0)
    _wrapped(ds, "dev", MESSAGES, 1.0)
    with pytest.raises(dsm.DatasetError):  # built here, every row is another dataset's held-out row: none goes in
        ds.training_file("train", tmp_path / "x.jsonl")
    head = "Route the message to one intent. Labels: " + ", ".join(f"intent_{k}" for k in range(40)) + "."
    run = _launched(tmp_path, "train", prompts=[f"{head}\n\nMessage: {m}" for m in MESSAGES])  # built elsewhere
    _, v = _version(tmp_path, run)
    why, note, out = D.judged_elsewhere(tmp_path, v, "dev")  # left out of both sides, not a refusal
    assert why is None and len(out) == 10 and note.startswith("10 of dev's") and "appear in what" in note


def test_the_same_requests_wrapped_another_way_are_found(tmp_path):
    from opentrain.kernel.tools import data as D

    ds = dsm.Datasets(tmp_path)
    _wrapped(ds, "dev", MESSAGES, 1.0)
    run = _launched(tmp_path, "train", prompts=[f"Customer says: {m}" for m in MESSAGES[:4]])
    _, v = _version(tmp_path, run)
    why, note, out = D.judged_elsewhere(tmp_path, v, "dev")  # left out of both sides, not a refusal
    assert why is None and len(out) == 4 and note.startswith("4 of dev's")


def test_different_requests_behind_the_same_instruction_are_not_a_leak(tmp_path, monkeypatch):
    from opentrain.kernel.tools import data as D

    ds = dsm.Datasets(tmp_path)
    _wrapped(ds, "train", requests(40), 0.0)
    _wrapped(ds, "dev", MESSAGES, 1.0)
    run = _launched(tmp_path, "train")
    reg, v = _version(tmp_path, run)
    assert D.judged_elsewhere(tmp_path, v, "dev") == (None, "", set())
    monkeypatch.setattr(evals, "complete", lambda t, m, **kw: Completion("done" if t == v.version else "no", 0.1))
    evals.run(tmp_path, tmp_path, "dev", "base")
    evals.run(tmp_path, tmp_path, "dev", v.version)
    assert D.judging_set(tmp_path, v, None)[0] == "dev"  # the one other dataset it was evaluated on
    d = D.gate_and_promote(tmp_path, v, "base", on="dev", rule=None)
    assert d["judged_on"] == "dev" and "appear in what" not in " ".join(d["reasons"])


def test_a_job_resumed_from_another_counts_that_jobs_data_too(tmp_path):
    from opentrain.kernel.tools import data as D

    ds = dsm.Datasets(tmp_path)
    _wrapped(ds, "dev", MESSAGES, 1.0)
    run = _launched(tmp_path, "train", job="j1", prompts=MESSAGES[:3])  # the first job saw three dev requests
    run = _launched(tmp_path, "train", run=run, job="j2", resume_from="j1", prompts=requests(20))
    _, v = _version(tmp_path, run, job="j2")
    assert len(D.trained_on(tmp_path, v)["files"]) == 2
    why, note, out = D.judged_elsewhere(tmp_path, v, "dev")  # left out of both sides, not a refusal
    assert why is None and len(out) == 3 and note.startswith("3 of dev's")


def test_a_prompt_version_with_eval_rows_as_examples_is_refused(tmp_path):
    from opentrain.evals.registry import Registry
    from opentrain.kernel.tools import data as D

    ds = dsm.Datasets(tmp_path)
    _wrapped(ds, "dev", MESSAGES, 1.0)
    head = "Route the message to one intent. Labels: " + ", ".join(f"intent_{k}" for k in range(40)) + "."
    shots = "Examples:\n" + "\n".join(f"{head}\n\nMessage: {m} -> done" for m in MESSAGES[:5])
    p = Registry(tmp_path).add_prompt("base", shots, base_model="m", dataset="train", how="hand")
    why, note, out = D.judged_elsewhere(tmp_path, Registry(tmp_path).get(p.version), "dev")
    assert why is None and len(out) == 5 and note.startswith("5 of dev's") and "system prompt" in note


def test_weights_from_outside_are_judged_with_the_unknown_said(tmp_path):
    from opentrain.evals.registry import Registry
    from opentrain.kernel.tools import data as D

    ds = dsm.Datasets(tmp_path)
    _wrapped(ds, "dev", MESSAGES, 1.0)
    reg = Registry(tmp_path)
    v = reg.update(reg.add(run_id=None, base_model="m", backend="fake", checkpoint="hf://x").version,
                   dataset="train", origin={"kind": "adapter", "given": "x"})
    why, note, _ = D.judged_elsewhere(tmp_path, v, "dev")
    assert why is None and "trained outside OpenTrain" in note


def _outside(tmp_path, data=None):
    """Weights registered from outside, judged on their own dataset, with the training files they declared."""
    from opentrain.evals.registry import Registry
    from opentrain.recipes.service import _freeze_declared

    origin = {"kind": "adapter", "given": "x", **({"data": _freeze_declared(tmp_path, [str(data)])} if data else {})}
    reg = Registry(tmp_path)
    return reg.update(reg.add(run_id=None, base_model="m", backend="fake", checkpoint="hf://x").version,
                      dataset="dev", origin=origin)


def test_outside_weights_on_their_own_dataset_are_checked_against_declared_data_or_caveated(tmp_path, monkeypatch):
    """A custom script's weights were promoted on their own dataset with no check and no word that their training
    data was unknown. Declared training files are checked like a build here; without them the verdict says so."""
    from opentrain.kernel.tools import data as D

    ds = dsm.Datasets(tmp_path)
    _wrapped(ds, "dev", MESSAGES, 1.0)
    # the scores are beside the point here: every version beats the base
    left_out: list[set[str]] = []
    monkeypatch.setattr(evals, "decide", lambda *a, **kw: left_out.append(set(kw.get("exclude") or ())) or {
        "promote": True, "reasons": [], "candidate_score": 1.0, "baseline_score": 0.5})
    monkeypatch.setattr(D, "best_prompt_version", lambda *a, **kw: None)
    unknown = _outside(tmp_path)
    d = D.gate_and_promote(tmp_path, unknown, "base")
    assert d["promote"] and "trained outside OpenTrain" in d["caveat"]  # promoted, with the unknown said

    leaked = tmp_path / "script_data.jsonl"  # what the script trained on: the public split, held-out rows and all
    leaked.write_text("".join(json.dumps({"prompt": m, "completion": "done"}) + "\n" for m in MESSAGES))
    v = _outside(tmp_path, leaked)
    d = D.gate_and_promote(tmp_path, v, "base")  # the leaked rows never count: decided on the rest
    assert len(left_out[-1]) == len(MESSAGES) and d["caveat"].startswith(f"{len(MESSAGES)} of dev's")

    clean = tmp_path / "clean.jsonl"
    clean.write_text("".join(json.dumps({"prompt": r, "completion": "done"}) + "\n" for r in requests(20)))
    ok = _outside(tmp_path, clean)
    d = D.gate_and_promote(tmp_path, ok, "base")
    assert "checked against the training files declared" in d["caveat"] and "appear in what" not in str(d)
    clean.write_text("changed after it was registered")  # the frozen copy is what counts
    assert D.trained_on(tmp_path, ok)["declared"] == ok.version
    Path(ok.origin["data"]["snapshot"]).unlink()
    d = D.gate_and_promote(tmp_path, ok, "base")
    assert not d["promote"] and "cannot be found" in d["reasons"][0]


def test_the_gate_refuses_when_the_training_data_cannot_be_found(tmp_path):
    from opentrain.kernel.tools import data as D

    _train_and_dev(tmp_path)
    reg, v = _versions_without_record(tmp_path)
    d = D.gate_and_promote(tmp_path, v, "base", on="dev")
    assert not d["promote"] and "cannot be found" in d["reasons"][0] and "Train it again" in d["reasons"][0]


def _versions_without_record(tmp_path):
    from opentrain.evals.registry import Registry

    reg = Registry(tmp_path)
    v = reg.update(reg.add(run_id=None, base_model="m", backend="fake", checkpoint="fake://y").version,
                   dataset="train")
    return reg, v


def _versions(tmp_path):
    return _versions_without_record(tmp_path)


def test_a_mistyped_eval_set_is_an_answer_not_a_rejection(tmp_path):
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools import data as D

    _train_and_dev(tmp_path)
    reg, v = _versions(tmp_path)
    with pytest.raises(ToolError, match="no dataset 'devv'.*have: "):
        D.judging_set(tmp_path, v, "devv")
    assert not reg.get(v.version).decision.startswith("rejected")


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
    _call(c, "recipe_set", data={"name": "strict", "recipe": {"filters": ["dedup", "decontaminate", "near_dedup:0.9",
                                                                          f"max_chars:{cap}",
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
    assert r["is_error"] and r["output"].startswith("Not started yet: check the data first.")
    assert f"max_chars:{cap} took" in r["output"] and not c.get("/api/job")  # nothing launched, nothing spent
    r = c.post("/api/outside/call", {"name": "dataset_train", "input": {"name": "bank", "method": "sft"}})
    assert not r["is_error"], r["output"]  # the same call again: trained as asked
    assert r["output"].startswith("Trained as asked, after these warnings:") and "Started." in r["output"]

"""Training runs on the built-in trainer unless a step says why not; a run goes on from an earlier version; versions
are compared and averaged; and what training cost in general ability is measured."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from opentrain.data import datasets as dsm
from opentrain.evals import general as G
from opentrain.evals import graders
from opentrain.evals.registry import Registry
from opentrain.kernel import failures


def _chat(tmp_path, training=None):
    from opentrain.kernel.project import Project
    from opentrain.recipes import recipe as rc

    p = Project(tmp_path)
    sid = p.store.create("session", {"title": "run"})["id"]
    p.store.update("session", sid, {"metadata": {"model": {"trainer": "modal", "base_model": "org/base-4b"}}})
    if training:
        rc.set_recipe(p, sid, training=training) if hasattr(rc, "set_recipe") else rc.write_meta(
            p, sid, {"recipe": {"training": training}})
    return p, sid, SimpleNamespace(project=p, session_id=sid)


# ------------------------------------------------------------------ the default


def test_a_script_step_that_trains_is_planned_on_the_built_in_trainer(tmp_path):
    from opentrain.kernel.tools.command import built_in_steps

    _, _, ctx = _chat(tmp_path)
    steps = [{"kind": "command", "label": "baseline", "about": "base", "method": "sft"},
             {"kind": "command", "label": "SFT", "method": "sft", "estimate_usd": 2, "implements": ["method"]},
             {"kind": "command", "label": "GRPO", "method": "grpo"},
             {"kind": "command", "label": "score it"},
             {"kind": "command", "label": "odd", "method": "dpo-variant"}]
    out, said = built_in_steps(ctx, steps)
    assert [s["kind"] for s in out] == ["command", "train", "train", "command", "command"]
    assert out[1]["method"] == "sft" and out[1]["estimate_usd"] == 2 and "implements" not in out[1]
    assert out[2]["method"] == "rl"
    assert "run dataset" in said and "script_why" in said and "unsloth" in said
    for other in ({"implements": ["data"]}, {"implements": ["eval"], "about": "version"}):  # it says it does not train
        assert built_in_steps(ctx, [{"kind": "command", "label": "x", "method": "rl", **other}])[1] is None
    assert steps[1]["kind"] == "command"  # what the agent passed is not changed under it


def test_a_reason_or_a_script_that_already_ran_keeps_the_step(tmp_path):
    from opentrain.kernel import plan
    from opentrain.kernel.tools.command import built_in_steps

    p, sid, ctx = _chat(tmp_path)
    step = {"id": "s1", "kind": "command", "label": "SFT", "method": "sft", "estimate_usd": 1}
    why = [{**step, "script_why": "full-weight training"}]
    assert built_in_steps(ctx, why) == (why, None)
    plan.set_plan(p, sid, "r", why)
    assert (plan.show(p, sid) or {})["steps"][0]["script_why"] == "full-weight training"
    rec = plan._record(p, sid)
    rec["steps"][0]["job_id"] = "job_1"
    from unittest.mock import patch

    with patch.object(plan, "_record", lambda *a: rec):
        assert built_in_steps(ctx, [step]) == ([step], None)


def test_steps_that_implement_a_recipe_set_by_hand_count_too(tmp_path, monkeypatch):
    from opentrain.kernel.tools import command, data

    _, _, ctx = _chat(tmp_path)
    monkeypatch.setattr(data, "chat_training", lambda c: {"method": "sft", "settings": {}, "name": "mine"})
    out, said = command.built_in_steps(ctx, [{"kind": "command", "label": "t", "implements": ["data", "method"]}])
    assert out[0]["kind"] == "train" and said
    assert "sft" in (command.builtin_note(ctx) or "")  # the note reads a recipe set by hand as well


# ------------------------------------------------------------------ going on from an earlier version


def test_unsloth_goes_on_from_an_adapter_and_what_cannot_says_so(tmp_path):
    from opentrain.kernel.plugs import TrainSpec
    from opentrain.recipes import frameworks
    from opentrain.recipes.backends import check

    data = tmp_path / "d.jsonl"
    data.write_text(json.dumps({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}))

    def spec(**extra):
        return TrainSpec(base_model="Qwen/Qwen3.5-4B", data=data, method="sft", framework=extra.pop("framework", ""),
                         extra=extra)

    assert frameworks.default_for(spec(init_from="modal-x"), "modal")[0] == "unsloth"
    check("modal", spec(init_from="modal-x", framework="unsloth"))
    with pytest.raises(ValueError, match="cannot go on from modal-x"):
        check("modal", spec(init_from="modal-x", framework="trl"))
    with pytest.raises(ValueError, match="cannot start from an earlier version"):
        check("runpod", spec(init_from="modal-x"))


def test_a_runner_never_trains_from_the_base_when_the_adapter_is_missing(tmp_path, monkeypatch):
    from pathlib import Path

    import opentrain.recipes as R

    monkeypatch.syspath_prepend(str(Path(R.__file__).parent / "frameworks/runners"))
    monkeypatch.syspath_prepend(str(Path(R.__file__).parent / "backends"))
    import common

    out = str(tmp_path / "adapters" / "job2")
    assert common.start_dir({"extra": {}}, out) is None
    with pytest.raises(ValueError, match="no adapter of job1"):
        common.start_dir({"extra": {"init_from": "job1"}}, out)
    (tmp_path / "adapters" / "job1").mkdir(parents=True)
    (tmp_path / "adapters" / "job1" / "adapter_config.json").write_text("{}")
    assert common.start_dir({"extra": {"init_from": "job1"}}, out).endswith("job1")


def _launched(state, job, prompts, run=None, **extra):
    """A real training set, frozen for a job the way a launch freezes it, and the launch event that records it."""
    from opentrain.kernel.record import RunRecord
    from opentrain.recipes.service import _freeze_training_data

    out, man = state / f"{job}.jsonl", state / f"{job}.json"
    out.write_text("".join(json.dumps({"messages": [{"role": "user", "content": p}, {"role": "assistant", "content": "x"}]})
                           + "\n" for p in prompts))
    man.write_text(json.dumps({"examples": len(prompts)}))
    run = run or RunRecord(state).open("test", {})
    _, snap = _freeze_training_data(state, out, man, run.run_id)
    run.add("job", job_id=job, backend="modal", state="launched", data_snapshot=snap, spec={"extra": str(extra)})
    return run


def test_a_version_carries_the_data_of_the_versions_it_was_made_from(tmp_path):
    from opentrain.kernel.tools import data as D

    ds, reg = dsm.Datasets(tmp_path), Registry(tmp_path)
    held = [f"please route message number {i} about my lost bank card to the right team" for i in range(12)]
    ds.add("t", [{"prompt": p, "completion": "x"} for p in held], heldout=1.0)
    add = lambda job, run: reg.add(run_id=run.run_id, base_model="m", backend="modal", dataset="t",  # noqa: E731
                                   checkpoint=f"modal://{job}", training_job_id=job)
    v1 = add("j1", _launched(tmp_path, "j1", held[:3]))
    v2 = add("j2", _launched(tmp_path, "j2", ["something else entirely, about weather in Lisbon today"], init_from="j1"))
    v3 = add("j3", _launched(tmp_path, "j3", ["a third unrelated request on cooking rice for dinner"]))
    avg = reg.add(run_id=None, base_model="m", backend="modal", checkpoint="modal://avg-1", dataset="t",
                  origin={"kind": "average", "of": [v2.version, v3.version], "checkpoints": ["modal://j2", "modal://j3"]})
    for v, files in ((v1, 1), (v2, 2), (v3, 1), (avg, 3)):
        assert len(D.trained_on(tmp_path, v)["files"]) == files
    for v in (v2, avg):  # judged on its own dataset, whose rows an earlier version learned from
        assert D.trained_on(tmp_path, v)["inherited"] and len(D.judged_elsewhere(tmp_path, v, "t")[2]) == 3
    # resumed from a job that itself went on from v1, with other data: all three count
    run = _launched(tmp_path, "j4", held[6:8], init_from="j1")
    other = ["one more unrelated question about train times to Porto"]
    v5 = add("j5", _launched(tmp_path, "j5", other, run=run, init_from="j1", resume_from="j4"))
    assert len(D.trained_on(tmp_path, v5)["files"]) == 3 and len(D.judged_elsewhere(tmp_path, v5, "t")[2]) == 5
    learned = tmp_path / "attempts.jsonl"  # an RL update's attempts, and the version it went on from
    learned.write_text(json.dumps({"messages": [{"role": "user", "content": held[5]}]}) + "\n")
    from opentrain.kernel.integrity import _sha

    up = reg.add(run_id=None, base_model="m", backend="modal", checkpoint="modal://up", dataset="t",
                 origin={"kind": "rl_update", "learned": str(learned), "learned_sha256": _sha(learned),
                         "from_checkpoint": "modal://j1"})
    assert len(D.judged_elsewhere(tmp_path, up, "t")[2]) == 4
    D.trained_on(tmp_path, v1)["files"][0].unlink()  # one parent's data gone: not known, never "clean"
    assert D.trained_on(tmp_path, avg) is None and D._descends(tmp_path, avg) and D._descends(tmp_path, v2)
    assert not D._descends(tmp_path, v3)


# ------------------------------------------------------------------ crashes


def test_deepgemm_is_off_everywhere_and_a_closing_client_is_no_timeout():
    crash = "RuntimeError: DeepGEMM backend is not available or outdated. Please install or reinstall the `deep_gemm`"
    assert failures.classify([crash])["kind"] == "deep_gemm"
    assert failures.SAFE_ENV["VLLM_USE_DEEP_GEMM"] == "0"
    noise = "[modal-client] 2026-12-22T03:15:10+0530 Timed out waiting for final app logs."
    assert failures.classify(["ValueError: bad shape", noise])["kind"] != "timeout"
    assert failures.classify(["the request timed out", noise])["kind"] == "timeout"


# ------------------------------------------------------------------ the general check


@pytest.mark.parametrize("rule,good,bad", [
    ({"rule": "choice", "letter": "B"}, "It is B because...\nAnswer: B", "Answer: C"),
    ({"rule": "choice", "letter": "B"}, "**Answer:** **B**", "B is wrong.\nAnswer: A"),
    ({"rule": "choice", "letter": "B"}, "Answer: <B>", "Answer: <A>"),
    ({"rule": "choice", "letter": "B"}, "Answer: `B`", "no letter"),
    ({"rule": "choice", "letter": "B"}, "Answer: \\boxed{B}", "Answer: \\boxed{C}"),
    ({"rule": "choice", "letter": "B"}, "Answer: B\nThis answer is a good one.", "The answer is a bad one."),
    ({"rule": "choice", "letter": "B"}, "The answer is (B).", "**D**"),
    ({"rule": "punctuation:no_comma"}, "one two", "one, two"),
    ({"rule": "length_constraints:number_words", "relation": "at least", "num_words": 3}, "a b c", "a b"),
    ({"rule": "length_constraints:number_words", "relation": "less than", "num_words": 3}, "a b", "a b c"),
    ({"rule": "keywords:forbidden_words", "forbidden_words": ["cat"]}, "concatenate", "a cat"),
    ({"rule": "change_case:english_lowercase"}, "all low", "Not low"),
    ({"rule": "detectable_format:title"}, "<<My day>>\ntext", "My day"),
    ({"rule": "detectable_format:number_bullet_lists", "num_bullets": 2}, "* a\n* b", "* a"),
    ({"rule": "detectable_format:number_highlighted_sections", "num_highlights": 2}, "*a* and *b*", "*a*"),
    ({"rule": "detectable_format:json_format"}, '```json\n{"a": 1}\n```', "a: 1"),
    ({"rule": "detectable_format:multiple_sections", "section_spliter": "Section", "num_sections": 2},
     "Section 1\na\nSection 2\nb", "Section 1\na"),
    ({"rule": "length_constraints:number_paragraphs", "num_paragraphs": 2}, "a\n***\nb", "a"),
    ({"rule": "combination:two_responses"}, "one\n******\ntwo", "one\n******\none"),
    ({"rule": "startend:quotation"}, '"hi"', "hi"),
    ({"rule": "startend:end_checker", "end_phrase": "Bye now."}, "Well. Bye now.", "Bye now. Well."),
    ({"rule": "detectable_content:postscript", "postscript_marker": "P.S."}, "x\nP.S. y", "x"),
])
def test_the_general_checks_rules(rule, good, bad):
    ref, spec = json.dumps([rule]), {"type": "rules"}
    assert graders.grade(spec, "", good, ref).passed and not graders.grade(spec, "", bad, ref).passed
    assert not graders.grade(spec, "", "", ref).passed
    with pytest.raises(graders.GraderError):
        graders.grade(spec, "", good, "[{\"rule\": \"unknown\"}]")


def _public(hf, *, config, split, limit):
    if hf == "cais/mmlu":
        return [{"question": f"Which is number {i}?", "choices": ["a", "b", "c", "d"], "answer": i % 4}
                for i in range(300)], {}
    return [{"prompt": f"Write about topic {i} without commas.", "kwargs": [{"num_words": None}],
             "instruction_id_list": ["punctuation:no_comma" if i % 2 else "language:response_language"]}
            for i in range(400)], {}


def test_the_general_check_compares_the_same_rows_per_skill(tmp_path, monkeypatch):
    from opentrain.evals import datasets as evals
    from opentrain.kernel.complete import Completion

    rows = G.rows(_public)
    assert rows == G.rows(_public) and len(rows) == 300
    monkeypatch.setattr(G, "rows", lambda: rows)
    name = G.ensure(tmp_path, None)
    ds = dsm.Datasets(tmp_path)
    assert ds.rows(name) == [] and len(ds.heldout_ids(name)) == 300 and G.ensure(tmp_path, None) == name
    assert G.ensure(tmp_path, True) != name  # asked with thinking on: its own rows and base score
    v = Registry(tmp_path).add(run_id=None, base_model="m", backend="fake", checkpoint="fake://1")
    assert G.compared(tmp_path, name, v.version, "base") is None
    answers = {json.dumps(r["messages"][0]["content"]): json.loads(r["messages"][1]["content"])[0].get("letter")
               for r in rows}

    def fake(target, messages, **kw):
        letter = answers[json.dumps(messages[-1]["content"])]
        if letter:
            return Completion(f"Answer: {letter}", 0.1)
        return Completion("fine" if target == "base" else "no, not fine", 0.1)

    monkeypatch.setattr(evals, "complete", fake)
    evals.run(tmp_path, tmp_path, name, "base")
    evals.run(tmp_path, tmp_path, name, v.version)
    c = G.compared(tmp_path, name, v.version, "base")
    assert c["skills"]["knowledge"]["change"] == 0 and c["skills"]["instructions"]["change"] == -1
    assert "instructions 100.0% to 0.0%" in G.said(c) and "a loss beyond noise" in G.said(c)
    assert G.of_version(tmp_path, v.version, ["nobody", "base"]) == c


# ------------------------------------------------------------------ picking and averaging


def test_what_cannot_be_averaged_is_refused():
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.compare import _can_average

    def v(n, base="m", ck=None, **serving):
        return SimpleNamespace(version=n, base_model=base, is_prompt=False, checkpoint=ck or f"modal://{n}",
                               serving=serving)

    _can_average([v("v1"), v("v2")])
    for vs, why in (([v("v1")], "at least two"), ([v("v1"), v("v2", base="k")], "one base model"),
                    ([v("v1"), v("v2", ck="hf://x")], "only LoRA adapters"),
                    ([v("v1", thinking=True), v("v2", thinking=False)], "thinking"),
                    ([v("v1", trained_system="a"), v("v2")], "system prompts")):
        with pytest.raises(ToolError, match=why):
            _can_average(vs)


def test_pick_scores_versions_and_their_average_on_practice(live, monkeypatch):
    from opentrain.evals import datasets as evals
    from opentrain.kernel import complete as complete_mod
    from opentrain.kernel.complete import Completion
    from opentrain.kernel.tools import data, ladder
    from opentrain.recipes.backends import modal_backend

    monkeypatch.setattr(ladder, "POLL", 0.02)
    monkeypatch.setattr(data, "usd_estimate", lambda *a, **k: 0.1)
    monkeypatch.setattr(evals, "batch_target", lambda *a: None)  # each row asked on its own: no Modal here
    monkeypatch.setattr(evals, "prepare", lambda *a, **k: None)
    right = {"v1": 3, "v2": 2, "v3": 10}

    def fake(state, version, messages, max_tokens, timeout, t0, thinking, probe=True, sampling=None):
        n = int(messages[-1]["content"].split()[-1])
        return Completion(text=f"a{n}" if n % 10 < right[version if isinstance(version, str) else version.version]
                          else "no", seconds=0.0, cost=0.0)

    monkeypatch.setattr(complete_mod, "_version", fake)
    monkeypatch.setattr(modal_backend, "average_adapters",
                        lambda jobs, name: {"rank": 32, "lost": 0.0, "layers": 4, "jobs": jobs})
    c = live.client(live.proj)
    (live.proj / "Trainfile").write_text("trainer      fake\nbase model   m\n")
    project = live.hub.project(live.proj)
    ds = dsm.Datasets(project.state)
    ds.add("t", [{"prompt": f"item {i}", "completion": f"a{i}"} for i in range(80)], heldout=1.0)
    ds.update_meta("t", grader={"type": "exact"})
    reg = Registry(project.state)
    for i in (1, 2):
        reg.add(run_id=None, base_model="m", backend="modal", checkpoint=f"modal://j{i}", serving={"lora_rank": 16})

    def call(tool, **inp):
        return c.post("/api/outside/call", {"name": tool, "input": inp})

    r = call("eval", action="pick", name="t", versions=["v1", "v2"])
    assert r["is_error"] and "eval freeze" in r["output"]
    assert not call("test_freeze", name="t")["is_error"]
    sid = project.services["runner"].outside_session()
    call("plan_set", recipe="pick", steps=[{"kind": "eval", "label": "compare", "estimate_usd": 1, "about": "version"}])
    c.post(f"/api/session/{sid}/plan/approve", {})
    r = call("eval", action="pick", name="t", versions=["v1", "v2"], average=["v1", "v2"])
    assert not r["is_error"], r["output"]
    jid = r["output"].split("job ")[1].split(":")[0]
    job = json.loads(call("job_wait", job_id=jid, timeout=60)["output"])
    assert job["state"] == "succeeded", job
    res = job["result"]
    assert res["top"] == "v3" == res["average"] and [x["version"] for x in res["versions"]] == ["v3", "v1", "v2"]
    assert res["versions"][1]["behind_top"]["ci"][0] > 0
    v3 = Registry(project.state).get("v3")
    assert v3.origin["of"] == ["v1", "v2"] and v3.checkpoint == f"modal://avg-{jid}" and v3.serving["lora_rank"] == 32


# ------------------------------------------------------------------ the weights themselves (needs torch)


def _write_adapter(path, seed, r=4, alpha=8, prefix="model."):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(seed)
    path.mkdir(parents=True)
    state = {}
    for layer in ("layers.0.q_proj", "layers.1.v_proj"):
        state[f"base_model.model.{prefix}{layer}.lora_A.weight"] = torch.randn(r, 12, generator=g)
        state[f"base_model.model.{prefix}{layer}.lora_B.weight"] = torch.randn(10, r, generator=g)
    save_file(state, str(path / "adapter_model.safetensors"))
    (path / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": alpha, "peft_type": "LORA"}))
    return str(path)


def test_the_shape_a_run_goes_on_with_scales_as_the_adapter_did(tmp_path):
    from opentrain.recipes.backends.adapter_names import shape

    def cfg(**k):
        (tmp_path / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 16, **k}))
        return shape(tmp_path)

    assert cfg()["lora_alpha"] == 16 and cfg(use_rslora=True)["lora_alpha"] / 16 == 16 / 16 ** 0.5
    for odd in ({"alpha_pattern": {"q_proj": 64}}, {"modules_to_save": ["lm_head"]}, {"use_dora": True}):
        with pytest.raises(ValueError, match="cannot go on from"):
            cfg(**odd)


def test_the_general_check_is_not_the_before_and_after_page(tmp_path, monkeypatch):
    from opentrain.app.artifacts import dataset_pair
    from opentrain.evals import datasets as evals
    from opentrain.kernel.complete import Completion

    ds = dsm.Datasets(tmp_path)
    for name in ("task", G.NAME):
        ds.add(name, [{"prompt": f"{name} {i}", "completion": "ok"} for i in range(6)], heldout=1.0)
        ds.update_meta(name, grader={"type": "exact"})
    v = Registry(tmp_path).add(run_id=None, base_model="m", backend="fake", checkpoint="fake://1", dataset="task")
    monkeypatch.setattr(evals, "complete", lambda t, m, **kw: Completion("ok", 0.1))
    for name in ("task", G.NAME):  # the general check is the newest pair both have
        for model in ("m", v.version):
            evals.run(tmp_path, tmp_path, name, model)
    assert dataset_pair(tmp_path, "base", v.version)[0]["dataset"] == "task"


def _delta(path):
    from pathlib import Path

    from safetensors.torch import load_file

    s, cfg = load_file(str(Path(path) / "adapter_model.safetensors")), json.loads((Path(path) / "adapter_config.json").read_text())
    return {k: cfg["lora_alpha"] / cfg["r"] * s[k.replace("lora_A", "lora_B")] @ s[k] for k in s if "lora_A" in k}


def test_the_average_is_of_what_the_adapters_add_to_the_weights(tmp_path):
    torch = pytest.importorskip("torch")
    from opentrain.recipes.backends.adapter_average import average

    a, b = _write_adapter(tmp_path / "a", 1, r=4, alpha=8), _write_adapter(tmp_path / "b", 2, r=2, alpha=6)
    da, db = _delta(a), _delta(b)
    made = average([a, b], str(tmp_path / "m"), max_rank=64)
    assert made == {"rank": 6, "lost": 0.0, "layers": 2}
    for k, d in _delta(tmp_path / "m").items():
        assert torch.allclose(d, (da[k] + db[k]) / 2, atol=1e-5)
    cut = average([a, b], str(tmp_path / "c"), max_rank=3)  # cut to rank 3: the best rank-3 fit, and what it lost
    num = den = 0.0
    for k, d in _delta(tmp_path / "c").items():
        want = (da[k] + db[k]) / 2
        u, s, vh = torch.linalg.svd(want)
        assert torch.allclose(d, u[:, :3] * s[:3] @ vh[:3], atol=1e-4)
        num, den = num + float(((want - d) ** 2).sum()), den + float((want ** 2).sum())
    assert cut["rank"] == 3 and cut["lost"] == pytest.approx((num / den) ** 0.5, abs=1e-3)
    other = _write_adapter(tmp_path / "o", 3, prefix="model.language_model.")
    with pytest.raises(ValueError, match="do not cover the same layers"):
        average([a, other], str(tmp_path / "x"))


def test_an_adapter_loads_whole_under_a_renamed_prefix_or_not_at_all(tmp_path):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    from opentrain.recipes.backends.adapter_names import into_model

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.ModuleDict({"layers": torch.nn.ModuleList([
                torch.nn.ModuleDict({"q_proj": torch.nn.Linear(12, 10)}),
                torch.nn.ModuleDict({"v_proj": torch.nn.Linear(12, 10)})])})

    def fresh(r=4):
        return peft.get_peft_model(Net(), peft.LoraConfig(r=r, lora_alpha=8, target_modules=["q_proj", "v_proj"]))

    from safetensors.torch import load_file

    for prefix in ("model.", "model.language_model."):  # as trained, and as renamed for the served checkpoint
        src = _write_adapter(tmp_path / prefix, 5, prefix=prefix)
        m = fresh()
        assert into_model(m, src) == 4
        got = peft.get_peft_model_state_dict(m)
        want = {k.replace(prefix, "model."): v for k, v in load_file(src + "/adapter_model.safetensors").items()}
        assert all(torch.equal(got[k], want[k]) for k in want)
    with pytest.raises(ValueError, match="does not fit"):
        into_model(fresh(r=8), str(tmp_path / "model."))

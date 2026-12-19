"""Training reads the recipe: whether the chat's model trains on its trainer and where else it does (``support``),
which designed settings reach the trainer and which do not (``fit``), and a researched framework for what no loop
here runs (``frameworks.specs``, its generic runner, the framework agent)."""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import pytest

from opentrain.recipes import fit as F
from opentrain.recipes import support as S
from opentrain.recipes.frameworks import specs


def _hub(model_id: str, **facts):
    """What the Hub said about a model, as `models.resolve` caches it (tests never reach the Hub)."""
    from opentrain.recipes.models import _cache

    p = _cache(model_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"id": model_id, **facts}))


# ------------------------------------------------------------------ where a model trains


def test_a_model_too_large_for_one_gpu_is_routed_to_where_it_trains_never_refused():
    _hub("Qwen/Qwen3.8-Flash-Next", params_b=180.0, architecture="Qwen4ExpForCausalLM", model_type="qwen4_exp")
    s = S.support("Qwen/Qwen3.8-Flash-Next", "modal")
    assert s.status == "route" and "180B" in s.said() and "trains another way" in s.said()
    assert {"how": "trainer", "trainer": "river", "id": "Qwen/Qwen3.8-Flash-Next-FP8"} in s.routes
    assert {"how": "research"} in s.routes  # or a multi-GPU framework, researched for it
    assert "does not" not in s.said() and "refus" not in s.said()
    r = S.support("Qwen/Qwen3.8-Flash-Next", "river")
    assert r.status == "ready" and r.as_id == "Qwen/Qwen3.8-Flash-Next-FP8"


def test_any_hugging_face_model_a_hosted_trainer_lacks_routes_to_modal():
    _hub("acme/coder-14b", params_b=14.0, architecture="Qwen3ForCausalLM")
    s = S.support("acme/coder-14b", "tinker")
    assert s.status == "route" and s.routes[0] == {"how": "trainer", "trainer": "modal", "id": "acme/coder-14b"}


def test_catalog_models_are_ready_where_the_catalog_says_and_routed_elsewhere():
    assert S.support("Qwen/Qwen3.5-9B", "modal", look=False).status == "ready"
    r = S.support("thinkingmachines/Inkling-2-Mini", "modal", look=False)
    assert r.status == "route" and r.elsewhere == [{"trainer": "tinker", "id": "thinkingmachines/Inkling-2-Mini"}]


def test_an_unknown_model_gets_a_smoke_run_first_never_a_guess():
    _hub("acme/new-arch-7b", params_b=7.0, architecture="NewArchForCausalLM", transformers_version="5.40.0",
         custom_code=True)
    s = S.support("acme/new-arch-7b", "modal")
    assert s.status == "check"
    said = s.said()
    assert "smoke run (a few steps) shows whether it does" in said and "auto_map" in said and "5.40.0" in said
    assert S.pinned_transformers() in said
    assert S.support("acme/nothing-known", "modal").status == "check"  # no size, no facts: a smoke run, not "works"


def test_routes_are_facts_for_the_agent_a_researched_framework_first():
    _hub("Qwen/Qwen3.8-Flash-Next", params_b=180.0)
    specs.save(specs.check(SPEC))
    s = S.support("Qwen/Qwen3.8-Flash-Next", "modal")
    assert s.routes[0] == {"how": "framework", "name": "swift-flash-lora"} and "(not run yet)" in s.said()
    specs.passed_smoke("swift-flash-lora", "job_1", "m")
    assert S.support("Qwen/Qwen3.8-Flash-Next", "modal").routes[0]["proved"] == "yes"


def test_a_launch_the_built_in_loop_cannot_hold_lists_the_ways_it_trains(tmp_path):
    from opentrain.kernel.tools.train import _ways, trainer_set

    _hub("Qwen/Qwen3.8-Flash-Next", params_b=180.0)
    ctx = _ctx(tmp_path, "train")
    trainer_set(ctx, trainer="modal", base_model="Qwen/Qwen3.8-Flash-Next")
    said = _ways(ctx, "sft")
    assert "on river as Qwen/Qwen3.8-Flash-Next-FP8" in said and "recipe framework" in said


def test_the_search_keeps_the_labs_own_releases_and_leaves_community_copies_out():
    from opentrain.recipes import models

    assert models.lineage("Qwen/Qwen3-8B", ["base_model:finetune:Qwen/Qwen3-8B-Base"]) == {
        "kind": "original", "of": "Qwen/Qwen3-8B-Base"}
    assert models.lineage("someone/qwen3-coder-sft", ["base_model:finetune:Qwen/Qwen3-8B"]) == \
        {"kind": "finetune", "of": "Qwen/Qwen3-8B"}
    assert models.lineage("Qwen/Qwen3-8B-FP8", ["base_model:quantized:Qwen/Qwen3-8B"])["kind"] == "quantized"
    assert models.lineage("x/lora", ["base_model:adapter:Qwen/Qwen3-8B"])["kind"] == "adapter"


def test_the_whole_hub_is_searchable_with_how_each_model_trains_here(tmp_path, monkeypatch):
    from opentrain.kernel.tools.train import model_search
    from opentrain.recipes import models

    asked = []

    def hub(url, timeout=15):
        asked.append(url)
        return [{"id": "Qwen/Qwen3.8-Flash-Next", "safetensors": {"total": 180e9}, "downloads": 9,
                 "config": {"architectures": ["Qwen4ExpForCausalLM"], "model_type": "qwen4_exp"}},
                {"id": "acme/coder-7b", "safetensors": {"total": 7.2e9}, "gated": "auto", "lastModified": "2026-12-01T0",
                 "tags": ["base_model:finetune:acme/coder-7b-base"]},
                {"id": "fan/coder-7b-sft", "safetensors": {"total": 7.2e9},
                 "tags": ["base_model:finetune:acme/coder-7b"]},
                {"id": "fan/coder-7b-gguf", "tags": ["base_model:quantized:acme/coder-7b"]}]

    monkeypatch.setattr(models, "_fetch", hub)
    ctx = _ctx(tmp_path, "recipe")
    out = model_search(ctx, query="coder", author="acme", trainer="modal")
    assert "search=coder" in asked[0] and "author=acme" in asked[0] and "pipeline_tag=text-generation" in asked[0]
    by = {m["id"]: m for m in out["models"]}
    assert by["acme/coder-7b"]["params_b"] == 7.2 and by["acme/coder-7b"]["gated"] is True
    assert by["acme/coder-7b"]["trains"] == "check"
    assert by["Qwen/Qwen3.8-Flash-Next"]["trains"] == "route" and "river" in by["Qwen/Qwen3.8-Flash-Next"]["how"]
    assert set(by) == {"Qwen/Qwen3.8-Flash-Next", "acme/coder-7b"}  # the labs' own; no community copies
    assert "tags" in asked[0]
    every = {m["id"]: m for m in model_search(ctx, finetunes=True, trainer="modal")["models"]}
    assert every["fan/coder-7b-sft"]["kind"] == "finetune" and every["fan/coder-7b-sft"]["of"] == "acme/coder-7b"
    assert model_search(ctx, max_b=10)["models"][0]["id"] == "acme/coder-7b"
    from opentrain.kernel.tools.research import seen_by

    assert any("acme/coder-7b" in u for u in seen_by(ctx).get("links") or [])  # a found model may be cited


def test_every_catalog_model_trainer_and_method_gets_an_answer():
    """2026-12-16: support asked where() for routes and where() asked support again: opd on any catalog model and
    rejection or RL on the 31B and 35B ones recursed without end, and opd's size check, asked without a teacher,
    crashed into "more than one GPU" even for a 4B model."""
    from opentrain.recipes.models import CATALOG

    for m in CATALOG:
        for t in ("modal", "runpod", "tinker", "river", "fireworks", "local"):
            for method in ("sft", "rejection", "opd", "rl"):
                assert S.support(m.id, t, method, look=False).status in ("ready", "check", "route")
    assert S.support("Qwen/Qwen3.5-4B", "modal", "opd", look=False).status == "ready"
    assert S.support("google/gemma-4-31B-it", "modal", "rl", look=False).status == "route"


def test_a_run_as_designed_has_no_note_and_no_options():
    f = F.fit({"method": "sft", "settings": {"lr": 1e-4}}, "Qwen/Qwen3.5-9B", "modal", look=False)
    assert f["ok"] and f["summary"] == "" and f["options"] == [] and f["constraints"] == []
    from opentrain.kernel.tools.recipe_design import with_fit

    assert with_fit([{"type": "text"}], f) == [{"type": "text"}]


def test_the_pinned_transformers_is_read_from_the_modal_app():
    assert S.pinned_transformers() and S.pinned_transformers()[0].isdigit()


def test_choosing_a_trainer_says_when_the_model_does_not_train_there(tmp_path):
    from opentrain.kernel.tools.train import trainer_set

    ctx = _ctx(tmp_path, "train")
    out = trainer_set(ctx, trainer="modal", base_model="thinkingmachines/Inkling-2-Mini").output
    assert "trains another way" in out and "tinker" in out
    assert "another way" not in trainer_set(ctx, base_model="Qwen/Qwen3.5-9B").output


# ------------------------------------------------------------------ which settings reach the trainer


def test_the_fit_applies_what_the_loop_takes_and_names_what_it_does_not():
    f = F.fit({"method": "sft", "settings": {"lr": 5e-5, "num_epochs": 2, "max_context": 32768, "lora_targets": "all",
                                             "full_parameter": True, "lora_rank": "default:OpenTrain"}},
              "Qwen/Qwen3.5-9B", "modal", look=False)
    assert f["applied"] == {"learning_rate": 5e-5, "epochs": 2, "max_tokens": 32768, "lora_target": "all"}
    lost = {x["setting"]: x for x in f["not_applied"]}
    assert set(lost) == {"full_parameter", "lora_rank"}
    assert "not a number" in lost["lora_rank"]["why"] and "no training loop here applies it" in lost["full_parameter"]["why"]
    assert not f["ok"] and {"setting:full_parameter", "setting:lora_rank"} <= {c["id"] for c in f["constraints"]}
    dos = {o["do"]: o["solves"] for o in f["options"]}
    assert dos["recipe framework"] == ["setting:full_parameter"] and dos["train as is"] == ["setting:full_parameter"]
    assert dos["recipe design"] == ["setting:lora_rank"]
    assert len(f["summary"].split(". ")) <= 3 and "2 settings" in f["summary"]
    assert F.fit({"method": "sft", "settings": {"lr": 1e-4}}, "Qwen/Qwen3.5-9B", "modal", look=False)["ok"]


def test_the_coding_run_takes_the_core_settings_and_says_so_for_the_rest():
    f = F.fit({"method": "rejection", "settings": {"samples": 8, "epochs": 2}}, "Qwen/Qwen3.5-9B", "modal",
              kind="coding", look=False)
    assert f["applied"] == {"epochs": 2} and "run sample" in f["not_applied"][0]["why"]
    d = F.fit({"method": "rejection", "settings": {"samples": 8}}, "Qwen/Qwen3.5-9B", "modal", look=False)
    assert d["applied"] == {"samples": 8}


def test_a_model_on_another_trainer_is_switched_to_not_trained_around():
    _hub("Qwen/Qwen3.8-Flash-Next", params_b=180.0)
    f = F.fit({"method": "sft", "settings": {}}, "Qwen/Qwen3.8-Flash-Next", "modal")
    assert f["model"]["status"] == "route" and f["constraints"][0]["id"] == "model"
    dos = {o["do"] for o in f["options"]}
    assert "recipe trainer trainer=river base_model=Qwen/Qwen3.8-Flash-Next-FP8" in dos and "recipe framework" in dos
    assert "not ranked" in f["next"]


def test_a_setting_a_researched_framework_applies_points_to_it():
    specs.save(specs.check(SPEC))
    f = F.fit({"method": "sft", "settings": {"freeze_router": True}}, "Qwen/Qwen3.8-Flash-Next", "modal", look=False)
    assert f["not_applied"][0]["where"] == ["swift-flash-lora@modal"]
    assert f["researched"] == [{"name": "swift-flash-lora", "smoke": False}]
    fw = next(o for o in f["options"] if o["do"] == "extra.framework=swift-flash-lora")
    assert fw["solves"] == ["model", "setting:freeze_router"] and "proved" not in fw
    other = F.fit({"method": "sft", "settings": {"freeze_router": True}}, "Qwen/Qwen3.5-9B", "modal", look=False)
    assert "where" not in other["not_applied"][0]  # researched for another model: not offered here


def test_designed_runs_take_the_context_length_and_the_options_their_loop_applies(tmp_path):
    from opentrain.kernel.tools.data import designed_args, designed_options

    top, rest = designed_args({"settings": {"lr": "1e-5", "max_context": 32768, "epochs": "default", "freeze": 1}})
    assert top == {"learning_rate": 1e-5, "max_tokens": 32768} and rest == ["epochs", "freeze"]
    ctx = _ctx(tmp_path, "train")
    assert designed_options(ctx, {"settings": {"lora_targets": "attention", "freeze": 1}}, "sft", None) == \
        {"lora_target": "attention"}


# ------------------------------------------------------------------ researched frameworks

SPEC = {"name": "swift-flash-lora", "models": ["Qwen/Qwen3.8-Flash-Next*"], "methods": ["sft"],
        "pip": ["ms-swift==4.2.0", "git+https://github.com/huggingface/transformers@" + "a" * 40],
        "command": "swift sft --model {model} --dataset {data} --output_dir {out} --train_type lora "
                   "--lora_rank {lora_rank} --num_train_epochs {epochs} --freeze_router {setting.freeze_router}",
        "gpu": "H200", "gpus": 8, "applies": ["freeze_router"],
        "sources": [{"claim": "ms-swift LoRA for Qwen MoE", "url": "https://github.com/modelscope/ms-swift"}]}


@pytest.mark.parametrize("bad, said", [
    ({"pip": ["ms-swift"]}, "pin every package"),
    ({"pip": ["git+https://github.com/x/y@main"]}, "pin every package"),
    ({"command": "swift sft --model {model}"}, "it must use {data}"),
    ({"command": "train {data} {out} {secret}"}, "{secret}: not a placeholder"),
    ({"command": "train {data} {out} {setting.freeze}"}, "{setting.freeze}: not a placeholder"),
    ({"methods": ["dpo"]}, "runs sft, rl, opd, not dpo"),
    ({"methods": ["rl"]}, r"rl: the command \(or a file it reads\) must use OpenTrain's reward"),
    ({"methods": ["opd"]}, r"opd: the command \(or a file it reads\) must use the teacher model"),
    ({"gpus": 16}, "1 to 8"),
    ({"name": "trl"}, "built-in framework"),
    ({"sources": []}, "sources"),
    ({"base_image": "nvidia/cuda:latest"}, "fixed tag"),
])
def test_a_framework_spec_is_refused_listing_what_to_fix(bad, said):
    with pytest.raises(specs.SpecError, match=said.replace("{", r"\{").replace("}", r"\}")):
        specs.check({**SPEC, **bad})


def test_every_problem_in_a_spec_is_listed_at_once():
    with pytest.raises(specs.SpecError) as e:
        specs.check({**SPEC, "pip": ["x"], "gpus": 0, "gpu": "TPU"})
    assert "pin every package" in str(e.value) and "1 to 8" in str(e.value) and "gpu is one of" in str(e.value)


def test_a_saved_spec_is_a_framework_every_check_and_launch_sees():
    from opentrain.kernel.plugs import TrainSpec
    from opentrain.recipes import frameworks as FW

    specs.save(specs.check(SPEC))
    assert "swift-flash-lora" in FW.known() and FW.capabilities("swift-flash-lora", "modal").methods == ("sft",)
    assert FW.capabilities("swift-flash-lora", "runpod") is None
    ext = FW.external("swift-flash-lora")
    spec = TrainSpec(base_model="Qwen/Qwen3.8-Flash-Next", data=Path("/dev/null"), name="x", framework="swift-flash-lora",
                     extra={"freeze_router": True})
    assert ext.gpus(spec) == ["H200:8"]
    img = ext.image()
    assert img["runner"] == "spec_run.py" and img["pip"] == SPEC["pip"]
    assert Path(img["files"]["framework.json"]).is_file() and img["files"]["spec_run.py"].endswith("spec_run.py")
    FW.check(spec, "modal")  # a setting the spec applies is not refused
    with pytest.raises(ValueError, match="does not apply"):
        FW.check(TrainSpec(base_model="m", data=Path("/dev/null"), name="x", framework="swift-flash-lora",
                           extra={"thinking": True}), "modal")


def test_a_passed_smoke_run_proves_a_spec_and_refiling_the_same_command_keeps_it():
    specs.save(specs.check(SPEC))
    specs.passed_smoke("swift-flash-lora", "job_1", "Qwen/Qwen3.8-Flash-Next")
    assert specs.load("swift-flash-lora").smoke["job"] == "job_1"
    specs.save(specs.check({**SPEC, "notes": "clearer notes"}))
    assert specs.load("swift-flash-lora").smoke  # same packages and command: still proved
    specs.save(specs.check({**SPEC, "gpus": 4, "command": SPEC["command"] + " --bf16"}))
    assert not specs.load("swift-flash-lora").smoke  # another command: prove it again


def test_the_generic_runner_feeds_the_command_and_hands_back_its_adapter(tmp_path, monkeypatch, capsys):
    runners = Path(specs.__file__).with_name("runners")
    monkeypatch.syspath_prepend(str(runners))
    sys.modules.pop("spec_run", None)
    import spec_run

    trainer = tmp_path / "train.py"
    trainer.write_text(
        "import json, os, sys\n"
        "data, out, rank = sys.argv[1], sys.argv[2], sys.argv[3]\n"
        "rows = [json.loads(x) for x in open(data)]\n"
        "assert rows[0]['messages'][-1]['role'] == 'assistant' and rows[0]['tools']\n"
        "for i in range(2): print(f\"{{'loss': {0.9 - i * 0.1}, 'step': {i + 1}}} {i + 1}/2\", flush=True)\n"
        "os.makedirs(f'{out}/checkpoint-2', exist_ok=True)\n"
        "json.dump({'r': int(rank)}, open(f'{out}/checkpoint-2/adapter_config.json', 'w'))\n"
        "open(f'{out}/checkpoint-2/adapter_model.safetensors', 'w').write('w')\n")
    fw = {**specs.check({**SPEC, "command": f"python {trainer} {{data}} {{out}} {{lora_rank}}"}).public()}
    (tmp_path / "framework.json").write_text(json.dumps(fw))
    monkeypatch.setattr(spec_run, "FRAMEWORK", tmp_path / "framework.json")
    monkeypatch.setattr(spec_run, "WORK", tmp_path / "work")
    rows = [{"messages": [{"role": "user", "content": "fix it"},
                          {"role": "assistant", "content": "", "tool_calls": [
                              {"id": "1", "function": {"name": "bash", "arguments": "{\"cmd\": \"ls\"}"}}]},
                          {"role": "tool", "content": "a.py", "tool_call_id": "1", "name": "bash"},
                          {"role": "assistant", "content": "done"}],
             "tools": [{"type": "function", "function": {"name": "bash"}}]}]
    out = tmp_path / "adapter"
    spec_run.run({"base_model": "m", "method": "sft", "epochs": 1, "learning_rate": 1e-4, "lora_rank": 16,
                  "batch_size": 8, "max_tokens": 4096, "extra": {"freeze_router": "true"}}, rows, str(out))
    assert json.loads((out / "adapter_config.json").read_text()) == {"r": 16}
    events = [json.loads(x.split("OT_EVENT ", 1)[1]) for x in capsys.readouterr().out.splitlines() if "OT_EVENT " in x]
    steps = [e for e in events if e["event"] == "step"]
    assert [(e["step"], e["total"], round(e["loss"], 2)) for e in steps] == [(1, 2, 0.9), (2, 2, 0.8)]
    assert events[-1]["event"] == "summary" and events[-1]["framework"] == "swift-flash-lora"


def test_the_runner_quotes_what_it_puts_in_the_shell():
    runners = Path(specs.__file__).with_name("runners")
    sys.path.insert(0, str(runners))
    try:
        import spec_run
    finally:
        sys.path.remove(str(runners))
    assert spec_run.fill("run {setting.x}", {"setting.x": "a; rm -rf /"}, quote=True) == "run 'a; rm -rf /'"
    with pytest.raises(ValueError, match="no value"):
        spec_run.fill("run {setting.y}", {}, quote=True)


# ------------------------------------------------------------------ the framework agent


def _ctx(tmp_path, agent):
    from opentrain.kernel.project import Project

    p = Project(tmp_path)
    sid = p.store.create("session", {"title": "run"})["id"]
    return types.SimpleNamespace(project=p, session_id=sid, agent=types.SimpleNamespace(name=agent))


def test_the_framework_agent_can_only_read_and_file():
    import tempfile

    from opentrain.kernel.agent import Agents

    class P:
        def __init__(self, d):
            self.directory = d

    a = Agents(P(Path(tempfile.mkdtemp()))).find("framework")
    assert a is not None and a.subagent and not a.primary
    allowed = {r["action"] for r in a.permissions if r["effect"] == "allow"}
    assert allowed == {"*_help", "research_search", "paper_read", "page_read", "frameworks_list", "framework_file",
                       "todo", "deps_check"}  # deps_check: a free resolver run, nothing spent or written


def test_only_the_framework_agent_files_a_framework_and_only_from_pages_it_read(tmp_path):
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.framework_design import framework_file
    from opentrain.kernel.tools.research import note_links

    with pytest.raises(ToolError, match="only the framework agent"):
        framework_file(_ctx(tmp_path / "a", "train"), **SPEC)
    ctx = _ctx(tmp_path / "b", "framework")
    with pytest.raises(ToolError, match="was not"):
        framework_file(ctx, **SPEC)
    note_links(ctx, {"url": "https://github.com/modelscope/ms-swift"})
    out = framework_file(ctx, **SPEC).output
    assert "Filed framework swift-flash-lora" in out and "8 x H200" in out
    meta = ctx.project.session(ctx.session_id)["metadata"]
    assert meta["framework_design"]["name"] == "swift-flash-lora" and specs.load("swift-flash-lora")


def test_the_brief_gives_the_contract_and_the_model_as_the_hub_describes_it(tmp_path):
    from opentrain.kernel.tools.framework_design import brief

    _hub("Qwen/Qwen3.8-Flash-Next", params_b=180.0, architecture="Qwen4ExpForCausalLM",
         transformers_version="5.30.0")
    text = brief(_ctx(tmp_path, "train"), "Qwen/Qwen3.8-Flash-Next", "sft", {"freeze_router": True}, "")
    assert text.startswith("Framework brief") and "180B parameters" in text and "transformers 5.30.0" in text
    assert "{data}" in text and "{out}" in text and "PEFT adapter" in text and "freeze_router" in text
    assert "1 to 8" in text


def test_training_asks_the_framework_agent_which_reads_and_files_a_framework(live, monkeypatch):
    """`recipe framework` end to end: the train agent asks, the framework agent reads in its own session (a source
    it never read is sent back to fix), files the spec, and training gets it with the call to train with it."""
    from opentrain.kernel.engines.scripted import ScriptedProvider
    from opentrain.recipes import research as R

    _hub("Qwen/Qwen3.8-Flash-Next", params_b=180.0, architecture="Qwen4ExpForCausalLM")
    read = []
    monkeypatch.setattr(R, "read_page", lambda url: read.append(url) or ("ms-swift supports Qwen MoE LoRA.", "direct"))
    unseen = {**SPEC, "sources": [*SPEC["sources"], {"claim": "8 x H200", "url": "https://blog.example/gpus"}]}
    allow = [{"action": "*", "resource": "*", "effect": "allow"}]
    c = live.client(live.proj)
    ScriptedProvider.register("fw", [
        [{"tool": "framework_design", "input": {"base_model": "Qwen/Qwen3.8-Flash-Next", "settings": {
            "freeze_router": True}, "why": "180B does not fit one GPU"}}],
        [{"tool": "page_read", "input": {"url": "https://github.com/modelscope/ms-swift"}}],
        [{"tool": "job_start", "input": {}}],  # a spend tool: not its to use
        [{"tool": "framework_file", "input": unseen}],  # refused: a source it never read
        [{"tool": "framework_file", "input": SPEC}],
        ["Filed swift-flash-lora: ms-swift LoRA on 8 x H200. Least certain: the router setting."],
        ["Researched a framework for it: ms-swift LoRA on 8 H200s."],
    ])
    s = c.post("/api/session", {"model": "scripted/fw", "permissions": allow})
    c.post(f"/api/session/{s['id']}/prompt", {"text": "find a way to train the 180B qwen"})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 30})

    parent = [p["tool"] for m in c.get(f"/api/session/{s['id']}/message") for p in m["parts"] if p["type"] == "tool"]
    assert parent[0]["name"] == "framework_design" and parent[0]["state"] == "completed", parent[0]
    out = json.loads(parent[0]["output"])
    assert out["framework"]["name"] == "swift-flash-lora" and "extra={framework: swift-flash-lora}" in out["next"]

    child = next(x for x in c.get("/api/session", children="1") if x.get("parent_id") == s["id"])
    assert child["agent"] == "framework"
    by = [(t["name"], t["state"]) for m in c.get(f"/api/session/{child['id']}/message") for p in m["parts"]
          if p["type"] == "tool" for t in [p["tool"]]]
    assert by == [("page_read", "completed"), ("job_start", "error"), ("framework_file", "error"),
                  ("framework_file", "completed")], by
    brief = c.get(f"/api/session/{child['id']}/message")[0]["parts"][0]["text"]
    assert brief.startswith("Framework brief") and "180B parameters" in brief and "freeze_router" in brief
    assert read == ["https://github.com/modelscope/ms-swift"] and specs.load("swift-flash-lora")


def test_a_researched_rl_framework_is_scored_by_opentrains_grader(tmp_path, monkeypatch, capsys):
    """RL in a researched framework: the command gets the prompts and OpenTrain's reward, imports it as any
    TRL-style framework would, and the scores are the dataset grader's."""
    import shutil

    from opentrain.recipes.frameworks.remote import shipped

    root = tmp_path / "root"  # the files beside the runner, as the GPU container's /root has them
    root.mkdir()
    for name, src in shipped("spec_run.py").items():
        shutil.copy(src, root / name)
    runners = root
    monkeypatch.syspath_prepend(str(root))
    for m in ("spec_run", "opentrain_reward", "common", "runtime", "algorithm", "gpu_train", "graders",
              "checkpoints", "defaults", "windows"):
        monkeypatch.delitem(sys.modules, m, raising=False)
    import spec_run

    trainer = tmp_path / "rl.py"
    trainer.write_text(
        "import json, os, sys\n"
        "from opentrain_reward import reward\n"
        "data, out, k = sys.argv[1], sys.argv[2], int(sys.argv[3])\n"
        "rows = [json.loads(x) for x in open(data)]\n"
        "assert rows[0]['prompt'][-1]['role'] == 'user' and 'reference' in rows[0]\n"
        "r = reward([x['prompt'] for x in rows], ['4', 'five'], reference=[x['reference'] for x in rows])\n"
        "print(f'step 1/1 loss=0.1 reward={sum(r) / len(r)} k={k}', flush=True)\n"
        "os.makedirs(f'{out}/a', exist_ok=True)\n"
        "json.dump({'r': 8}, open(f'{out}/a/adapter_config.json', 'w'))\n")
    fw = specs.check({**SPEC, "methods": ["rl"],
                      "command": f"python {trainer} {{data}} {{out}} {{samples}} # {{reward}}"}).public()
    (tmp_path / "framework.json").write_text(json.dumps(fw))
    monkeypatch.setattr(spec_run, "FRAMEWORK", tmp_path / "framework.json")
    monkeypatch.setattr(spec_run, "WORK", tmp_path / "work")
    rows = [{"messages": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}]},
            {"messages": [{"role": "user", "content": "3+3?"}, {"role": "assistant", "content": "6"}]}]
    spec_run.run({"base_model": "m", "method": "rl", "lora_rank": 8, "max_tokens": 512,
                  "extra": {"grader": {"type": "exact"}, "samples": 4}}, rows, str(tmp_path / "adapter"))
    events = [json.loads(x.split("OT_EVENT ", 1)[1]) for x in capsys.readouterr().out.splitlines() if "OT_EVENT " in x]
    steps = [e for e in events if e["event"] == "step"]
    assert steps and steps[0]["reward"] == 0.5  # "4" right, "five" wrong, by the exact grader
    assert (tmp_path / "adapter" / "adapter_config.json").exists()
    # the JSONL way in: any framework, any language
    import subprocess

    p = subprocess.run([sys.executable, str(runners / "opentrain_reward.py")], text=True, capture_output=True,
                       input=json.dumps({"prompt": "2+2?", "completion": "4", "reference": "4"}) + "\n",
                       env={**os.environ, "OT_REWARD_SPEC": str(tmp_path / "work" / "spec.json")})
    assert p.stdout.split() == ["1.0"], p.stderr[-500:]


def test_the_generic_runner_keeps_the_runs_thinking_switch_in_both_formats(monkeypatch):
    runners = Path(specs.__file__).with_name("runners")
    monkeypatch.syspath_prepend(str(runners))
    sys.modules.pop("spec_run", None)
    import spec_run

    kw = {"enable_thinking": False}
    rows = [{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
             "chat_template_kwargs": kw}]
    for fmt in ("messages", "prompt_completion"):
        assert spec_run.data_rows(rows, fmt)[0]["chat_template_kwargs"] == kw
    assert "chat_template_kwargs" not in spec_run.data_rows([{"messages": rows[0]["messages"]}], "messages")[0]


def test_the_recipes_framework_trains_or_the_run_says_why_never_dropped(tmp_path):
    """A recipe that names a framework (`framework: unsloth` in its settings) trains with it: the run's options
    carry it to the job. One OpenTrain cannot run is refused with the ways forward, never left out quietly."""
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.data import _tf, designed_options
    from opentrain.recipes.frameworks import capabilities

    ctx = _ctx(tmp_path, "train")
    trainer = _tf(ctx).trainer
    if capabilities("unsloth", trainer) is not None:
        assert designed_options(ctx, {"settings": {"framework": "unsloth"}}, "sft", None)["framework"] == "unsloth"
    else:
        with pytest.raises(ToolError, match="does not run on trainer"):
            designed_options(ctx, {"settings": {"framework": "unsloth"}}, "sft", None)
    with pytest.raises(ToolError, match="no spec for"):
        designed_options(ctx, {"settings": {"Framework": "made-up-trainer"}}, "sft", None)
    # the call's own framework wins over the recipe's
    assert "framework" not in designed_options(ctx, {"settings": {"framework": "made-up-trainer"}}, "sft",
                                               {"framework": "own"})
    f = F.fit({"method": "sft", "settings": {"framework": "unsloth", "lr": 1e-4}}, "Qwen/Qwen3.5-4B", "modal",
              look=False)
    assert f["framework"] == "unsloth" and not any(x["setting"] == "framework" for x in f["not_applied"])

"""Unsloth as the default GPU framework: configured as its docs say, adapters that serve, the default and its
fallback, memory per framework and as measured, and local training on hardware Unsloth supports."""

from __future__ import annotations

import json
import struct
import sys
import types
from dataclasses import replace
from pathlib import Path

import pytest

from opentrain.kernel.plugs import TrainSpec
from opentrain.recipes import frameworks, hardware
from opentrain.recipes.backends import JobStore, adapter_names, spec_to_dict
from opentrain.recipes.backends import modal_backend as mb

ROOT = Path(__file__).resolve().parents[1] / "src/opentrain/recipes"
ROWS = [{"messages": [{"role": "user", "content": "1+1"}, {"role": "assistant", "content": "2"}]},
        {"messages": [{"role": "user", "content": "2+2"}, {"role": "assistant", "content": "4"}]}]


BIG = [{"messages": [{"role": "user", "content": "word " * 800}, {"role": "assistant", "content": "ok " * 200}]}] * 3000
"""A job long enough that Unsloth's faster steps outweigh its longer start."""


def _data(tmp_path: Path, rows=BIG) -> Path:
    p = tmp_path / "train.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    return p


def _spec(tmp_path, method="sft", framework="", **extra) -> TrainSpec:
    return TrainSpec(base_model="Qwen/Qwen3.5-4B", data=_data(tmp_path), method=method, framework=framework,
                     max_tokens=2048, extra=dict(extra))


# ------------------------------------------------------------------ 1. the runner, as Unsloth's docs set it


@pytest.fixture
def runner(monkeypatch):
    for d in (ROOT / "frameworks/runners", ROOT / "backends"):
        monkeypatch.syspath_prepend(str(d))
    for n in ("common", "trl_run", "unsloth_run", "gpu_train", "algorithm", "checkpoints"):
        monkeypatch.delitem(sys.modules, n, raising=False)
    made: dict = {"loads": []}

    class Model:
        def __init__(self, names, model_type):
            self.names, self.config = names, types.SimpleNamespace(model_type=model_type)

        def named_modules(self):
            return [(n, None) for n in self.names]

    class Fast:
        model = None
        fail_fast = None

        @staticmethod
        def from_pretrained(**kw):
            made["loads"].append(kw)
            if kw.get("fast_inference") and Fast.fail_fast:
                raise Fast.fail_fast
            from test_external_frameworks import TraceTok

            return Fast.model, TraceTok()

        @staticmethod
        def get_peft_model(model, **kw):
            made["lora"] = kw
            return "peft-model"

    unsloth = types.ModuleType("unsloth")
    unsloth.FastLanguageModel, unsloth.__version__ = Fast, "2026.12.10"
    monkeypatch.setitem(sys.modules, "unsloth", unsloth)
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    import unsloth_run

    made["Fast"], made["Model"] = Fast, Model
    yield unsloth_run, made
    for n in ("common", "trl_run", "unsloth_run", "gpu_train"):
        sys.modules.pop(n, None)


QWEN35 = [f"model.language_model.layers.{i}.{m}" for i in range(2) for m in
          ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "linear_attn.in_proj_qkvz",
           "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")] + ["model.visual.blocks.0.attn.qkv"]
GPT2 = ["transformer.h.0.attn.c_attn", "transformer.h.0.attn.c_proj", "transformer.h.0.mlp.c_fc"]


def test_a_qwen35_like_model_gets_the_guides_lora_and_the_qlora_warning(runner, capsys):
    run, made = runner
    made["Fast"].model = made["Model"](QWEN35, "qwen3_5")
    spec = {"method": "sft", "base_model": "Qwen/Qwen3.5-4B", "lora_rank": 16, "max_tokens": 2048,
            "extra": {"load_in_4bit": True}}
    model, tok, how = run.load(spec, {})
    lora = made["lora"]
    assert lora["target_modules"] == "all-linear"  # the recipe's default, as on our own loop: linear_attn too
    assert (lora["r"], lora["lora_alpha"], lora["lora_dropout"], lora["bias"]) == (16, 32, 0.0, "none")
    assert lora["use_gradient_checkpointing"] == "unsloth"
    assert made["loads"][-1]["load_in_4bit"] is True  # run as asked, never refused
    out = capsys.readouterr().out
    assert "advises against QLoRA" in out and "unsloth.ai/docs/models/qwen3.5/fine-tune" in out
    # 16-bit LoRA (the guide's recommendation) says nothing
    run.load({**spec, "extra": {}}, {})
    assert "advises against" not in capsys.readouterr().out and made["loads"][-1]["load_in_16bit"] is True


def test_a_plain_text_model_without_those_names_trains_every_linear_layer_and_a_recipe_target_wins(runner):
    run, made = runner
    made["Fast"].model = made["Model"](GPT2, "gpt2")
    spec = {"method": "sft", "base_model": "org/gpt2-like", "lora_rank": 8, "max_tokens": 512, "extra": {}}
    run.load(spec, {})
    assert made["lora"]["target_modules"] == "all-linear"
    run.load({**spec, "extra": {"lora_target": "attention", "lora_alpha": 8}}, {})
    assert made["lora"]["target_modules"] != "all-linear" and made["lora"]["lora_alpha"] == 8


def test_the_guides_learning_rate_only_when_none_was_set(runner):
    run, _ = runner
    base = {"method": "sft", "learning_rate": 1e-4, "extra": {}}
    assert run.args(base)["learning_rate"] == 1e-4
    assert run.args({**base, "extra": {"learning_rate_default": True}})["learning_rate"] == 2e-4
    assert run.args({**base, "method": "rl", "extra": {"learning_rate_default": True}})["learning_rate"] == 5e-6


def test_rl_loads_with_the_vllm_engine_and_falls_back_without_it_saying_why(runner, capsys):
    run, made = runner
    made["Fast"].model = made["Model"](QWEN35, "qwen3_5")
    made["Fast"].fail_fast = NotImplementedError("Unsloth: vLLM does not support Qwen3_5ForConditionalGeneration")
    spec = {"method": "rl", "base_model": "Qwen/Qwen3.5-4B", "lora_rank": 16, "max_tokens": 2048, "extra": {}}
    _, _, how = run.load(spec, {})
    assert [x.get("fast_inference") for x in made["loads"]] == [True, None]
    assert how["fast_inference"] is False and "vLLM does not support" in how["fast_inference_failed"]
    assert "fast_inference=False" in capsys.readouterr().out
    # out of memory is not a loader problem: it is raised, not hidden by a second load
    made["loads"].clear()
    made["Fast"].fail_fast = RuntimeError("CUDA out of memory")
    with pytest.raises(RuntimeError, match="out of memory"):
        run.load(spec, {})
    # a model the engine runs keeps it
    made["Fast"].fail_fast = None
    _, _, how = run.load(spec, {})
    assert how["fast_inference"] is True


# ------------------------------------------------------------------ 2. adapters that serve


def _safetensors(path: Path, names: list[str]) -> None:
    header, off = {}, 0
    for n in names:
        header[n] = {"dtype": "F32", "shape": [1], "data_offsets": [off, off + 4]}
        off += 4
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(struct.pack("<Q", len(text)) + text + b"".join(struct.pack("<f", i) for i in range(len(names))))


def _adapter(tmp_path: Path, mods: list[str], targets=("q_proj", "v_proj")) -> Path:
    d = tmp_path / "adapter"
    d.mkdir()
    keys = [f"base_model.model.{m}.lora_{ab}.weight" for m in mods for ab in "AB"]
    _safetensors(d / "adapter_model.safetensors", keys)
    (d / "adapter_config.json").write_text(json.dumps({"target_modules": list(targets)}))
    return d


def _base(tmp_path: Path, names: list[str]) -> Path:
    b = tmp_path / "base"
    b.mkdir()
    (b / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {n: "x" for n in names}}))
    return b


def test_an_adapter_whose_names_differ_by_a_prefix_is_renamed_to_the_served_checkpoint(tmp_path):
    mods = ["model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.v_proj"]
    ad = _adapter(tmp_path, mods)
    base = _base(tmp_path, [f"model.language_model.layers.0.self_attn.{m}.weight" for m in ("q_proj", "v_proj")]
                 + ["model.visual.blocks.0.attn.qkv.weight"])
    before = (ad / "adapter_model.safetensors").read_bytes()
    r = adapter_names.align(ad, str(base))
    assert r["ok"] is True and (r["matched"], r["of"], r["renamed"]) == (2, 2, 4)
    assert r["note"].startswith("2 of 2 adapter layers match the served checkpoint")
    names = adapter_names.safetensors_names(adapter_names.local_read(ad / "adapter_model.safetensors"))
    assert "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight" in names
    after = (ad / "adapter_model.safetensors").read_bytes()
    assert before[-16:] == after[-16:]  # the weights are the same bytes
    # the other way round too: the adapter names the language model, the checkpoint does not
    other = tmp_path / "o"
    other.mkdir()
    ad2 = _adapter(other, ["model.language_model.layers.0.mlp.down_proj"])
    base2 = _base(other, ["model.layers.0.mlp.down_proj.weight"])
    assert adapter_names.align(ad2, str(base2))["ok"] is True


def test_an_adapter_that_cannot_be_made_to_match_says_so_plainly(tmp_path):
    ad = _adapter(tmp_path, ["model.layers.0.self_attn.q_proj"])
    base = _base(tmp_path, ["transformer.h.0.attn.c_attn.weight"])
    r = adapter_names.align(ad, str(base))
    assert r["ok"] is False and r["matched"] == 0 and "only 0 of 1 adapter layers match" in r["note"]
    assert "scores like the base" in r["note"]
    # no LoRA layers at all: not checked, and said, with nothing fetched
    empty = tmp_path / "e"
    empty.mkdir()
    (empty / "adapter_config.json").write_text("{}")
    assert adapter_names.align(empty, "org/model", fetch=lambda *a: pytest.fail("fetched"))["ok"] is None


def test_the_runners_put_the_layer_check_in_the_done_event(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(ROOT / "frameworks/runners"))
    monkeypatch.syspath_prepend(str(ROOT / "backends"))
    monkeypatch.delitem(sys.modules, "common", raising=False)
    import common

    ad = _adapter(tmp_path, ["model.layers.0.self_attn.q_proj"])
    base = _base(tmp_path, ["model.language_model.layers.0.self_attn.q_proj.weight"])
    common.finish(str(ad), str(base), method="sft", steps=3)
    summary = next(json.loads(ln[len("OT_EVENT "):]) for ln in capsys.readouterr().out.splitlines()
                   if '"summary"' in ln)
    assert summary["adapter_layers"]["ok"] is True and summary["adapter_layers"]["note"].startswith("1 of 1")
    sys.modules.pop("common", None)


def test_modal_ships_the_check_to_every_loop():
    src = (ROOT / "backends/opentrain_modal.py").read_text()
    assert src.count('"/root/adapter_names.py"') == 2 and src.count("_layers(out, spec[\"base_model\"])") == 2
    from opentrain.recipes.frameworks.remote import shipped

    assert "adapter_names.py" in shipped("unsloth_run.py")


# ------------------------------------------------------------------ 3. the default, and the fallback


def test_a_job_naming_no_framework_trains_with_unsloth_where_it_runs_the_job(tmp_path):
    spec = _spec(tmp_path)
    assert frameworks.default_for(spec, "modal")[0] == "unsloth"
    out, chosen = frameworks.resolved(spec, "modal")
    assert out.framework == "unsloth" and chosen["default"] and frameworks.chosen_by_default(out)
    assert frameworks.default_for(_spec(tmp_path, "rl", grader={"type": "exact"}), "modal")[0] == "unsloth"
    # a named framework always wins
    named, chosen = frameworks.resolved(_spec(tmp_path, framework="own"), "modal")
    assert named.framework == "own" and not chosen["default"]
    assert frameworks.resolved(_spec(tmp_path, framework="trl"), "modal")[0].framework == "trl"
    # what only the own loop runs stays there, with the reason
    for spec, why in ((_spec(tmp_path, "rejection"), "does not run this job"),
                      (_spec(tmp_path, "rl", grader={"type": "exact"}, environment="attempts"), "does not run"),
                      (_spec(tmp_path, prefer="short"), "does not run")):
        name, reason = frameworks.default_for(spec, "modal")
        assert name == "own" and why in reason
    assert frameworks.default_for(_spec(tmp_path, init_from="modal-x"), "modal")[0] == "unsloth"
    assert frameworks.default_for(_spec(tmp_path), "modal", rows=[{"advantage": 1.0, "messages": []}])[0] == "own"
    # other trainers keep their own loop
    assert frameworks.default_for(_spec(tmp_path), "tinker")[0] == "tinker"
    assert frameworks.default_for(_spec(tmp_path), "runpod")[0] == "own"


@pytest.mark.parametrize("row", [
    {"messages": [{"role": "user", "content": "fix it"}, {"role": "assistant", "content": "wrong", "train": False},
                  {"role": "user", "content": "no"}, {"role": "assistant", "content": "right"}]},
    {"messages": ROWS[0]["messages"], "meta": {"kind": "session"}}], ids=["a masked turn", "a whole session"])
def test_sessions_default_to_a_loop_that_trains_them_as_written(tmp_path, row):
    """The default was Unsloth whatever the rows held, and the launch then refused it: coding sessions, which mark
    failed turns train: false, never trained on Modal unless the job named another loop."""
    from opentrain.recipes.backends import check
    from opentrain.recipes.service import _with_framework

    data = tmp_path / "sessions.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in [*BIG[:50], row]))
    spec = TrainSpec(base_model="Qwen/Qwen3.5-4B", data=data, method="sft", max_tokens=2048)
    q = mb.quote(spec)
    assert q["framework"]["name"] == "own" and "train: false" in q["framework"]["why"]
    check("modal", _with_framework(spec, "modal", q["framework"]))  # what is launched is what was quoted
    with pytest.raises(ValueError, match="cannot train whole sessions"):  # named by the job: told, not rerouted
        check("modal", TrainSpec(**{**spec.__dict__, "framework": "unsloth"}))


def test_the_default_follows_this_projects_jobs(tmp_path):
    spec = _spec(tmp_path)
    failed = {"job_id": "modal-1", "spec": {"base_model": "Qwen/Qwen3.5-4B"},
              frameworks.FALLBACK_KEY: {"from": "unsloth", "error": "ImportError: unsloth_zoo"}}
    name, why = frameworks.default_for(spec, "modal", jobs=[failed])
    assert name == "own" and "failed before training" in why and "unsloth_zoo" in why
    # a resume goes on in the loop that made the saves
    resume = _spec(tmp_path, resume_from="modal-2")
    assert frameworks.default_for(resume, "modal", jobs=[{"job_id": "modal-2", "framework": "unsloth"}])[0] == "unsloth"
    assert frameworks.default_for(resume, "modal", jobs=[{"job_id": "modal-2", "framework": "own"}])[0] == "own"


def test_the_estimate_says_the_default_and_its_fallback(tmp_path):
    q = mb.quote(_spec(tmp_path))
    assert q["framework"]["name"] == "unsloth" and q["framework"]["default"] is True
    assert "Trains with unsloth (default; OpenTrain's own loop if it fails before its first step)" in q["note"]
    assert q["memory"]["basis"] == "rule of thumb for unsloth"
    own = mb.quote(_spec(tmp_path, framework="own"))
    assert own["framework"]["name"] == "own" and "OpenTrain's own loop" in own["note"]


def test_recipe_backends_shows_the_default(monkeypatch):
    from opentrain.kernel.tools import train

    d = train._default_loop("modal")
    assert d["name"] == "unsloth" and "fails before its first training step" in d["fallback"]
    assert train._default_loop("tinker") is None
    marked = train._marked(frameworks.capabilities("unsloth", "modal").public())
    assert marked.get("default") is True


def _job(tmp_path, **fields):
    tmp_path.mkdir(parents=True, exist_ok=True)
    store = JobStore(tmp_path)
    spec, _ = frameworks.resolved(_spec(tmp_path), "modal")
    job = store.new("modal", spec, framework="unsloth", gpu=["L40S"], **fields)
    return store, job


def test_fallback_only_for_a_default_that_failed_before_its_first_step(tmp_path):
    store, job = _job(tmp_path)
    j = store.load(job["job_id"])
    assert mb.fallback_reason(j, mb.ModalError("ImportError: cannot import name 'X' from 'unsloth_zoo'\nmore")) \
        == "ImportError: cannot import name 'X' from 'unsloth_zoo'"
    assert mb.fallback_reason(j, mb.ModalError("RuntimeError: CUDA out of memory")) is None
    assert mb.fallback_reason(j, mb.ModalError("ValueError: an SFT row must end with the assistant's answer")) is None
    assert mb.fallback_reason({**j, "runtime": {"clock": {"first": [1, 1, None]}}}, mb.ModalError("Boom")) is None
    named = {**j, "spec": {**j["spec"], "extra": {}}}  # unsloth named by the job: no silent switch
    assert mb.fallback_reason(named, mb.ModalError("ImportError: x")) is None
    assert mb.fallback_reason({**j, frameworks.FALLBACK_KEY: {"from": "unsloth"}}, mb.ModalError("x")) is None


def test_a_failed_start_relaunches_once_on_the_own_loop_and_says_so(tmp_path, monkeypatch):
    store, job = _job(tmp_path)
    calls = []

    def fake_run(store_, job_, carried_usd=0.0, launch=1):
        calls.append((job_["framework"], job_["spec"]["framework"], carried_usd, launch))
        if len(calls) == 1:
            store_.update(job_["job_id"], cost_usd=0.12)
            raise mb.ModalError("ImportError: libcuda mismatch in unsloth_zoo")
        store_.update(job_["job_id"], state="succeeded")

    monkeypatch.setattr(mb, "_run", fake_run)
    monkeypatch.setattr(mb, "quote", lambda spec, **kw: {"gpus": ["L40S"]})
    mb.run(store, store.load(job["job_id"]))
    assert calls == [("unsloth", "unsloth", 0.0, 1), ("own", "", 0.12, 2)]  # the rerun is the job's second launch
    j = store.load(job["job_id"])
    fb = j[frameworks.FALLBACK_KEY]
    assert fb["note"] == ("unsloth failed before training: ImportError: libcuda mismatch in unsloth_zoo; retried "
                          "with own loop")
    assert j["framework"] == "own" and "framework_default" not in j["spec"]["extra"]
    # the rerun's spec resolves to the own loop, not to the default that just failed
    assert j["spec"]["extra"].get("own_loop") is True
    assert frameworks.default_for(mb.spec_from_dict(j["spec"]), "modal")[0] == "own"
    assert mb._trained_with(mb.spec_from_dict(j["spec"]), j) == f"trained with own loop ({fb['note']})"
    # a failure on the data is not retried
    store2, job2 = _job(tmp_path / "b")
    calls.clear()

    def data_fail(store_, job_, carried_usd=0.0, launch=1):
        calls.append(1)
        raise mb.ModalError("ValueError: no prompts in the training set")

    monkeypatch.setattr(mb, "_run", data_fail)
    with pytest.raises(mb.ModalError):
        mb.run(store2, store2.load(job2["job_id"]))
    assert calls == [1]


def test_the_status_names_the_default():
    spec = TrainSpec(base_model="m", data=Path("d"), framework="unsloth", extra={"framework_default": "x"})
    assert mb._trained_with(spec, {}) == "trained with unsloth (default)"
    assert mb._trained_with(TrainSpec(base_model="m", data=Path("d"), framework="unsloth"), {}) == "trained with unsloth"


# ------------------------------------------------------------------ 4. memory per framework, and as measured


def test_unsloth_needs_less_memory_than_the_own_loop_and_fits_more_gpus():
    own = hardware.train_memory("Qwen/Qwen3.5-4B", "sft", max_tokens=16384)
    uns = hardware.train_memory("Qwen/Qwen3.5-4B", "sft", max_tokens=16384, framework="unsloth")
    assert uns["trainer_gb"] < own["trainer_gb"] * 0.6
    assert set(mb.loop_gpu("Qwen/Qwen3.5-4B", "sft", None, 16384, framework="unsloth")) \
        >= set(mb.loop_gpu("Qwen/Qwen3.5-4B", "sft", None, 16384))
    assert "L4" in mb.loop_gpu("Qwen/Qwen3.5-4B", "sft", None, 16384, framework="unsloth")


def test_a_measured_run_in_this_project_replaces_the_rule_of_thumb():
    job = {"job_id": "modal-9", "created_at": "2026-12-18T10:00:00", "framework": "unsloth",
           "spec": {"base_model": "Qwen/Qwen3.5-4B", "method": "sft", "max_tokens": 16384},
           "runtime": {"peak_memory_gb": 40.0, "device": "NVIDIA H100 80GB HBM3", "settings": {"device_batch": 4}}}
    m = hardware.measured_need([job], "Qwen/Qwen3.5-4B", "sft", "unsloth", 16384)
    assert m and m["gpu"] == "H100" and m["device_batch"] == 4
    w = hardware.model_memory("Qwen/Qwen3.5-4B")["weights_gb"] * 1.05
    assert m["trainer_gb"] == pytest.approx(round((w + (40.0 - w) / 4) * 1.1 + hardware.CUDA_GB, 2))
    need = hardware.train_memory("Qwen/Qwen3.5-4B", "sft", max_tokens=16384, framework="unsloth", measured=m)
    assert need["trainer_gb"] == m["trainer_gb"] and need["basis"].startswith("measured: peak 40.0 GB")
    # another framework, model, method or a shorter measured sequence does not count
    assert hardware.measured_need([job], "Qwen/Qwen3.5-4B", "sft", "own", 16384) is None
    assert hardware.measured_need([job], "Qwen/Qwen3.5-9B", "sft", "unsloth", 16384) is None
    assert hardware.measured_need([job], "Qwen/Qwen3.5-4B", "rl", "unsloth", 16384) is None
    assert hardware.measured_need([job], "Qwen/Qwen3.5-4B", "sft", "unsloth", 32768) is None


def test_the_estimate_reads_this_projects_measurements(tmp_path):
    store = JobStore(tmp_path)
    spec, _ = frameworks.resolved(_spec(tmp_path), "modal")
    j = store.new("modal", spec, framework="unsloth")
    store.update(j["job_id"], runtime={"peak_memory_gb": 20.0, "device": "NVIDIA L40S", "settings": {"device_batch": 1}})
    q = mb.ModalBackend(tmp_path).quote(_spec(tmp_path))
    assert q["memory"]["basis"].startswith("measured: peak 20.0 GB") and j["job_id"] in q["memory"]["basis"]
    assert spec_to_dict(spec)["framework"] == "unsloth"


# ------------------------------------------------------------------ 5. local training


def test_local_uses_unsloth_on_a_gpu_its_package_trains_on(monkeypatch):
    from opentrain.recipes.backends import local

    present = {"unsloth": True}
    monkeypatch.setattr(local, "missing_modules", lambda *m: [x for x in m if not present.get(x)])
    monkeypatch.setattr(local, "gpu_kind", lambda dev=None: {"cuda": "nvidia", "mps": "apple", "cpu": "cpu",
                                                             "rocm": "amd", "xpu": "intel"}[dev])
    for dev in ("cuda", "rocm", "xpu"):
        assert local.unsloth_here(None, dev)[0] is True
    import shutil

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/uv")
    ok, why = local.unsloth_here(None, "mps")
    assert ok and "MLX" in why
    monkeypatch.setattr(shutil, "which", lambda name: None)
    ok, why = local.unsloth_here(None, "mps")
    assert not ok and "uv" in why
    assert not local.unsloth_here(None, "cpu")[0]
    present["unsloth"] = False
    ok, why = local.unsloth_here(None, "cuda")
    assert not ok and "not installed" in why and "Modal" in why
    present["unsloth"] = True
    own = TrainSpec(base_model="m", data=Path("d"), framework="own")
    assert local.unsloth_here(own, "cuda") == (False, "the job names own")


def test_local_without_unsloth_hardware_says_so_with_the_cloud_alternative(tmp_path, monkeypatch):
    from opentrain.recipes.backends import local

    monkeypatch.setattr(local, "device", lambda: "cpu")
    monkeypatch.setattr(mb, "quote", lambda spec, **kw: {"gpus": ["L40S"], "minutes": 12.0, "usd": 0.41,
                                                         "seen": spec.framework})
    a = local.LocalBackend(tmp_path).advice(_spec(tmp_path))
    assert a["framework"] == "own" and "CPU" in a["why"]
    assert a["cloud"]["framework"] == "unsloth" and a["cloud"]["gpu"] == "L40S"
    assert "~12 min on L40S, ~$0.41" in a["cloud"]["note"]
    assert "NVIDIA" in a["unsloth_runs_on"] and "AMD" in a["unsloth_runs_on"]


def test_one_row_too_long_is_left_out_and_said_not_a_failed_run(runner, capsys):
    unsloth_run, _ = runner
    import common
    from test_external_frameworks import TraceTok

    rows = [{"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": "ok"}]}
            for u in ("hi", "x" * 500)]
    out = common.answer_only({"base_model": "m", "max_tokens": 100}, rows, TraceTok())
    assert len(out) == 1  # the short row trains
    assert "too long for any 100-token window" in capsys.readouterr().out  # said, not a failed run


def test_unsloth_is_the_default_wherever_it_runs_and_says_when_the_own_loop_would_be_sooner(tmp_path):
    (tmp_path / "s").mkdir()
    short = TrainSpec(base_model="Qwen/Qwen3.5-4B", data=_data(tmp_path / "s", ROWS), max_tokens=2048)
    name, why = frameworks.default_for(short, "modal")
    assert name == "unsloth" and "would finish sooner" in why and "own_loop" in why  # a short job: said, not switched
    name, why = frameworks.default_for(_spec(tmp_path), "modal")
    assert name == "unsloth" and "would finish sooner" not in why  # a long one: its steps win
    # this project's own clocks are what the note reads once it has run both
    def job(fw, first, tps):
        return {"framework": fw, "spec": {"base_model": "Qwen/Qwen3.5-4B", "method": "sft"},
                "runtime": {"clock": {"first": [first, 1, 0], "last": [first + 100, 5, int(100 * tps)]}}}
    slow = [job("own", 60, 9000), job("unsloth", 290, 3000)]
    name, why = frameworks.default_for(_spec(tmp_path), "modal", jobs=slow)
    assert name == "unsloth" and "measured in this project" in why and "would finish sooner" in why
    # asking for the own loop is how to get it
    own = replace(_spec(tmp_path), extra={"own_loop": True})
    assert frameworks.default_for(own, "modal")[0] == "own"


def test_unsloth_keeps_the_models_own_chat_template_when_its_loader_drops_it(runner, monkeypatch):
    unsloth_run, _ = runner

    class Tok:
        chat_template = None

    fake = types.ModuleType("transformers")
    fake.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda base: types.SimpleNamespace(chat_template="T"))
    monkeypatch.setitem(sys.modules, "transformers", fake)
    tok = Tok()
    unsloth_run._keep_template("org/base", tok)
    assert tok.chat_template == "T"
    kept = types.SimpleNamespace(chat_template="mine")
    unsloth_run._keep_template("org/base", kept)
    assert kept.chat_template == "mine"  # one it has is never replaced

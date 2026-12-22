"""The self-hosted training and serving paths agree with each other: one vLLM version and the catalog decide
what a trainer accepts, one ``vllm serve`` command serves a model everywhere, the sampler's context comes from
the job, and Modal's functions ask for what the cost model prices."""

from __future__ import annotations

import base64
import json
import re
import types
from pathlib import Path

import pytest

from opentrain.kernel.plugs import TrainSpec
from opentrain.recipes import models
from opentrain.recipes.backends import check, gpu_train, modal_backend, runpod_backend

ROOT = Path(models.__file__).parent
APP = (ROOT / "backends" / "opentrain_modal.py").read_text()


def _data(tmp_path, rows=None) -> Path:
    p = tmp_path / "d.jsonl"
    rows = rows or [{"messages": [{"role": "user", "content": "1+1?"}, {"role": "assistant", "content": "2"}]}]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return p


# ------------------------------------------------------------------ (a) one vLLM version, the catalog decides


def test_a_model_the_pinned_vllm_cannot_serve_is_refused_on_the_self_hosted_trainers(tmp_path, monkeypatch):
    gemma = TrainSpec(base_model="google/gemma-4-E4B-it", data=_data(tmp_path))
    check("modal", gemma)  # min_vllm 0.22.0 <= SERVE_VLLM
    check("runpod", gemma)
    monkeypatch.setattr(models, "SERVE_VLLM", "0.21.0")
    for trainer in ("modal", "runpod"):
        with pytest.raises(ValueError, match=r"needs vLLM 0\.22\.0 or newer.*run vLLM 0\.21\.0"):
            check(trainer, gemma)


def test_a_trainer_the_catalog_does_not_list_for_a_model_is_refused(tmp_path):
    inkling = TrainSpec(base_model="thinkingmachines/Inkling-2-Mini", data=_data(tmp_path))
    for trainer in ("modal", "runpod"):
        with pytest.raises(ValueError, match="trains on tinker, not " + trainer):
            check(trainer, inkling)
    assert models.refusal("thinkingmachines/Inkling-2-Mini", "tinker") is None  # Tinker serves it: no vLLM check
    with pytest.raises(ValueError, match="trains on modal, runpod, not tinker"):
        check("tinker", TrainSpec(base_model="google/gemma-4-31B-it", data=_data(tmp_path)))
    check("modal", TrainSpec(base_model="someone/unknown-7b", data=_data(tmp_path)))  # not in the catalog: allowed
    assert models.get("Qwen/Qwen3.5-4B").trainers == ("modal", "runpod", "tinker")


def test_every_catalog_model_on_a_self_hosted_trainer_is_servable_by_the_pinned_vllm():
    for m in models.CATALOG:
        for t in m.trainers:
            assert models.refusal(m.id, t) is None, (m.id, t)


# ------------------------------------------------------------------ (g) one serve command


def test_one_serve_command_for_modal_runpod_and_this_machine(monkeypatch):
    base = "Qwen/Qwen3.5-4B"
    modal_cmd = modal_backend.modal_serve_command(base, {"v1": 16, "v2": 64})
    pod = runpod_backend._serve_body(base, {"v1": 16})["cmd"]
    for cmd in (modal_cmd, pod):
        assert cmd[:3] == ["vllm", "serve", base] and cmd[cmd.index("--served-model-name") + 1] == "base"
        assert cmd[cmd.index("--max-model-len") + 1] == str(models.serve_context(base))
        assert cmd[cmd.index("--tool-call-parser") + 1] == "qwen3_coder"  # the model's parser, not hermes
        assert json.loads(cmd[cmd.index("--default-chat-template-kwargs") + 1]) == {"enable_thinking": False}
        assert "--api-key" not in cmd  # added where it runs, from that place's secret
    assert modal_cmd[modal_cmd.index("--max-lora-rank") + 1] == str(models.RUNTIME_MAX_RANK)
    assert "--enable-lora" in modal_cmd and "--lora-modules" not in modal_cmd  # adapters load by name, at runtime
    assert "--enforce-eager" not in modal_cmd and "--enforce-eager" in pod
    assert pod[pod.index("--host") + 1] == "127.0.0.1" and pod[pod.index("--port") + 1] == "8001"
    assert "v1=/work/adapters/v1" in pod and pod[pod.index("--max-lora-rank") + 1] == "16"

    from opentrain.serve import serving

    monkeypatch.setattr(serving.shutil, "which", lambda name: "/usr/bin/vllm" if name == "vllm" else None)
    version = types.SimpleNamespace(base_model=base, checkpoint="/tmp/ad", version="v3",
                                    serving={"model": "opentrain-v3", "lora_rank": 20})
    local = serving.local_server_command(version, port=8123)
    assert local == models.serve_command(base, adapters={"opentrain-v3": ("/tmp/ad", 20)}, host="127.0.0.1",
                                         port=8123)
    assert local[local.index("--max-lora-rank") + 1] == "32"  # rounded up to a size vLLM accepts
    assert "hermes" not in local and '{"enable_thinking": false}' in local


def test_the_modal_deploy_ships_the_built_command_and_the_pinned_vllm(monkeypatch):
    seen = {}

    def fake_run(cmd, env=None, **kw):
        seen.update(env)
        return types.SimpleNamespace(returncode=1, stderr="stop here", stdout="")

    monkeypatch.setattr(modal_backend.subprocess, "run", fake_run)
    monkeypatch.setattr(modal_backend, "serving_key", lambda: "k")
    with pytest.raises(modal_backend.ModalError):
        modal_backend.deploy("Qwen/Qwen3.5-4B", {"v1": 8})
    assert seen["OT_VLLM"] == models.SERVE_VLLM
    sent = json.loads(base64.b64decode(seen["OT_SERVE_CMD_B64"]))
    assert sent == modal_backend.modal_serve_command("Qwen/Qwen3.5-4B", {"v1": 8})
    assert "OT_SERVE_CMD_B64" in APP and "cmd += json.loads" not in APP  # the container runs it as built


def test_the_pod_agent_serves_the_command_it_is_sent():
    agent = (ROOT / "backends" / "runpod_agent.py").read_text()
    assert 'body.get("cmd")' in agent and "--max-lora-rank" not in agent and "--tool-call-parser" not in agent


# ------------------------------------------------------------------ Modal's functions, and RunPod's saves


def test_modal_functions_ask_for_the_cpu_and_memory_the_cost_model_prices():
    cpu, mem = re.search(r"CPU, MEMORY = ([\d.]+), (\d+)", APP).groups()
    assert float(cpu) == modal_backend.CPU_CORES and int(mem) == modal_backend.MEMORY_GIB * 1024
    assert modal_backend.CPU_RATE == pytest.approx(0.0000131 * float(cpu) + 0.00000222 * int(mem) / 1024)
    assert APP.count("@app.function(") == 7 and APP.count("cpu=CPU,") == APP.count("memory=MEMORY,") == 5
    # of the two CPU-only functions, the one that compiles kernel packages is priced at what it asks for; the other
    # averages adapters in a minute or two (cents)
    bcpu, bmem = re.search(r"BUILD_CPU, BUILD_MEMORY = ([\d.]+), (\d+)", APP).groups()
    assert "cpu=BUILD_CPU, memory=BUILD_MEMORY" in APP
    assert float(bcpu) == modal_backend.BUILD_CORES and int(bmem) == modal_backend.BUILD_GIB * 1024
    # vLLM's compile cache persists for every function that runs vLLM
    assert '"/root/.cache/vllm"' in APP and APP.count("volumes=vllm_mounts") == 4
    assert "12 * 3600" not in APP and APP.count("timeout=LOOP_TIMEOUT_S") == 2


def test_a_framework_job_on_modal_is_capped_by_the_loop_limit():
    from opentrain.recipes.backends import caps

    assert caps.cap_seconds("modal", "sft") == 6 * 3600
    assert caps.cap_seconds("modal", "sft", "trl") == 12 * 3600 == caps.cap_seconds("modal", "rl", "own")


def test_runpod_does_not_offer_a_resume_its_pod_deletion_would_break(tmp_path):
    src = (ROOT / "backends" / "runpod_backend.py").read_text()
    assert "resume=" not in src
    agent = (ROOT / "backends" / "runpod_agent.py").read_text()
    assert "resume_dir" not in agent
    spec = TrainSpec(base_model="Qwen/Qwen3.5-4B", data=_data(tmp_path), extra={"resume_from": "runpod-x"})
    with pytest.raises(ValueError, match="RunPod jobs cannot resume"):
        check("runpod", spec)


# ------------------------------------------------------------------ (f) the sampler's context


class Tok:
    """Characters as tokens, with a chat template: what ``completion_ids`` needs of a tokenizer."""

    eos_token_id = 0
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
        text = "".join(f"<{m['role']}>{m.get('content') or ''}" for m in messages)
        text += "<assistant>" if add_generation_prompt else ""
        return [ord(c) for c in text] if tokenize else text

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


def test_the_sampler_context_comes_from_the_job():
    assert gpu_train.sampler_len({"max_tokens": 16384, "method": "rl"}) == 16384
    assert gpu_train.sampler_len({"max_tokens": 16384, "method": "rl", "extra": {"max_model_len": 8192}}) == 8192
    src = (ROOT / "backends" / "gpu_train.py").read_text()
    assert "max_model_len=limit" in src and "4096" not in src


def test_prompts_too_long_to_sample_are_left_out_before_the_gpu_loads(monkeypatch):
    monkeypatch.setattr(gpu_train, "load_tokenizer", lambda model: Tok())

    class Loaded(Exception):
        pass

    def policy(*a, **kw):
        raise Loaded

    monkeypatch.setattr(gpu_train, "Policy", policy)
    rows = [{"prompt": [{"role": "user", "content": "x" * n}], "completion": [{"role": "assistant", "content": "y"}]}
            for n in (5, 200)]
    spec = {"method": "rl", "base_model": "m", "max_tokens": 64, "extra": {"max_new_tokens": 16}}
    events = []
    with pytest.raises(Loaded):  # it gets as far as loading the model, with the long prompt left out
        gpu_train.run(spec, rows, "/tmp/unused", events.append, lambda p, a, r: 1.0)
    assert any("left out 1 of 2 prompts" in e.get("note", "") for e in events)
    with pytest.raises(ValueError, match="no prompt fits"):  # none fits: stops before the model loads
        gpu_train.run(spec, rows[1:], "/tmp/unused", events.append, lambda p, a, r: 1.0)


def test_a_sampling_run_with_no_room_for_a_prompt_is_refused_at_launch(tmp_path):
    spec = TrainSpec(base_model="Qwen/Qwen3.5-4B", data=_data(tmp_path), method="rl", max_tokens=512,
                     extra={"max_new_tokens": 512, "grader": {"type": "exact"}})
    with pytest.raises(ValueError, match="leaves no room for a prompt"):
        check("modal", spec)

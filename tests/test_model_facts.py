"""Model facts come from what the Hub says about the model (``models.resolve``, cached), not from its name: the
context a server allows, its parsers and thinking switch, the GPUs that hold it, whether the built-in loops can
train it. A model nothing was read about gets a labelled assumption, never a refusal."""

from __future__ import annotations

import json

from opentrain.recipes import models


def _hub(model_id: str, **facts):
    """What the Hub said about a model, as ``models.resolve`` caches it (tests never reach the Hub)."""
    p = models._cache(model_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"id": model_id, **facts}))


def test_the_server_context_is_the_models_own_when_shorter():
    _hub("acme/llama2-ish-7b", params_b=6.7, context=4096)
    _hub("acme/long-8b", params_b=8.0, context=131072)
    assert models.serve_context("acme/llama2-ish-7b") == 4096
    assert models.serve_context("acme/long-8b") == models.SERVE_CONTEXT
    assert models.serve_context("acme/never-read-3b") == models.SERVE_CONTEXT  # nothing read: the default
    assert models.serve_context("Qwen/Qwen3.5-4B") == models.get("Qwen/Qwen3.5-4B").context  # the catalog's
    cmd = models.serve_command("acme/llama2-ish-7b")
    assert cmd[cmd.index("--max-model-len") + 1] == "4096"


def test_resolve_records_the_chat_templates_tool_format_thinking_switch_and_think_block(monkeypatch):
    template = ("{% if tools %}<tool_call>{{ tool }}</tool_call>{% endif %}{% if enable_thinking %}<think>"
                "{% endif %}")

    def hub(url, timeout=15):
        if url.endswith("config.json"):
            return {"architectures": ["SmolLM3ForCausalLM"], "model_type": "smollm3", "max_position_embeddings": 65536}
        return {"id": "acme/smol-3b", "safetensors": {"total": 3.1e9}, "pipeline_tag": "text-generation",
                "config": {"tokenizer_config": {"chat_template": template}}}

    monkeypatch.setattr(models, "_fetch", hub)
    got = models.resolve("acme/smol-3b")
    assert got["template_marks"] == ["tools", "<tool_call>", "<think>", "enable_thinking"]
    p = models.parsers("acme/smol-3b")
    assert (p["tool"], p["reasoning"]) == ("hermes", models.GENERIC_REASONING) and p["basis"] == "its chat template"
    assert models.thinks("acme/smol-3b")
    assert models.chat_template_kwargs("acme/smol-3b", True) == {"enable_thinking": True}


def test_parsers_follow_the_template_not_the_name():
    # an R1 distill thinks always, with no switch: a reasoning parser, nothing to switch
    _hub("acme/r1-distill-7b", architecture="Qwen2ForCausalLM", template_marks=["<think>"])
    assert models.family_of("acme/r1-distill-7b") == (None, models.GENERIC_REASONING)
    assert not models.thinks("acme/r1-distill-7b")
    # an Instruct-only Qwen3 release: no think block in its template, so no reasoning parser and no switch
    _hub("acme/qwen3-4b-instruct-2507", architecture="Qwen3ForCausalLM", template_marks=["tools", "<tool_call>"])
    assert models.family_of("acme/qwen3-4b-instruct-2507") == ("hermes", None)
    # a Qwen3.5 fine-tune with XML tool calls, named after nothing: its template says qwen3_coder
    _hub("acme/coder-9b", architecture="Qwen3_5ForConditionalGeneration", vision=True,
         template_marks=["tools", "<tool_call>", "<function=", "<think>", "enable_thinking"])
    assert models.family_of("acme/coder-9b") == ("qwen3_coder", models.GENERIC_REASONING)
    # a family's own parser name is kept where the template agrees
    _hub("acme/qwen3-8b-ft", architecture="Qwen3ForCausalLM",
         template_marks=["tools", "<tool_call>", "<think>", "enable_thinking"])
    assert models.family_of("acme/qwen3-8b-ft") == ("hermes", "qwen3")


def test_a_speech_or_encoder_model_named_like_a_chat_family_gets_no_parser():
    _hub("Qwen/Qwen3-ASR-1.7B", architecture="Qwen3ASRForConditionalGeneration", pipeline="automatic-speech-recognition")
    assert models.family_of("Qwen/Qwen3-ASR-1.7B") == (None, None)
    assert not models.thinks("Qwen/Qwen3-ASR-1.7B")
    assert models.vllm_tool_args("Qwen/Qwen3-ASR-1.7B") == []


def test_a_model_with_no_known_parser_says_so_and_a_setting_names_one(monkeypatch):
    _hub("acme/granite-ish-8b", architecture="GraniteForCausalLM", template_marks=["tools"])
    assert models.family_of("acme/granite-ish-8b") == (None, None)
    assert "no tool-call parser known" in models.serving_note("acme/granite-ish-8b")
    monkeypatch.setenv("OPENTRAIN_SERVE_TOOL_PARSER", "granite")
    assert models.family_of("acme/granite-ish-8b") == ("granite", None)
    assert "--tool-call-parser" in models.vllm_tool_args("acme/granite-ish-8b")
    assert "serve_tool_parser" in models.serving_note("acme/granite-ish-8b")


def test_a_model_whose_template_was_never_read_keeps_its_family_by_name():
    assert models.family_of("someone/Qwen3-8B-copy") == ("hermes", "qwen3")
    assert models.thinks("someone/Qwen3-8B-copy") and not models.thinks("someone/Qwen3-4B-Instruct-2507-copy")
    assert models.parsers("someone/Qwen3-8B-copy")["basis"].startswith("its family, by name")


def test_a_model_the_built_in_loops_cannot_load_routes_to_a_custom_recipe_by_its_architecture():
    from opentrain.recipes import fit as F
    from opentrain.recipes import support as S

    _hub("openai/whisper-large-v3", params_b=1.54, architecture="WhisperForConditionalGeneration",
         pipeline="automatic-speech-recognition")
    _hub("BAAI/bge-reranker-v2-m3", params_b=0.57, architecture="XLMRobertaForSequenceClassification",
         pipeline="text-classification")
    _hub("nvidia/parakeet-tdt-0.6b-v2", pipeline="automatic-speech-recognition")  # NeMo: no config architectures
    for mid in ("openai/whisper-large-v3", "BAAI/bge-reranker-v2-m3", "nvidia/parakeet-tdt-0.6b-v2"):
        for trainer in ("modal", "tinker"):
            s = S.support(mid, trainer, look=False)
            assert s.status == "route" and s.routes == [{"how": "custom"}], (mid, trainer)
            assert "custom recipe" in s.said() and "smoke" not in s.said()
        assert S.routes(mid, "modal") == [{"how": "custom"}]
    f = F.fit({"method": "sft"}, "openai/whisper-large-v3", "modal", look=False)
    assert any(o["do"] == "method=custom" for o in f["options"])
    assert not any(o["do"] == "recipe framework" for o in f["options"])
    # a decoder reranker is a causal LM: it trains on the built-in loop like any other
    _hub("Qwen/Qwen3-Reranker-4B", params_b=4.02, architecture="Qwen3ForCausalLM", pipeline="text-ranking")
    assert S.support("Qwen/Qwen3-Reranker-4B", "modal", look=False).status == "check"
    # a vision-language model's generation class is one too
    _hub("acme/vlm-8b", params_b=8.0, architecture="AcmeVLForConditionalGeneration", vision=True)
    assert S.support("acme/vlm-8b", "modal", look=False).status == "check"


def test_a_model_not_looked_up_is_not_said_to_be_missing_from_the_hub():
    from opentrain.recipes import support as S

    s = S.support("acme/never-read", "modal", look=False)
    assert s.status == "check" and "not looked up" in s.said() and "not on the Hub" not in s.said()


def test_a_list_of_lora_modules_is_trained_as_asked_or_reported_not_applied():
    from pathlib import Path

    import pytest

    from opentrain.kernel.plugs import TrainSpec
    from opentrain.recipes import fit as F
    from opentrain.recipes import frameworks
    from opentrain.recipes.backends import gpu_train, river_worker, tinker_worker

    pick = ["q_proj", "v_proj"]
    # the PEFT loops pass the list to target_modules
    assert gpu_train.lora_targets({"lora_target": pick}) == pick
    assert gpu_train.lora_targets({"lora_target": "attention"}) == gpu_train.ATTENTION
    assert gpu_train.lora_targets({}) == "all-linear"
    with pytest.raises(ValueError):
        gpu_train.lora_targets({"lora_target": "mlp-ish"})  # never trained as all-linear in its place
    f = F.fit({"method": "sft", "settings": {"target_modules": pick}}, "Qwen/Qwen3.5-9B", "modal", look=False)
    assert f["applied"]["lora_target"] == pick and not f["not_applied"]
    # Tinker and River map it to their nearest switches, and say so
    assert tinker_worker.lora_layers({"lora_target": pick}) == {"train_mlp": False, "train_attn": True,
                                                                 "train_unembed": False}
    assert tinker_worker.lora_layers({"lora_target": ["q_proj", "down_proj"]})["train_mlp"] is True
    f = F.fit({"method": "sft", "settings": {"target_modules": pick}}, "Qwen/Qwen3.5-4B", "tinker", look=False)
    assert f["applied"]["lora_target"].startswith("attention (tinker's nearest switches")
    # a module no switch covers is not applied on Tinker, and refused before a job starts
    odd = ["q_proj", "router"]
    f = F.fit({"method": "sft", "settings": {"target_modules": odd}}, "Qwen/Qwen3.5-4B", "tinker", look=False)
    assert "lora_target" not in f["applied"] and "router" in f["not_applied"][0]["why"]
    with pytest.raises(ValueError, match="router"):
        frameworks.check(TrainSpec(base_model="Qwen/Qwen3.5-4B", data=Path("d"), extra={"lora_target": odd}), "tinker")
    with pytest.raises(ValueError):
        tinker_worker.lora_layers({"lora_target": odd})

    class River:
        def LoraConfig(self, **kw):  # noqa: N802 - River's own name
            return kw

    spec = TrainSpec(base_model="m", data=Path("d"), lora_rank=8, extra={"lora_target": pick})
    assert river_worker.lora_config(River(), spec) == {"rank": 8, "train_mlp": False, "train_attn": True,
                                                       "train_unembed": False}
    # a value that is neither all, attention nor a list is never reported as applied
    f = F.fit({"method": "sft", "settings": {"target_modules": "q.*"}}, "Qwen/Qwen3.5-9B", "modal", look=False)
    assert "lora_target" not in f["applied"] and f["not_applied"][0]["setting"] == "target_modules"


# ------------------------------------------------------------------ the GPUs a run trains on


def _sft_rows(path, n=200, words=400):
    rows = [{"messages": [{"role": "user", "content": "q " * words}, {"role": "assistant", "content": "a " * words}]}
            for _ in range(n)]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return path


def test_training_gpus_hold_the_model_and_go_soonest_to_finish_first_each_priced(tmp_path, monkeypatch):
    from opentrain.kernel.plugs import TrainSpec
    from opentrain.recipes import hardware
    from opentrain.recipes.backends import modal_backend as mb

    # memory first: a GPU the run does not fit on is never offered
    assert "L40S" not in mb.train_gpu("Qwen/Qwen3-14B") and "L40S" in mb.train_gpu("Qwen/Qwen3-4B")
    # then time to finish this run, start-up included: a long run starts on the fastest GPU, never the cheapest
    long = TrainSpec(base_model="Qwen/Qwen3-4B", data=_sft_rows(tmp_path / "long.jsonl", n=3000), epochs=3)
    q = mb.quote(long)
    assert q["gpus"] == [o["gpu"] for o in q["options"]] == [o["gpu"] for o in sorted(q["options"],
                                                                                    key=lambda o: o["minutes"])]
    assert q["gpus"][0] == max(q["gpus"], key=lambda g: hardware.SPEED[g])
    cheapest = min(q["options"], key=lambda o: o["usd"])["gpu"]
    assert all(f"{o['gpu']} ~" in q["note"] for o in q["options"][1:]) and f"${q['options'][1]['usd']:.2f}" in q["note"]
    # a short run: the long wait for a rare GPU is part of its time to finish
    short = TrainSpec(base_model="Qwen/Qwen3-4B", data=_sft_rows(tmp_path / "short.jsonl", n=20, words=20))
    assert mb.quote(short)["gpus"][0] != "B200"
    # the person's or agent's gpu= is that GPU, in their order
    chosen = mb.quote(TrainSpec(base_model="Qwen/Qwen3-4B", data=long.data, extra={"gpu": ["L40S", "H100"]}))
    assert chosen["gpus"] == ["L40S", "H100"] and "L40S (the GPU chosen)" in chosen["note"]
    assert cheapest in q["gpus"]
    # launch starts on the quote's order
    monkeypatch.setattr(mb.ModalBackend, "available", lambda self: (True, "ready"))
    monkeypatch.setattr(mb.JobStore, "spawn", lambda self, module, jid: None)
    b = mb.ModalBackend(tmp_path / "state")
    jid = b.launch(long)
    assert json.loads(b.store.path(jid).read_text())["gpu"] == q["gpus"]


def test_a_model_of_unknown_size_is_placed_as_8b_and_the_quote_says_so(tmp_path):
    from opentrain.kernel.plugs import TrainSpec
    from opentrain.recipes.backends import modal_backend as mb

    q = mb.quote(TrainSpec(base_model="acme/mystery", data=_sft_rows(tmp_path / "d.jsonl", n=20)))
    assert q["assumed"] == ["size unknown, assumed 8B"] and "size unknown, assumed 8B" in q["note"]
    assert "gpu=" in q["note"]


# ------------------------------------------------------------------ the GPUs a model serves on


def test_serving_gpus_come_from_what_the_model_holds_in_memory_and_split_over_several_when_one_is_not_enough():
    from opentrain.recipes.backends import batch_gen
    from opentrain.recipes.backends import modal_backend as mb

    assert mb.serve_gpu("Qwen/Qwen2.5-1.5B-Instruct") == ["L40S", "A100-80GB", "H100"]  # smallest that holds it first
    # the Hub's own bytes and shape: a 32B in bf16 with its KV cache passes 80 GB, so H200 first
    _hub("acme/big-32b", params_b=32.8, weights_gb=65.5, layers=64, kv_heads=8, head_dim=128, context=40960)
    fit = mb.serve_fit("acme/big-32b")
    assert fit["gpus"][0] == "H200" and "H100" not in fit["gpus"] and f"{65.5:.0f} GB of weights" in fit["note"]
    # the same model quantized to 4 bits fits one L40S
    _hub("acme/big-32b-awq", params_b=32.8, weights_gb=19.0, layers=64, kv_heads=8, head_dim=128, context=40960)
    assert mb.serve_gpu("acme/big-32b-awq")[0] == "L40S"
    # a model no one GPU holds is split, never sent to OOM
    _hub("acme/huge-235b", params_b=235.0, weights_gb=470.0, layers=94, kv_heads=4, head_dim=128, context=40960)
    fit = mb.serve_fit("acme/huge-235b")
    assert fit["count"] == 4 and all(g.endswith(":4") for g in fit["gpus"]) and "4 GPUs together" in fit["note"]
    cmd = mb.modal_serve_command("acme/huge-235b")
    assert cmd[cmd.index("--tensor-parallel-size") + 1] == "4"
    assert "--tensor-parallel-size" not in mb.modal_serve_command("Qwen/Qwen2.5-1.5B-Instruct")
    assert batch_gen.llm_kwargs({"base": "b", "max_model_len": 8, "tensor_parallel": 4})["tensor_parallel_size"] == 4
    assert "tensor_parallel_size" not in batch_gen.llm_kwargs({"base": "b", "max_model_len": 8})
    # a size nothing gives: placed as 8B, and said so
    assert "size unknown, assumed 8B" in mb.serve_fit("acme/unsized")["note"]


def test_a_gpu_count_can_be_chosen_and_reaches_the_server_and_the_pod(monkeypatch):
    import pytest

    from opentrain.kernel import trainfile
    from opentrain.recipes.backends import modal_backend as mb
    from opentrain.recipes.backends import runpod_backend as rb

    assert trainfile.gpu_list("H100:2 or H200:2") == ["H100:2", "H200:2"]
    assert trainfile.gpu_list("h100:1") == ["H100"]
    with pytest.raises(trainfile.TrainfileError):
        trainfile.gpu_list("H100:3")
    assert mb.serve_gpu("Qwen/Qwen3.5-4B", "H100:2") == ["H100:2"] and mb.gpu_count(["H100:2"]) == 2
    cmd = mb.modal_serve_command("Qwen/Qwen3.5-4B", gpus=["H100:2"])
    assert cmd[cmd.index("--tensor-parallel-size") + 1] == "2"
    body = rb._serve_body("Qwen/Qwen3.5-4B", {}, "H100:2")["cmd"]
    assert body[body.index("--tensor-parallel-size") + 1] == "2"
    sent = []
    monkeypatch.setattr(rb, "serving_key", lambda: "k")
    monkeypatch.setattr(rb, "api_key", lambda: "rk")
    monkeypatch.setattr(rb, "_api", lambda method, path, body: sent.append(body) or (200, {"id": "p1", "cost": 7.0}))
    pod = rb.create_pod("x", ["H200:2"], log=lambda *_: None)
    assert sent[0]["gpu"]["count"] == 2 and pod["gpu"] == "H200:2"


# ------------------------------------------------------------------ how long the sampling methods sample


def test_max_new_tokens_comes_from_measured_answer_lengths_and_rank_and_lr_stay_by_kind(tmp_path):
    from opentrain.kernel.tools.data import answer_lengths
    from opentrain.recipes.defaults import gen_tokens, recipe

    # a number grader with bare references is an "extract" task: rank and learning rate by kind, as before
    kw = {"grader": {"type": "number"}, "method": "rl"}
    plain = recipe("extract", 200, "Qwen/Qwen3-4B", **kw)
    assert plain["extra"]["max_new_tokens"] == 96 and "by task kind" in plain["starting_points"]["extra"]
    # the base model writes working before its number: its own answers size the samples, not the task kind
    worked = recipe("extract", 200, "Qwen/Qwen3-4B", answer_tokens=[180] * 90 + [300] * 10,
                    answers_from="Qwen/Qwen3-4B's own answers on gsm", **kw)
    assert worked["extra"]["max_new_tokens"] == 480  # 1.5 x 300, rounded up to 32
    assert (worked["lora_rank"], worked["learning_rate"]) == (plain["lora_rank"], plain["learning_rate"])
    assert "own answers" in worked["starting_points"]["extra"]
    # references only: twice their length, at least 64
    assert gen_tokens("extract", [3, 4, 5])[0] == 64
    assert gen_tokens("answer", [200] * 20, "the reference answers of x")[0] == 416

    # the base model's latest eval on the dataset wins over references; a trained version's never counts
    state = tmp_path / "state"
    evals = state / "evals"
    evals.mkdir(parents=True)
    rows = [{"id": str(i), "tokens": 250} for i in range(5)] + [{"id": "x", "tokens": 0, "error": "timeout"}]
    (evals / "eval_20261201000000_a.json").write_text(json.dumps(
        {"id": "e1", "dataset": "gsm", "target": "modal/Qwen/Qwen3-4B", "split": "heldout", "rows": rows}))
    (evals / "eval_20261202000000_b.json").write_text(json.dumps(
        {"id": "e2", "dataset": "gsm", "target": "v3", "split": "heldout", "rows": [{"id": "1", "tokens": 9}]}))
    lens, whose = answer_lengths(state, "gsm", "Qwen/Qwen3-4B", ["72", "18"])
    assert lens == [250] * 5 and whose == "Qwen/Qwen3-4B's own answers on gsm"
    lens, whose = answer_lengths(state, "other", "Qwen/Qwen3-4B", ["a" * 40])
    assert lens == [10] and whose == "the reference answers of other"

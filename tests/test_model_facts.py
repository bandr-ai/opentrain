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


def test_training_gpus_hold_the_model_and_nothing_measured_lists_them_by_published_peak_with_a_range(tmp_path, monkeypatch):
    from opentrain.kernel.plugs import TrainSpec
    from opentrain.recipes.backends import modal_backend as mb

    # memory first: a GPU the run does not fit on is never offered
    assert "L40S" not in mb.train_gpu("Qwen/Qwen3-14B") and "L40S" in mb.train_gpu("Qwen/Qwen3-4B")
    # every GPU that holds it is priced, cheaper ones included; nothing measured: by published peak, highest first,
    # each with a range from no speed-up to the peak ratio (no guessed speed), and nothing called dominated
    long = TrainSpec(base_model="Qwen/Qwen3-4B", data=_sft_rows(tmp_path / "long.jsonl", n=3000), epochs=3)
    q = mb.quote(long)
    assert q["gpus"] == [o["gpu"] for o in q["options"]]
    peaks = [o["peak_tflops"] or 0 for o in q["options"]]
    assert peaks == sorted(peaks, reverse=True)
    assert all(not o["measured"] and not o["dominated"] and o["basis"].startswith("not measured")
               and o["minutes_low"] <= o["minutes"] and o["usd_low"] <= o["usd"] for o in q["options"])
    assert "no GPU chosen, fewer than two measured: the highest published peak of the GPUs that hold it" in q["note"]
    assert all(f"{o['gpu']} ${o['usd_per_hour']:.2f}/h, peak" in q["note"] for o in q["options"])
    assert q["usd_low"] == q["options"][0]["usd_low"] and q["usd"] >= q["options"][0]["usd"]  # held at the safe end
    small = mb.quote(TrainSpec(base_model="Qwen/Qwen3.5-0.8B", data=_sft_rows(tmp_path / "s.jsonl", n=20, words=20),
                               max_tokens=4096))
    assert "L4" in small["gpus"]
    # the person's or agent's gpu= is that GPU, in their order
    chosen = mb.quote(TrainSpec(base_model="Qwen/Qwen3-4B", data=long.data, extra={"gpu": ["L40S", "H100"]}))
    assert chosen["gpus"] == ["L40S", "H100"] and "L40S (the GPU chosen)" in chosen["note"]
    # launch starts on the quote's order
    monkeypatch.setattr(mb.ModalBackend, "available", lambda self: (True, "ready"))
    monkeypatch.setattr(mb.JobStore, "spawn", lambda self, module, jid, **k: None)
    b = mb.ModalBackend(tmp_path / "state")
    jid = b.launch(long)
    assert json.loads(b.store.path(jid).read_text())["gpu"] == q["gpus"]


def test_a_gpu_measured_for_this_model_is_priced_from_the_measurement(tmp_path, monkeypatch):
    from opentrain.kernel.plugs import TrainSpec
    from opentrain.recipes import measured
    from opentrain.recipes.backends import modal_backend as mb

    spec = TrainSpec(base_model="Qwen/Qwen3-4B", data=_sft_rows(tmp_path / "d.jsonl", n=400))
    est = {o["gpu"]: o for o in mb.quote(spec)["options"]}

    def best(base, method, per_row, gpus):
        return {"gpu": "H100", "tokens_per_s": 1_000_000, "match": "exact", "evidence": "3 runs",
                "band": 512, "runs": 3} if gpus == ["H100"] else None

    monkeypatch.setattr(measured, "best", best)
    q = mb.quote(spec)
    h100 = next(o for o in q["options"] if o["gpu"] == "H100")
    assert h100["measured"] and "measured 1,000,000 tokens/s" in h100["basis"] and h100["usd"] < est["H100"]["usd"]
    assert "(measured" in q["note"] and q["gpus"] == [o["gpu"] for o in q["options"]]
    assert not next(o for o in q["options"] if o["gpu"] == "L40S")["measured"]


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

    fit = mb.serve_fit("Qwen/Qwen2.5-1.5B-Instruct")  # every GPU that holds it, by published peak, each priced
    assert fit["gpus"][0] == "B200" and fit["gpus"][-1] == "L4" and "L4 $" in fit["note"]
    assert f"starts on {fit['gpus'][0]} (highest peak; nothing measured)" in fit["note"]
    # the Hub's own bytes and shape: a 32B in bf16 with its KV cache passes 80 GB: only H200 and B200 hold it
    _hub("acme/big-32b", params_b=32.8, weights_gb=65.5, layers=64, kv_heads=8, head_dim=128, context=40960)
    fit = mb.serve_fit("acme/big-32b")
    assert set(fit["gpus"]) == {"B200", "H200"} and fit["gpus"][0] == "B200" and f"{65.5:.0f} GB of weights" in fit["note"]
    # the same model quantized to 4 bits fits one L40S
    _hub("acme/big-32b-awq", params_b=32.8, weights_gb=19.0, layers=64, kv_heads=8, head_dim=128, context=40960)
    awq = mb.serve_gpu("acme/big-32b-awq")
    assert awq[0] == "B200" and "L40S" in awq  # highest peak first; the smaller ones that hold 19 GB stay listed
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


def test_max_new_tokens_comes_from_measured_answer_lengths_else_a_plain_default(tmp_path):
    from opentrain.kernel.tools.data import answer_lengths
    from opentrain.recipes.defaults import gen_tokens, recipe

    kw = {"grader": {"type": "number"}, "method": "rl"}
    plain = recipe("extract", 200, "Qwen/Qwen3-4B", **kw)
    assert plain["extra"]["max_new_tokens"] == 512 and plain["defaulted"]["max_new_tokens"] == 512
    # the base model writes working before its number: its own answers size the samples, not the task kind
    worked = recipe("extract", 200, "Qwen/Qwen3-4B", answer_tokens=[180] * 90 + [300] * 10,
                    answers_from="Qwen/Qwen3-4B's own answers on gsm", **kw)
    assert worked["extra"]["max_new_tokens"] == 480  # 1.5 x 300, rounded up to 32
    assert (worked["lora_rank"], worked["learning_rate"]) == (plain["lora_rank"], plain["learning_rate"])
    assert "own answers" in worked["max_new_tokens_from"] and "max_new_tokens" not in worked["defaulted"]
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


# ------------------------------------------------------------------ how evals decode


def test_greedy_stays_for_plain_evals_and_a_thinking_dataset_samples_as_the_model_advises(tmp_path, monkeypatch):
    from opentrain.data import datasets as dsm
    from opentrain.evals import datasets as evals
    from opentrain.kernel import complete as cm
    from opentrain.recipes.backends import batch_gen
    from opentrain.recipes.backends import modal_backend as mb

    def hub(url, timeout=15):
        if url.endswith("generation_config.json"):
            return {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "do_sample": True}
        raise OSError("offline")

    monkeypatch.setattr(models, "_fetch", hub)
    assert models.sampling_for("Qwen/Qwen3-8B", "sampled") == {
        "params": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": models.EVAL_SEED},
        "basis": "Qwen/Qwen3-8B's generation_config.json"}
    assert models.sampling_for("Qwen/Qwen3-8B", None)["params"] == {"temperature": 0}
    assert models.sampling_for(None, "sampled")["params"] == {"temperature": 0}  # an API model decodes its own way
    monkeypatch.setattr(models, "_fetch", lambda url, timeout=15: (_ for _ in ()).throw(OSError("offline")))
    s = models.sampling_for("acme/unread-4b", "sampled")
    assert s["params"]["temperature"] == models.ASSUMED_SAMPLING["temperature"] and s["basis"].startswith("assumed")
    # settings that compare: an old greedy eval still compares with a new greedy one; a sampled one does not
    assert evals.settings({"thinking": False, "max_tokens": 64}) == evals.settings({"max_tokens": 64,
                                                                                    "decoding": "greedy"})
    assert evals.settings({"thinking": True, "decoding": "sampled"}) != evals.settings({"thinking": True})
    assert "decoding sampled" in evals._describe(evals.settings({"thinking": True, "decoding": "sampled"}))
    # a batched eval sends the dataset's decoding and records it
    sent = {}

    def generate(spec, convs, *, timeout_s):
        sent.update(spec)
        yield {"event": "app", "app_id": "ap-1", "gpus": ["L40S"]}
        yield {"event": "loaded", "seconds": 1}
        yield {"event": "rows", "start": 0, "seconds": 1.0,
               "answers": [{"text": "ok", "input_tokens": 1, "output_tokens": 1} for _ in convs]}
        yield {"event": "done", "seconds": 2}

    monkeypatch.setattr(mb, "batch_generate", generate)
    ds = dsm.Datasets(tmp_path)
    ds.add("d", [{"prompt": f"say {i}", "completion": "ok"} for i in range(3)], heldout=1.0)
    ds.update_meta("d", grader={"type": "exact"}, inference={"thinking": True, "max_tokens": 512,
                                                              "decoding": "sampled"})
    rec = evals.run(tmp_path, tmp_path, "d", "modal/Qwen/Qwen3-8B")
    assert sent["sampling"]["seed"] == models.EVAL_SEED and sent["sampling"]["temperature"] > 0
    assert rec["decoding"]["params"] == sent["sampling"] and rec["inference"]["decoding"] == "sampled"
    assert batch_gen.sampling_kwargs(sent) == {**sent["sampling"], "max_tokens": 512}
    assert batch_gen.sampling_kwargs({"max_tokens": 8}) == {"temperature": 0.0, "max_tokens": 8}
    # a request to a server carries the same fields
    bodies = []

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": "hi"}}]}).encode()

    monkeypatch.setattr(cm.urllib.request, "urlopen", lambda req, timeout: bodies.append(json.loads(req.data)) or Resp())
    from opentrain.evals.registry import Registry

    v = Registry(tmp_path).add(run_id=None, base_model="b", backend="local", checkpoint="x",
                               serving={"base_url": "http://127.0.0.1:9/v1", "model": "m"})
    cm.complete(v.version, [{"role": "user", "content": "hi"}], state=tmp_path, sampling={"temperature": 0.7, "seed": 0})
    cm.complete(v.version, [{"role": "user", "content": "hi"}], state=tmp_path)
    assert bodies[0]["temperature"] == 0.7 and bodies[0]["seed"] == 0 and bodies[1]["temperature"] == 0
    assert cm.open_base(v.version, tmp_path) == "b" and cm.open_base("modal/Qwen/Qwen3-8B") == "Qwen/Qwen3-8B"
    assert cm.open_base("anthropic/claude-x") is None


def test_turning_thinking_on_samples_by_default_and_decoding_can_be_set(live):
    c = live.client(live.proj)
    rows = "".join(json.dumps({"question": f"item {i}", "answer": f"yes-{i}"}) + "\n" for i in range(40))
    c.post("/api/dataset/t/upload", {"filename": "t.jsonl", "content": rows})

    def edit(**inference):
        r = c.post("/api/outside/call", {"name": "dataset_edit", "input": {"name": "t", "inference": inference}})
        return r["is_error"], r["output"]

    err, out = edit(thinking=True)
    assert not err and json.loads(out)["inference"]["decoding"] == "sampled"
    err, out = edit(thinking=False)
    assert not err and "decoding" not in json.loads(out)["inference"]  # greedy: no key, as before
    err, out = edit(thinking=True, decoding={"temperature": 0.7, "top_p": 0.8})
    assert not err and json.loads(out)["inference"]["decoding"] == {"temperature": 0.7, "top_p": 0.8}
    err, out = edit(thinking=True, decoding="beam")
    assert err and "inference.decoding" in out


def _jinja_hub(template, *, with_files=True):
    """A Hub whose model ships its template only as chat_template.jinja (nothing under tokenizer_config's key)."""
    import io

    def hub(url, timeout=15):
        if url.endswith("config.json") and "tokenizer" not in url:
            return {"architectures": ["GraniteForCausalLM"], "model_type": "granite"}
        if url.endswith("tokenizer_config.json"):
            return {"eos_token": "<|end_of_text|>"}
        return {"id": "acme/jinja-3b", "pipeline_tag": "text-generation", "config": {"tokenizer_config": {}},
                **({"siblings": [{"rfilename": f} for f in ("config.json", "tokenizer_config.json",
                                                             "chat_template.jinja")]} if with_files else {})}

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout=15):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if url.endswith("chat_template.jinja"):
            return Resp(template.encode())
        raise OSError("not faked")
    return hub, urlopen


def test_a_template_shipped_as_chat_template_jinja_is_read(monkeypatch):
    """R7 trl: granite-4.2-3b ships chat_template.jinja only; it was cached as "no template, does not think", so no
    enable_thinking was sent and the template's default (on) broke the SFT smoke and the eval records."""
    import urllib.request

    template = "{% if enable_thinking %}<think>\n{% else %}<think></think>{% endif %}{{ messages }}"
    hub, urlopen = _jinja_hub(template)
    monkeypatch.setattr(models, "_fetch", hub)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    got = models.resolve("acme/jinja-3b")
    assert got["chat_template"] is True and "enable_thinking" in got["template_marks"] and got["template_sha"]
    assert models.thinks("acme/jinja-3b")
    assert models.chat_template_kwargs("acme/jinja-3b", False) == {"enable_thinking": False}
    assert models.chat_template_kwargs("acme/jinja-3b", True) == {"enable_thinking": True}


def test_a_record_cached_before_templates_files_were_read_is_read_again(monkeypatch):
    import urllib.request

    _hub("acme/jinja-3b", chat_template=False, template_marks=[])  # what the old resolve cached
    hub, urlopen = _jinja_hub("{% if enable_thinking %}<think>{% endif %}")
    monkeypatch.setattr(models, "_fetch", hub)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    assert models.resolve("acme/jinja-3b")["chat_template"] is True
    _hub("acme/stale-3b", chat_template=False, template_marks=[])
    monkeypatch.setattr(models, "_fetch", lambda url, timeout=15: (_ for _ in ()).throw(OSError("offline")))
    assert models.resolve("acme/stale-3b")["chat_template"] is False  # the Hub is out of reach: the old record

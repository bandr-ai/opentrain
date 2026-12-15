"""One thinking setting, decided by the dataset and carried everywhere: every trainer renders the same prompt
tokens for a Qwen3-style hybrid template, the version records the setting, and evals and serving ask with it."""

from __future__ import annotations

import pytest

from opentrain.kernel.plugs import Endpoint, TrainSpec
from opentrain.recipes import models
from opentrain.recipes.backends import gpu_train
from opentrain.recipes.backends import modal_backend as mb
from opentrain.recipes.backends import tinker as tk

BASE = "Qwen/Qwen3.5-4B"


class QwenTok:
    """Characters as tokens, with Qwen3.5's chat template logic for thinking (chat_template.jinja: an
    assistant turn always carries a think block; the generation prompt ends ``<think>\\n`` unless
    ``enable_thinking`` is false, then with an empty block)."""

    eos_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, tools=None,
                            enable_thinking=None, **_):
        text = ""
        for m in messages:
            if m["role"] == "assistant":
                text += f"<|im_start|>assistant\n<think>\n\n</think>\n\n{m.get('content') or ''}<|im_end|>\n"
            else:
                text += f"<|im_start|>{m['role']}\n{m.get('content') or ''}<|im_end|>\n"
        if add_generation_prompt:
            text += "<|im_start|>assistant\n" + ("<think>\n\n</think>\n\n" if enable_thinking is False else "<think>\n")
        return [ord(c) for c in text] if tokenize else text

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        return {"input_ids": [ord(c) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def convert_tokens_to_ids(self, t):
        return None


ROW = {"messages": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}]}


def _text(ids):
    return "".join(chr(t) for t in ids)


def _trl_prompt(tok, example):
    """What TRL 1.19's SFTTrainer renders for a conversational prompt-completion row (sft_trainer.py
    tokenize_fn: the row's ``chat_template_kwargs`` go into apply_chat_template)."""
    return tok.apply_chat_template(example["prompt"], tokenize=True, add_generation_prompt=True,
                                   **example.get("chat_template_kwargs", {}))


@pytest.mark.parametrize("thinking", [False, True])
def test_every_trainer_evals_and_serving_render_the_same_prompt(thinking):
    tok = QwenTok()
    spec = TrainSpec(base_model=BASE, data="x", extra={"thinking": True} if thinking else {})
    (stamped,) = mb.template_rows(spec, [ROW])
    kw = stamped["chat_template_kwargs"]
    assert kw == {"enable_thinking": thinking}

    trl = _trl_prompt(tok, mb.prompt_completion(stamped))  # Modal/RunPod/local TRL SFT
    own, _ = gpu_train.completion_ids(tok, ROW["messages"][:1], "4", thinking=bool(spec.extra.get("thinking")))
    trace = gpu_train.trace_tokens(tok, mb.sft_row({**stamped, "messages": stamped["messages"] * 2}), 10_000)
    tokens, weights = tk.hf_supervised_tokens(tok, ROW["messages"], None, template=kw)  # Tinker without cookbook
    served = tok.apply_chat_template(ROW["messages"][:1], tokenize=True, add_generation_prompt=True,
                                     **models.request_extra(BASE, thinking)["chat_template_kwargs"])
    from opentrain.kernel.complete import template_kwargs

    evaled = tok.apply_chat_template(ROW["messages"][:1], tokenize=True, add_generation_prompt=True,
                                     **template_kwargs(BASE, thinking))  # batched evals and per-row requests
    assert trl == own == served == evaled
    end = "<think>\n" if thinking else "<think>\n\n</think>\n\n"
    assert _text(own).endswith("assistant\n" + end)
    first_weighted = next(i for i, w in enumerate(weights) if w)
    assert _text(tokens[:first_weighted]) == _text(own)  # Tinker's trained answer starts where the prompt ends
    # the trace render carries the same switch: with thinking off, the generation prompt's empty block is context
    assert all(x["labels"][: len(own)] == [-100] * len(own) for x in trace)


def test_without_the_row_switch_trl_rendered_thinking_on_the_bug():
    """Before: TRL rows had no chat_template_kwargs, so Qwen3/3.5 rendered the template default (thinking on)
    while the own loop and Tinker rendered it off."""
    tok = QwenTok()
    bare = _trl_prompt(tok, {"prompt": ROW["messages"][:1]})
    own, _ = gpu_train.completion_ids(tok, ROW["messages"][:1], "4")
    assert _text(bare).endswith("<think>\n") and bare != own


def test_a_model_that_does_not_think_gets_a_no_op():
    assert models.thinking_for("Qwen/Qwen2.5-1.5B-Instruct", True) is None
    assert models.chat_template_kwargs("Qwen/Qwen2.5-1.5B-Instruct", True) == {}
    assert mb.template_rows(TrainSpec(base_model="Qwen/Qwen2.5-1.5B-Instruct", data="x",
                                      extra={"thinking": True}), [ROW]) == [ROW]
    # an instruct-only Qwen3 has the parser but no thinking: asked thinking, it still renders off
    assert models.thinking_for("Qwen/Qwen3-4B-Instruct-2507", True) is None
    assert models.chat_template_kwargs("Qwen/Qwen3-4B-Instruct-2507", True) == {"enable_thinking": False}
    assert models.thinking_for(BASE, None) is False and models.thinking_for(BASE, True) is True


def test_the_recipe_takes_the_datasets_thinking_and_sample_length():
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.data import with_inference

    rl = {"method": "rl", "kind": "reason", "extra": {"steps": 10, "max_new_tokens": 512}, "why": "rl recipe"}
    on = with_inference(rl, {"thinking": True, "max_tokens": 4096}, BASE, "gsm")
    assert on["extra"]["thinking"] is True and on["extra"]["max_new_tokens"] == 4096  # a thinking answer needs room
    assert on["inference"] == {"thinking": True, "max_tokens": 4096, "max_new_tokens": 4096}
    assert "thinking on and up to 4096 tokens per answer, as gsm is scored" in on["why"]
    assert with_inference(on, {"thinking": True, "max_tokens": 4096}, BASE, "gsm")["why"] == on["why"]  # idempotent
    off = with_inference(rl, {"max_tokens": 300}, BASE, "gsm")
    assert "thinking" not in off["extra"] and off["extra"]["max_new_tokens"] == 300  # never past what evals allow
    assert with_inference(rl, None, BASE, "gsm")["extra"]["max_new_tokens"] == 512
    asked = {**rl, "extra": {**rl["extra"], "max_new_tokens": 9000}}
    assert with_inference(asked, {"thinking": True, "max_tokens": 4096}, BASE, "gsm",
                          {"max_new_tokens": 9000})["extra"]["max_new_tokens"] == 4096
    with pytest.raises(ToolError, match="differs from how gsm is scored"):
        with_inference(rl, {"thinking": False}, BASE, "gsm", {"thinking": True})
    plain = with_inference(rl, {"thinking": True}, "Qwen/Qwen2.5-1.5B-Instruct", "gsm", {"thinking": True})
    assert "thinking" not in plain["extra"] and plain["inference"]["thinking"] is None
    sft = with_inference({"method": "sft", "extra": {}, "why": ""}, {"thinking": True}, BASE, "gsm")
    assert sft["extra"] == {"thinking": True} and "max_new_tokens" not in sft["inference"]


def test_the_job_log_says_how_the_template_renders():
    from opentrain.kernel.tools.train import rendering_note

    assert rendering_note(BASE, "rl", {"thinking": True, "max_new_tokens": 4096}) == (
        "chat template: thinking on in training and sampling, as the version is scored and served; "
        "samples up to 4096 new tokens")
    assert "thinking off in training," in rendering_note(BASE, "sft", {})
    assert "n/a (the model does not think)" in rendering_note("Qwen/Qwen2.5-1.5B-Instruct", "sft", {})


def _trained(tmp_path, monkeypatch, thinking):
    """A Modal training job of a run that ends: the version it registers."""
    from opentrain.evals.registry import Registry
    from opentrain.kernel import trainfile
    from opentrain.recipes.backends import JobStatus
    from opentrain.recipes.service import RunService

    state = tmp_path / ".opentrain"
    state.mkdir()
    srv = RunService(state, "trainer", None, trainfile.parse(f"trainer  modal\nbase model  {BASE}\nbudget  $5 a week"))
    rid = srv.ledger.reserve(1.0, "training", srv.run.run_id)

    class B:
        def status(self, jid):
            return JobStatus(job_id=jid, state="succeeded", cost_usd=0.5, checkpoint="modal://job1")

    monkeypatch.setattr(srv, "_job_event", lambda jid: {"backend": "modal", "estimate_usd": 1.0, "reservation": rid,
                                                         "spec": {"lora_rank": "16"}, "thinking": thinking})
    monkeypatch.setattr("opentrain.recipes.backends.get_backend", lambda name, st: B())
    out = srv.t_train_status("j")
    return state, Registry(state).get(out["version"])


def test_a_version_records_its_thinking_and_is_served_and_asked_with_it(tmp_path, monkeypatch):
    from opentrain.kernel import complete as cm
    from opentrain.serve import serving

    state, v = _trained(tmp_path, monkeypatch, True)
    assert v.serving == {"lora_rank": 16, "thinking": True} and models.version_thinking(v) is True

    off = Endpoint("https://m/v1", "job1", extra={"chat_template_kwargs": {"enable_thinking": False}})
    monkeypatch.setattr(mb, "endpoint", lambda *a, **k: off)  # the Modal server's base default: off
    ep = serving.endpoint_for(v)
    assert ep.extra == {"chat_template_kwargs": {"enable_thinking": True}}
    # the proxy: the version's switch goes with each request; a client's own choice wins
    assert serving.thinking_extra(ep, {"messages": []})["chat_template_kwargs"] == {"enable_thinking": True}
    assert serving.thinking_extra(ep, {"chat_template_kwargs": {"enable_thinking": False}})[
        "chat_template_kwargs"] == {"enable_thinking": False}

    seen = {}
    monkeypatch.setattr(cm, "_openai", lambda *a, **k: seen.update(k) or cm.Completion("4", 0.1))
    monkeypatch.setattr(serving, "project_gpu", lambda *a: None)
    cm.complete(v.version, [{"role": "user", "content": "2+2?"}], state=state)
    assert seen["thinking"] is True  # asked outside an eval: as it was trained

    # an eval whose dataset answers another way would not measure this model: refused
    assert "trained with thinking on" in cm.thinking_mismatch(state, v.version, False)
    assert cm.thinking_mismatch(state, v.version, True) is None


def test_a_version_from_before_or_of_a_non_thinking_model_serves_off(tmp_path, monkeypatch):
    state, v = _trained(tmp_path, monkeypatch, None)
    assert v.serving == {"lora_rank": 16} and models.version_thinking(v) is False
    from opentrain.kernel import complete as cm

    assert cm.thinking_mismatch(state, v.version, True) is None  # nothing recorded: nothing to contradict


def test_sft_with_thinking_on_needs_answers_that_show_their_reasoning():
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.data import _thinking_fit, refuse_thinking_conflict

    def row(answer):
        return {"messages": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": answer}]}

    bare, shown = [row("4")] * 3, [row("<think>two and two</think>4")] * 3
    on, plan = {"thinking": True}, ["sft", "rl", "rejection"]

    def make(m):
        return {"method": m, "plan": plan}

    sft = make("sft")
    assert _thinking_fit(sft, bare, {"thinking": False}, BASE, "gsm") is sft  # thinking off: fine
    assert _thinking_fit(sft, shown, on, BASE, "gsm") is sft  # the rows show their reasoning
    assert _thinking_fit(sft, bare, on, "Qwen/Qwen2.5-1.5B-Instruct", "gsm") is sft  # does not think
    said = _thinking_fit(sft, bare, on, BASE, "gsm")  # explained, never switched for the agent
    assert said["method"] == "sft" and "3 of its 3 answers show no reasoning" in said["thinking_conflict"]["why"]
    assert "train with rl or rejection" in said["thinking_conflict"]["options"][2]
    assert _thinking_fit(make("rl"), bare, on, BASE, "gsm")["method"] == "rl"  # samples its own: no conflict
    assert "thinking_conflict" not in _thinking_fit(make("rl"), bare, on, BASE, "gsm")
    with pytest.raises(ToolError, match="Choose one: add the reasoning.*train with rl or rejection"):
        refuse_thinking_conflict(said)  # a training run waits for the agent's choice
    refuse_thinking_conflict(make("rl"))
    plan = ["sft"]
    with pytest.raises(ToolError, match="python grader"):
        refuse_thinking_conflict(_thinking_fit({"method": "sft", "plan": plan}, bare, on, BASE, "gsm"))

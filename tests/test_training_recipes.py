"""Training recipes that tell the truth: RL quotes that match the run, a recipe memory across projects, masked
sessions on Modal, any Hugging Face model, and a trained adapter you can take away."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import types
import urllib.error
from dataclasses import replace
from pathlib import Path

import pytest

from opentrain.kernel.plugs import TrainSpec
from opentrain.recipes import ledger, models
from opentrain.recipes.backends import modal_backend as mb
from opentrain.recipes.defaults import recipe

PROMPT = ("Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
          "How many clips did Natalia sell altogether in April and May? ") * 2
def _distinct(i: int) -> str:
    """Words no other row shares, so near-duplicate and held-out overlap filters keep every row."""
    return " ".join(f"k{i}w{j}" for j in range(60))


ANSWER = "Natalia sold 48/2 = 24 clips in May. Altogether she sold 48+24 = 72 clips. #### 72" * 2


def _reasoning(path: Path, n: int = 400) -> Path:
    path.write_text("\n".join(json.dumps({"messages": [{"role": "user", "content": PROMPT},
                                                       {"role": "assistant", "content": ANSWER}]}) for _ in range(n)))
    return path


def _rl_spec(tmp_path: Path, rows: int = 400) -> TrainSpec:
    r = recipe("reason", rows, "Qwen/Qwen3-4B", grader={"type": "number"}, method="rl")
    return TrainSpec(base_model="Qwen/Qwen3-4B", data=_reasoning(tmp_path / "t.jsonl", rows), method="rl",
                     extra=r["extra"], lora_rank=r["lora_rank"], learning_rate=r["learning_rate"])


# ------------------------------------------------------------------ 1. RL quotes


def test_rl_quote_for_a_small_reasoning_run_is_not_inflated(tmp_path):
    """Audit, 2026-12-10: Qwen3-4B, 400 reasoning rows, RL was quoted $16-17.50 for a ~$3 job, so the agent
    trained outside OpenTrain. Causes: 100 steps from the row count, a sampler at half speed, training tokens
    counted twice, the dearest GPU's price on the first GPU's time, and a 30% pad."""
    spec = _rl_spec(tmp_path)
    assert spec.extra["steps"] == 50  # about two passes over 400 prompts at 16 a step, not 100
    q = mb.quote(spec)
    assert 1.0 < q["usd_low"] < 3.5 and q["usd_low"] < q["usd"]  # the best case; the hold is the safe end
    assert 1.0 < mb.quote(replace(spec, extra={**spec.extra, "steps": 100}))["usd_low"] < 7.0  # the old step count
    b = q["breakdown"]
    assert b["answers_sampled"] == 50 * 16 * 8 and b["sample_tokens_per_s"] == 1500
    prompt = len(json.dumps([{"role": "user", "content": PROMPT}])) / 4
    assert b["trained_tokens"] == round(b["answers_sampled"] * (prompt + 512 * 0.6))  # once, not twice
    # held on the GPU Modal tries first (the soonest to finish), for its own time, plus 10%; each other GPU is priced
    # for its own time too, and named in the note
    usd = {o["gpu"]: o["usd"] for o in q["options"]}
    assert {"L40S", "A100-80GB", "H100"} <= set(usd) and max(o["usd_low"] for o in q["options"]) < 3.5
    assert q["gpus"] == [o["gpu"] for o in q["options"]]
    assert q["usd"] == pytest.approx(usd[q["gpus"][0]] * mb.PAD, abs=0.01)
    assert "50 steps x 16 prompts x 8 samples = 6400 answers" in q["note"]
    assert (f"Starts on {q['gpus'][0]} (no GPU chosen, fewer than two measured: the highest published peak of the "
            "GPUs that hold it") in q["note"] and "L40S $" in q["note"]


def test_a_smoke_run_prices_every_method_from_its_measured_speed(tmp_path):
    from opentrain.recipes import hardware

    spec = _rl_spec(tmp_path)
    q = mb.quote(spec, {"seconds_per_step": 12.0, "gpu": "NVIDIA L40S"})
    l40s = next(o for o in q["options"] if o["gpu"] == "L40S")
    assert l40s["minutes"] == round((12 * 50 + mb.SETUP_S["loop"] + hardware.STARTUP_MIN * 60) / 60, 1)
    assert l40s["measured"] and l40s["basis"] == "measured: smoke run 12.0 s/step on L40S" and "12.0 s/step" in q["note"]
    assert all(not o["measured"] and o["basis"].startswith("not measured: from smoke run on L40S")
               for o in q["options"] if o["gpu"] != "L40S")
    assert mb.quote(spec, {"seconds_per_step": 1.0})["usd"] < mb.quote(spec, {"seconds_per_step": 30.0})["usd"]
    rej = replace(spec, method="rejection", extra={"rounds": 2, "samples": 8, "keep": 2, "grader": {"type": "number"}})
    assert next(o for o in mb.quote(rej, {"seconds_per_step": 5.0, "gpu": "NVIDIA L40S"})["options"]
                if o["gpu"] == "L40S")["measured"]
    unknown = mb.quote(spec, {"seconds_per_step": 12.0})  # no GPU recorded: an estimate, and said so
    assert not any(o["measured"] for o in unknown["options"]) and "did not record" in unknown["options"][0]["basis"]


def test_dataset_recipe_never_cuts_rl_steps_to_fit_money(live, monkeypatch):
    """RL steps used to be cut before launch to fit what a budget had left (50 to 34, say), and the run then
    proved little. Now the quote is for the steps the recipe or the agent chose; the price is just said."""
    monkeypatch.setattr(mb.ModalBackend, "available", lambda self: (True, "ready"))
    (live.proj / "Trainfile").write_text("trainer      modal\nbase model   Qwen/Qwen3-4B\n")
    c = live.client(live.proj)
    c.post("/api/outside/call", {"name": "trainer_set", "input": {"base_model": "Qwen/Qwen3-4B"}})  # each chat picks its model
    content = "".join(json.dumps({"question": f"{_distinct(i)} {PROMPT}", "answer": f"{_distinct(1000 + i)} {ANSWER}"}) + "\n" for i in range(300))
    c.post("/api/dataset/gsm/upload", {"filename": "gsm.jsonl", "content": content})
    c.patch("/api/dataset/gsm", {"grader": {"type": "number"}})
    r = c.post("/api/outside/call", {"name": "dataset_recipe", "input": {"name": "gsm", "method": "rl"}})
    assert not r["is_error"], r["output"]
    out = json.loads(r["output"])
    assert "fitted" not in out["cost"] and "over_budget" not in out["cost"] and "fits" not in out["why"]
    assert out["extra"]["steps"] >= 20 and out["cost"]["usd"] > 0
    assert "steps x 16 prompts x 8 samples" in out["cost"]["estimate"]
    r = c.post("/api/outside/call", {"name": "dataset_recipe", "input": {"name": "gsm", "method": "rl",
                                                                         "settings": {"steps": 30}}})
    assert json.loads(r["output"])["extra"]["steps"] == 30


def _rl_project(live, monkeypatch):
    monkeypatch.setattr(mb.ModalBackend, "available", lambda self: (True, "ready"))
    (live.proj / "Trainfile").write_text("trainer      modal\nbase model   Qwen/Qwen3-4B\n")
    c = live.client(live.proj)
    c.post("/api/outside/call", {"name": "trainer_set", "input": {"base_model": "Qwen/Qwen3-4B"}})  # each chat picks its model
    content = "".join(json.dumps({"question": f"{_distinct(i)} {PROMPT}", "answer": f"{_distinct(1000 + i)} #### 72"})
                      + "\n" for i in range(300))  # nothing shared, so no held-out row overlaps training
    c.post("/api/dataset/gsm/upload", {"filename": "gsm.jsonl", "content": content})
    c.patch("/api/dataset/gsm", {"grader": {"type": "number"}})
    started: list[dict] = []

    async def job_start(ctx, epochs, lora_rank, learning_rate, method, extra, batch_size, smoke=False, **kw):
        from opentrain.kernel.tool import ToolResult

        started.append({"epochs": epochs, "lora_rank": lora_rank, "learning_rate": learning_rate, "method": method,
                        "extra": extra, "batch_size": batch_size, "defaulted": kw.get("defaulted")})
        return ToolResult("started")

    monkeypatch.setattr("opentrain.kernel.tools.train.job_start", job_start)
    return c, started


def test_dataset_train_launches_what_it_quoted_with_the_callers_settings(live, monkeypatch):
    c, started = _rl_project(live, monkeypatch)
    ask = {"name": "gsm", "method": "rl", "settings": {"samples": 24}}
    plan = json.loads(c.post("/api/outside/call", {"name": "dataset_recipe", "input": ask})["output"])
    assert plan["extra"]["samples"] == 24 and plan["cost"]["usd"] > 0 and "fitted" not in plan["cost"]
    r = c.post("/api/outside/call", {"name": "dataset_train", "input": ask})
    assert not r["is_error"], r["output"]
    (job,) = started
    assert job["extra"]["samples"] == 24 and job["extra"]["steps"] == plan["extra"]["steps"]  # one path, one answer
    assert "x 8 samples" not in plan["cost"]["estimate"] and "x 24 samples" in plan["cost"]["estimate"]


def test_dataset_train_reports_as_defaulted_only_what_neither_the_call_nor_the_design_set(live, monkeypatch):
    c, started = _rl_project(live, monkeypatch)
    r = c.post("/api/outside/call", {"name": "dataset_train", "input": {"name": "gsm", "method": "rl", "lora_rank": 64,
                                                                        "settings": {"samples": 24}}})
    assert not r["is_error"], r["output"]
    (job,) = started
    d = job["defaulted"]
    assert d is not None and "learning_rate" in d and "steps" in d  # filled from defaults: said so
    assert not {"lora_rank", "samples", "method"} & set(d)  # the call set these, so none is called a default


# ------------------------------------------------------------------ 3. masked sessions on Modal


class CharTokenizer:
    """One token per character, and a plain chat template: enough to see which characters carry a loss."""

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, **kw):
        assert all("train" not in m for m in msgs)  # the mask never reaches the template
        text = "".join(f"<{m['role']}>{m.get('content') or ''}</>" for m in msgs)
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        return {"input_ids": [ord(ch) for ch in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def test_masked_session_rows_train_on_modal_with_their_mask():
    """Coding data with default filters marks some turns ``train: false``; Modal refused such rows only after
    launch, with its estimate already counted. Now the masked turns are context, and the rest are trained."""
    from opentrain.recipes.backends.gpu_train import trace_tokens

    row = {"messages": [{"role": "user", "content": "what is my wifi password"},
                        {"role": "assistant", "content": "SKIP", "train": False},
                        {"role": "user", "content": "fix the bug"},
                        {"role": "assistant", "content": "KEEP"}]}
    sent = mb.sft_row(row)  # was: ValueError "masked session training requires trainer tinker"
    assert [m.get("train", True) for m in sent["messages"]] == [True, False, True, True]
    (ex,) = trace_tokens(CharTokenizer(), sent, 10_000)
    learned = "".join(chr(t) for t in ex["labels"] if t != -100)
    assert "KEEP" in learned and "SKIP" not in learned and "wifi" not in learned
    every = {"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a", "train": False}]}
    assert trace_tokens(CharTokenizer(), mb.sft_row(every), 100) == []  # nothing to learn: no example


def _session(n_requests: int = 6) -> dict:
    """A whole coding session: a question answered without edits (masked) and requests that edit, long enough
    to need several windows."""
    msgs = [{"role": "system", "content": "you are a coding agent"}]
    for i in range(n_requests):
        msgs.append({"role": "user", "content": f"request {i}: " + "context " * 20})
        call = {"id": f"c{i}", "type": "function", "function": {"name": "edit", "arguments": "{}"}}
        msgs.append({"role": "assistant", "content": f"T{i}", "tool_calls": [call], **({"train": False} if i == 0 else {})})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": "ok " * 10})
        msgs.append({"role": "assistant", "content": f"D{i}", **({"train": False} if i == 0 else {})})
    return {"messages": msgs, "meta": {"kind": "session", "trace": "s1"}}


def test_a_long_masked_session_trains_on_modal_in_windows(tmp_path, monkeypatch):
    """Live failure, 2026-12-10: `recipe estimate` on modal refused a coding session ("whole-session SFT with masking
    and lossless windows currently requires trainer tinker"), and the agent asked the person to switch to Tinker.
    Now OpenTrain's own loop on Modal and RunPod windows long sessions and honours masks, as Tinker does."""
    from opentrain.recipes.backends import get_backend
    from opentrain.recipes.backends.gpu_train import trace_tokens, windowed

    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-x")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-y")
    row = _session()
    data = tmp_path / "train.jsonl"
    data.write_text(json.dumps(row) + "\n")
    spec = TrainSpec(base_model="Qwen/Qwen3-4B", data=data, max_tokens=200)
    q = get_backend("modal", tmp_path).quote(spec)  # was: ValueError at the estimate
    assert q["breakdown"]["examples"] > 1 and "long sessions split into windows" in q["note"]
    assert get_backend("runpod", tmp_path).estimate(spec) > 0  # RunPod runs the same loop

    tok, logs = CharTokenizer(), []
    rendered = len(tok.apply_chat_template([{k: v for k, v in m.items() if k != "train"} for m in row["messages"]]))
    assert rendered > 1000  # far longer than one 1000-token window
    examples = windowed(tok, [mb.sft_row(row)], 1000, logs.append)
    assert len(examples) > 1 and all(len(ex["input_ids"]) <= 1000 for ex in examples)
    learned = "".join(chr(t) for ex in examples for t in ex["labels"] if t != -100)
    for i in range(1, 6):  # every trained turn once, none truncated; the masked request's turns never
        assert learned.count(f"T{i}") == 1 and learned.count(f"D{i}") == 1
    assert "T0" not in learned and "D0" not in learned and "request" not in learned
    assert "conversations -> " in logs[0]
    windows = [ex for ex in examples if "request 3" in "".join(chr(t) for t in ex["input_ids"])]
    assert windows and all("you are a coding agent" in "".join(chr(t) for t in ex["input_ids"]) for ex in examples)
    skipped: list = []
    assert trace_tokens(tok, mb.sft_row(row), 60, skipped) == [] and skipped  # one turn alone is too long: said
    windowed(tok, [mb.sft_row(row)], 60, logs.append)
    assert "in 1 session(s)); nothing was truncated" in logs[-1]


def test_trainers_that_cannot_honour_masks_refuse_at_the_estimate(tmp_path, monkeypatch):
    from opentrain.recipes.backends import get_backend

    data = tmp_path / "train.jsonl"
    data.write_text(json.dumps({"messages": [{"role": "user", "content": "u"},
                                             {"role": "assistant", "content": "a", "train": False},
                                             {"role": "user", "content": "v"}, {"role": "assistant", "content": "b"}],
                                "meta": {"kind": "session"}}) + "\n")
    with pytest.raises(ValueError, match="cannot train whole sessions"):
        get_backend("local", tmp_path).estimate(TrainSpec(base_model="Qwen/Qwen3-0.6B", data=data))
    monkeypatch.setenv("FIREWORKS_API_KEY", "fw-x")
    with pytest.raises(ValueError, match="fireworks cannot train"):
        get_backend("fireworks", tmp_path).estimate(TrainSpec(base_model="Qwen/Qwen3-8B", data=data))


def test_rl_on_agent_traces_is_refused_before_launch(tmp_path):
    data = tmp_path / "t.jsonl"
    data.write_text(json.dumps({"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"},
                                             {"role": "user", "content": "v"}, {"role": "assistant", "content": "b"}]}))
    with pytest.raises(ValueError, match="train with sft"):
        mb.quote(TrainSpec(base_model="Qwen/Qwen3-4B", data=data, method="rl", extra={"grader": {"type": "exact"}}))


# ------------------------------------------------------------------ 4. any model on the Hub


def _hub(monkeypatch, calls=None, info=None, config=None):
    info = info or {"id": "someone/Tiny-Reasoner", "pipeline_tag": "text-generation", "gated": False,
                    "safetensors": {"total": 4_022_468_096},
                    "config": {"architectures": ["Qwen3ForCausalLM"],
                               "tokenizer_config": {"chat_template": "{% if enable_thinking %}<think>{% endif %}"}}}
    config = config or {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "max_position_embeddings": 40960}

    def fetch(url, timeout=15):
        if calls is not None:
            calls.append(url)
        if "nobody/" in url:
            raise urllib.error.HTTPError(url, 404, "not found", {}, io.BytesIO())
        return config if url.endswith("config.json") else info

    monkeypatch.setattr(models, "_fetch", fetch)


def test_a_model_is_read_from_the_hub_once_and_cached(monkeypatch):
    calls: list[str] = []
    _hub(monkeypatch, calls)
    m = models.resolve("someone/Tiny-Reasoner")
    assert m == {"id": "someone/Tiny-Reasoner", "architecture": "Qwen3ForCausalLM", "model_type": "qwen3",
                 "params_b": 4.02, "vision": False, "context": 40960, "chat_template": True, "thinking": True,
                 "template_marks": ["<think>", "enable_thinking"], "gated": False, "pipeline": "text-generation",
                 "transformers_version": None, "custom_code": False, "weights_gb": None, "layers": None,
                 "kv_heads": None, "head_dim": None,
                 "template_sha": hashlib.sha256(b"{% if enable_thinking %}<think>{% endif %}").hexdigest()[:16]}
    monkeypatch.setattr(models, "_fetch", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    assert models.resolve("someone/Tiny-Reasoner") == m and len(calls) == 2  # from the cache
    # the size every recipe and GPU choice uses: from the Hub, not "8B" for a name without one
    assert models.size_b("someone/Tiny-Reasoner") == 4.02 and mb.params_b("someone/Tiny-Reasoner") == 4.02
    assert models.size_b("someone/Unseen") is None and models.size_b("Qwen/Qwen3-14B") == 14
    r = recipe("label", 100, "someone/Unseen")
    assert any("size is unknown" in b for b in r["before"])


def test_trainer_set_refuses_a_model_the_hub_does_not_have(live, monkeypatch):
    _hub(monkeypatch)
    c = live.client(live.proj)
    c.post("/api/outside/call", {"name": "trainer_set", "input": {"base_model": "Qwen/Qwen3-4B"}})  # each chat picks its model
    r = c.post("/api/outside/call", {"name": "trainer_set", "input": {"trainer": "modal", "base_model": "nobody/x-4B"}})
    assert r["is_error"] and "Hugging Face has no model 'nobody/x-4B'" in r["output"]
    assert not (live.proj / "Trainfile").exists() or "nobody" not in (live.proj / "Trainfile").read_text()
    r = c.post("/api/outside/call", {"name": "trainer_set", "input": {"trainer": "modal",
                                                                      "base_model": "someone/Tiny-Reasoner"}})
    assert not r["is_error"] and "Qwen3ForCausalLM, 4.02B, text, context 40960, chat template, thinks" in r["output"]
    monkeypatch.setattr(models, "_fetch", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    r = c.post("/api/outside/call", {"name": "trainer_set", "input": {"base_model": "someone/Other-1B"}})
    assert not r["is_error"] and "not checked: could not reach Hugging Face" in r["output"]


# ------------------------------------------------------------------ 2. the recipe ledger


def _row(**kw):
    base = {"version": "v1", "dataset": "tickets", "task_kind": "label", "method": "sft", "base_model": "Qwen/Qwen3-4B",
            "model_b": 4.0, "baseline": "base", "delta": 0.2, "ci": [0.1, 0.3], "cost_usd": 0.4, "minutes": 9,
            "recipe": {"method": "sft", "epochs": 3, "lora_rank": 16, "learning_rate": 1e-4, "seed": 0}}
    return {**base, **kw}


def test_the_ledger_keeps_the_full_recipe_in_a_machine_wide_copy(tmp_path):
    a, b = tmp_path / "a" / ".opentrain", tmp_path / "b" / ".opentrain"
    ledger.record(a, _row())
    ledger.record(b, _row(version="v7", task_kind="reason", model_b=8.0, method="rl"))
    ledger.record(a, _row(delta=0.25))  # the same version again replaces its row
    assert len(ledger.rows_of(a)) == 1 and ledger.rows_of(a)[0]["delta"] == 0.25
    found = ledger.priors("label", 3.0, "sft")  # another project, a model of similar size
    assert [r["delta"] for r in found] == [0.25] and found[0]["recipe"]["learning_rate"] == 1e-4
    assert ledger.priors("label", 14.0) == [] and ledger.priors("reason", 4.0, "rl")[0]["version"] == "v7"
    assert ledger.priors("label", 4.0, "rl") == []


def test_a_recipe_starts_from_what_past_runs_measured():
    default = recipe("label", 100, "Qwen/Qwen3-4B")
    assert default["learning_rate"] == 1e-4 and "learned" not in default and default["defaulted"]["learning_rate"] == 1e-4
    won = {"method": "sft", "epochs": 3, "lora_rank": 16, "learning_rate": 2e-4, "seed": 0}
    past = [_row(recipe=won),
            _row(version="v2", delta=0.05, ci=[-0.02, 0.12], recipe={"learning_rate": 5e-4, "lora_rank": 64})]
    r = recipe("label", 100, "Qwen/Qwen3-4B", priors=past)
    assert r["learning_rate"] == 2e-4 and r["epochs"] == 3 and r["lora_rank"] == 16  # the certain gain, not v2
    assert r["learned"].startswith("based on 2 past runs (1 with a certain gain): learning rate 0.0002")
    assert "Qwen/Qwen3-4B on tickets (+0.200, 95% interval 0.100 to 0.300, $0.40)" in r["learned"]
    assert "based on 2 past runs" in r["why"]
    assert not {"learning_rate", "lora_rank", "epochs"} & set(r["defaulted"])  # learned, not defaulted
    unsure = recipe("label", 100, "Qwen/Qwen3-4B", priors=[_row(ci=[-0.1, 0.3], recipe=won)])
    assert unsure["learning_rate"] == 1e-4 and "none gained for certain" in unsure["learned"]
    # a ladder's dev-slice row, or a comparison its rows could not decide, teaches no other project anything
    for noisy in (_row(split="dev", recipe=won), _row(decided=False, recipe=won), _row(better=False, recipe=won)):
        assert recipe("label", 100, "Qwen/Qwen3-4B", priors=[noisy])["learning_rate"] == 1e-4, noisy


def test_the_ledger_compares_with_the_gates_exact_test():
    four = ledger.paired({f"r{i}": float(i < 4) for i in range(30)}, {f"r{i}": 0.0 for i in range(30)})
    assert four["rows"] == 30 and four["p"] == 0.0625 and not four["better"] and four["ci"][0] <= 0
    assert not four["decided"]  # 30 rows cannot rule a gain in or out here
    from opentrain.evals.rule import Rule

    tie = ({f"r{i}": 1.0 for i in range(200)}, {f"r{i}": 1.0 for i in range(200)})
    flat = ledger.paired(*tie)
    assert not flat["better"] and not flat["decided"]  # no size floor: a tie cannot rule out every gain above 0
    floored = ledger.paired(*tie, rule=Rule(min_gain=0.02, gain_set=True))
    assert floored["decided"] and not floored["better"]  # the floor the person set is ruled out


def test_a_ledger_row_says_what_the_version_trained_with(tmp_path):
    from opentrain.evals.registry import Registry
    from opentrain.kernel.record import RunRecord

    state = tmp_path / ".opentrain"
    frozen = state / "data" / "runs" / "r-abc" / "train.jsonl"
    frozen.parent.mkdir(parents=True)
    frozen.write_text('{"messages": []}\n{"messages": []}\n')
    (frozen.parent / "manifest.json").write_text(json.dumps({"recipe_hash": "rh123"}))
    run = RunRecord(state).open("test", {})
    spec = TrainSpec(base_model="Qwen/Qwen3-4B", data=frozen, method="rl", lora_rank=32, learning_rate=4e-5,
                     max_tokens=4096, extra={"steps": 50, "samples": 8, "grader": {"type": "number"}})
    from dataclasses import asdict

    run.add("job", job_id="j1", backend="modal", state="launched", spec={k: str(v) for k, v in asdict(spec).items()},
            data_snapshot={"data": str(frozen), "data_sha256": "d" * 64})
    v = Registry(state).add(run_id=run.run_id, base_model="Qwen/Qwen3-4B", backend="modal", checkpoint="modal://j1")
    got = ledger.trained_with(state, v)
    assert got["trainer"] == "modal" and got["model_b"] == 4
    assert got["recipe"] == {"method": "rl", "epochs": 2, "lora_rank": 32, "learning_rate": 4e-5, "batch_size": 8,
                             "max_tokens": 4096, "steps": 50, "samples": 8, "seed": 0}
    assert got["data"] == {"sha256": "d" * 64, "rows": 2, "recipe_hash": "rh123"}


# ------------------------------------------------------------------ 5. weights you can take away


class FakeVolume:
    def __init__(self, files):
        self.files = files

    def listdir(self, prefix, recursive=False):
        return [types.SimpleNamespace(path=p, type="FileEntryType.FILE") for p in self.files if p.startswith(prefix)]

    def read_file(self, path):
        yield self.files[path]


def test_a_modal_version_exports_its_adapter(tmp_path, monkeypatch):
    from opentrain.data import export as ex
    from opentrain.evals.registry import Registry

    state = tmp_path / ".opentrain"
    v = Registry(state).add(run_id=None, base_model="Qwen/Qwen3-4B", backend="modal", checkpoint="modal://j9",
                            serving={"lora_rank": 16})
    vol = FakeVolume({"adapters/j9/adapter_config.json": b'{"r": 16}', "adapters/j9/adapter_model.safetensors": b"W",
                      "adapters/j9/checkpoints/step-5/adapter_model.safetensors": b"old", "adapters/j8/x": b"other"})
    monkeypatch.setattr(ex, "_modal_volume", lambda: vol)
    out = ex.export_weights(state, v.version, tmp_path / "out")
    folder = Path(out["folder"])
    assert sorted(p.name for p in folder.iterdir()) == ["adapter_config.json", "adapter_model.safetensors",
                                                        "opentrain.json"]
    assert (folder / "adapter_model.safetensors").read_bytes() == b"W"
    assert json.loads((folder / "opentrain.json").read_text())["base_model"] == "Qwen/Qwen3-4B"
    p = Registry(state).add_prompt("base", "be brief", base_model="Qwen/Qwen3-4B")
    with pytest.raises(ValueError, match="prompt version"):
        ex.export_weights(state, p.version, tmp_path / "out")
    t = Registry(state).add(run_id=None, base_model="Qwen/Qwen3-8B", backend="tinker", checkpoint="tinker://x")
    with pytest.raises(ValueError, match="only Modal and local adapters"):
        ex.export_weights(state, t.version, tmp_path / "out")

    pushed = []

    class HfApi:
        def create_repo(self, repo, **kw):
            pushed.append(("create", repo, kw["private"]))

        def upload_folder(self, **kw):
            pushed.append(("upload", kw["repo_id"], sorted(p.name for p in Path(kw["folder_path"]).iterdir())))

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=HfApi))
    assert ex.push_weights(folder, "me/tickets-lora") == "https://huggingface.co/me/tickets-lora"
    assert pushed[0] == ("create", "me/tickets-lora", True) and "adapter_config.json" in pushed[1][2]


def test_the_finished_job_message_names_the_weight_export(tmp_path):
    from opentrain.evals.registry import Registry
    from opentrain.kernel.jobs import weights_line

    v = Registry(tmp_path).add(run_id=None, base_model="Qwen/Qwen3-4B", backend="modal", checkpoint="modal://j9")
    line = weights_line(tmp_path, {"version": v.version})
    assert "download its LoRA adapter with `ship export` (version v1" in line


def test_frameworks_show_their_measured_runs_not_a_fixed_label(live):
    c = live.client(live.proj)
    c.post("/api/outside/call", {"name": "trainer_set", "input": {"base_model": "Qwen/Qwen3-4B"}})  # each chat picks its model
    r = c.post("/api/outside/call", {"name": "backends", "input": {}})
    rows = json.loads(r["output"])
    modal = next(x for x in rows if x["name"] == "modal")
    marked = {f["framework"]: f.get("tested") for f in modal.get("also_runs", [])}
    assert marked and all(v is None for v in marked.values())
    assert all(isinstance(f.get("measured_runs"), int) for f in [modal["runs"], *modal.get("also_runs", [])])


def test_a_smoke_run_prices_a_launch_only_for_the_same_model_batch_and_shape(tmp_path):
    from opentrain.kernel.plugs import TrainSpec
    from opentrain.kernel.tools.train import last_smoke
    from opentrain.recipes.measured import shape

    spec = TrainSpec(base_model="Qwen/Qwen3-4B", data=tmp_path / "d.jsonl", method="rl", batch_size=8,
                     extra={"steps": 40, "samples": 8})
    smoke_shape = shape(TrainSpec(**{**spec.__dict__, "extra": {"steps": 5, "samples": 8}}))  # a smoke cuts steps
    passed = {"passed": True, "seconds_per_step": 9.0, "gpu": "NVIDIA L40S"}
    ok = {"smoke": True, "state": "succeeded", "method": "rl", "base_model": "Qwen/Qwen3-4B", "batch_size": 8,
          "shape": smoke_shape, "smoke_result": passed}
    jobs = [ok, {**ok, "base_model": "Qwen/Qwen3-8B", "smoke_result": {**passed, "seconds_per_step": 1.0}},
            {**ok, "batch_size": 32, "smoke_result": {**passed, "seconds_per_step": 2.0}},
            {**ok, "state": "failed", "smoke_result": {**passed, "passed": False}}]

    class Store:
        def find(self, kind, session_id=None, newest_first=False):
            return list(reversed(jobs)) if newest_first else jobs

    ctx = types.SimpleNamespace(session_id="s", project=types.SimpleNamespace(store=Store()))
    assert last_smoke(ctx, spec) == passed  # not the newer 8B or batch-32 smoke runs
    assert last_smoke(ctx, TrainSpec(**{**spec.__dict__, "lora_rank": 64})) is None  # another shape
    assert last_smoke(ctx, TrainSpec(**{**spec.__dict__, "base_model": "Qwen/Qwen3-1.7B"})) is None
    assert last_smoke(ctx, "rl") is None  # a method name alone says too little to reuse a pace


def test_a_bookkeeping_error_after_a_paid_launch_does_not_fail_the_tool_or_invite_a_second_launch(live, monkeypatch):
    """Laxman's 6: record_credit (and the records after it) ran unguarded after the paid job started, so an
    error there made the tool fail with no job id, and the agent launched, and paid, again."""
    c, started = _rl_project(live, monkeypatch)

    async def job_start(ctx, *a, **kw):
        from opentrain.kernel.tool import ToolResult

        job = ctx.project.store.create("job", {"session_id": ctx.session_id, "kind": "train", "title": "rl",
                                               "state": "running"})
        started.append(job["id"])
        return ToolResult(f"Training job {job['id']} launched", metadata={"job_id": job["id"]})

    def broken(*a, **k):
        raise OSError("library folder is read-only")

    monkeypatch.setattr("opentrain.kernel.tools.train.job_start", job_start)
    monkeypatch.setattr("opentrain.kernel.tools.data.record_credit", broken)
    r = c.post("/api/outside/call", {"name": "dataset_train", "input": {"name": "gsm", "method": "rl"}})
    assert not r["is_error"], r["output"]
    (jid,) = started
    assert jid in r["output"] and "the recipe credit was not recorded" in r["output"]
    assert "do not launch it again" in r["output"]


def test_after_launch_logs_the_error_on_the_job_and_returns_a_note(tmp_path):
    from types import SimpleNamespace

    from opentrain.kernel.jobs import Jobs
    from opentrain.kernel.project import Project
    from opentrain.kernel.tools.train import after_launch

    p = Project(tmp_path)
    p.services["jobs"] = Jobs(p)
    job = p.store.create("job", {"session_id": "s", "kind": "train", "title": "x", "state": "running"})
    ctx = SimpleNamespace(project=p, session_id="s")
    assert after_launch(ctx, job["id"], "the plan link", lambda: None) == ""
    note = after_launch(ctx, job["id"], "the plan link", lambda: 1 / 0)
    assert "ZeroDivisionError" in note and "do not launch it again" in note
    assert any("the plan link was not recorded" in line for line in p.services["jobs"].logs(job["id"]))


def test_a_run_on_another_method_is_credited_with_what_the_agent_set_not_the_methods_defaults(live, monkeypatch):
    """A run that switched method was scored under a hash of every default it ran with, while `recipe set` had
    announced the variant by what the agent set: the announced variant stayed "not run yet"."""
    c, started = _rl_project(live, monkeypatch)
    credited = []

    async def job_start(ctx, *a, **kw):
        from opentrain.kernel.tool import ToolResult

        job = ctx.project.store.create("job", {"session_id": ctx.session_id, "kind": "train", "title": "rl",
                                               "state": "running"})
        started.append(job["id"])
        return ToolResult(f"Training job {job['id']} launched", metadata={"job_id": job["id"]})

    monkeypatch.setattr("opentrain.kernel.tools.train.job_start", job_start)
    monkeypatch.setattr("opentrain.kernel.tools.data.record_credit",
                        lambda ctx, jid, method, call=None: credited.append((method, call)))
    r = c.post("/api/outside/call", {"name": "dataset_train", "input": {"name": "gsm", "method": "rl"}})
    assert not r["is_error"], r["output"]
    assert credited == [("rl", {})]  # the method's defaults are not a change
    r = c.post("/api/outside/call", {"name": "dataset_train", "input": {"name": "gsm", "method": "rl", "lora_rank": 64}})
    assert not r["is_error"], r["output"]
    assert credited[-1] == ("rl", {"lora_rank": 64})  # what the call set is

"""The training recipes for real, on a CPU and a tiny model: every method runs end to end and saves
an adapter, and an agent trace trains on its assistant turns only.

Skipped without torch (CI installs no ML stack). To run them:
``uv run --with torch --with transformers --with peft pytest tests/test_recipes_cpu.py``
"""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from opentrain.evals.runtime.direct import SYSTEM_PROMPT, TOOLS  # noqa: E402
from opentrain.recipes.backends import gpu_train  # noqa: E402
from opentrain.recipes.backends.modal_backend import sft_row  # noqa: E402

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"


def _rows(n=6):
    return [{"prompt": [{"role": "user", "content": f"{i} + {i}?"}],
             "completion": [{"role": "assistant", "content": str(2 * i)}]} for i in range(n)]


def _spec(method):
    return {"method": method, "base_model": TINY, "lora_rank": 4, "learning_rate": 1e-3, "epochs": 1,
            "batch_size": 3, "max_tokens": 512,
            "extra": {"rounds": 1, "samples": 2, "steps": 2, "prompts_per_step": 2, "max_new_tokens": 4,
                      "teacher": TINY}}


@pytest.fixture
def ends_answers(monkeypatch):
    """The tiny random model never emits its end-of-turn token in a few tokens, so every sample would be cut off
    (and score 0): count its samples as finished where a test needs graded answers."""
    monkeypatch.setattr(gpu_train.Policy, "finished", lambda self, ids: True)


@pytest.mark.parametrize("method", gpu_train.METHODS)
def test_every_method_trains_and_saves_an_adapter(method, tmp_path, ends_answers):
    events = []
    grade = (lambda p, a, r: 1.0) if method in ("rejection", "rl") else None
    summary = gpu_train.run(_spec(method), _rows(), str(tmp_path), events.append, grade)
    assert summary["method"] == method and summary["steps"] >= 1
    assert (tmp_path / "adapter_config.json").exists()
    assert any(e["event"] == "step" for e in events)


def _trace(n):
    def call(i, name, args):
        return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}

    return {"messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"make {n}.txt"},
        {"role": "assistant", "content": "", "tool_calls": [call(1, "write_file", {"path": f"{n}.txt", "content": "x"})]},
        {"role": "tool", "tool_call_id": "c1", "content": "TOOL-OUTPUT-NOT-TRAINED"},
        {"role": "assistant", "content": "", "tool_calls": [call(2, "finish", {"summary": "done"})]}],
        "tools": TOOLS}


def test_a_trace_trains_on_every_assistant_turn_and_nothing_else(tmp_path):
    from transformers import AutoTokenizer

    row = sft_row(_trace("a"))  # what Modal and RunPod send: the trace kept whole
    assert "messages" in row
    tok = AutoTokenizer.from_pretrained(TINY)
    labelled = tok.decode([t for ex in gpu_train.trace_tokens(tok, row, 8192) for t in ex["labels"] if t != -100])
    assert "write_file" in labelled and "finish" in labelled
    assert "make a.txt" not in labelled and "TOOL-OUTPUT-NOT-TRAINED" not in labelled

    events = []
    rows = [sft_row(_trace(n)) for n in "abc"] + _rows(2)  # traces and plain pairs in one batch
    summary = gpu_train.run({**_spec("sft"), "max_tokens": 8192}, rows, str(tmp_path), events.append)
    assert summary["steps"] == 2 and (tmp_path / "adapter_config.json").exists()


def test_a_masked_turn_is_read_not_learned_and_a_long_session_is_windowed_not_cut():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TINY)
    row = {"messages": [{"role": "user", "content": "what is CONTEXT-ONLY?"},
                        {"role": "assistant", "content": "MASKED-ANSWER", "train": False},
                        {"role": "user", "content": "now fix it"},
                        {"role": "assistant", "content": "LEARNED-ANSWER"}]}
    labelled = tok.decode([t for ex in gpu_train.trace_tokens(tok, row, 8192, []) for t in ex["labels"] if t != -100])
    assert "LEARNED-ANSWER" in labelled and "MASKED-ANSWER" not in labelled

    long = {"messages": [m for i in range(40) for m in (
        {"role": "user", "content": f"step {i} " + "word " * 30},
        {"role": "assistant", "content": f"ANSWER-{i}"})]}
    full = len(tok(tok.apply_chat_template(long["messages"], tokenize=False), add_special_tokens=False)["input_ids"])
    skipped: list = []
    examples = gpu_train.trace_tokens(tok, long, full // 3, skipped)
    assert len(examples) >= 3 and not skipped
    assert all(len(ex["input_ids"]) <= full // 3 for ex in examples)
    learned = tok.decode([t for ex in examples for t in ex["labels"] if t != -100])
    # Every turn trains once: these cuts fall where the person speaks next, so none is held back as context.
    import re

    from opentrain.recipes.data.windows import split_windows

    def count(row):
        return len(tok(tok.apply_chat_template(row["messages"], tokenize=False), add_special_tokens=False)["input_ids"])

    windows = split_windows(long, full // 3, count)
    turns = [m for w in windows for m in w["messages"] if m["role"] == "assistant" and m.get("train", True)]
    assert [m["content"] for m in turns] == [f"ANSWER-{i}" for i in range(40)]  # each trains once
    assert re.findall(r"ANSWER-\d+", learned) == [m["content"] for m in turns]


def test_a_sampling_method_refuses_traces_before_loading_a_model(tmp_path):
    with pytest.raises(ValueError, match="train with sft"):
        gpu_train.run({**_spec("rl"), "base_model": "no/such-model"}, [sft_row(_trace("a"))], str(tmp_path),
                      lambda e: None, lambda p, a, r: 1.0)


def test_rl_with_a_reward_that_varies_updates_the_adapter(tmp_path, ends_answers):
    from safetensors.torch import load_file

    steps = []
    grade = lambda p, a, r: float(len(a) % 2 == 0)  # noqa: E731 - differs between samples of one group
    spec = _spec("rl")
    spec["extra"].update(samples=4, steps=3, temperature=1.5, max_new_tokens=6)
    gpu_train.run(spec, _rows(), str(tmp_path), lambda e: steps.append(e) if e["event"] == "step" else None, grade)
    assert any(not e.get("note", "").startswith("0 samples") for e in steps), "no group had signal"
    weights = load_file(str(tmp_path / "adapter_model.safetensors"))
    assert any(float(w.abs().sum()) > 0 for k, w in weights.items() if "lora_B" in k)  # B starts at zero


def test_a_trace_cut_before_its_answers_is_refused():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TINY)
    with pytest.raises(ValueError, match="max_tokens"):
        gpu_train.trace_tokens(tok, sft_row(_trace("a")), 20)


def test_sft_saves_along_the_way_keeps_the_newest_and_a_resumed_run_goes_on(tmp_path):
    from opentrain.recipes.backends import checkpoints

    spec = {**_spec("sft"), "batch_size": 1, "extra": {"checkpoint_every_steps": 2, "checkpoint_keep": 2}}
    events = []
    first = gpu_train.run(spec, _rows(6), str(tmp_path / "a"), events.append)
    saves = checkpoints.saves(str(tmp_path / "a" / "checkpoints"))
    assert first["steps"] == 6 and [n for n, _ in saves] == [4, 6]  # every 2 steps, the newest 2 kept
    assert (tmp_path / "a" / "checkpoints" / "step-4" / "optimizer.pt").exists()
    assert [e["step"] for e in events if e["event"] == "checkpoint"] == [2, 4, 6]
    # a second run told to go on from the save at step 4 trains only the 2 steps left
    resumed = gpu_train.run({**spec, "extra": {**spec["extra"], "resume_dir": saves[0][1]}}, _rows(6),
                            str(tmp_path / "b"), [].append)
    assert resumed["resumed_from"] == 4 and (tmp_path / "b" / "adapter_config.json").exists()


def test_a_run_stops_and_saves_before_its_time_limit(tmp_path, monkeypatch):
    from opentrain.recipes.backends import checkpoints

    calls = {"n": 0}

    def reached(self):  # the limit is reached after the first step
        calls["n"] += 1
        return calls["n"] > 1

    monkeypatch.setattr(checkpoints.Deadline, "reached", reached)
    summary = gpu_train.run({**_spec("sft"), "batch_size": 1}, _rows(6), str(tmp_path), [].append, time_cap_s=3600)
    assert summary["stopped_at_cap"] and summary["step"] == 1
    assert (tmp_path / "adapter_config.json").exists()  # the adapter is there, not lost
    assert checkpoints.latest(str(tmp_path / "checkpoints"))[0] == 1


def test_agent_rl_weights_each_transcript_by_its_advantage_and_starts_from_the_last_adapter(tmp_path):
    """One agent-RL step on Modal: transcripts carry their advantage (pass above the task's mean pushes up,
    fail pushes down, zero is skipped), and the step starts from the previous step's adapter."""
    from peft import get_peft_model_state_dict  # noqa: F401
    from safetensors.torch import load_file

    first, second = tmp_path / "a", tmp_path / "b"
    rows = [{**sft_row(_trace(n)), "advantage": adv} for n, adv in (("a", 0.5), ("b", -0.5), ("c", 0.0))]
    assert rows[1]["advantage"] == -0.5  # sft_row keeps it
    spec = {**_spec("sft"), "max_tokens": 8192, "batch_size": 3}
    gpu_train.run(spec, rows, str(first), lambda e: None)
    logs: list[str] = []
    gpu_train.run({**spec, "extra": {**spec["extra"], "init_dir": str(first)}}, rows, str(second),
                  lambda e: logs.append(e.get("note", "")))
    assert any("started from the adapter" in line for line in logs)
    a, b = load_file(str(first / "adapter_model.safetensors")), load_file(str(second / "adapter_model.safetensors"))
    assert any(not torch.equal(a[k], b[k]) for k in a)  # it moved on from the first adapter

    # a batch whose advantages are all zero trains nothing: the adapter is the one it started from
    zero = tmp_path / "z"
    gpu_train.run({**spec, "extra": {**spec["extra"], "init_dir": str(first)}},
                  [{**r, "advantage": 0.0} for r in rows], str(zero), lambda e: None)
    z = load_file(str(zero / "adapter_model.safetensors"))
    assert all(torch.equal(a[k], z[k]) for k in a)


def test_selective_projection_matches_full_signed_update(tmp_path):
    spec = _spec("sft")
    torch.manual_seed(123)
    policy = gpu_train.Policy(spec, str(tmp_path), print)
    batch = [{"input_ids": [1, 2, 3, 4, 5], "labels": [-100, -100, 3, -100, 5], "advantage": -0.3}]
    full = policy.masked_step(batch)
    weights = [p.detach().clone() for p in policy.params]
    torch.manual_seed(123)
    policy_keeps = policy._keeps_logits()
    assert policy_keeps  # read from the model's forward, not its name: tiny Qwen2 takes logits_to_keep
    sparse = gpu_train.Policy(spec.copy(), str(tmp_path), print)
    sparse._keep_ok = False  # the full projection, for a model whose forward does not take it
    assert sparse.masked_step(batch) == pytest.approx(full, abs=1e-5)
    for expected, actual in zip(weights, sparse.params, strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_an_agent_rl_round_goes_on_with_the_last_rounds_optimizer_state(tmp_path):
    """Each Modal agent-RL round is its own job: the second must load the first round's Adam state and step,
    or every round is a first Adam step (about lr times the sign of the gradient)."""
    from opentrain.recipes.backends import checkpoints

    first, second = tmp_path / "a", tmp_path / "b"
    rows = [{**sft_row(_trace(n)), "advantage": adv} for n, adv in (("a", 0.5), ("b", -0.5))]
    spec = {**_spec("sft"), "max_tokens": 8192}
    gpu_train.run(spec, rows, str(first), lambda e: None)
    saved = checkpoints.latest(str(first / "checkpoints"))
    assert saved and saved[0] == 1 and (first / "checkpoints" / "step-1" / "optimizer.pt").exists()
    one = torch.load(first / "checkpoints" / "step-1" / "optimizer.pt")
    assert one["state"] and all(int(v["step"]) == 1 for v in one["state"].values())

    logs: list[str] = []
    gpu_train.run({**spec, "extra": {**spec["extra"], "init_dir": str(first)}}, rows, str(second),
                  lambda e: logs.append(e.get("note", "")))
    assert any("with its optimizer state (step 1)" in line for line in logs), logs
    two = torch.load(second / "checkpoints" / "step-2" / "optimizer.pt")
    assert all(int(v["step"]) == 2 for v in two["state"].values())  # Adam's own count went on: 1, then 2
    k = next(iter(one["state"]))
    assert not torch.equal(one["state"][k]["exp_avg_sq"], two["state"][k]["exp_avg_sq"])
    assert not (second / "optimizer.pt").exists()  # the served adapter folder stays the PEFT files


def test_agent_rl_loss_is_the_token_mean_over_the_update(tmp_path):
    """Every trained token counts the same, whichever transcript or window it is in (as on Tinker)."""
    pol = gpu_train.Policy(_spec("sft"), str(tmp_path), print)
    short = {"input_ids": [1, 2, 3], "labels": [-100, 2, 3], "advantage": 1.0, "group": "a"}
    long_a = {"input_ids": [1, 2, 3, 4, 5, 6], "labels": [-100, 2, 3, 4, 5, 6], "advantage": 1.0, "group": "b"}
    long_b = {"input_ids": [1, 7, 8, 9], "labels": [-100, -100, 8, 9], "advantage": 1.0, "group": "b"}
    batch = [short, long_a, long_b]

    def ce(ex):
        ids = torch.tensor([ex["input_ids"]])
        labels = torch.tensor(ex["labels"][1:])
        keep = (labels != -100).nonzero()[:, 0]
        with torch.no_grad():
            logits = pol.model(input_ids=ids).logits[0, :-1][keep].float()
        return float(torch.nn.functional.cross_entropy(logits, labels[keep], reduction="sum")), len(keep)

    (s0, n0), (s1, n1), (s2, n2) = (ce(ex) for ex in batch)
    expected = (s0 + s1 + s2) / (n0 + n1 + n2)
    assert pol.masked_step(batch) == pytest.approx(expected, rel=1e-4)


def test_a_sample_cut_off_by_max_new_tokens_scores_zero_on_the_real_policy(tmp_path):
    """Without an end-of-turn token in its budget, the tiny model's every answer is cut off: scored 0 whatever the
    grader says, and the step log says so."""
    steps = []
    gpu_train.run(_spec("rl"), _rows(), str(tmp_path), lambda e: steps.append(e) if e["event"] == "step" else None,
                  lambda p, a, r: 1.0)
    assert steps and all(e["cut_off"] == 1.0 and e["reward"] == 0 for e in steps)
    assert "100% of answers were cut off at max_new_tokens (4)" in steps[0]["note"]


def test_fixed_distillation_moves_the_student_toward_another_teacher(tmp_path, monkeypatch):
    """A teacher that is not the student: the gap between them on the student's own answers falls."""
    real = gpu_train.load_lm

    def load(model_id, dtype):  # both say one of eight tokens; the teacher prefers every other one
        m = real(TINY, dtype)
        torch.manual_seed(1)
        with torch.no_grad():
            m.lm_head.weight = torch.nn.Parameter(m.lm_head.weight.clone())
            m.lm_head.weight[100:108] = torch.randn(8, m.lm_head.weight.shape[1])
            bias = torch.zeros(m.lm_head.weight.shape[0])
            bias[100:108] = 25.0
            if model_id == "teacher":
                bias[100:108] += torch.tensor([2.0, -2.0] * 4)
            m.lm_head.bias = torch.nn.Parameter(bias)
        return m

    monkeypatch.setattr(gpu_train, "load_lm", load)
    tok = gpu_train.load_tokenizer(TINY)
    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: tok)
    spec = {**_spec("opd"), "learning_rate": 1e-2, "lora_rank": 8}
    spec["extra"] = {"teacher": "teacher", "steps": 16, "prompts_per_step": 6, "samples": 4, "max_new_tokens": 8,
                     "stop_on_collapse": 0}
    events = []
    out = gpu_train.run(spec, _rows(), str(tmp_path / "a"), events.append)
    gaps = [e["gap"] for e in events if e["event"] == "step"]
    assert sum(gaps[-4:]) < 0.5 * sum(gaps[:4]), gaps
    assert out["match"]["kl"] > 0.5 and (tmp_path / "a" / gpu_train.ROLLOUTS_FILE).is_file()

    # another run trains on the same scored answers: no teacher is loaded, and another teacher's are refused
    monkeypatch.setattr(gpu_train.Policy, "load_teacher", lambda *a: pytest.fail("scored again"))
    spec["extra"] |= {"rollouts_from": "a", "rollouts_dir": str(tmp_path / "a"), "steps": 2}
    assert gpu_train.run(spec, _rows(), str(tmp_path / "b"), events.append)["steps"] == 2
    assert (tmp_path / "b" / gpu_train.ROLLOUTS_FILE).is_file()  # its own copy, for its restart or the next run
    spec["extra"]["max_new_tokens"] = 9
    with pytest.raises(ValueError, match="max_new_tokens .8, here 9"):
        gpu_train.run(spec, _rows(), str(tmp_path / "c"), events.append)


def test_two_end_tokens_count_as_one_end_and_go_back_restores_the_adapter(tmp_path):
    pol = gpu_train.Policy(_spec("opd"), str(tmp_path), lambda n: None)
    eos = pol.tok.eos_token_id
    other = next(i for i in range(50) if i not in pol._stops())
    seqs = [([5, 6, 7], [8, eos]), ([5], [8])]
    plain = pol.no_grad_logprobs(pol.model, seqs)
    both = pol.no_grad_logprobs(pol.model, seqs, {eos, other})
    alone = pol.no_grad_logprobs(pol.model, [([5, 6, 7], [8, other])])
    assert both[0][0] == plain[0][0] and [len(x) for x in both] == [2, 1]
    assert float(both[0][1].exp()) == pytest.approx(float(plain[0][1].exp() + alone[0][1].exp()), rel=1e-3)
    pol.hold()
    before = pol.token_logprobs(seqs)
    pol.step(seqs, [1.0, 1.0])
    assert pol.token_logprobs(seqs) != before
    assert pol.go_back() == 0 and pol.token_logprobs(seqs) == before


def test_running_out_of_memory_halves_the_micro_batch_and_takes_the_same_step(tmp_path, monkeypatch):
    seqs, advs = [([5, 6], [7, 8 + i]) for i in range(6)], [1.0, [0.5, -1.0], 1.0, 2.0, 1.0, 1.0]
    whole = gpu_train.Policy(_spec("opd"), str(tmp_path / "a"), lambda n: None)
    want_lp, _ = whole.token_logprobs(seqs), whole.step(seqs, advs)
    said = []
    small = gpu_train.Policy(_spec("opd"), str(tmp_path / "b"), said.append)
    real = small.logprobs

    def tight(model, some, grad, ends=None):
        if len(some) > 2:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return real(model, some, grad, ends)

    monkeypatch.setattr(small, "logprobs", tight)
    small.step(seqs, advs)
    assert small.s["micro_batch"] <= 2 and any("do not fit in memory" in n for n in said)
    for a, b in zip(whole.params, small.params):
        assert torch.allclose(a, b, atol=1e-5)
    assert len(small.token_logprobs(seqs)) == len(want_lp)


def test_stopped_before_the_first_step_there_is_no_adapter(tmp_path):
    with pytest.raises(gpu_train.algorithm.NothingKept, match="nothing was trained"):
        gpu_train.run(_spec("opd"), _rows(), str(tmp_path), lambda e: None, should_stop=lambda: True)

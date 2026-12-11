"""SFT on Modal, 2026-12-11 run: windowing ran on the paid H100 for 7.7 minutes, the trainer had no held-out signal,
and the speed knobs (Liger, gradient checkpointing, device batch) were not in the log. Now the windows are built on a
CPU container and cached on the volume, held-out rows give a loss per epoch and never train, and the knobs are
explicit, pure and logged."""

from __future__ import annotations

import contextlib
import json
import re
import sys
import types
from pathlib import Path

import pytest

from opentrain.kernel.plugs import TrainSpec
from opentrain.recipes.backends import JobStore, gpu_train, modal_backend
from opentrain.recipes.data.windows import split_windows

APP = (Path(modal_backend.__file__).with_name("opentrain_modal.py")).read_text()


# ------------------------------------------------------------------ windowing: the same examples, faster


class ChatMLTok:
    """A ChatML tokenizer in miniature: ``<|im_start|>`` and ``<|im_end|>`` are atomic special tokens, words and
    punctuation are tokens, and the template renders the last assistant turn with an empty think block, as
    Qwen3.5's does (so no turn's own render is a prefix of the whole: the ChatML path). ``stable`` renders every
    turn the same (the stable path)."""

    SPECIAL = ("<|im_start|>", "<|im_end|>")

    def __init__(self, stable: bool = False):
        self.stable = stable
        self.chars = 0  # characters tokenized, over every call
        self.added_tokens_decoder = {i: types.SimpleNamespace(content=c, special=True, lstrip=False, rstrip=False,
                                                              single_word=False) for i, c in enumerate(self.SPECIAL)}

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, tools=None, **kw):
        assert all("train" not in m for m in msgs)
        out = f"<|im_start|>system\ntools: {json.dumps(tools)}<|im_end|>\n" if tools else ""
        for i, m in enumerate(msgs):
            body = m.get("content") or ""
            if m["role"] == "assistant" and i == len(msgs) - 1 and not self.stable:
                body = "<think>\n\n</think>\n\n" + body
            body += "".join(f"<tool_call>{c['function']['name']}</tool_call>" for c in m.get("tool_calls") or [])
            out += f"<|im_start|>{m['role']}\n{body}<|im_end|>\n"
        return out + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        self.chars += len(text)
        ids, offsets = [], []
        for m in re.finditer(r"<\|im_start\|>|<\|im_end\|>|\w+|\s+|[^\w\s]", text):
            ids.append(sum(map(ord, m.group())) % 50_000)
            offsets.append((m.start(), m.end()))
        return {"input_ids": ids, "offset_mapping": offsets}


class CrossTok(ChatMLTok):
    """Claims an atomic ``<|im_start|>`` but counts across it (two characters a token over the whole text): the
    per-message count is wrong for it, and the one check against a whole tokenization must catch that."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        n = (len(text) + 1) // 2
        return {"input_ids": [ord(text[2 * i]) for i in range(n)], "offset_mapping": [(2 * i, 2 * i + 2)
                                                                                       for i in range(n)]}


def _reference(tok, row, max_tokens, skipped=None):
    """``trace_tokens`` as it was before 2026-12-11 (whole renders counted whole, every turn rendered alone)."""
    msgs = row.get("messages") or [*row["prompt"], *row["completion"]]
    kw = {"tools": row["tools"]} if row.get("tools") else {}

    def count(r):
        text = tok.apply_chat_template(gpu_train._unmasked(r["messages"]), tokenize=False, **kw)
        return len(tok(text, add_special_tokens=False)["input_ids"])

    def window_tokens(msgs):
        trained = [m.get("train", True) is not False for m in msgs]
        msgs = gpu_train._unmasked(msgs)

        def encode(text, spans):
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            ids = list(enc["input_ids"])
            labels = [t if any(a <= s < b for a, b in spans) else -100 for t, (s, _) in zip(ids, enc["offset_mapping"])]
            return {"input_ids": ids[:max_tokens], "labels": labels[:max_tokens]}

        full = tok.apply_chat_template(msgs, tokenize=False, **kw)
        turns, stable = [], True
        for i, m in enumerate(msgs):
            if m.get("role") != "assistant":
                continue
            before = tok.apply_chat_template(msgs[:i], tokenize=False, add_generation_prompt=True, **kw)
            through = tok.apply_chat_template(msgs[: i + 1], tokenize=False, **kw)
            stable = stable and full.startswith(through)
            if trained[i]:
                turns.append((before, through))
        if not turns:
            return []
        spans = None if stable else gpu_train.chatml_spans(full, msgs, trained)
        if stable:
            out = [encode(full, [(len(b), len(t)) for b, t in turns])]
        elif spans is not None:
            out = [encode(full, spans)]
        else:
            out = [encode(t, [(len(b), len(t))]) for b, t in turns]
        return [ex for ex in out if any(x != -100 for x in ex["labels"][1:])]

    whole = {**row, "messages": msgs}
    out = []
    for w in [whole] if count(whole) <= max_tokens else split_windows(whole, max_tokens, count, skipped):
        out += window_tokens(w["messages"])
    return out


def _conversation(n: int, seed: int, tools: bool = False) -> dict:
    msgs = [{"role": "system", "content": "you are a coding agent, be brief"}]
    for i in range(n):
        msgs.append({"role": "user", "content": f"request {seed}.{i}: " + "fix the parser please " * (1 + i % 3)})
        call = {"id": f"c{i}", "type": "function", "function": {"name": "edit", "arguments": {"path": "a.py"}}}
        msgs.append({"role": "assistant", "content": f"looking {i}", "tool_calls": [call],
                     **({"train": False} if (i + seed) % 4 == 0 else {})})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": "ok, edited " * (2 + (i * seed) % 5)})
        msgs.append({"role": "assistant", "content": f"done {i}: the parser handles nested lists now"})
    return {"messages": msgs, **({"tools": [{"type": "function", "function": {"name": "edit"}}]} if tools else {})}


@pytest.mark.parametrize("stable", [False, True])
def test_windowing_gives_the_same_examples_as_before(stable):
    rows = [_conversation(n, seed, tools=seed % 2 == 0) for seed, n in enumerate((1, 3, 8, 15, 30))]
    rows.append({"prompt": [{"role": "user", "content": "hi"}], "completion": [{"role": "assistant", "content": "yo"}]})
    for max_tokens in (60, 150, 400, 100_000):
        tok = ChatMLTok(stable)
        for r in rows:
            got_skipped, want_skipped = [], []
            got = gpu_train.trace_tokens(tok, r, max_tokens, got_skipped)
            want = _reference(ChatMLTok(stable), r, max_tokens, want_skipped)
            assert got == want and got_skipped == want_skipped


def test_counting_per_message_tokenizes_each_message_once():
    row = _conversation(30, 1)
    tok, ref = ChatMLTok(), ChatMLTok()
    assert gpu_train.trace_tokens(tok, row, 150) == _reference(ref, row, 150)
    assert tok.chars * 2 < ref.chars  # the windows' searches reuse each message's count


def test_a_tokenizer_that_counts_across_messages_is_counted_whole():
    rows = [_conversation(n, seed) for seed, n in enumerate((4, 12, 25))]
    tok = CrossTok()
    for r in rows:
        assert gpu_train.trace_tokens(tok, r, 200, []) == _reference(CrossTok(), r, 200, [])
    assert gpu_train._proof(tok) is False


def test_labels_are_the_tokens_inside_any_span():
    ids, offsets = list(range(10)), [(i, i + 1) for i in range(10)]
    spans = [(5, 7), (2, 3), (6, 9), (4, 4)]
    want = [t if any(a <= s < b for a, b in spans) else -100 for t, (s, _) in zip(ids, offsets)]
    assert gpu_train._labelled(ids, offsets, spans) == want


def test_windowing_matches_on_the_real_qwen_tokenizer():
    """Old and new on Qwen3.5-4B's own tokenizer and template, when it is on this machine (the HF cache)."""
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B", local_files_only=True)
    except Exception:  # noqa: BLE001 - not downloaded here
        pytest.skip("Qwen/Qwen3.5-4B tokenizer not in the HF cache")
    for seed, n in enumerate((2, 10, 40)):
        r = modal_backend.sft_row({**_conversation(n, seed, tools=True), "meta": {"kind": "session"}})
        assert gpu_train.trace_tokens(tok, r, 512, []) == _reference(tok, r, 512, [])


# ------------------------------------------------------------------ held-out rows: a loss per epoch, never trained


def _trace(text: str, split: str | None = None) -> dict:
    return {"messages": [{"role": "user", "content": f"u {text}"}, {"role": "assistant", "content": f"a {text}"},
                         {"role": "user", "content": "more"}, {"role": "assistant", "content": f"b {text}"}],
            "meta": {"kind": "session", "trace": text, **({"split": split} if split else {})}}


def test_heldout_rows_reach_the_trainer_marked_and_never_train():
    rows = [modal_backend.sft_row(_trace("t1")), modal_backend.sft_row(_trace("h1", "heldout")),
            modal_backend.sft_row(_trace("t2", "train"))]
    assert "meta" not in rows[0] and rows[1]["meta"] == {"split": "heldout"} and "meta" not in rows[2]
    single = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
              "meta": {"split": "heldout"}}
    assert modal_backend.sft_row(single)["meta"] == {"split": "heldout"}  # prompt-completion rows keep it too
    train, held = gpu_train.split_heldout(rows)
    assert [r["messages"][1]["content"] for r in train] == ["a t1", "a t2"]
    assert [r["messages"][1]["content"] for r in held] == ["a h1"] and all("meta" not in r for r in train + held)
    tok, notes = ChatMLTok(), []
    train_ex, held_ex = gpu_train.prepare_windows(tok, rows, 1000, notes.append)
    learned = " ".join(" ".join(str(t) for t in ex["labels"] if t != -100) for ex in train_ex)
    assert len(train_ex) == 2 and len(held_ex) == 1
    assert held_ex == gpu_train.trace_tokens(tok, held[0], 1000)
    assert str(sum(map(ord, "h1")) % 50_000) not in learned  # the held-out answer's tokens are not labelled in training
    assert notes[0].startswith("2 conversations") and notes[1].startswith("held out: 1 conversations")
    with pytest.raises(ValueError, match="all 1 rows are held out"):
        gpu_train.split_heldout([rows[1]])


def test_without_heldout_rows_nothing_changes():
    rows = [modal_backend.sft_row(_trace("t1"))]
    train, held = gpu_train.split_heldout(rows)
    assert train == rows and held == []
    kw = gpu_train.sft_config_kwargs({"epochs": 2, "batch_size": 8, "learning_rate": 1e-4, "max_tokens": 16384},
                                     "/out", 2, heldout=False)
    assert "eval_strategy" not in kw and "per_device_eval_batch_size" not in kw


def test_own_sft_measures_the_heldout_loss_each_epoch_and_never_trains_on_it():
    trained, measured, events = [], [], []

    class Pol:
        spec = {"epochs": 2, "batch_size": 2, "learning_rate": 1e-4}

        def stop(self):
            return False

        def set_lr(self, lr):
            pass

        def masked_step(self, batch):
            trained.extend(batch)
            return 1.0

        def heldout_loss(self, items):
            measured.append(items)
            return 0.5 + len(measured)

    import random

    items = [{"trace": {"input_ids": [i], "labels": [i]}} for i in range(4)]
    held = [{"trace": {"input_ids": [99], "labels": [99]}}]
    out = gpu_train._sft(Pol(), items, {}, events.append, None, random.Random(0), 0.0, held=held)
    assert {"input_ids": [99], "labels": [99]} not in trained and len(trained) == 8
    assert measured == [held, held] and out["heldout_losses"] == [{"epoch": 1, "loss": 1.5}, {"epoch": 2, "loss": 2.5}]
    notes = [e["note"] for e in events if e["event"] == "log"]
    assert notes == ["epoch 1 held-out loss 1.5000", "epoch 2 held-out loss 2.5000"]
    assert "heldout_losses" not in gpu_train._sft(Pol(), items, {}, events.append, None, random.Random(0), 0.0)


def test_the_modal_trainer_routes_heldout_rows_to_eval_and_reports_each_epoch():
    assert "eval_dataset=held" in APP and '"eval_loss" in logs' in APP and "gpu_train.heldout_note" in APP
    assert "gpu_train.split_heldout(rows)" in APP and "gpu_train.prepare_windows(" in APP


def test_heldout_losses_reach_the_job_log_and_json(monkeypatch, tmp_path):
    events = [{"event": "started", "gpu": "NVIDIA H100 80GB HBM3", "versions": {},
               "sft": {"liger": True, "gradient_checkpointing": True, "device_batch": 1, "windows": "precomputed on CPU"}},
              {"event": "step", "step": 1, "total": 2, "loss": 0.9, "seconds": 1},
              {"event": "log", "note": "epoch 1 held-out loss 1.2345", "epoch": 1, "heldout_loss": 1.2345},
              {"event": "step", "step": 2, "total": 2, "loss": 0.8, "seconds": 2},
              {"event": "log", "note": "epoch 2 held-out loss 1.1000", "epoch": 2, "heldout_loss": 1.1},
              {"event": "done", "adapter": "/vol/adapters/j", "seconds": 3}]
    store, sent, prepared = _fake_modal(monkeypatch, tmp_path, events, rows=[{"messages": [
        {"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}])
    modal_backend.run(store, store.load("j"))
    job, log = store.load("j"), store.log_path("j").read_text()
    assert job["heldout_loss"] == 1.1 and job["heldout_losses"] == [{"epoch": 1, "loss": 1.2345},
                                                                    {"epoch": 2, "loss": 1.1}]
    assert "epoch 1 held-out loss 1.2345" in log and "epoch 2 held-out loss 1.1000" in log
    assert "sft: liger on, gradient checkpointing on, device batch 1, windows precomputed on CPU" in log


# ------------------------------------------------------------------ the trainer's knobs


SPEC = {"epochs": 2, "batch_size": 8, "learning_rate": 1e-4, "max_tokens": 16384}


def test_sft_config_turns_liger_and_checkpointing_on_by_default():
    kw = gpu_train.sft_config_kwargs(SPEC, "/vol/adapters/j/checkpoints", 3, heldout=True)
    assert kw["use_liger_kernel"] is True and kw["liger_kernel_config"] == {"fused_linear_cross_entropy": False}
    assert kw["gradient_checkpointing"] is True
    assert kw["per_device_train_batch_size"] == 1 and kw["gradient_accumulation_steps"] == 8
    assert kw["eval_strategy"] == "epoch" and kw["per_device_eval_batch_size"] == 1
    assert kw["num_train_epochs"] == 2 and kw["max_length"] == 16384 and kw["save_total_limit"] == 3


@pytest.mark.parametrize("off", [False, "off", "false", "0", "no"])
def test_each_knob_turns_off(off):
    kw = gpu_train.sft_config_kwargs({**SPEC, "extra": {"liger": off, "gradient_checkpointing": off,
                                                        "device_batch": 2}}, "/o", 2, heldout=False)
    assert kw["use_liger_kernel"] is False and "liger_kernel_config" not in kw
    assert kw["gradient_checkpointing"] is False
    assert kw["per_device_train_batch_size"] == 2 and kw["gradient_accumulation_steps"] == 4


def test_liger_is_off_when_it_is_not_installed():
    assert gpu_train.sft_config_kwargs(SPEC, "/o", 2, heldout=False, liger_installed=False)["use_liger_kernel"] is False
    assert gpu_train.sft_options(SPEC, liger_installed=False)["liger"] is False


def test_the_image_installs_liger_and_the_trainer_uses_the_pure_config():
    assert '"liger-kernel==0.8.6"' in APP
    assert "SFTConfig(**gpu_train.sft_config_kwargs(" in APP and '"sft": {**opts' in APP


# ------------------------------------------------------------------ windows built off the GPU, once


def _fake_modal(monkeypatch, tmp_path, events, rows, cached: dict | None = None):
    sent: list = []
    prepared: list = []

    class Dict(dict):
        @staticmethod
        def from_name(name, create_if_missing=False):
            return Dict()

    def remote_gen(jid, spec, payload):
        sent.append((spec, payload))
        yield from events

    def prepare(key, spec, payload):
        prepared.append((key, payload))
        return {"key": key, "train": 3, "heldout": 1, "tokens": 1234, "seconds": 1.5, "cached": False,
                "notes": ["2 conversations -> 3 training examples"]}

    app = types.SimpleNamespace(app_id="ap-test", run=lambda detach=False: contextlib.nullcontext())
    mod = types.SimpleNamespace(app=app, train=types.SimpleNamespace(remote_gen=remote_gen),
                                train_loop=types.SimpleNamespace(remote_gen=remote_gen),
                                prepare=types.SimpleNamespace(remote=prepare))
    monkeypatch.setitem(sys.modules, "modal", types.SimpleNamespace(Dict=Dict, enable_output=contextlib.nullcontext))
    monkeypatch.setattr(modal_backend, "load_app", lambda **env: mod)
    monkeypatch.setattr(modal_backend, "stop_app", lambda a: (True, "stopped"))
    monkeypatch.setattr(modal_backend, "volume_file",
                        lambda path: json.dumps(cached).encode() if cached else None)
    monkeypatch.setattr("opentrain.serve.gpus.remember", lambda *a, **k: None)
    data = tmp_path / "d.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    store = JobStore(tmp_path)
    job = store.new("modal", TrainSpec(base_model="Qwen/Qwen3.5-4B", data=data))
    job["job_id"] = "j"
    store.save(job)
    return store, sent, prepared


DONE = [{"event": "started", "gpu": "NVIDIA H100 80GB HBM3", "versions": {}},
        {"event": "done", "adapter": "/vol/adapters/j", "seconds": 3}]


def test_traces_are_windowed_on_cpu_and_the_gpu_gets_only_the_key(monkeypatch, tmp_path):
    rows = [_trace("t1"), _trace("h1", "heldout")]
    store, sent, prepared = _fake_modal(monkeypatch, tmp_path, DONE, rows)
    modal_backend.run(store, store.load("j"))
    (key, payload), = prepared
    assert [r.get("meta") for r in payload] == [None, {"split": "heldout"}]  # the split travels; the rest stays here
    (spec, gpu_rows), = sent
    assert spec["windows"] == key and gpu_rows == []  # the rows are not uploaded twice
    log = store.log_path("j").read_text()
    assert "on a CPU container, before the GPU starts" in log and "3 training examples, 1 held out" in log
    assert store.load("j")["state"] == "succeeded"


def test_the_same_data_is_never_windowed_twice(monkeypatch, tmp_path):
    rows = [_trace("t1")]
    store, sent, prepared = _fake_modal(monkeypatch, tmp_path, DONE, rows,
                                        cached={"train": 3, "heldout": 0, "notes": []})
    modal_backend.run(store, store.load("j"))
    assert prepared == [] and sent[0][0]["windows"] and sent[0][1] == []
    assert "not tokenized again" in store.log_path("j").read_text()


def test_the_cache_key_follows_the_rows_the_tokenizer_and_max_tokens():
    rows = [modal_backend.sft_row(_trace("t1"))]
    spec = TrainSpec(base_model="Qwen/Qwen3.5-4B", data=Path("x"), max_tokens=16384)
    key = modal_backend.windows_key(rows, spec)
    assert key == modal_backend.windows_key([dict(r) for r in rows], spec)
    assert key != modal_backend.windows_key([modal_backend.sft_row(_trace("t2"))], spec)
    assert key != modal_backend.windows_key(rows, TrainSpec(base_model="Qwen/Qwen3-4B", data=Path("x"), max_tokens=16384))
    assert key != modal_backend.windows_key(rows, TrainSpec(base_model="Qwen/Qwen3.5-4B", data=Path("x"), max_tokens=8192))


def test_prompt_completion_rows_skip_the_cpu_step(monkeypatch, tmp_path):
    rows = [{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}]
    store, sent, prepared = _fake_modal(monkeypatch, tmp_path, DONE, rows)
    modal_backend.run(store, store.load("j"))
    assert prepared == [] and "windows" not in sent[0][0] and len(sent[0][1]) == 1


def test_a_failed_windowing_ends_the_job_before_any_gpu(monkeypatch, tmp_path):
    store, sent, prepared = _fake_modal(monkeypatch, tmp_path, DONE, [_trace("t1")])
    mod = modal_backend.load_app()
    mod.prepare = types.SimpleNamespace(remote=lambda *a: (_ for _ in ()).throw(ValueError("bad turn")))
    with pytest.raises(modal_backend.ModalError, match="tokenizing the training data failed: ValueError: bad turn"):
        modal_backend.run(store, store.load("j"))
    assert sent == []


def test_the_prepare_function_runs_on_cpu_and_keeps_its_windows_on_the_volume():
    fn = APP[APP.index("def prepare("):APP.index("# Rejection sampling")]
    head = APP[APP.rindex("@app.function(", 0, APP.index("def prepare(")):APP.index("def prepare(")]
    assert "gpu=" not in head and "volumes=mounts" in head
    assert "done.json" in fn and "vol.commit()" in fn and "save_to_disk" in fn
    assert 'spec.get("windows")' in APP and "load_from_disk" in APP


# ------------------------------------------------------------------ the estimate


def test_the_estimate_trains_only_non_heldout_rows_and_counts_their_eval(tmp_path):
    rows = [_trace(f"t{i}") for i in range(8)] + [_trace("h", "heldout"), _trace("h2", "heldout")]
    spec = TrainSpec(base_model="Qwen/Qwen3.5-4B", data=tmp_path / "x", epochs=2, batch_size=8)
    b = modal_backend.breakdown(spec, rows)
    alone = modal_backend.breakdown(spec, rows[:8])
    assert b["examples"] == alone["examples"] == 8 and b["trained_tokens"] == alone["trained_tokens"]
    assert b["heldout_rows"] == 2 and b["eval_s"] > 0
    assert modal_backend.gpu_seconds(spec, rows) == pytest.approx(modal_backend.gpu_seconds(spec, rows[:8]) + b["eval_s"])
    assert "eval_s" not in alone


def test_own_sft_on_cpu_reports_a_heldout_loss_per_epoch(tmp_path):
    """The real loop (tiny model, CPU): held-out rows give one loss per epoch and are never batched for training."""
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    tiny = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
    try:
        transformers.AutoTokenizer.from_pretrained(tiny)
    except Exception:  # noqa: BLE001 - not downloaded here
        pytest.skip(f"{tiny} not available")
    rows = [{"prompt": [{"role": "user", "content": f"{i} + {i}?"}],
             "completion": [{"role": "assistant", "content": str(2 * i)}]} for i in range(6)]
    rows += [{**r, "meta": {"split": "heldout"}} for r in rows[:2]]
    spec = {"method": "sft", "base_model": tiny, "lora_rank": 4, "learning_rate": 1e-3, "epochs": 2,
            "batch_size": 3, "max_tokens": 512, "extra": {}}
    events: list = []
    summary = gpu_train.run(spec, rows, str(tmp_path), events.append)
    assert summary["steps"] == 4  # 6 training rows, batch 3, 2 epochs: the 2 held-out rows are not batched
    held = [e for e in events if "heldout_loss" in e]
    assert [e["epoch"] for e in held] == [1, 2] and all(e["heldout_loss"] > 0 for e in held)
    assert held[0]["note"].startswith("epoch 1 held-out loss ")

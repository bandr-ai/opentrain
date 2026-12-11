"""The four training recipes, run on one GPU (Modal, RunPod) or a CPU (tests): SFT, rejection
sampling, on-policy distillation and RL.

This file is shipped to the GPU as it stands, with ``algorithm.py``, ``checkpoints.py``, ``windows.py`` and
``graders.py`` next to it, so it imports only the standard library and those at the top; torch, transformers and peft are imported inside, and vLLM only when it
is installed (it samples ~10x faster than ``generate``; without it, sampling falls back to
transformers, which is what the CPU tests use).

``run(spec, rows, out_dir, emit)`` trains a LoRA adapter and saves it to ``out_dir``, with resumable saves
under ``out_dir/checkpoints`` along the way (``checkpoints``). ``rows`` are
``{"prompt": [messages], "completion": [{"role": "assistant", "content": reference}]}``. ``emit``
receives ``{"event": "step", "step", "total", "loss", "reward"?, "seconds", "note"?}`` dicts.

``Policy`` here is the vLLM + PEFT policy: it trains SFT itself and hands rejection, OPD and RL to
``algorithm``, which runs the same math on every policy (Tinker's too). The methods
(``spec["method"]``), all on one LoRA adapter, one optimizer:

* ``sft``: cross-entropy on the reference answers (the completion tokens only).
* ``rejection`` (rejection-sampling fine-tuning, a.k.a. RFT / STaR): each round, sample ``k`` answers
  per prompt from the current model, grade them, keep the correct ones (at most 2 distinct per
  prompt) and fine-tune on those. The model learns from its own correct reasoning, not a reference's.
* ``opd`` (on-policy distillation): the student samples, a frozen teacher of the same tokenizer
  scores every sampled token, and the student is pushed toward the teacher on its own outputs:
  per-token advantage ``teacher_logprob - student_logprob`` (sampled reverse KL), as in
  Agarwal et al. 2024 (GKD) and Thinking Machines' "On-Policy Distillation" (2025).
* ``rl`` (GRPO): per prompt a group of ``k`` samples, reward from the grader, advantage = reward minus
  the group mean (no std division, Dr. GRPO, Liu et al. 2025), token-mean loss (DAPO, Yu et al. 2025),
  one optimizer step per batch, so the update is on-policy and needs no ratio clipping.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import tempfile
import time
from collections.abc import Callable
from typing import Any

try:  # the package (opentrain.recipes.backends), or loose files next to each other on a GPU
    from opentrain.recipes.backends import algorithm, checkpoints
    from opentrain.recipes.data.windows import split_windows
except ImportError:
    import algorithm
    import checkpoints
    from windows import split_windows

# The method constants and the sampling recipes live in ``algorithm``; these names stay importable here.
METHODS, DEFAULTS, settings = algorithm.METHODS, algorithm.DEFAULTS, algorithm.settings
THINK_END, final_answer, cosine = algorithm.THINK_END, algorithm.final_answer, algorithm.cosine


# ---------------------------------------------------------------------------- shared pieces


def render(tokenizer, messages: list[dict[str, Any]], *, generation: bool, thinking: bool = False) -> list[int]:
    """Chat-template token ids. By default ``enable_thinking=False``: answers are trained and served without
    a thinking block. ``thinking`` (the recipe's ``extra.thinking``) keeps it, for a reasoning model whose
    reasoning is what gets sampled and trained (to reason shorter, say). Templates that do not know the
    flag ignore it."""
    out = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=generation,
                                        enable_thinking=thinking)
    if isinstance(out, dict) or hasattr(out, "input_ids"):  # transformers 5 may return a BatchEncoding
        out = out["input_ids"]
    return list(out)


def completion_ids(tokenizer, prompt: list[dict[str, Any]], answer: str,
                   thinking: bool = False) -> tuple[list[int], list[int]]:
    """(prompt ids, answer ids) where prompt + answer is exactly the rendered conversation, so the
    answer's tokens are the ones the template puts there (end-of-turn token included)."""
    p = render(tokenizer, prompt, generation=True, thinking=thinking)
    full = render(tokenizer, prompt + [{"role": "assistant", "content": answer}], generation=False, thinking=thinking)
    if full[:len(p)] != p:  # a template that rewrites earlier turns: fall back to plain concatenation
        a = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
        return p, a
    a = full[len(p):]
    while a and a[-1] in _trailing(tokenizer):  # a trailing newline after the end-of-turn token
        a = a[:-1]
    return p, a


def trace_tokens(tok, row: dict[str, Any], max_tokens: int,
                 skipped: list[dict[str, Any]] | None = None) -> list[dict[str, list[int]]]:
    """Training examples (``input_ids``, ``labels`` = -100 except on assistant tokens) for one agent
    trace or whole session, or for a prompt-completion pair whose answer calls tools.

    A conversation longer than ``max_tokens`` is split at message boundaries into windows that each fit
    (``windows.split_windows``, as on Tinker): every assistant turn is trained once, in a window that carries
    the system prompt and the latest user message before it. Nothing is truncated. A single turn too long for
    any window is left out whole and recorded in ``skipped`` (without ``skipped``, refused).

    Assistant turns marked ``train: false`` (a masked session: requests that changed no file, repeated calls)
    stay in as context and get no loss; a window with every turn masked gives no example.

    One example per window, with the loss on every assistant turn, when the chat template renders
    earlier turns the same way once later ones are added (Qwen3.5, Qwen3.8). Templates that rewrite
    history (Qwen3 drops old reasoning) get one example per assistant turn instead: the window up to it,
    rendered as the model will see it, then that turn, unless the window is ChatML, where each turn is found
    in one render of the whole window (``chatml_spans``).
    """
    msgs = row.get("messages") or [*row["prompt"], *row["completion"]]
    if not any(m.get("role") == "assistant" for m in msgs):
        raise ValueError("a training example must have an assistant turn")
    kw = {"tools": row["tools"]} if row.get("tools") else {}
    count = _counter(tok, kw)
    whole = {**row, "messages": msgs}
    size = count(whole)
    if size > max_tokens and (row.get("meta") or {}).get("kind") in ("request", "episode"):
        # An episode is one task's work: a later window would start cold, with every file read and search
        # before it gone, and teach naming files never seen. Too long for one window: left out whole.
        if skipped is None:
            raise ValueError(f"an episode of {size} tokens does not fit max_tokens={max_tokens}")
        skipped.append({"trace": (row.get("meta") or {}).get("trace", ""), "tokens": size, "episode": True})
        return []
    out = []
    for w in [whole] if size <= max_tokens else split_windows(whole, max_tokens, count, skipped):
        out += _window_tokens(tok, w["messages"], kw, max_tokens)
    return out


def _unmasked(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The messages as the chat template expects them: without OpenTrain's ``train`` flag."""
    return [{k: v for k, v in m.items() if k != "train"} for m in msgs]


CHATML_START = "<|im_start|>"
_PROVED: Any = None  # tokenizer -> whether counting per ChatML message proved exact on it (weakly held)


def _proved() -> Any:
    global _PROVED
    if _PROVED is None:
        import weakref

        _PROVED = weakref.WeakKeyDictionary()
    return _PROVED


def _proof(tok) -> bool | None:
    try:
        return _proved().get(tok)
    except TypeError:  # a tokenizer that cannot be weakly referenced: proved again for each conversation
        return None


def _prove(tok, ok: bool) -> None:
    try:
        _proved()[tok] = ok
    except TypeError:
        pass


def _splits_at(tok, marker: str) -> bool:
    """Whether ``marker`` is an atomic special token of ``tok`` that tokenization never merges across: then the
    text before and after it are tokenized independently, and a render's token count is the sum of its pieces'."""
    if getattr(tok, "split_special_tokens", False):
        return False
    dec = getattr(tok, "added_tokens_decoder", None)
    if not isinstance(dec, dict):
        return False
    for t in dec.values():
        if getattr(t, "content", None) == marker:
            return bool(getattr(t, "special", False)) and not any(
                getattr(t, k, False) for k in ("lstrip", "rstrip", "single_word"))
    return False


def _counter(tok, kw: dict[str, Any]) -> Callable[[dict[str, Any]], int]:
    """``count(window)``: the tokens of a window as the chat template renders it, exactly.

    ``split_windows`` asks for many windows of one conversation (a binary search per window), and each used to be
    tokenized whole: most of the time windowing took. With a ChatML tokenizer whose ``<|im_start|>`` is an atomic
    special token (Qwen), the count is the sum over the render's pieces between those tokens, and a piece is
    tokenized once per conversation: every later window that holds the same message reuses its count. The split
    is checked once per tokenizer against a whole tokenization; any other tokenizer counts the whole render."""
    def whole(text: str) -> int:
        return len(tok(text, add_special_tokens=False)["input_ids"])

    proof = _proof(tok)
    fast = _splits_at(tok, CHATML_START) if proof is None else proof
    unproved = [fast and proof is None]
    seen: dict[str, int] = {}

    def count(r: dict[str, Any]) -> int:
        nonlocal fast
        text = tok.apply_chat_template(_unmasked(r["messages"]), tokenize=False, **kw)
        if not fast:
            return whole(text)
        parts = text.split(CHATML_START)
        n = len(parts) - 1
        for p in parts:
            if p not in seen:
                seen[p] = whole(p) if p else 0
            n += seen[p]
        if unproved[0]:  # the first count with this tokenizer: prove the split on a real render
            exact = whole(text)
            fast, unproved[0] = exact == n, False
            _prove(tok, fast)
            return exact
        return n

    return count


def _labelled(ids: list[int], offsets, spans: list[tuple[int, int]]) -> list[int]:
    """Each token's id where its first character falls in one of ``spans`` (character ranges), else -100.
    The spans are merged and searched (the same answer as testing every span for every token, without the
    tokens x turns loop over a 16k-token window)."""
    from bisect import bisect_right

    merged: list[list[int]] = []
    for a, b in sorted(s for s in spans if s[0] < s[1]):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    starts = [a for a, _ in merged]
    out = []
    for t, (s, _) in zip(ids, offsets):
        k = bisect_right(starts, s) - 1
        out.append(t if k >= 0 and s < merged[k][1] else -100)
    return out


def _window_tokens(tok, msgs: list[dict[str, Any]], kw: dict[str, Any], max_tokens: int) -> list[dict[str, list[int]]]:
    trained = [m.get("train", True) is not False for m in msgs]  # ``train: false`` turns are context, not targets
    msgs = _unmasked(msgs)
    assistants = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
    if not any(trained[i] for i in assistants):  # every assistant turn masked: nothing to learn from this window
        return []

    def encode(text: str, spans: list[tuple[int, int]]) -> dict[str, list[int]]:
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = list(enc["input_ids"])
        labels = _labelled(ids, enc["offset_mapping"], spans)
        return {"input_ids": ids[:max_tokens], "labels": labels[:max_tokens]}

    def turn(i: int) -> tuple[str, str]:
        before = tok.apply_chat_template(msgs[:i], tokenize=False, add_generation_prompt=True, **kw)
        through = tok.apply_chat_template(msgs[: i + 1], tokenize=False, **kw)
        if not through.startswith(before) or len(through) <= len(before):
            raise ValueError(f"cannot find assistant turn {i} in the rendered conversation")
        return before, through

    # Each turn rendered alone repeats the conversation before it (quadratic in turns), so turns are rendered only
    # until the template proves unstable (Qwen3.5: at the first one); ChatML then finds every turn in ``full``.
    full = tok.apply_chat_template(msgs, tokenize=False, **kw)
    rendered: dict[int, tuple[str, str]] = {}
    stable = True
    for i in assistants:
        rendered[i] = turn(i)
        stable = full.startswith(rendered[i][1])
        if not stable:
            break
    spans = None if stable else chatml_spans(full, msgs, trained)
    if stable:
        out = [encode(full, [(len(b), len(t)) for b, t in (rendered[i] for i in assistants if trained[i])])]
    elif spans is not None:  # one render, each turn found in it: no per-turn copies of the conversation
        out = [encode(full, spans)]
    else:
        turns = [rendered[i] if i in rendered else turn(i) for i in assistants if trained[i]]
        out = [encode(t, [(len(b), len(t))]) for b, t in turns]
    out = [ex for ex in out if any(x != -100 for x in ex["labels"][1:])]  # truncation can cut every answer
    if not out:
        raise ValueError(f"every assistant turn of this example starts after max_tokens ({max_tokens}); "
                         "raise max_tokens or shorten the conversation")
    return out


def chatml_spans(full: str, msgs: list[dict[str, Any]],
                 trained: list[bool] | None = None) -> list[tuple[int, int]] | None:
    """The trained assistant turns' character spans in one ChatML render of the whole conversation, or None.

    Qwen3.5's template renders the last assistant turn with an empty ``<think></think>`` block and earlier
    turns without one, so no turn's own render is a prefix of the full one and ``trace_tokens`` fell back to
    one example per turn, each repeating the conversation before it: on 255 coding sessions that was 19.6M
    tokens to train 1.6M (5.96M rendered once). Here each ``<|im_start|>assistant`` block of the full render
    is matched, in order, to its assistant message; the loss covers the block's text through ``<|im_end|>``,
    so every turn is still trained once. ``trained`` (one flag per message) says which turns learn; without
    it, a message's own ``train`` flag does. None (fall back) when the blocks and messages do not line up."""
    head, end = "<|im_start|>assistant\n", "<|im_end|>"
    if trained is None:
        trained = [m.get("train", True) is not False for m in msgs]
    assistants = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
    if full.count(head) != len(assistants):
        return None
    spans, pos = [], 0
    for i in assistants:
        a = full.find(head, pos)
        b = full.find(end, a + len(head))
        if a < 0 or b < 0:
            return None
        if trained[i]:
            spans.append((a + len(head), b + len(end)))
        pos = b + len(end)
    return spans


def too_long_note(skipped: list[dict[str, Any]], max_tokens: int) -> str:
    """What was left out because it did not fit: a turn too long for any window, or a whole episode (which is
    never split into cold windows). Said out loud, never truncated."""
    notes = []
    episodes = [t for t in skipped if t.get("episode")]
    turns = [t for t in skipped if not t.get("episode")]
    if turns:
        notes.append(f"left out {len(turns)} turn(s) too long for any {max_tokens}-token window, each with its "
                     f"results (largest {max(t['tokens'] for t in turns)} tokens, in "
                     f"{len({t['trace'] for t in turns})} session(s))")
    if episodes:
        notes.append(f"left out {len(episodes)} episode(s) longer than {max_tokens} tokens (largest "
                     f"{max(t['tokens'] for t in episodes)}): an episode is never split, a later window would start "
                     "without the files it read")
    return "; ".join(notes) + "; nothing was truncated. Raise max_tokens to train them."


def windowed(tok, rows: list[dict[str, Any]], max_tokens: int, log: Callable[[str], None]) -> list[dict[str, Any]]:
    """``trace_tokens`` over many rows, saying how many windows they became and which turns were too long."""
    skipped: list[dict[str, Any]] = []
    out = [ex for r in rows for ex in trace_tokens(tok, r, max_tokens, skipped)]
    log(f"{len(rows)} conversations -> {len(out)} training examples in windows of at most {max_tokens} tokens; "
        "nothing truncated")
    if skipped:
        log(too_long_note(skipped, max_tokens))
    return out


HELDOUT = "heldout"


def is_heldout(row: dict[str, Any]) -> bool:
    """A row kept out of training (``meta.split == "heldout"``): only its loss is measured, after each epoch."""
    return (row.get("meta") or {}).get("split") == HELDOUT


def split_heldout(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(rows to train on, held-out rows): a held-out row never reaches training. ``meta`` goes, except a request
    row's ``kind``, which the windowing reads (a request is never split into cold windows)."""
    train: list[dict[str, Any]] = []
    held: list[dict[str, Any]] = []
    for r in rows:
        out = {k: v for k, v in r.items() if k != "meta"}
        kind = (r.get("meta") or {}).get("kind")
        if kind in ("request", "episode"):
            out["meta"] = {"kind": kind}
        (held if is_heldout(r) else train).append(out)
    if held and not train:
        raise ValueError(f"all {len(held)} rows are held out (meta.split = heldout): nothing left to train on")
    return train, held


def heldout_note(epoch: int, loss: float) -> str:
    return f"epoch {epoch} held-out loss {loss:.4f}"


def prepare_windows(tok, rows: list[dict[str, Any]], max_tokens: int,
                    log: Callable[[str], None]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(training examples, held-out examples) as ``input_ids`` + ``labels``: ``windowed`` over each split."""
    train, held = split_heldout(rows)
    out = windowed(tok, train, max_tokens, log)
    return out, (windowed(tok, held, max_tokens, lambda note: log(f"held out: {note}")) if held else [])


def flag(v: Any, default: bool = True) -> bool:
    """A recipe switch (``extra.liger``): a bool, or what a Trainfile writes for one ("off", "false", "0", "no")."""
    if v is None:
        return default
    if isinstance(v, str):
        return v.strip().lower() not in ("0", "false", "no", "off", "")
    return bool(v)


def sft_options(spec: dict[str, Any], liger_installed: bool = True) -> dict[str, Any]:
    """The SFT trainer's speed knobs, from the recipe's ``extra``: ``liger`` (Liger's Triton kernels for RMSNorm,
    SwiGLU and RoPE; default on, when installed), ``gradient_checkpointing`` (default on) and ``device_batch``
    (pieces per forward pass, default 1; the rest of ``batch_size`` is gradient accumulation)."""
    extra = spec.get("extra") or {}
    return {"liger": flag(extra.get("liger")) and liger_installed,
            "gradient_checkpointing": flag(extra.get("gradient_checkpointing")),
            "device_batch": max(1, int(extra.get("device_batch") or 1))}


def sft_config_kwargs(spec: dict[str, Any], output_dir: str, keep: int, *, heldout: bool,
                      liger_installed: bool = True) -> dict[str, Any]:
    """TRL ``SFTConfig`` arguments for OpenTrain's SFT on Modal (a pure function, so tests see them without a GPU).

    Liger: TRL 1.19 already scores the labelled positions through its own fused LM head (no full logits), and
    refuses Liger's fused linear cross-entropy; ``use_liger_kernel`` adds Liger's layer kernels only, so
    ``fused_linear_cross_entropy`` is set off here as TRL would. Held-out rows: evaluated at each epoch's end,
    one piece at a time."""
    extra = spec.get("extra") or {}
    o = sft_options(spec, liger_installed)
    db = o["device_batch"]
    kw: dict[str, Any] = dict(
        output_dir=output_dir, num_train_epochs=spec["epochs"],
        # one piece per pass by default (``device_batch``); accumulation keeps the batch the same
        per_device_train_batch_size=db, gradient_accumulation_steps=max(1, int(spec["batch_size"]) // db),
        # warmup_steps under 1 is a ratio of the steps: transformers 5 dropped warmup_ratio
        learning_rate=spec["learning_rate"], lr_scheduler_type="cosine", warmup_steps=0.05,
        max_length=spec["max_tokens"], bf16=True, logging_steps=1, save_strategy="no",
        save_total_limit=keep, report_to="none", seed=int(extra.get("seed", 0)),
        gradient_checkpointing=o["gradient_checkpointing"], use_liger_kernel=o["liger"])
    if o["liger"]:
        kw["liger_kernel_config"] = {"fused_linear_cross_entropy": False}
    if heldout:
        kw.update(eval_strategy="epoch", per_device_eval_batch_size=1)
    return kw


def multi_turn(row: dict[str, Any]) -> bool:
    """A row the plain prompt-completion path would flatten: a whole conversation, tool specs, or an
    answer that calls tools."""
    return bool(row.get("messages") or row.get("tools")
                or any(m.get("tool_calls") for m in row.get("completion") or [])
                or any(m.get("role") in ("assistant", "tool") for m in row.get("prompt") or []))


def _trailing(tokenizer) -> set[int]:
    return {i for i in tokenizer.encode("\n", add_special_tokens=False)}


ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]


def lora_targets(s: dict[str, Any]) -> Any:
    """Which layers the adapter trains (``extra.lora_target``): "all" (every linear layer, the default) or
    "attention" (the attention projections only, leaving the MLP and experts as they were)."""
    return ATTENTION if s.get("lora_target") == "attention" else "all-linear"


def text_of(messages: list[dict[str, Any]]) -> str:
    return "\n".join(str(m.get("content") or "") for m in messages if m.get("role") == "user")


def load_lm(model_id: str, dtype):
    """The model to train, as SFT (TRL) loads it: vision-language checkpoints (Qwen3.5, Gemma 3) with
    their image-text class, so the weights land where they are and the adapter serves on vLLM like an
    SFT one; text-only checkpoints with the causal-LM class. Text in, logits out, either way."""
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(model_id)
    if getattr(cfg, "vision_config", None) is not None or (getattr(cfg, "text_config", None) is not None
                                                            and not hasattr(cfg, "vocab_size")):
        from transformers import AutoModelForImageTextToText

        return AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype)
    return AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)


def load_tokenizer(model_id: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def sampler_len(spec: dict[str, Any], s: dict[str, Any] | None = None) -> int:
    """The sampler's context (vLLM ``max_model_len``): the recipe's ``max_model_len`` if set, else the job's
    ``max_tokens``, so every sequence the run trains on also fits when it is sampled."""
    s = settings(spec) if s is None else s
    return int(s.get("max_model_len") or spec.get("max_tokens") or 16384)


def fit_prompts(items: list[dict[str, Any]], limit: int, max_new: int) -> tuple[list[dict[str, Any]], int]:
    """(the prompts whose tokens ``p`` leave room for ``max_new`` sampled tokens in a ``limit``-token context, how
    many did not). vLLM refuses a request longer than its context, which would end the run mid-way."""
    kept = [x for x in items if len(x["p"]) + max_new <= limit]
    return kept, len(items) - len(kept)


class Policy:
    """The trainable model (base + LoRA), its optimizer, and a sampler that follows its weights."""

    def __init__(self, spec: dict[str, Any], out_dir: str, log: Callable[[str], None], tok=None):
        import torch
        from peft import LoraConfig, get_peft_model

        self.spec, self.out_dir, self.log = spec, out_dir, log
        self.stop = _stopper(None, log)
        self.s = settings(spec)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.tok = tok or load_tokenizer(spec["base_model"])
        self.vllm = None
        self.version = 0
        self.lora_dir: str | None = None
        self.done = 0  # optimizer steps taken (a resumed run counts the saved ones too)
        self.saves: dict[str, Any] | None = None  # set by ``run``: where and how often to save
        if self.device == "cuda" and spec.get("method") != "sft" and not self.s.get("no_vllm"):
            self._start_vllm()  # before the training model, so vLLM sizes its memory against a free GPU
        model = load_lm(spec["base_model"], self.dtype).to(self.device)
        model.config.use_cache = False
        if self.device == "cuda":
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        r = int(spec["lora_rank"])
        self.model = get_peft_model(model, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.0,
                                                      target_modules=lora_targets(self.s), task_type="CAUSAL_LM"))
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(params, lr=float(spec["learning_rate"]), betas=(0.9, 0.99),
                                     weight_decay=0.0)
        self.params = params

    # -- sampling

    def _start_vllm(self) -> None:
        try:
            from vllm import LLM
        except ImportError:
            self.log("vLLM is not installed: sampling with transformers (slower)")
            return
        mem = float(self.s.get("vllm_memory", 0.3 if self.spec.get("method") != "opd" else 0.25))
        rank = next(x for x in (8, 16, 32, 64, 128, 256) if x >= int(self.spec["lora_rank"]))
        limit = sampler_len(self.spec, self.s)
        self.vllm = LLM(model=self.spec["base_model"], enable_lora=True, max_lora_rank=rank, max_loras=1,
                        gpu_memory_utilization=mem, max_model_len=limit,
                        enforce_eager=True, seed=int(self.s.get("seed", 0)))
        self.log(f"vLLM sampler up ({mem:.0%} of GPU memory, {limit}-token context)")

    def sync(self) -> None:
        """Make the sampler follow the current weights: save the adapter, point vLLM at it."""
        self.version += 1
        if self.vllm is None:
            return
        d = os.path.join(tempfile.gettempdir(), "opentrain-policy", str(os.getpid()), str(self.version))
        self.model.save_pretrained(d)
        self.lora_dir = d

    def sample(self, prompts: list[list[int]], n: int, temperature: float, max_new: int) -> list[list[list[int]]]:
        """``n`` completions (token ids, end-of-turn included when the model stopped) per prompt."""
        if self.vllm is not None:
            from vllm import SamplingParams
            from vllm.lora.request import LoRARequest

            sp = SamplingParams(n=n, temperature=temperature, top_p=1.0, max_tokens=max_new,
                                seed=random.randint(0, 2**31 - 1))
            lora = LoRARequest(f"policy-{self.version}", self.version, self.lora_dir) if self.lora_dir else None
            outs = self.vllm.generate([{"prompt_token_ids": p} for p in prompts], sp, lora_request=lora,
                                      use_tqdm=False)
            return [[list(c.token_ids) for c in o.outputs] for o in outs]
        return self._hf_sample(prompts, n, temperature, max_new)

    def _hf_sample(self, prompts, n, temperature, max_new):
        import torch

        self.model.eval()
        self.model.config.use_cache = True
        out: list[list[list[int]]] = []
        try:
            for p in prompts:
                ids = torch.tensor([p], device=self.device)
                with torch.no_grad():
                    g = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True,
                                            temperature=max(temperature, 1e-3), top_p=1.0, top_k=0,
                                            max_new_tokens=max_new, num_return_sequences=n,
                                            pad_token_id=self.tok.pad_token_id)
                group = []
                for row in g[:, len(p):].tolist():
                    stop = self._stops()
                    cut = next((i + 1 for i, t in enumerate(row) if t in stop), len(row))
                    group.append(row[:cut])
                out.append(group)
        finally:
            self.model.config.use_cache = False
            self.model.train()
        return out

    def _stops(self) -> set[int]:
        stops = {self.tok.eos_token_id}
        gc = getattr(self.model, "generation_config", None)
        e = getattr(gc, "eos_token_id", None)
        stops |= set(e if isinstance(e, list) else [e] if e is not None else [])
        return {s for s in stops if s is not None}

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)

    # -- training

    def logprobs(self, model, seqs: list[tuple[list[int], list[int]]], grad: bool):
        """Per-token logprobs of each completion given its prompt, as a list of 1-D tensors. Sequences
        are right-padded into one batch, so this is one forward pass per call."""
        import torch

        if not seqs:
            return []
        width = max(len(p) + len(c) for p, c in seqs)
        pad = self.tok.pad_token_id
        ids = torch.tensor([p + c + [pad] * (width - len(p) - len(c)) for p, c in seqs], device=self.device)
        mask = torch.tensor([[1] * (len(p) + len(c)) + [0] * (width - len(p) - len(c)) for p, c in seqs],
                            device=self.device)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        out = []
        with ctx:
            logits = model(input_ids=ids, attention_mask=mask).logits
            for i, (p, c) in enumerate(seqs):
                lg = logits[i, len(p) - 1:len(p) + len(c) - 1].float()
                tgt = torch.tensor(c, device=self.device)[:, None]
                out.append(torch.log_softmax(lg, -1).gather(-1, tgt)[:, 0])
        return out

    def no_grad_logprobs(self, model, seqs):
        micro = int(self.s.get("micro_batch", 8))
        return [lp for i in range(0, len(seqs), micro) for lp in self.logprobs(model, seqs[i:i + micro], False)]

    # -- the policy operations ``algorithm`` uses for on-policy distillation

    teacher = None

    def load_teacher(self, teacher_id: str) -> None:
        """Load a frozen teacher next to the student; refuse one that tokenizes differently."""
        from transformers import AutoTokenizer

        ttok = AutoTokenizer.from_pretrained(teacher_id)
        probe = "Natalia sold 48 clips in April. <|im_end|> 12 + 7 = 19 ✓"
        if ttok.encode(probe, add_special_tokens=False) != self.tok.encode(probe, add_special_tokens=False):
            raise ValueError(f"teacher {teacher_id} tokenizes differently from {self.spec['base_model']}; "
                             "on-policy distillation needs a teacher of the same family")
        self.teacher = load_lm(teacher_id, self.dtype).to(self.device).eval()

    def token_logprobs(self, seqs: list[tuple[list[int], list[int]]], teacher: bool = False) -> list[list[float]]:
        """Per-token logprobs of each completion, under the teacher or the current policy (no gradient)."""
        return [lp.tolist() for lp in self.no_grad_logprobs(self.teacher if teacher else self.model, seqs)]

    def drop_teacher(self) -> None:
        import torch

        self.teacher = None
        if self.device == "cuda":
            torch.cuda.empty_cache()

    def step(self, seqs: list[tuple[list[int], list[int]]], advantages: list[Any]) -> float:
        """One optimizer step on ``-sum(adv * logprob) / tokens`` (token mean over the whole batch).
        ``advantages[i]`` is a number (whole sequence) or a per-token list. SFT is advantage 1."""
        import torch

        self.model.train()
        tokens = sum(len(c) for _, c in seqs) or 1
        total = 0.0
        self.opt.zero_grad(set_to_none=True)
        micro = int(self.s.get("micro_batch", 8))
        for i in range(0, len(seqs), micro):
            chunk = seqs[i:i + micro]
            lps = self.logprobs(self.model, chunk, grad=True)
            loss = 0
            for lp, adv in zip(lps, advantages[i:i + micro]):
                a = torch.tensor(adv, device=self.device, dtype=lp.dtype) if isinstance(adv, list) else adv
                loss = loss - (a * lp).sum()
            loss = loss / tokens
            loss.backward()
            total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        self.opt.step()
        self.sync()
        self._stepped()
        return total

    def masked_step(self, batch: list[dict[str, list[int]]]) -> float:
        """One optimizer step of cross-entropy on the labelled tokens of each example (agent traces:
        every assistant turn), token mean over the batch. One sequence per forward pass, and only
        the labelled positions are scored: traces are long."""
        import torch

        self.model.train()
        tokens = sum(1 for ex in batch for t in ex["labels"][1:] if t != -100) or 1
        total = 0.0
        self.opt.zero_grad(set_to_none=True)
        for ex in batch:
            labels = torch.tensor(ex["labels"][1:], device=self.device)
            keep = (labels != -100).nonzero()[:, 0]
            if not len(keep):
                continue
            ids = torch.tensor([ex["input_ids"]], device=self.device)
            logits = self.model(input_ids=ids).logits[0, :-1][keep].float()
            loss = torch.nn.functional.cross_entropy(logits, labels[keep], reduction="sum") / tokens
            loss.backward()
            total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        self.opt.step()
        self.sync()
        self._stepped()
        return total

    def heldout_loss(self, items: list[dict[str, Any]]) -> float:
        """Cross-entropy per labelled token over held-out items (traces, or prompt-completion pairs), no gradient:
        the same loss ``masked_step`` trains on, measured on rows that never train."""
        import torch

        self.model.eval()
        total, n = 0.0, 0
        try:
            with torch.no_grad():
                for x in items:
                    ex = x["trace"] if "trace" in x else _as_trace(x)
                    labels = torch.tensor(ex["labels"][1:], device=self.device)
                    keep = (labels != -100).nonzero()[:, 0]
                    if not len(keep):
                        continue
                    ids = torch.tensor([ex["input_ids"]], device=self.device)
                    logits = self.model(input_ids=ids).logits[0, :-1][keep].float()
                    total += float(torch.nn.functional.cross_entropy(logits, labels[keep], reduction="sum"))
                    n += len(keep)
        finally:
            self.model.train()
        return total / max(1, n)

    def set_lr(self, lr: float) -> None:
        for g in self.opt.param_groups:
            g["lr"] = lr

    def save(self) -> None:
        self.model.save_pretrained(self.out_dir)
        self.tok.save_pretrained(self.out_dir)

    # -- resumable saves

    def _stepped(self) -> None:
        self.done += 1
        if self.saves and self.saves["cadence"].due(self.done):
            self.checkpoint()

    def checkpoint(self) -> str | None:
        """Save the adapter, the optimizer and the step under ``checkpoints/step-<n>``; keep the newest few."""
        import torch

        if not self.saves or self.done == 0:
            return None
        root = self.saves["root"]
        path = checkpoints.step_dir(root, self.done)
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        torch.save(self.opt.state_dict(), os.path.join(path, "optimizer.pt"))
        checkpoints.write_meta(path, self.done, method=self.spec.get("method", "sft"),
                               base_model=self.spec["base_model"])
        checkpoints.prune(root, self.saves["keep"])
        self.saves["cadence"].mark(self.done)
        self.saves["on_saved"](self.done, path)
        return path

    def restore(self, path: str) -> int:
        """Load a save's adapter weights and optimizer; return its step."""
        import torch
        from peft import set_peft_model_state_dict

        weights = os.path.join(path, "adapter_model.safetensors")
        if os.path.exists(weights):
            from safetensors.torch import load_file

            state = load_file(weights)
        else:
            state = torch.load(os.path.join(path, "adapter_model.bin"), map_location=self.device)
        set_peft_model_state_dict(self.model, state)
        opt = os.path.join(path, "optimizer.pt")
        if os.path.exists(opt):
            self.opt.load_state_dict(torch.load(opt, map_location=self.device))
        self.done = int(checkpoints.read_meta(path).get("step") or checkpoints.step_of(os.path.basename(path)) or 0)
        self.sync()
        return self.done


# ---------------------------------------------------------------------------- the recipes


def run(spec: dict[str, Any], rows: list[dict[str, Any]], out_dir: str, emit: Callable[[dict], None],
        grade: Callable[[str, str, str], float] | None = None,
        should_stop: Callable[[], bool] | None = None, *, time_cap_s: float | None = None,
        on_saved: Callable[[int, str], None] | None = None) -> dict[str, Any]:
    """Train; return a summary. ``grade(prompt_text, answer, reference) -> score in [0, 1]``.
    ``should_stop()`` is asked before each step: when it says yes (the budget ran out), training ends
    there and the adapter as it stands is saved, so the steps already paid for are kept.

    Along the way it saves under ``out_dir/checkpoints`` (see ``checkpoints``) and calls
    ``on_saved(step, path)`` after each save (Modal commits its volume there). ``time_cap_s``: the
    trainer's hard limit, counted from now; the run saves and stops a margin before it.
    ``extra.resume_dir``: a folder of saves, or one save, to go on from."""
    method = spec.get("method", "sft")
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; one of {', '.join(METHODS)}")
    if method in ("rejection", "rl") and grade is None:
        raise ValueError(f"{method} needs a grader that runs on the GPU (exact, contains, regex, json, number)")
    if method != "sft" and any(multi_turn(r) for r in rows):
        # checked before the model loads: a paid GPU should not start for a run that cannot work
        raise ValueError(f"{method} samples single-turn answers; agent traces and tool-calling examples "
                         "train with sft")
    t0 = time.time()
    rng = random.Random(int(settings(spec).get("seed", 0)))

    def log(note: str) -> None:
        emit({"event": "log", "note": note, "seconds": round(time.time() - t0, 1)})

    # the examples first, with the tokenizer alone: prompts too long for the sampler are left out (and said so)
    # before vLLM and the model take the GPU, and a run with none left stops here
    s = settings(spec)
    tok = load_tokenizer(spec["base_model"])
    rows, held_rows = split_heldout(rows)
    if held_rows and method != "sft":
        log(f"left out {len(held_rows)} held-out rows: {method} measures no held-out loss, and they never train")
        held_rows = []

    def as_items(rows: list[dict[str, Any]], say: Callable[[str], None]) -> list[dict[str, Any]]:
        items = [{"trace": ex} for ex in windowed(tok, [r for r in rows if multi_turn(r)],
                                                  int(spec.get("max_tokens") or 8192), say)] \
            if any(multi_turn(r) for r in rows) else []
        for r in rows:
            if multi_turn(r):
                continue
            ref = (r["completion"][-1].get("content") or "") if r.get("completion") else ""
            p, a = completion_ids(tok, r["prompt"], ref, thinking=bool(s.get("thinking")))
            items.append({"prompt": r["prompt"], "text": text_of(r["prompt"]), "reference": ref, "p": p, "a": a})
        return items

    items = as_items(rows, log)
    held = as_items(held_rows, lambda note: log(f"held out: {note}")) if held_rows else []
    if method != "sft":
        limit, max_new = sampler_len(spec, s), int(s["max_new_tokens"])
        items, dropped = fit_prompts(items, limit, max_new)
        if dropped:
            log(f"left out {dropped} of {dropped + len(items)} prompts: longer than the sampler's {limit}-token "
                f"context less {max_new} new tokens (raise max_tokens, or shorten them)")
        if not items:
            raise ValueError(f"no prompt fits the sampler's {limit}-token context with {max_new} tokens to sample; "
                             "raise max_tokens or lower max_new_tokens")

    pol = Policy(spec, out_dir, log, tok=tok)
    pol.stop = _stopper(should_stop, log, checkpoints.Deadline(time_cap_s, started=t0))
    pol.sync()
    every = checkpoints.plan(spec.get("extra"))

    def saved(step: int, path: str) -> None:
        emit({"event": "checkpoint", "step": step, "path": path, "seconds": round(time.time() - t0, 1)})
        if on_saved:
            on_saved(step, path)

    pol.saves = {"root": os.path.join(out_dir, "checkpoints"), "keep": every["keep"], "on_saved": saved,
                 "cadence": checkpoints.Cadence(every["every_steps"], every["every_minutes"])}
    start = 0
    resume = (spec.get("extra") or {}).get("resume_dir")
    found = checkpoints.latest(resume) if resume else None
    if resume and not found:
        log(f"nothing saved at {resume} to go on from: starting from the base model")
    if found:
        start = pol.restore(found[1])
        pol.saves["cadence"].mark(start)
        log(f"resumed from the save at step {start}")
    s = pol.s
    if start and method in ("rl", "opd"):  # the steps already taken are not taken again
        s["steps"] = max(0, int(s["steps"]) - start)
    summary = _sft(pol, items, s, emit, grade, rng, t0, start=start, held=held) if method == "sft" else \
        algorithm.run(method, pol, items, emit, grade, rng, t0)
    if pol.stop.reason == "time_cap":
        pol.checkpoint()
        log(checkpoints.cap_note(pol.done))
    pol.save()
    stopped = {"stopped_early": True} if pol.stop.reason == "budget" else \
        {"stopped_at_cap": True, "step": pol.done} if pol.stop.reason == "time_cap" else {}
    return {**summary, **stopped, **({"resumed_from": start} if start else {}), "seconds": round(time.time() - t0, 1)}


def _stopper(should_stop: Callable[[], bool] | None, log: Callable[[str], None], deadline=None):
    """``stop()`` is True once ``should_stop`` says so (checked at most every 10 s; errors mean no), or once
    ``deadline`` (a ``checkpoints.Deadline``) is reached. ``stop.reason``: "budget" or "time_cap"."""
    state = {"at": 0.0}

    def stop() -> bool:
        if stop.fired:
            return True
        if deadline is not None and deadline.reached():
            stop.fired, stop.reason = True, "time_cap"
            log("near the time cap: saving and stopping")
            return True
        if should_stop is None or time.time() - state["at"] < 10:
            return False
        state["at"] = time.time()
        try:
            stop.fired = bool(should_stop())
        except Exception:  # noqa: BLE001 - a lookup that fails is not a request to stop
            return False
        if stop.fired:
            stop.reason = "budget"
            log("asked to stop early: saving the adapter as it stands")
        return stop.fired

    stop.fired, stop.reason = False, None
    return stop


_emit_step, _batches, _grade_groups = algorithm.emit_step, algorithm.batches, algorithm.grade_groups
_rejection, _rl, _opd = algorithm.rejection, algorithm.rl, algorithm.opd


def _sft(pol, items, s, emit, grade, rng, t0, start: int = 0, held: list[dict[str, Any]] | None = None):
    """SFT over ``epochs``. ``start``: steps a resumed run already took. The same seed gives the same
    batches, so those are skipped, not trained again. ``held``: held-out items, whose loss is measured (never
    trained) at the end of each epoch this run trained in."""
    epochs, bs, lr = int(pol.spec["epochs"]), int(pol.spec["batch_size"]), float(pol.spec["learning_rate"])
    per = math.ceil(len(items) / bs)
    total, step = per * epochs, 0
    losses = []
    for epoch in range(1, epochs + 1):
        trained = stopped = False
        for b in _batches(items, bs, rng):
            if step < start:
                step += 1
                continue
            if pol.stop():
                stopped = True
                break
            pol.set_lr(cosine(step, total, lr))
            traces, plain = [x["trace"] for x in b if "trace" in x], [x for x in b if "trace" not in x]
            loss = pol.masked_step(traces + [_as_trace(x) for x in plain]) if traces else \
                pol.step([(x["p"], x["a"]) for x in plain], [1.0] * len(plain))
            step += 1
            trained = True
            _emit_step(emit, t0, step, total, loss)
        if held and trained and not stopped:
            h = pol.heldout_loss(held)
            losses.append({"epoch": epoch, "loss": h})
            emit({"event": "log", "note": heldout_note(epoch, h), "epoch": epoch, "heldout_loss": h,
                  "seconds": round(time.time() - t0, 1)})
    return {"method": "sft", "steps": step, **({"heldout_losses": losses} if losses else {})}


def _as_trace(x: dict[str, Any]) -> dict[str, list[int]]:
    """A prompt-completion item as a masked example, to share a batch with traces."""
    return {"input_ids": x["p"] + x["a"], "labels": [-100] * len(x["p"]) + x["a"]}


# ---------------------------------------------------------------------------- a command line, for pods


def grader_fn(grader: dict[str, Any] | None, *, inprocess: bool = True):
    """The dataset's grader as ``(prompt, answer, reference) -> score``, if it runs here.

    A python reward runs in this process on a remote GPU (``inprocess``); on the user's own machine
    (the Fireworks loop) it runs in a sandboxed child process, as in evals, so it cannot reach the
    sealed rows. A reward that raises scores 0 for that sample instead of killing a paid job."""
    if not grader or grader.get("type") in ("judge", "command"):
        return None
    try:
        from graders import grade as g  # shipped next to this file
        from graders import load_reward
    except ImportError:
        from opentrain.evals.graders import grade as g
        from opentrain.evals.graders import load_reward
    if grader.get("type") == "python" and inprocess:
        fn = load_reward(grader["source"], grader.get("function", "reward"))
        score = lambda prompt, answer, ref: fn(prompt, answer, ref)[0]  # noqa: E731
    else:
        score = lambda prompt, answer, ref: g(grader, prompt, answer, ref).score  # noqa: E731
    failures = [0]

    def safe(prompt: str, answer: str, ref: str | None) -> float:
        try:
            return score(prompt, answer, ref)
        except Exception as exc:  # noqa: BLE001 - the user's reward; one bad sample is not the run
            failures[0] += 1
            if failures[0] in (1, 10, 100):
                print(f"opentrain: the grader failed {failures[0]} time(s), scored 0: {type(exc).__name__}: {exc}",
                      file=sys.stderr, flush=True)
            return 0.0

    return safe


def main(argv: list[str]) -> int:
    """``python gpu_train.py job.json out_dir``: job.json is {spec, rows}; events go to stdout."""
    job = json.loads(open(argv[0]).read())

    def emit(ev):
        print(json.dumps(ev), flush=True)

    cap = float(os.environ.get("OT_TIME_CAP_S") or 0) or None  # the pod's agent sets it: the hours it has left
    try:
        summary = run(job["spec"], job["rows"], argv[1], emit, grader_fn(job["spec"].get("extra", {}).get("grader")),
                      time_cap_s=cap)
        emit({"event": "done", "adapter": argv[1], **summary})
        return 0
    except Exception as e:  # noqa: BLE001
        emit({"event": "error", "error": f"{type(e).__name__}: {e}"})
        return 1


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))

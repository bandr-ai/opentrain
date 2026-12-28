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
* ``opd`` (on-policy distillation): the student answers, a frozen teacher of the same tokenizer scores every
  token it wrote, and the student is pushed toward the teacher there. By default in three stages, each with the
  GPU to itself: sample the starting student, score with the teacher, train (``algorithm._opd_fixed``).
* ``rl`` (GRPO): per prompt a group of ``k`` samples, reward from the grader, advantage = reward minus
  the group mean (no std division, Dr. GRPO, Liu et al. 2025), token-mean loss (DAPO, Yu et al. 2025),
  one optimizer step per batch, so the update is on-policy and needs no ratio clipping.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import time
from collections.abc import Callable
from typing import Any

try:  # the package (opentrain.recipes.backends), or loose files next to each other on a GPU
    from opentrain.recipes.backends import adapter_names, algorithm, checkpoints
    from opentrain.recipes.data.windows import split_windows
except ImportError:
    import algorithm
    import checkpoints

    try:
        import adapter_names
    except ImportError:  # RunPod ships this file without it, and starts no run from an adapter
        adapter_names = None

    from windows import split_windows

# The method constants and the sampling recipes live in ``algorithm``; these names stay importable here.
METHODS, DEFAULTS, settings = algorithm.METHODS, algorithm.DEFAULTS, algorithm.settings
_sampler_share = algorithm._defaults.sampler_share
THINK_END, final_answer, cosine = algorithm.THINK_END, algorithm.final_answer, algorithm.cosine


# ---------------------------------------------------------------------------- shared pieces


def render(tokenizer, messages: list[dict[str, Any]], *, generation: bool, thinking: bool = False) -> list[int]:
    """Chat-template token ids. ``thinking`` is the run's one thinking setting (``extra.thinking``: the dataset's
    ``inference.thinking``, which evals and serving use too; ``models.thinking_for``). Off by default: answers
    are trained, scored and served without a thinking block. Templates that do not know the flag ignore it."""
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
    kw.update(row.get("chat_template_kwargs") or {})  # the run's thinking switch, as every trainer renders it

    def count(r: dict[str, Any]) -> int:
        text = tok.apply_chat_template(_unmasked(r["messages"]), tokenize=False, **kw)
        return len(tok(text, add_special_tokens=False)["input_ids"])

    whole = {**row, "messages": msgs}
    out = []
    for w in [whole] if count(whole) <= max_tokens else split_windows(whole, max_tokens, count, skipped):
        out += _window_tokens(tok, w["messages"], kw, max_tokens)
    return out


def _unmasked(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The messages as the chat template expects them: without OpenTrain's ``train`` flag."""
    return [{k: v for k, v in m.items() if k != "train"} for m in msgs]


def _window_tokens(tok, msgs: list[dict[str, Any]], kw: dict[str, Any], max_tokens: int) -> list[dict[str, list[int]]]:
    trained = [m.get("train", True) is not False for m in msgs]  # ``train: false`` turns are context, not targets
    msgs = _unmasked(msgs)

    def encode(text: str, spans: list[tuple[int, int]]) -> dict[str, list[int]]:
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
        if not through.startswith(before) or len(through) <= len(before):
            raise ValueError(f"cannot find assistant turn {i} in the rendered conversation")
        stable = stable and full.startswith(through)
        if trained[i]:
            turns.append((before, through))
    if not turns:  # every assistant turn masked: nothing to learn from this window
        return []
    spans = None if stable else chatml_spans(full, msgs, trained)
    if stable:
        out = [encode(full, [(len(b), len(t)) for b, t in turns])]
    elif spans is not None:  # one render, each turn found in it: no per-turn copies of the conversation
        out = [encode(full, spans)]
    else:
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


def turn_end(template: Any, specials: dict[int, str], eos: Any) -> list[int]:
    """The special token the chat template writes right after a message's content (ChatML's ``<|im_end|>``,
    Llama's ``<|eot_id|>``, Gemma's ``<end_of_turn>``), as ``[id]``, when it is not already a stop token (``eos``: an
    id or a set of them). A base model's tokenizer often stops only at end-of-text, so without it a model trained on
    the template's turns would keep writing past its answer. Read from the template's text: of the special tokens,
    the one most often written first right after ``content``; none found: ``[]``."""
    if isinstance(template, list):
        template = " ".join(str(t.get("template", "")) for t in template if isinstance(t, dict))
    template = str(template or "")
    stops = set(eos) if isinstance(eos, (set, list, tuple)) else {eos}
    hits: dict[int, int] = {}
    for m in re.finditer(r"content", template):
        span = template[m.end():m.end() + 30]  # written right after it, not a later turn's start
        first = min(((span.find(text), tid) for tid, text in specials.items() if text and text in span), default=None)
        if first is not None:  # the special token written first after this content
            hits[first[1]] = hits.get(first[1], 0) + 1
    best = max(hits, key=hits.get) if hits else None
    return [best] if best is not None and best not in stops else []  # already a stop token: nothing to add


# ---------------------------------------------------------------------------- an untrained turn-end row
#
# A base model's tokenizer may carry its chat template's turn-end token without the model ever having seen it in
# pretraining: that token's output row (the embedding row, when the embeddings are tied) keeps its initial value.
# LoRA on the linear layers moves only the hidden state, so a model trained to end its answers with that token
# rarely emits it, and the push toward that row lifts every other never-seen row with it (they all kept the same
# value): greedy decoding writes junk tokens after the answer until max_tokens. Measured, not assumed: the row's
# norm against the median of the vocabulary's rows, and whether it is a copy of another never-used row (another
# special token, or a padding row past the tokenizer). An instruct model's turn-end row can be small too, but it is
# its own vector; an untrained one is the same vector as the rows no text ever reached.

UNTRAINED_NORM = 0.5
"""A row under this fraction of the median row norm is small enough to be untrained..."""
TWIN_COS = 0.98
"""...when it is (nearly) the same vector as another never-used row (cosine at least this)."""
TINY_NORM = 0.1
"""A row under this fraction of the median is untrained whatever it resembles (zeroed rows)."""


def _norm(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def _cos(a: list[float], b: list[float]) -> float:
    na, nb = _norm(a), _norm(b)
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


def row_plan(rows: int, regular: int, target: int, eos: int | None, specials: Any) -> dict[str, Any]:
    """Which rows of the output matrix the check reads: ``sample`` (8 runs of 16 ordinary-token rows spread over
    ``[0, regular)``, for the median norm), ``twins`` (the other special tokens nearest ``target``, and the last
    padding row when the matrix is larger than the tokenizer), ``target`` and ``eos``."""
    regular = max(1, min(int(regular), int(rows)))
    block = min(16, regular)
    starts = sorted({min(regular - block, max(0, int(regular * (k + 0.5) / 8) - block // 2)) for k in range(8)})
    sample = sorted({i for s in starts for i in range(s, s + block)})
    others = sorted((int(i) for i in specials if int(i) not in (target, eos) and 0 <= int(i) < rows),
                    key=lambda i: abs(i - target))[:16]
    known = max([target, *(int(i) for i in specials), *([eos] if eos is not None else [])])
    if rows - 1 > known:  # rows past every token the tokenizer has: never seen in any text
        others.append(rows - 1)
    return {"sample": sample, "twins": sorted(set(others)), "target": int(target),
            "eos": int(eos) if eos is not None and 0 <= int(eos) < rows else None}


def row_stats(v: list[float], median: float, twins: list[list[float]]) -> dict[str, Any]:
    """One row against the vocabulary: its norm, the median's, the nearest never-used row's cosine, untrained or
    not (``UNTRAINED_NORM``, ``TWIN_COS``, ``TINY_NORM``)."""
    n = _norm(v)
    ratio = n / median if median else 0.0
    twin = max((_cos(v, t) for t in twins), default=0.0)
    return {"norm": round(n, 4), "ratio": round(ratio, 3), "twin_cos": round(twin, 3),
            "untrained": ratio < UNTRAINED_NORM and (twin >= TWIN_COS or ratio < TINY_NORM)}


def row_verdict(vectors: dict[int, list[float]], plan: dict[str, Any]) -> dict[str, Any]:
    """The measured verdict on ``plan``'s target (the turn-end token) and eos, from the rows read
    (``{id: vector}``, the output matrix's)."""
    norms = sorted(_norm(vectors[i]) for i in plan["sample"] if i in vectors)
    median = norms[len(norms) // 2] if len(norms) % 2 else (norms[len(norms) // 2 - 1] + norms[len(norms) // 2]) / 2
    twins = {i: vectors[i] for i in plan["twins"] if i in vectors}
    t, e = plan["target"], plan["eos"]
    out = {"id": t, "median": round(median, 4), **row_stats(vectors[t], median, list(twins.values()))}
    if e is not None and e in vectors and e != t:
        others = [v for i, v in twins.items() if i != e] + [vectors[t]]
        es = row_stats(vectors[e], median, others)
        out.update(eos_id=e, eos_norm=es["norm"], eos_trained=not es["untrained"])
    return out


def _decode(raw: bytes, dtype: str, dim: int) -> list[list[float]]:
    """Rows of a safetensors tensor from their bytes: BF16, F16 or F32."""
    import struct

    if dtype == "BF16":
        ints = struct.unpack(f"<{len(raw) // 2}H", raw)
        flat = list(struct.unpack(f"<{len(ints)}f", struct.pack(f"<{len(ints)}I", *(x << 16 for x in ints))))
    elif dtype == "F16":
        flat = list(struct.unpack(f"<{len(raw) // 2}e", raw))
    elif dtype == "F32":
        flat = list(struct.unpack(f"<{len(raw) // 4}f", raw))
    else:
        raise ValueError(f"cannot read {dtype} rows")
    return [flat[i:i + dim] for i in range(0, len(flat), dim)]


OUTPUT_TENSORS = ("lm_head.weight", "embed_out.weight")
INPUT_TENSORS = ("embed_tokens.weight", "wte.weight", "word_embeddings.weight", "tok_embeddings.weight")


def checkpoint_rows(get_json: Callable[[str], Any], get_bytes: Callable[[str, int, int], bytes],
                    ids_of: Callable[[int], dict[str, Any]]) -> tuple[dict[int, list[float]], dict[str, Any], str]:
    """Rows of a checkpoint's output matrix (its own output layer, else the tied input embeddings), read from the
    safetensors files without loading them: the index, one file's header, then only the rows ``ids_of(rows)`` names
    (``row_plan``), in a few contiguous reads. ``get_json(file)`` raises ``FileNotFoundError`` for a file that is not
    there; ``get_bytes(file, start, end)`` reads bytes ``start..end`` inclusive."""
    import struct

    try:
        files = dict(get_json("model.safetensors.index.json")["weight_map"])
    except FileNotFoundError:
        files = None
    names = list(files) if files else None
    header: dict[str, Any] | None = None
    if names is None:  # one file: its header names the tensors
        n = struct.unpack("<Q", get_bytes("model.safetensors", 0, 7))[0]
        header = json.loads(get_bytes("model.safetensors", 8, 8 + n - 1))
        names, files = [k for k in header if k != "__metadata__"], {}
    pick = next((k for suffix in (*OUTPUT_TENSORS, *INPUT_TENSORS) for k in sorted(names, key=len)
                 if k.endswith(suffix)), None)
    if pick is None:
        raise ValueError("no embedding or output tensor in the checkpoint")
    fname = (files or {}).get(pick, "model.safetensors")
    if header is None or fname != "model.safetensors":
        n = struct.unpack("<Q", get_bytes(fname, 0, 7))[0]
        header = json.loads(get_bytes(fname, 8, 8 + n - 1))
    t = header[pick]
    rows, dim = int(t["shape"][0]), int(t["shape"][1])
    size = {"BF16": 2, "F16": 2, "F32": 4}.get(t["dtype"])
    if len(t["shape"]) != 2 or size is None:
        raise ValueError(f"{pick} is {t['dtype']} {t['shape']}: not rows this check reads")
    plan = ids_of(rows)
    want = sorted({*plan["sample"], *plan["twins"], plan["target"], *([plan["eos"]] if plan["eos"] is not None else [])})
    runs: list[list[int]] = []
    for i in want:  # contiguous reads: a gap of a few rows is cheaper read than asked for again
        if runs and i - runs[-1][1] <= 4:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    base = 8 + n + int(t["data_offsets"][0])
    out: dict[int, list[float]] = {}
    for a, b in runs:
        raw = get_bytes(fname, base + a * dim * size, base + (b + 1) * dim * size - 1)
        for k, row in enumerate(_decode(raw, t["dtype"], dim)):
            out[a + k] = row
    return out, plan, pick


def tokenizer_facts(tok) -> dict[str, Any]:
    """What the check needs from a loaded tokenizer: its special tokens, eos, the template's turn end and how many
    ordinary tokens come before the added ones."""
    specials = {int(i): t.content for i, t in (getattr(tok, "added_tokens_decoder", None) or {}).items()
                if getattr(t, "special", False)}
    eos = getattr(tok, "eos_token_id", None)
    turn = turn_end(getattr(tok, "chat_template", None) or "", specials, set())
    return {"specials": specials, "eos": eos, "turn_end": turn[0] if turn else None,
            "regular": int(getattr(tok, "vocab_size", 0) or (min(specials) if specials else 0))}


def measure_turn_end(facts: dict[str, Any], *, model=None, get_json=None, get_bytes=None) -> dict[str, Any] | None:
    """The turn-end row's verdict (``row_verdict``) with its token's text, from the loaded ``model``'s output matrix
    when there is one (no extra read: the weights are on the GPU), else from the checkpoint's files
    (``checkpoint_rows``). None when the template has no turn-end token."""
    t = facts.get("turn_end")
    if t is None:
        return None

    def ids_of(rows: int) -> dict[str, Any]:
        return row_plan(rows, facts.get("regular") or rows, t, facts.get("eos"), facts.get("specials") or {})

    if model is not None:
        out_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
        w = (out_emb if out_emb is not None else model.get_input_embeddings()).weight
        plan = ids_of(int(w.shape[0]))
        ids = sorted({*plan["sample"], *plan["twins"], t, *([plan["eos"]] if plan["eos"] is not None else [])})
        vectors = {i: w[i].detach().float().cpu().tolist() for i in ids}
    else:
        vectors, plan, _ = checkpoint_rows(get_json, get_bytes, ids_of)
    specials = facts.get("specials") or {}
    v = row_verdict(vectors, plan)
    v["token"] = specials.get(t, str(t))
    if v.get("eos_id") is not None:
        v["eos"] = specials.get(v["eos_id"], str(v["eos_id"]))
    return v


def hub_reader(model_id: str, timeout: float = 20) -> tuple[Callable[[str], Any], Callable[[str, int, int], bytes]]:
    """``(get_json, get_bytes)`` over a local checkpoint folder, or the Hub's files by HTTP range reads (with the
    person's token when one is set): what ``checkpoint_rows`` reads."""
    import urllib.error
    import urllib.parse
    import urllib.request

    if os.path.isdir(model_id):
        def local_json(name: str) -> Any:
            p = os.path.join(model_id, name)
            if not os.path.isfile(p):
                raise FileNotFoundError(p)
            with open(p) as f:
                return json.load(f)

        def local_bytes(name: str, a: int, b: int) -> bytes:
            with open(os.path.join(model_id, name), "rb") as f:
                f.seek(a)
                return f.read(b - a + 1)

        return local_json, local_bytes
    root = f"https://huggingface.co/{urllib.parse.quote(model_id, safe='/')}/resolve/main/"
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    def get(name: str, rng: tuple[int, int] | None = None) -> bytes:
        headers = {"User-Agent": "opentrain", **({"Authorization": f"Bearer {token}"} if token else {}),
                   **({"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {})}
        for attempt in range(3):
            try:
                with urllib.request.urlopen(urllib.request.Request(root + name, headers=headers),  # noqa: S310
                                            timeout=timeout) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    raise FileNotFoundError(name) from None
                if attempt == 2:
                    raise
            except OSError:
                if attempt == 2:
                    raise
            time.sleep(1 + attempt)
        raise OSError(name)

    return (lambda name: json.loads(get(name))), (lambda name, a, b: get(name, (a, b)))


def turn_end_note(v: dict[str, Any] | None) -> str | None:
    """One plain line for the job log or the agent when the turn-end row is untrained, else None."""
    if not v or not v.get("untrained"):
        return None
    eos = (f"; eos {v['eos']} is {v['eos_norm']:.2f}" + ("" if v.get("eos_trained") else ", untrained too")) \
        if v.get("eos") else ""
    return (f"the base model's turn-end token {v['token']} is untrained here (norm {v['norm']:.2f} against a "
            f"{v['median']:.2f} median row{eos})")


def eos_target(v: dict[str, Any] | None) -> tuple[int, int] | None:
    """``(turn-end id, eos id)`` when answers should end on eos instead: the turn-end row is untrained and eos is
    a trained row, so a model can learn to emit it; every inference path already stops on eos."""
    if v and v.get("untrained") and v.get("eos_trained") and v.get("eos_id") is not None:
        return int(v["id"]), int(v["eos_id"])
    return None


def end_with_eos(examples: list[dict[str, Any]], swap: tuple[int, int] | None) -> int:
    """Make each answer's target end on eos where it ended on the untrained turn-end token (``eos_target``), in
    place; returns how many targets changed.

    Why this and not training the token's row: PEFT's ``trainable_token_indices`` (peft 0.22, pinned) would train
    it, but the adapter then carries ``trainable_tokens_delta`` weights that vLLM (0.34, pinned) refuses to load as
    a LoRA ("unsupported LoRA weight"), and vLLM is both the server and the RL sampler, which reloads the adapter
    every step; serving merged full weights instead would change how every version is stored and served. Ending
    the target on eos needs no new weights: eos is a row the model already emits, every inference path stops on it,
    and the inputs keep the template's turn-end token, so later turns read as the template renders them.

    An example is a masked trace (``labels``: the turn-end label becomes eos, the input stays) or a prompt-answer
    item (``a``: its last token, input and target at once, as nothing follows it)."""
    if not swap:
        return 0
    turn, eos = swap
    changed = 0
    for ex in examples:
        if "labels" in ex:
            labels = ex["labels"]
            for k, t in enumerate(labels):
                if t == turn:
                    labels[k] = eos
                    changed += 1
        elif ex.get("a") and ex["a"][-1] == turn:
            ex["a"] = [*ex["a"][:-1], eos]
            changed += 1
        elif isinstance(ex.get("trace"), dict):
            changed += end_with_eos([ex["trace"]], swap)
    return changed


def turn_end_fix(tok, log: Callable[[str], None], *, model=None, model_id: str | None = None) -> tuple[int, int] | None:
    """Measure the turn-end row (on ``model`` when loaded, else from ``model_id``'s files) and say what it found in
    one plain line; ``(turn-end, eos)`` to retarget with (``end_with_eos``), or None. A check that cannot run says
    so and changes nothing."""
    try:
        facts = tokenizer_facts(tok)
    except Exception:  # noqa: BLE001 - a tokenizer without these facts: nothing to measure
        return None
    if facts["turn_end"] is None or facts["turn_end"] == facts["eos"]:
        return None  # the template ends turns on eos, or has no turn-end token: inference stops on what it learns
    try:
        if model is not None:
            v = measure_turn_end(facts, model=model)
        else:
            get_json, get_bytes = hub_reader(str(model_id))
            v = measure_turn_end(facts, get_json=get_json, get_bytes=get_bytes)
    except Exception as e:  # noqa: BLE001 - a check, never the reason a paid run fails
        log(f"the turn-end token's row was not measured ({type(e).__name__}: {e})")
        return None
    note = turn_end_note(v)
    if not note:
        return None
    swap = eos_target(v)
    if swap:
        log(f"{note}: ending each answer's target on {v['eos']} instead, which inference stops on")
    else:
        log(f"{note}: no trained end token to end answers on; check a few generations stop before a long run")
    return swap


def too_long_note(skipped: list[dict[str, Any]], max_tokens: int) -> str:
    """What was left out because a single turn did not fit any window: said out loud, never truncated."""
    biggest = max(t["tokens"] for t in skipped)
    return (f"left out {len(skipped)} turn(s) too long for any {max_tokens}-token window, each with its results "
            f"(largest {biggest} tokens, in {len({t['trace'] for t in skipped})} session(s)); nothing was truncated. "
            "Raise max_tokens to train them.")


def windowed(tok, rows: list[dict[str, Any]], max_tokens: int, log: Callable[[str], None]) -> list[dict[str, Any]]:
    """``trace_tokens`` over many rows, saying how many windows they became and which turns were too long."""
    skipped: list[dict[str, Any]] = []
    out = [ex for r in rows for ex in trace_tokens(tok, r, max_tokens, skipped)]
    log(f"{len(rows)} conversations -> {len(out)} training examples in windows of at most {max_tokens} tokens; "
        "nothing truncated")
    if skipped:
        log(too_long_note(skipped, max_tokens))
    return out


def multi_turn(row: dict[str, Any]) -> bool:
    """A row the plain prompt-completion path would flatten: a whole conversation, tool specs, or an
    answer that calls tools."""
    return bool(row.get("messages") or row.get("tools")
                or any(m.get("tool_calls") for m in row.get("completion") or [])
                or any(m.get("role") in ("assistant", "tool") for m in row.get("prompt") or []))


def _trailing(tokenizer) -> set[int]:
    return {i for i in tokenizer.encode("\n", add_special_tokens=False)}


ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]
ATTENTION_NAMES = {*ATTENTION, "qkv_proj", "query_key_value", "c_attn", "Wqkv", "out_proj", "query", "key", "value",
                   "self_attn", "attn"}
MLP_NAMES = {"gate_proj", "up_proj", "down_proj", "gate_up_proj", "fc1", "fc2", "c_fc", "w1", "w2", "w3", "mlp",
             "experts"}
"""Module names that are attention or MLP layers across families: what a switch-only trainer (Tinker, River) can map a
list of modules to."""


def lora_target_of(value: Any) -> Any:
    """``extra.lora_target`` as the loops read it: "all" (every linear layer, the default), "attention", or a list of
    module names (``["q_proj", "v_proj"]``, PEFT's ``target_modules``); None for anything else, which no loop takes."""
    if value in (None, "", "all", "all-linear", "all_linear"):
        return "all"
    if value == "attention":
        return "attention"
    if isinstance(value, (list, tuple)) and value and all(isinstance(x, str) and x.strip() for x in value):
        return [x.strip() for x in value]
    return None


def lora_targets(s: dict[str, Any]) -> Any:
    """PEFT's ``target_modules`` for ``extra.lora_target``: "all-linear" (the default), the attention projections
    only (MLP and experts stay as they were), or the module names asked for. A value no loop takes is refused, never
    trained as all-linear in its place (``frameworks.check`` refuses it before a job starts)."""
    t = lora_target_of(s.get("lora_target"))
    if t is None:
        raise ValueError(f"lora_target {s.get('lora_target')!r}: use all, attention or a list of module names")
    return ATTENTION if t == "attention" else "all-linear" if t == "all" else t


def lora_switches(value: Any) -> dict[str, bool] | None:
    """A switch-only trainer's switches (Tinker, River: ``train_attn``, ``train_mlp``, ``train_unembed``) for
    ``extra.lora_target``: {} for every layer, attention only, or the nearest switches to a list of modules (its
    attention names turn on attention, its MLP names the MLP, ``lm_head`` the output layer). None: the value, or a
    module in the list, has no switch."""
    t = lora_target_of(value)
    if t is None:
        return None
    if t == "all":
        return {}
    if t == "attention":
        return {"train_mlp": False, "train_attn": True, "train_unembed": False}
    names = {n.split(".")[-1] for n in t}
    if names - ATTENTION_NAMES - MLP_NAMES - {"lm_head"}:
        return None
    return {"train_mlp": bool(names & MLP_NAMES), "train_attn": bool(names & ATTENTION_NAMES),
            "train_unembed": "lm_head" in names}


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


def end_tokens(tok, model) -> set[int]:
    """Every token ``model`` may end an answer on: its tokenizer's eos, its generation config's, and what its chat
    template closes a turn with."""
    stops = {tok.eos_token_id}
    gc = getattr(model, "generation_config", None)
    e = getattr(gc, "eos_token_id", None)
    stops |= set(e if isinstance(e, list) else [e] if e is not None else [])
    specials = {int(i): t.content for i, t in (getattr(tok, "added_tokens_decoder", None) or {}).items()
                if getattr(t, "special", False)}
    stops |= set(turn_end(getattr(tok, "chat_template", None) or "", specials, stops))
    return {s for s in stops if s is not None}


ROLLOUTS_FILE = os.path.join("checkpoints", "rollouts.jsonl")
"""On-policy distillation's scored answers, among the run's saves: they hold training prompts, and every export,
upload and copy of an adapter leaves ``checkpoints`` out."""


class Policy:
    """The trainable model (base + LoRA), its optimizer, and a sampler that follows its weights."""

    def __init__(self, spec: dict[str, Any], out_dir: str, log: Callable[[str], None], tok=None):
        import torch
        from peft import LoraConfig, get_peft_model

        self.spec, self.out_dir, self.log = spec, out_dir, log
        self.stop = _stopper(None, log)
        self.s = settings(spec)
        mps = getattr(torch.backends, "mps", None)
        self.device = "cuda" if torch.cuda.is_available() else "mps" if mps and mps.is_available() else "cpu"
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.tok = tok or load_tokenizer(spec["base_model"])
        self.vllm = None
        self.version = 0
        self.lora_dir: str | None = None
        self.done = 0  # optimizer steps taken (a resumed run, or an agent-RL round, counts the earlier ones too)
        self.rounds_done = 0  # rejection rounds finished: saved with the step, so a resumed run skips them
        self.seed = int(self.s.get("seed", 0))
        self.staged = spec.get("method") == "opd" and self.s.get("rollouts") == "fixed"  # one model on the GPU at a time
        self._asleep = False  # the sampler gave its memory back (``rest_sampler``)
        self._held: tuple[int, list[Any]] | None = None  # the last healthy adapter (``hold``)
        self._ends: set[int] = set()  # the teacher's end tokens, counted with the student's as one
        self._sampled = 0  # sampling calls so far: with the seed and the step, each call's sampling seed
        torch.manual_seed(self.seed)  # the adapter's initial weights and transformers' sampling follow the seed
        self.saves: dict[str, Any] | None = None  # set by ``run``: where and how often to save
        if self.device == "cuda" and spec.get("method") != "sft" and not self.s.get("no_vllm"):
            self._start_vllm()  # before the training model, so vLLM sizes its memory against a free GPU
        model = load_lm(spec["base_model"], self.dtype).to(self.device)
        model.config.use_cache = False
        if self.device == "cuda":
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        r = int(spec["lora_rank"])
        alpha: float = 2 * r
        targets = lora_targets(self.s)
        if (init := (spec.get("extra") or {}).get("init_dir")) and adapter_names:  # the shape of the adapter it goes on from
            was = adapter_names.shape(init)
            r, alpha, targets = was["r"], was["lora_alpha"], was["target_modules"] or targets
        self.model = get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0,
                                                      target_modules=targets, task_type="CAUSAL_LM"))
        log(f"LoRA rank {r} on {'every linear layer' if targets == 'all-linear' else targets if isinstance(targets, str) else ', '.join(targets)}, "
            f"training on {self.device}")
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(params, lr=float(spec["learning_rate"]), betas=(algorithm.ADAM["beta1"], algorithm.ADAM["beta2"]),
                                     weight_decay=0.0)
        self.params = params

    # -- sampling

    def _start_vllm(self) -> None:
        try:
            from vllm import LLM
        except ImportError:
            self.log("vLLM is not installed: sampling with transformers (slower)")
            return
        mem = float(self.s.get("vllm_memory") or _sampler_share(str(self.spec.get("method")), self.s.get("rollouts")))
        rank = next(x for x in (8, 16, 32, 64, 128, 256) if x >= int(self.spec["lora_rank"]))
        limit = sampler_len(self.spec, self.s)
        self.vllm = LLM(model=self.spec["base_model"], enable_lora=True, max_lora_rank=rank, max_loras=1,
                        gpu_memory_utilization=mem, max_model_len=limit,
                        enforce_eager=True, seed=int(self.s.get("seed", 0)),
                        **({"enable_sleep_mode": True} if self.staged else {}))
        self.log(f"vLLM sampler up ({mem:.0%} of GPU memory, {limit}-token context)")

    def sync(self) -> None:
        """Make the sampler follow the current weights: save the adapter, point vLLM at it."""
        self.version += 1
        if self.vllm is None:
            return
        d = os.path.join(tempfile.gettempdir(), "opentrain-policy", str(os.getpid()), str(self.version))
        self.model.save_pretrained(d)
        old, self.lora_dir = self.lora_dir, d
        if old and old != d:
            # one adapter copy per optimizer step would fill the disk on a long run; vLLM asks for the new
            # version's id from now on and keeps the ones it loaded in memory, so the old folder is not read again
            shutil.rmtree(old, ignore_errors=True)

    def sample(self, prompts: list[list[int]], n: int, temperature: float, max_new: int) -> list[list[list[int]]]:
        """``n`` completions (token ids, end-of-turn included when the model stopped) per prompt."""
        if self.vllm is not None:
            if self._asleep:
                self._free()
                self.vllm.wake_up()
                self._asleep = False
            from vllm import SamplingParams
            from vllm.lora.request import LoRARequest

            # a base model's own eos is only the end of a text: its template's turn end stops it too, as in evals
            sp = SamplingParams(n=n, temperature=temperature, top_p=1.0, max_tokens=max_new,
                                seed=self.sampling_seed(), stop_token_ids=sorted(self._stops()))
            lora = LoRARequest(f"policy-{self.version}", self.version, self.lora_dir) if self.lora_dir else None
            outs = self.vllm.generate([{"prompt_token_ids": p} for p in prompts], sp, lora_request=lora,
                                      use_tqdm=False)
            return [[list(c.token_ids) for c in o.outputs] for o in outs]
        return self._hf_sample(prompts, n, temperature, max_new)

    def rest_sampler(self) -> None:
        """Give the sampler's GPU memory back until the next ``sample``: vLLM's sleep level 1 keeps its weights in
        main memory (docs.vllm.ai, Sleep Mode, read for 0.34.0). Only a staged run starts it able to."""
        if self.vllm is None or not self.staged or self._asleep:
            return
        self.vllm.sleep(level=1)
        self._asleep = True
        self._free()

    def _free(self) -> None:
        import gc

        import torch

        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()

    def sampling_seed(self) -> int:
        """The seed of the next sampling call, from the spec's seed, the optimizer step and the calls before it at
        that step, so the same spec samples the same answers run after run (not a fresh random number)."""
        self._sampled += 1
        return (self.seed * 1_000_003 + self.done * 10_007 + self._sampled) % (2**31 - 1)

    def finished(self, ids: list[int]) -> bool:
        """Whether a sampled completion ended on its own (an end-of-turn token), not cut off at ``max_new``."""
        return bool(ids) and ids[-1] in self._stops()

    def _hf_sample(self, prompts, n, temperature, max_new):
        import torch

        torch.manual_seed(self.sampling_seed())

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
        return end_tokens(self.tok, self.model)

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)

    # -- training

    def logprobs(self, model, seqs: list[tuple[list[int], list[int]]], grad: bool, ends: set[int] | None = None):
        """Per-token logprobs of each completion given its prompt, as a list of 1-D tensors. Sequences
        are right-padded into one batch, so this is one forward pass per call. ``ends``: tokens that all mean "the
        answer is over"; where one was sampled, the probability of any of them."""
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
                lps = torch.log_softmax(lg, -1)
                lp = lps.gather(-1, tgt)[:, 0]
                if ends and (at := [j for j, t in enumerate(c) if t in ends]):
                    ids_ = torch.tensor(sorted(e for e in ends if e < lps.shape[-1]), device=self.device)
                    lp = lp.clone()
                    lp[at] = lps[at][:, ids_].logsumexp(-1)
                out.append(lp)
        return out

    def no_grad_logprobs(self, model, seqs, ends: set[int] | None = None):
        """``logprobs`` in micro-batches of similar length, so little of a batch is padding; in ``seqs``' order."""
        micro = int(self.s.get("micro_batch", 8))
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]) + len(seqs[i][1]))
        out: list[Any] = [None] * len(seqs)
        at = 0
        while at < len(order):
            idx = order[at:at + micro]
            try:
                got = self.logprobs(model, [seqs[i] for i in idx], False, ends)
            except Exception as exc:  # noqa: BLE001 - only running out of memory is handled
                micro = self._smaller(exc, len(idx))
                continue
            for i, lp in zip(idx, got):
                out[i] = lp
            at += micro
        return out

    def _smaller(self, exc: Exception, micro: int) -> int:
        """Half the micro-batch after ``exc`` said it did not fit in memory, kept for the rest of the run (the update
        is the same: token means are over the whole batch); any other failure, or a single sequence, is raised."""
        import torch

        if not isinstance(exc, torch.cuda.OutOfMemoryError) or micro <= 1:
            raise exc
        exc.__traceback__ = None  # it holds the failed pass's tensors
        self._free()
        self.s["micro_batch"] = micro // 2
        self.log(f"{micro} sequences at once do not fit in memory: {micro // 2} from now on")
        return micro // 2

    # -- the policy operations ``algorithm`` uses for on-policy distillation

    teacher = None

    def load_teacher(self, teacher_id: str) -> None:
        """Load a frozen teacher next to the student (in its place, when the run is staged: the student waits in main
        memory until ``drop_teacher``); refuse one that tokenizes differently."""
        from transformers import AutoTokenizer

        ttok = AutoTokenizer.from_pretrained(teacher_id)
        probe = "Natalia sold 48 clips in April. <|im_end|> 12 + 7 = 19 ✓"
        if ttok.encode(probe, add_special_tokens=False) != self.tok.encode(probe, add_special_tokens=False):
            raise ValueError(f"teacher {teacher_id} tokenizes differently from {self.spec['base_model']}; "
                             "on-policy distillation needs a teacher of the same family")
        if self.staged and self.device == "cuda":
            self.model.to("cpu")
            self._free()
        self.teacher = load_lm(teacher_id, self.dtype).to(self.device).eval()
        theirs = end_tokens(ttok, self.teacher)
        if theirs != (mine := self._stops()):
            # a base student and a chat teacher end their answers on different tokens: scored apart, the student
            # would be taught never to stop (arXiv 2609.20511)
            self.log(f"the teacher ends answers on {ttok.convert_ids_to_tokens(sorted(theirs))}, the student on "
                     f"{self.tok.convert_ids_to_tokens(sorted(mine))}: scored as one end")
        self._ends = theirs

    def token_logprobs(self, seqs: list[tuple[list[int], list[int]]], teacher: bool = False) -> list[list[float]]:
        """Per-token logprobs of each completion, under the teacher or the current policy (no gradient). Where an
        answer ended, the probability of ending: each model's end tokens count as one."""
        mine = self._stops()
        ends = mine | self._ends if teacher else mine
        return [lp.tolist() for lp in self.no_grad_logprobs(self.teacher if teacher else self.model, seqs, ends)]

    def top_tokens(self, seqs: list[tuple[list[int], list[int]]], k: int, positions: list[list[int]],
                   teacher: bool = False) -> list[list[list[int]]]:
        """The ``k`` likeliest next tokens at ``positions`` of each completion (0: its first token)."""
        import torch

        model, out = self.teacher if teacher else self.model, []
        for (p, c), at in zip(seqs, positions):
            with torch.no_grad():
                logits = model(input_ids=torch.tensor([p + c], device=self.device)).logits[0]
                rows = logits[torch.tensor([len(p) - 1 + i for i in at], device=self.device)]
                out.append(rows.topk(min(k, rows.shape[-1]), -1).indices.tolist())
        return out

    def drop_teacher(self) -> None:
        self.teacher = None
        self._free()
        if self.staged and self.device == "cuda":
            self.model.to(self.device)

    # -- the last healthy weights, and the scored answers a restart or another run can use

    def hold(self) -> None:
        """Keep a copy of the adapter as it stands, in main memory."""
        self._held = (self.done, [p.detach().to("cpu", copy=True) for p in self.params])

    def go_back(self) -> int | None:
        """The adapter back as ``hold`` last kept it; the step it was kept at, or None when it never was. This run's
        saves made after it (all of them, when it never was) are removed, so nothing resumes from them."""
        import torch

        step, kept = self._held or (None, [])
        with torch.no_grad():
            for p, was in zip(self.params, kept):
                p.copy_(was)
        self.done = step or 0
        if self.saves:
            for n, path in checkpoints.saves(self.saves["root"]):
                if n > self.done:
                    shutil.rmtree(path, ignore_errors=True)
            self.saves["on_file"]()
        return step

    def _rollouts_key(self) -> dict[str, Any]:
        """What the kept answers depend on: who wrote them, who scored them, and how they were sampled."""
        extra = self.spec.get("extra") or {}
        return {"student": self.spec["base_model"], "from": extra.get("init_from"), "teacher": self.s.get("teacher"),
                "max_new_tokens": int(self.s["max_new_tokens"]), "temperature": float(self.s["temperature"]),
                "thinking": bool(self.s.get("thinking"))}

    def keep_rollouts(self, head: dict[str, Any], rows: list[Any]) -> None:
        """Write the scored answers among the run's saves: one line of what they are, then ``[prompt, answer, teacher
        logprobs]`` a line. Written whole or not at all."""
        path = os.path.join(self.out_dir, ROLLOUTS_FILE)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".part", "w") as f:
            f.write(json.dumps({**head, "key": self._rollouts_key()}) + "\n")
            for row in rows:
                f.write(json.dumps(row) + "\n")
        os.replace(path + ".part", path)
        if self.saves:
            self.saves["on_file"]()
        if name := (self.spec.get("extra") or {}).get("rollouts_name"):
            self.log(f"kept {len(rows)} scored answers: rollouts_from={name} trains on them again (another learning "
                     "rate, rank or number of steps) without sampling or scoring")

    def kept_rollouts(self) -> dict[str, Any] | None:
        """The answers this run already kept (its container restarted, or it resumes a job that had them), or those
        of the run ``rollouts_from`` names, which must be the same student, teacher and sampling."""
        extra = self.spec.get("extra") or {}
        named = extra.get("rollouts_dir")
        dirs = [self.out_dir, named, os.path.dirname(os.path.normpath(extra.get("resume_dir") or "")) or None]
        for d in dirs:
            path = os.path.join(d, ROLLOUTS_FILE) if d else ""
            if not path or not os.path.isfile(path):
                continue
            with open(path) as f:
                head = json.loads(f.readline())
                key, was = self._rollouts_key(), head.get("key") or {}
                if differs := [k for k in key if key[k] != was.get(k)]:
                    if d == named:
                        raise ValueError(f"rollouts_from {extra.get('rollouts_from')}: its answers were made with another "
                                         + ", ".join(f"{k} ({was.get(k)}, here {key[k]})" for k in differs))
                    continue
                rows = [json.loads(line) for line in f if line.strip()]
            if d != self.out_dir:  # this run's own copy: its restart, or a run that names it, looks here
                mine = os.path.join(self.out_dir, ROLLOUTS_FILE)
                os.makedirs(os.path.dirname(mine), exist_ok=True)
                shutil.copyfile(path, mine + ".part")
                os.replace(mine + ".part", mine)
                if self.saves:
                    self.saves["on_file"]()
            return {"head": head, "rows": rows}
        if named:
            raise ValueError(f"rollouts_from {extra.get('rollouts_from')}: that run kept no scored answers (only "
                             "distillation on fixed answers keeps them, once they are all scored)")
        return None

    def step(self, seqs: list[tuple[list[int], list[int]]], advantages: list[Any]) -> float:
        """One optimizer step on ``-sum(adv * logprob) / tokens`` (token mean over the whole batch).
        ``advantages[i]`` is a number (whole sequence) or a per-token list. SFT is advantage 1."""
        import torch

        self.model.train()
        micro = int(self.s.get("micro_batch", 8))
        while True:
            try:
                total = self._backward(seqs, advantages, micro)
                break
            except Exception as exc:  # noqa: BLE001 - only running out of memory is handled
                self.opt.zero_grad(set_to_none=True)  # the whole batch again: no gradient is counted twice
                micro = self._smaller(exc, min(micro, len(seqs)))
        torch.nn.utils.clip_grad_norm_(self.params, algorithm.ADAM["grad_clip_norm"])
        self.opt.step()
        self.sync()
        self._stepped()
        return total

    def _backward(self, seqs, advantages: list[Any], micro: int) -> float:
        """The gradient of ``step``'s loss over ``seqs``, ``micro`` sequences at a time; the loss."""
        import torch

        tokens, total = sum(len(c) for _, c in seqs) or 1, 0.0
        self.opt.zero_grad(set_to_none=True)
        for i in range(0, len(seqs), micro):
            lps = self.logprobs(self.model, seqs[i:i + micro], grad=True)
            loss = 0
            for lp, adv in zip(lps, advantages[i:i + micro]):
                a = torch.tensor(adv, device=self.device, dtype=lp.dtype) if isinstance(adv, list) else adv
                loss = loss - (a * lp).sum()
            loss = loss / tokens
            loss.backward()
            total += float(loss.detach())
        return total

    def masked_step(self, batch: list[dict[str, list[int]]]) -> float:
        """One optimizer step of cross-entropy on the labelled tokens of each example (agent traces:
        every assistant turn), token mean over the batch (as on Tinker). One sequence per forward pass, and
        only the labelled positions are scored: traces are long."""
        import torch

        self.model.train()
        denom = sum(1 for ex in batch for t in ex["labels"][1:] if t != -100) or 1
        total = 0.0
        self.opt.zero_grad(set_to_none=True)
        for ex in batch:
            labels = torch.tensor(ex["labels"][1:], device=self.device)
            keep = (labels != -100).nonzero()[:, 0]
            if not len(keep):
                continue
            # an example's ``advantage`` (agent RL: the attempt's reward less its task's mean) weights its
            # tokens: above the mean pushes its turns up, below pushes them down; plain SFT is 1
            weight = float(ex.get("advantage", 1.0))
            if weight == 0.0:
                continue
            ids = torch.tensor([ex["input_ids"]], device=self.device)
            if self._keeps_logits():
                # Project only the positions that predict labelled tokens: the full sequence x vocabulary
                # projection (16k x 248k for a long trace) can exhaust the GPU during backward. Same loss.
                logits = self.model(input_ids=ids, logits_to_keep=keep).logits[0].float()
            else:
                logits = self.model(input_ids=ids).logits[0, :-1][keep].float()
            loss = weight * torch.nn.functional.cross_entropy(logits, labels[keep], reduction="sum") / denom
            loss.backward()
            total += float(loss.detach())
            del logits, loss
        torch.nn.utils.clip_grad_norm_(self.params, algorithm.ADAM["grad_clip_norm"])
        self.opt.step()
        self.sync()
        self._stepped()
        return total

    _keep_ok: bool | None = None

    def _keeps_logits(self) -> bool:
        """Whether the model's forward takes ``logits_to_keep`` (positions to project to the vocabulary): read
        from the model's own signature, for every model, not from its name."""
        if self._keep_ok is None:
            import inspect

            base = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
            try:
                self._keep_ok = "logits_to_keep" in inspect.signature(base.forward).parameters
            except (TypeError, ValueError):
                self._keep_ok = False
        return self._keep_ok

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

    def checkpoint(self, final: bool = False) -> str | None:
        """Save the adapter, the optimizer and the step under ``checkpoints/step-<n>``; keep the newest few.
        ``final``: the run's last save, the same weights as its adapter, so a run started from that adapter
        (``init_dir``) may take this save's optimizer with it."""
        import torch

        if not self.saves or self.done == 0:
            return None
        root = self.saves["root"]
        path = checkpoints.step_dir(root, self.done)
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        torch.save(self.opt.state_dict(), os.path.join(path, "optimizer.pt"))
        checkpoints.write_meta(path, self.done, method=self.spec.get("method", "sft"),
                               base_model=self.spec["base_model"], rounds=self.rounds_done,
                               **({"final": True} if final else {}))
        checkpoints.prune(root, self.saves["keep"])
        self.saves["cadence"].mark(self.done)
        self.saves["on_saved"](self.done, path)
        return path

    def restore(self, path: str, weights_from: str | None = None) -> int:
        """Load a save's adapter weights and optimizer; return its step. ``weights_from``: take the weights
        from that adapter instead (the save is then only the optimizer and the step)."""
        import torch
        from peft import set_peft_model_state_dict

        src = weights_from or path
        weights = os.path.join(src, "adapter_model.safetensors")
        if os.path.exists(weights) and adapter_names:  # every tensor checked: never on from the base model unsaid
            adapter_names.into_model(self.model, src)
        else:
            if os.path.exists(weights):
                from safetensors.torch import load_file

                state = load_file(weights)
            else:
                state = torch.load(os.path.join(src, "adapter_model.bin"), map_location=self.device)
            set_peft_model_state_dict(self.model, state)
        opt = os.path.join(path, "optimizer.pt")
        self.opt_restored = False
        if os.path.exists(opt):
            try:
                self.opt.load_state_dict(torch.load(opt, map_location=self.device))
                self.opt_restored = True
            except (ValueError, KeyError, RuntimeError) as exc:  # another rank or target layers: not this adapter's
                self.log(f"the optimizer state at {path} does not fit this adapter ({exc}): starting it fresh")
        meta = checkpoints.read_meta(path)
        self.done = int(meta.get("step") or checkpoints.step_of(os.path.basename(path)) or 0)
        self.rounds_done = int(meta.get("rounds") or 0)
        self.sync()
        return self.done


# ---------------------------------------------------------------------------- the recipes


def run(spec: dict[str, Any], rows: list[dict[str, Any]], out_dir: str, emit: Callable[[dict], None],
        grade: Callable[[str, str, str], float] | None = None,
        should_stop: Callable[[], bool] | None = None, *, time_cap_s: float | None = None,
        on_saved: Callable[[int, str], None] | None = None) -> dict[str, Any]:
    """Train; return a summary. ``grade(prompt_text, answer, reference) -> score in [0, 1]``.
    ``should_stop()`` is asked before each step: when it says yes (the person asked it to stop), training ends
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
    items = []
    if any(multi_turn(r) for r in rows):
        traced = [r for r in rows if multi_turn(r)]
        if any("advantage" in r for r in traced):  # agent RL: each window keeps its attempt's advantage
            per, dropped = [], {}
            for n, r in enumerate(traced):
                group, skipped = r.get("group", n), []
                windows = trace_tokens(tok, r, int(spec.get("max_tokens") or 8192), skipped)
                if skipped or not windows:
                    # the whole task is left out, not one attempt: advantages are against the task's mean, so its
                    # other attempts alone would be weighted against attempts that are not trained
                    dropped.setdefault(group, "a turn longer than max_tokens" if skipped
                                       else "no trainable assistant tokens")
                per.append((group, r, windows))
            for group, r, windows in per:
                if group in dropped:
                    continue
                for ex in windows:  # a task's attempts train in the same update (``algorithm.round_updates``)
                    items.append({"trace": {**ex, "advantage": float(r.get("advantage", 1.0)), "group": group}})
            if dropped:
                why = sorted(set(dropped.values()))
                log(f"left out {len(dropped)} of {len({g for g, _, _ in per})} tasks: an attempt has "
                    f"{' or '.join(why)} (raise max_tokens to keep them)")
            if not items:
                raise ValueError("no RL attempt is left to train on: every task has an attempt with "
                                 f"{' or '.join(sorted(set(dropped.values())))}; raise max_tokens")
        else:
            items = [{"trace": ex} for ex in windowed(tok, traced, int(spec.get("max_tokens") or 8192), log)]
    for r in rows:
        if multi_turn(r):
            continue
        ref = (r["completion"][-1].get("content") or "") if r.get("completion") else ""
        p, a = completion_ids(tok, r["prompt"], ref, thinking=bool(s.get("thinking")))
        items.append({"prompt": r["prompt"], "text": text_of(r["prompt"]), "reference": ref, "p": p, "a": a})
    if method != "sft":
        limit, max_new = sampler_len(spec, s), int(s["max_new_tokens"])
        items, dropped = fit_prompts(items, limit, max_new)
        if dropped:
            log(f"left out {dropped} of {dropped + len(items)} prompts: longer than the sampler's {limit}-token "
                f"context less {max_new} new tokens (raise max_tokens, or shorten them)")
        if not items:
            raise ValueError(f"no prompt fits the sampler's {limit}-token context with {max_new} tokens to sample; "
                             "raise max_tokens or lower max_new_tokens")

    agent_rl = any("advantage" in r for r in rows)
    if agent_rl:
        # Keep every window sampled from the same policy in one optimizer update.
        spec = {**spec, "batch_size": len(items), "epochs": 1}
    pol = Policy(spec, out_dir, log, tok=tok)
    # measured on the loaded weights: a base model whose turn-end row is untrained learns to end on eos instead
    if getattr(pol, "model", None) is not None:
        end_with_eos(items, turn_end_fix(tok, log, model=pol.model))
    pol.stop =_stopper(should_stop, log, checkpoints.Deadline(time_cap_s, started=t0))
    pol.sync()
    every = checkpoints.plan(spec.get("extra"))

    def saved(step: int, path: str) -> None:
        emit({"event": "checkpoint", "step": step, "path": path, "seconds": round(time.time() - t0, 1)})
        if on_saved:
            on_saved(step, path)

    pol.saves = {"root": os.path.join(out_dir, "checkpoints"), "keep": every["keep"], "on_saved": saved,
                 "on_file": (lambda: on_saved(0, out_dir)) if on_saved else (lambda: None),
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
    elif (spec.get("extra") or {}).get("init_dir"):  # goes on from an earlier run's adapter (agent RL: the last round's)
        init = spec["extra"]["init_dir"]
        state = checkpoints.latest(os.path.join(init, "checkpoints"))
        # the weights are always the finished adapter at ``init``: a save is only taken for its optimizer when it
        # is that run's final one. Another run's cadence saves (an SFT parent's checkpoint-100 of 120) are older
        # weights, and their optimizer belongs to those
        # only the next round of agent RL is the same optimization going on; another method or data starts Adam afresh
        final = agent_rl and bool(state) and checkpoints.read_meta(state[1]).get("final") is True
        if final and os.path.exists(os.path.join(state[1], "optimizer.pt")):
            # the last round's adapter with its optimizer (Adam's moments and step count) and its step: without
            # them every round would be a first Adam step, about lr times the sign of the gradient
            carried = pol.restore(state[1], weights_from=init)
            pol.saves["cadence"].mark(carried)
            log(f"started from the adapter at {init} with its optimizer state (step {carried})" if pol.opt_restored
                else f"started from the adapter at {init} (step {carried}); its optimizer state did not load, so "
                     "the optimizer starts fresh")
        else:
            pol.restore(init)
            pol.done = pol.rounds_done = 0
            log(f"started from the adapter at {init}; it has no final save with an optimizer state, so the "
                "optimizer starts fresh")
    s = pol.s
    summary = _agent_round(pol, items, emit, t0) if agent_rl else \
        _sft(pol, items, s, emit, grade, rng, t0, start=start) if method == "sft" else \
        algorithm.run(method, pol, items, emit, grade, rng, t0, start=start)
    if method == "opd" and pol.stop.fired and not pol.done:
        raise algorithm.NothingKept("stopped before the first training step, while the answers were sampled and scored: "
                                    "nothing was trained, so there is no adapter")
    if pol.stop.reason == "time_cap":
        pol.checkpoint(final=True)  # the adapter saved below is these same weights
        log(checkpoints.cap_note(pol.done))
    elif agent_rl:  # the next round goes on from this save (``init_dir``): the adapter, the optimizer, the step
        pol.checkpoint(final=True)
    pol.save()
    stopped = {"stopped_early": True} if pol.stop.reason == "asked" else \
        {"stopped_at_cap": True, "step": pol.done} if pol.stop.reason == "time_cap" else {}
    return {**summary, **stopped, **({"resumed_from": start} if start else {}), "seconds": round(time.time() - t0, 1)}


def _stopper(should_stop: Callable[[], bool] | None, log: Callable[[str], None], deadline=None):
    """``stop()`` is True once ``should_stop`` says so (checked at most every 10 s; errors mean no), or once
    ``deadline`` (a ``checkpoints.Deadline``) is reached. ``stop.reason``: "asked" or "time_cap"."""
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
            stop.reason = "asked"
            log("asked to stop early: saving the adapter as it stands")
        return stop.fired

    stop.fired, stop.reason = False, None
    return stop


_emit_step, _batches = algorithm.emit_step, algorithm.batches
_rejection, _rl, _opd = algorithm.rejection, algorithm.rl, algorithm.opd


def _sft(pol, items, s, emit, grade, rng, t0, start: int = 0):
    """SFT over ``epochs``. ``start``: steps a resumed run already took. The same seed gives the same
    batches, so those are skipped, not trained again."""
    epochs, bs, lr = int(pol.spec["epochs"]), int(pol.spec["batch_size"]), float(pol.spec["learning_rate"])
    per = math.ceil(len(items) / bs)
    total, step = per * epochs, 0
    for _ in range(epochs):
        for b in _batches(items, bs, rng):
            if step < start:
                step += 1
                continue
            if pol.stop():
                break
            pol.set_lr(cosine(step, total, lr))
            traces, plain = [x["trace"] for x in b if "trace" in x], [x for x in b if "trace" not in x]
            loss = pol.masked_step(traces + [_as_trace(x) for x in plain]) if traces else \
                pol.step([(x["p"], x["a"]) for x in plain], [1.0] * len(plain))
            step += 1
            _emit_step(emit, t0, step, total, loss)
    return {"method": "sft", "steps": step}


def _agent_round(pol, items, emit, t0):
    """One RL update from scored attempts (``rl_update``): its small steps (``algorithm.round_updates``) at
    ``extra.lrs`` (``algorithm.update_lrs``; one step at ``learning_rate`` without)."""
    traces = [x["trace"] for x in items]
    lrs = [float(v) for v in (pol.spec.get("extra") or {}).get("lrs") or [pol.spec["learning_rate"]]]
    chunks = algorithm.round_updates([t.get("group") for t in traces], len(lrs))
    done = 0
    for idx, lr in zip(chunks, lrs):
        if pol.stop():
            break
        pol.set_lr(lr)
        loss = pol.masked_step([traces[j] for j in idx])
        done += 1
        _emit_step(emit, t0, done, len(chunks), loss)
    return {"method": "sft", "steps": done}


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
        fn = load_reward(grader["source"], grader.get("function", "reward"), modules=grader.get("modules"),
                         filename=os.path.basename(str(grader.get("path") or "reward.py")))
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
                import traceback

                at = traceback.extract_tb(exc.__traceback__)
                where = f" (at {at[-1].filename}:{at[-1].lineno} in {at[-1].name})" if at else ""
                print(f"opentrain: the grader failed {failures[0]} time(s), scored 0: {type(exc).__name__}: {exc}"
                      f"{where}", file=sys.stderr, flush=True)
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

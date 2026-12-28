"""What every framework runner shares on the GPU: the job's inputs, OpenTrain's events on stdout, and the
reward. Shipped as a loose file next to the runner, ``gpu_train``, ``algorithm`` and ``graders`` (OpenTrain
itself is not installed there), so it imports only the standard library at the top.

A runner is ``python <runner> spec.json rows.jsonl <adapter dir>``. It prints ``OT_EVENT {json}`` lines
(``step``, ``log``, ``summary``) and must leave a PEFT adapter (``adapter_config.json``) in the adapter dir;
Modal's side turns that into ``done``. Stop-early is a file (``OT_STOP_FILE``) Modal's side creates when
OpenTrain asks the job to end and keep what it has."""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

EVENT = "OT_EVENT "
T0 = time.time()


def emit(event: str, **kw: Any) -> None:
    print(EVENT + json.dumps({"event": event, **kw}, default=str), flush=True)


def step(n: int, total: int, loss: float | None, **metrics: Any) -> None:
    """One step event, with the GPU's memory (``runtime.memory``) unless the runner measured it itself."""
    try:
        import runtime

        mem = runtime.memory()
    except ImportError:  # an older image without runtime.py
        mem = {}
    emit("step", step=int(n), total=int(total or 0), loss=float(loss or 0.0), seconds=round(time.time() - T0, 1),
         **{**mem, **{k: float(v) for k, v in metrics.items() if v is not None}})


def log(note: str) -> None:
    emit("log", note=note)


def stop_requested() -> bool:
    return os.path.exists(os.environ.get("OT_STOP_FILE", "/tmp/opentrain-stop"))


def load(argv: list[str]) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    spec = json.loads(Path(argv[1]).read_text())
    rows = [json.loads(line) for line in Path(argv[2]).read_text().split("\n") if line.strip()]  # not splitlines: rows keep U+2028
    return spec, rows, argv[3]


def settings(spec: dict[str, Any]) -> dict[str, Any]:
    import algorithm

    return algorithm.settings(spec)


def chat(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [{"role": m["role"], "content": str(m.get("content") or "")} for m in messages
            if m.get("role") in ("system", "user", "assistant")]


def hf_chat(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Messages as Hugging Face chat templates take them, tool use kept: assistant ``tool_calls`` (arguments as
    dicts, not JSON text), ``tool`` results with their ``tool_call_id`` and ``name``. The same conversion as
    ``tinker.hf_messages``, which OpenTrain's own SFT uses."""
    out = []
    for m in messages:
        role = m.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            continue
        msg: dict[str, Any] = {"role": role, "content": m.get("content") if m.get("content") is not None else ""}
        if not isinstance(msg["content"], (str, list)):
            msg["content"] = str(msg["content"])
        if role == "assistant" and m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                fn = dict(c.get("function") or {})
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"] or "{}")
                calls.append({**c, "type": c.get("type", "function"), "function": fn})
            msg["tool_calls"] = calls
        if role == "tool":
            msg.update({k: m[k] for k in ("tool_call_id", "name") if m.get(k)})
        out.append(msg)
    return out


def sft_row(row: dict[str, Any]) -> dict[str, Any]:
    """One SFT example: ``{"messages", "tools"?}`` for an agent trace (tool specs, tool calls, several answers:
    the loss goes on every assistant turn), else TRL's prompt-completion pair (the loss on the answer)."""
    msgs = hf_chat(row.get("messages") or [])
    if not msgs or msgs[-1]["role"] != "assistant":
        raise ValueError("an SFT row must end with the assistant's answer")
    tools = row.get("tools")
    if isinstance(tools, str):
        tools = json.loads(tools)
    trace = bool(tools) or any(m.get("tool_calls") or m["role"] == "tool" for m in msgs) or \
        sum(1 for m in msgs if m["role"] == "assistant") > 1
    kw = {"chat_template_kwargs": dict(row["chat_template_kwargs"])} if row.get("chat_template_kwargs") else {}
    if trace:
        return {"messages": msgs, **({"tools": tools} if tools else {}), **kw}
    return {"prompt": msgs[:-1], "completion": msgs[-1:], **kw}


def template_kwargs(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The run's chat-template switches (the thinking setting), as the host stamped them on every row
    (``modal_backend.template_rows``): for a trainer that takes them once, not per example (TRL's GRPO)."""
    return dict(next((r["chat_template_kwargs"] for r in rows if r.get("chat_template_kwargs")), {}))


def prompts(rows: list[dict[str, Any]], answered: bool = True) -> list[dict[str, Any]]:
    """Prompt-answer rows as ``{"prompt": chat messages, "reference": the answer, "text": the user's words}``.
    A multi-turn agent trace is refused: these loops learn from one answer per prompt. ``answered`` false: a row
    may be a prompt alone (distillation reads no reference)."""
    out = []
    for r in rows:
        msgs = r.get("messages") or []
        if sum(1 for m in msgs if m.get("role") == "assistant") > 1 or any(m.get("tool_calls") for m in msgs):
            raise ValueError("these loops are single-turn: an agent trace (tool calls, several assistant turns) "
                             "is SFT data, or a Harbor task for multi-turn RL")
        ends = bool(msgs) and msgs[-1].get("role") == "assistant"
        if not msgs or (answered and not ends):
            raise ValueError("a row must end with the assistant's answer (the reference)")
        prompt = chat(msgs[:-1] if ends else msgs)
        out.append({"prompt": prompt, "reference": str(msgs[-1].get("content") or "") if ends else "",
                    "text": "\n".join(m["content"] for m in prompt if m["role"] == "user")})
    if not out:
        raise ValueError("no prompts in the training set")
    return out


def reward(spec: dict[str, Any]) -> Callable[[str, str, str, int], float]:
    """``(prompt text, answer, reference, answer tokens) -> reward``: the dataset's grader on the final answer
    (after any reasoning), shaped by ``length_penalty``, exactly as OpenTrain's own loop scores it."""
    import algorithm
    import gpu_train

    s = settings(spec)
    grade = gpu_train.grader_fn(s.get("grader"))
    if grade is None:
        raise ValueError("RL needs a grader that runs on the GPU (exact, contains, regex, numeric or python); "
                         "a judge or command grader cannot score samples here")

    def score(text: str, answer: str, reference: str, tokens: int) -> float:
        return algorithm.shaped(float(grade(text, algorithm.final_answer(answer), reference)), tokens, s)

    return score


def sft_examples(spec: dict[str, Any], rows: list[dict[str, Any]], tokenizer=None) -> list[dict[str, Any]]:
    """What ``SFTTrainer`` trains on. Prompt-answer rows: TRL's conversational prompt-completion pairs (loss on
    the answer). With any agent trace in the set: every row rendered by the model's chat template with its tool
    specs, tool calls and tool results, as ``input_ids`` + ``labels`` (-100 except on assistant tokens), the
    pre-tokenized rows TRL trains on as they are. The tokens are ``gpu_train.trace_tokens``': the masking
    OpenTrain's own SFT uses, so the two loops learn the same thing from a trace, on any chat template (TRL's
    ``assistant_only_loss`` needs ``{% generation %}`` markers that many templates lack)."""
    data = [sft_row(r) for r in rows]
    import gpu_train

    traces = any("messages" in x for x in data)
    if tokenizer is None:
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(spec["base_model"])
        except Exception as e:  # noqa: BLE001 - prompt-answer pairs train without it, as TRL tokenizes them
            if traces:
                raise
            log(f"the turn-end token's row was not measured (no tokenizer: {type(e).__name__}: {e})")
            return data
    # a base model whose turn-end row is untrained: measured from its files (TRL loads the model later), and the
    # answers' targets end on eos, so the rows are tokenized here rather than by TRL's template
    swap = gpu_train.turn_end_fix(tokenizer, log, model_id=spec["base_model"])
    if not swap and not traces:
        return data
    out = [ex for x in data for ex in gpu_train.trace_tokens(tokenizer, x, int(spec["max_tokens"]))]
    gpu_train.end_with_eos(out, swap)
    log(f"{'agent traces: ' if traces else ''}{len(data)} rows as {len(out)} tokenized "
        "examples, loss on every assistant turn")
    return out


def answer_only(spec: dict[str, Any], rows: list[dict[str, Any]], tokenizer=None, model=None) -> list[dict[str, Any]]:
    """Every SFT row as ``input_ids`` + ``labels``, the loss on the assistant's tokens only: prompt-answer pairs
    and agent traces alike, rendered by the model's own chat template and masked where the template put each
    assistant turn (``gpu_train.trace_tokens``: found from the template's renders, so no family's marker strings
    are assumed). A loader that tokenizes rows its own way (Unsloth's patched trainer) gets them already masked,
    so the loss cannot fall back to the whole sequence. Refused when no row has an answer token left."""
    import gpu_train

    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(spec["base_model"])
    data = [sft_row(r) for r in rows]
    # A turn too long for any window is left out whole and said, as our own loop does (``gpu_train.windowed``):
    # one long row must not stop a run whose GPU is already paid for.
    out = gpu_train.windowed(tokenizer, data, int(spec["max_tokens"]), log)
    # a base model whose turn-end row is untrained ends its answers' targets on eos (``gpu_train.end_with_eos``):
    # measured on the loaded ``model`` when given, else from the checkpoint's files
    gpu_train.end_with_eos(out, gpu_train.turn_end_fix(tokenizer, log, model=model, model_id=spec["base_model"]))
    seen =sum(len(ex["labels"]) for ex in out)
    learned = sum(1 for ex in out for t in ex["labels"] if t != -100)
    if not learned:
        raise ValueError("no answer tokens to learn from: the chat template left no assistant turn in any row")
    log(f"loss on the answers only: {learned:,} of {seen:,} tokens in {len(out)} examples from {len(data)} rows "
        "(the model's chat template, masked to its assistant turns)")
    return out


def lora_targets(spec: dict[str, Any]):
    import gpu_train

    return gpu_train.lora_targets(spec.get("extra") or {})


def lora_switches(spec: dict[str, Any]) -> dict[str, bool]:
    """Attention/MLP switches for ``extra.lora_target`` (``gpu_train.lora_switches``), for a loop that takes switches."""
    import gpu_train

    value = (spec.get("extra") or {}).get("lora_target")
    out = gpu_train.lora_switches(value)
    if out is None:
        raise ValueError(f"lora_target {value!r}: give all, attention or a list of attention/MLP module names")
    return out


def durable(trainer: Any, spec: dict[str, Any], out: str) -> tuple[tuple[int, str] | None, list[int]]:
    """Make an HF trainer's run resumable, as OpenTrain's own loop is (``checkpoints``): it saves next to the
    adapter on the volume (``<out>/checkpoints``) every few steps or minutes, keeps the newest few, and saves and
    stops a margin before the function's time limit (``OT_LOOP_TIMEOUT_S``). Each save is a ``checkpoint``
    event, which the job record keeps for ``resume_from``. Returns (the (step, path) to go on from, for
    ``trainer.train(resume_from_checkpoint=path)``: this job's own newest save in ``<out>/checkpoints`` (left by an
    earlier container of it), else ``extra.resume_from``'s, else None; the step it stopped at the limit)."""
    import checkpoints

    extra = spec.get("extra") or {}
    every, root = checkpoints.plan(extra), os.path.join(out, "checkpoints")
    trainer.args.output_dir, trainer.args.save_total_limit = root, every["keep"]
    capped: list[int] = []
    limit = float(os.environ.get("OT_LOOP_TIMEOUT_S") or 0) or None

    def saved(n: int) -> None:
        emit("checkpoint", step=n, path=os.path.join(root, f"checkpoint-{n}"), seconds=round(time.time() - T0, 1))

    def at_cap(n: int) -> None:
        capped.append(n)
        log("near the time cap: saving and stopping")

    trainer.add_callback(checkpoints.trainer_callback(
        checkpoints.Cadence(every["every_steps"], every["every_minutes"]),
        checkpoints.Deadline(limit, started=T0), on_saved=saved, on_cap=at_cap))
    # this job's own saves first: Modal runs an input again in a new container when the one running it is lost,
    # and that run goes on from where the lost one saved instead of from step 0
    own = checkpoints.latest(root)
    if own:
        log(f"resuming from the save at step {own[0]} this job's earlier container left")
        return own, capped
    job = extra.get("resume_from")
    if not job:
        return None, capped
    # the job's own saves, next to its adapter: /vol/adapters/<job>/checkpoints
    found = checkpoints.latest(os.path.join(os.path.dirname(os.path.normpath(out)), str(job), "checkpoints"))
    if not found:
        log(f"nothing saved by {job} to go on from: starting from the base model")
        return None, capped
    log(f"resuming from the save at step {found[0]}")
    return found, capped


def start_dir(spec: dict[str, Any], out: str) -> str | None:
    """The adapter of the earlier job this run goes on from (``extra.init_from``: its job id, its adapter beside this
    run's on the volume), or None. A run that cannot find it stops: it must not train from the base model instead."""
    job = (spec.get("extra") or {}).get("init_from")
    if not job:
        return None
    path = os.path.join(os.path.dirname(os.path.normpath(out)), str(job))
    if not os.path.isfile(os.path.join(path, "adapter_config.json")):
        raise ValueError(f"no adapter of {job} on the volume ({path}) to go on from")
    return path


SPEC: dict[str, Any] = {}
"""The job's spec, once ``main`` has read it (``finish`` checks the adapter against its base model)."""


def adapter_layers(out: str, base: str | None) -> dict[str, Any] | None:
    """The adapter's layer names against the checkpoint the serving engine loads, renamed when they differ only by
    a module prefix (``adapter_names.align``), said in a log line and returned for the done event. Never fails the
    run: a check that cannot run says so."""
    if not base:
        return None
    try:
        import adapter_names
    except ImportError:  # an image without it
        return None
    try:
        r = adapter_names.align(out, base)
    except Exception as e:  # noqa: BLE001 - a check, never a reason to lose the adapter
        r = {"ok": None, "note": f"the adapter's layer names were not checked ({type(e).__name__}: {e})"}
    log(r["note"])
    return r


def finish(out: str, base: str | None = None, **summary: Any) -> None:
    """The run's summary (in the done event), with the adapter checked and aligned to the served checkpoint."""
    if not Path(out, "adapter_config.json").is_file():
        raise RuntimeError(f"the framework finished without a PEFT adapter in {out}")
    layers = adapter_layers(out, base or SPEC.get("base_model"))
    emit("summary", **summary, **({"adapter_layers": layers} if layers else {}))


def main(fn: Callable[[dict[str, Any], list[dict[str, Any]], str], None], argv: list[str] | None = None) -> None:
    try:
        spec, rows, out = load(argv or sys.argv)
        SPEC.clear()
        SPEC.update(spec)
        fn(spec, rows, out)
    except Exception as exc:  # noqa: BLE001 - reported to OpenTrain, then the process fails
        emit("error", error=f"{type(exc).__name__}: {exc}", trace=traceback.format_exc()[-2000:])
        sys.exit(1)

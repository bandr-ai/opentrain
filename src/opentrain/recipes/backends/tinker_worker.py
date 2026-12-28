"""The detached Tinker training worker: ``python -m opentrain.recipes.backends.tinker_worker <job.json>``.

It runs apart from the CLI so a multi-hour job is not tied to a terminal. Everything it learns
goes into the job file (progress, tokens, accrued cost, loss, checkpoint) and the job log; the
CLI only reads those. API calls follow the sync form documented for tinker 0.40 (each call
returns a future; ``.result()`` waits), see ``opentrain.recipes.backends.tinker`` for the doc links.

SFT trains on rendered conversations (``run_sft``). Rejection sampling, on-policy distillation and RL
run the same recipes as the GPU loop (``algorithm``), on ``TinkerPolicy``: Tinker's sampling client
samples, Tinker's training client takes each step, and a fresh sampling client follows the new weights.
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from typing import Any

from opentrain.recipes.backends import JobStore, missing_modules, spec_from_dict, worker_main
from opentrain.recipes.backends.algorithm import ADAM
from opentrain.recipes.backends.tinker import (
    hf_messages,
    hf_supervised_tokens,
    read_examples,
    split_example,
    tool_names_by_call_id,
)


def renderer_names(renderers: Any) -> set[str]:
    """The renderer names tinker-cookbook knows: its built-ins (listed in ``get_renderer``'s docstring, which
    is how the cookbook documents them) and any registered at run time."""
    import re

    names = set(re.findall(r'``"([a-z0-9_]+)"``', renderers.get_renderer.__doc__ or ""))
    try:
        names |= set(renderers.get_registered_renderer_names())
    except Exception:  # noqa: BLE001 - an older cookbook without the registry
        pass
    return names


def renderer_name(spec, family: str) -> str:
    """The tinker-cookbook renderer for this run. An explicit ``extra["renderer"]`` wins. Otherwise a reasoning
    model is trained with the run's thinking setting (``extra.thinking``: the dataset's ``inference.thinking``,
    which evals and serving use too), off by default, so it takes the family's no-thinking renderer when the
    cookbook has one (``qwen3_5_disable_thinking``). The sampler (``Prompter``) takes the same renderer:
    training, sampling and inference render the same tokens."""
    from tinker_cookbook import model_info, renderers

    from opentrain.recipes.models import family_of

    if spec.extra.get("renderer"):
        return str(spec.extra["renderer"])
    name = model_info.get_recommended_renderer_name(family)
    if spec.extra.get("thinking") or not family_of(family)[1] or "disable_thinking" in name:
        return name
    quiet = f"{name}_disable_thinking"
    return quiet if quiet in renderer_names(renderers) else name


def _conversation(row: dict[str, Any], renderer: Any, renderers: Any) -> list[dict[str, Any]]:
    """An OpenAI chat row as a tinker-cookbook conversation, tool calls and results included."""
    system, tools, msgs = split_example(row)
    if tools:
        conv = list(renderer.create_conversation_prefix_with_tools(tools, system))
    else:
        conv = [{"role": "system", "content": system}] if system else []
    names = tool_names_by_call_id(msgs)
    for m in msgs:
        msg: dict[str, Any] = {"role": m["role"], "content": m.get("content") or ""}
        if m.get("tool_calls"):
            msg["tool_calls"] = []
            for c in m["tool_calls"]:
                args = c["function"].get("arguments") or "{}"
                body = renderers.ToolCall.FunctionBody(
                    name=c["function"]["name"], arguments=args if isinstance(args, str) else json.dumps(args))
                msg["tool_calls"].append(renderers.ToolCall(id=c.get("id"), function=body))
        if m["role"] == "tool":
            msg["tool_call_id"] = m.get("tool_call_id", "")
            if m.get("tool_call_id") in names:
                msg["name"] = names[m["tool_call_id"]]
        msg["trainable"] = m.get("train", True)
        conv.append(msg)
    return conv


def _ids(datum: Any) -> list[int]:
    ints = datum.model_input.to_ints()
    return list(ints.tolist() if hasattr(ints, "tolist") else ints)


def _cookbook_datums(rows: list[dict[str, Any]], tokenizer: Any, spec, log) -> list[Any]:
    """Datums built by tinker-cookbook's renderer for this model family (preferred path).

    A renderer with the extension property renders each conversation once and trains every assistant turn.
    One without it may write earlier turns differently from how the model saw them (a reasoning template drops
    their thinking), so each conversation is checked here, locally and for free: when every per-turn render
    is an exact prefix of the whole render, the whole render already shows each turn as the model saw it, and
    it trains once. Otherwise it falls back to one datum per assistant turn, which re-reads the whole history
    for every turn and on long agent traces costs many times the tokens."""
    from tinker_cookbook import renderers
    from tinker_cookbook.supervised.data import conversation_to_datum

    family = spec.base_model.split(":")[0]  # Inkling-2-Mini:peft:65536:free renders as Inkling-2-Mini
    name = renderer_name(spec, family)
    renderer = renderers.get_renderer(name, tokenizer, model_name=family)
    whole, last = renderers.TrainOnWhat.CUSTOMIZED, renderers.TrainOnWhat.LAST_ASSISTANT_MESSAGE
    extends = getattr(renderer, "has_extension_property", True)
    out: list[Any] = []
    once = per_turn = 0
    import logging

    # The cookbook warns on every whole-conversation render with such a renderer; here each one is only made
    # after the prefix check below proved it renders every turn as the model saw it, so the warning is noise.
    quiet = logging.getLogger("tinker_cookbook.renderers.base")
    level, quiet.level = quiet.level, logging.ERROR
    try:
        from opentrain.recipes.data.windows import split_windows

        def count(row):
            conv = _conversation(row, renderer, renderers)
            return len(_ids(conversation_to_datum(conv, renderer, max_length=None, train_on_what=whole))) + 1

        too_big: list[dict[str, Any]] = []
        windows = [w for row in rows for w in split_windows(row, spec.max_tokens, count, too_big)]
        _report_too_big(too_big, spec.max_tokens, log)
        for row in windows:
            conv = _conversation(row, renderer, renderers)
            turns = [i for i, m in enumerate(conv) if m["role"] == "assistant" and m.get("trainable", True)]
            if not extends and len(turns) > 1:
                full = _ids(conversation_to_datum(conv, renderer, max_length=None, train_on_what=whole))
                parts = [_ids(conversation_to_datum(conv[:i + 1], renderer, max_length=None, train_on_what=last))
                         for i in turns]
                if not all(full[:len(p)] == p for p in parts):
                    # each example ends at the turn it trains, rendered as the model saw it when it wrote that turn
                    out += [conversation_to_datum(conv[:i + 1], renderer, max_length=None,
                                                  train_on_what=last, reduction="none") for i in turns]
                    per_turn += 1
                    continue
            out.append(conversation_to_datum(conv, renderer, max_length=None, train_on_what=whole, reduction="none"))
            once += 1
    finally:
        quiet.setLevel(level)
    log(f"renderer {name} (tinker-cookbook): {once} conversations rendered once"
        + (f", {per_turn} per assistant turn (their earlier turns render differently later)" if per_turn else ""))
    return out


def rendered_tokens(spec, rows: list[dict[str, Any]], tokenizer: Any = None) -> int | None:
    """Tokens one epoch of SFT on Tinker processes for ``rows``, from the same rendering the worker uses, or
    None when they cannot be rendered here (no cookbook or tokenizer, an Inkling model): the estimate then
    falls back to counting characters."""
    if tml_model(spec.base_model) or missing_modules("tinker_cookbook", "transformers"):
        return None
    try:
        if tokenizer is None:
            from transformers import AutoTokenizer

            # a tokenizer already on this machine only: an estimate never waits on a download
            tokenizer = AutoTokenizer.from_pretrained(spec.base_model.split(":")[0], local_files_only=True)
        datums = _cookbook_datums(rows, tokenizer, spec, lambda _line: None)
        return sum(len(_ids(d)) for d in datums)
    except Exception:  # noqa: BLE001 - an estimate never fails a launch; it falls back to characters
        return None


def tml_model(base_model: str) -> bool:
    """Thinking Machines' own models (Inkling): no HF tokenizer; tml-renderers renders them."""
    return base_model.startswith("thinkingmachines/")


def _tml_datums(rows: list[dict[str, Any]], tokenizer: Any, spec, log) -> list[Any]:
    """Datums for Inkling models from tml-renderers (TMLv0), one per training example it renders."""
    import torch
    from tinker_cookbook.supervised.common import datum_from_model_input_weights
    from tml_renderers import chat, renderers
    from tml_renderers.tinker import training_example_to_tinker_model_input_and_weights

    family = spec.base_model.split(":")[0].split("/")[-1]
    renderer = renderers.Inkling2() if family.startswith("Inkling-2") else renderers.Inkling()
    log(f"renderer {type(renderer).__name__} (tml-renderers)")
    from opentrain.recipes.data.windows import split_windows

    def render(row):
        msgs = chat.MessageList.from_openai_chat_dicts(row["messages"], tools=row.get("tools") or None)
        offset = 1 if row.get("tools") else 0
        masked = {i + offset for i, m in enumerate(row["messages"]) if not m.get("train", True)}
        converted = list(msgs.messages)
        for message in converted:
            if message.message_metadata.product_metadata.turn_id in masked:
                metadata = message.message_metadata
                metadata.training_metadata = chat.TrainingMetadata(weight=0.0, is_synthetic=False)
                message.message_metadata = metadata
        return [training_example_to_tinker_model_input_and_weights(ex) for ex in renderer.render_for_sft(chat.MessageList(converted))]

    out = []
    too_big: list[dict[str, Any]] = []
    for row in rows:
        for window in split_windows(row, spec.max_tokens, lambda r: max(
                (mi.length for mi, _ in render(r)), default=0), too_big):
            for model_input, weights in render(window):
                if any(weights):
                    out.append(datum_from_model_input_weights(model_input, torch.tensor(weights),
                                                              max_length=None, reduction="none"))
    _report_too_big(too_big, spec.max_tokens, log)
    log(f"{len(rows)} conversations -> {len(out)} windows; no truncation; token-weighted loss")
    return out



def _report_too_big(too_big: list[dict[str, Any]], max_tokens: int, log) -> None:
    """Say which single turns were left out because even alone they exceed the window: a turn is never cut
    short, and one oversized turn no longer fails the whole run."""
    if not too_big:
        return
    biggest = max(t["tokens"] for t in too_big)
    log(f"left out {len(too_big)} turn(s) too long for any {max_tokens}-token window, each with its results "
        f"(largest {biggest} tokens, in {len({t['trace'] for t in too_big})} session(s)); nothing was truncated. "
        "Raise max_tokens to train them.")


def _hf_datums(rows: list[dict[str, Any]], tokenizer: Any, spec, log) -> list[Any]:
    """Datums from the HF chat template, when tinker-cookbook is not installed."""
    import tinker

    log("renderer: HF tokenizer chat template (tinker-cookbook not installed)")
    from opentrain.recipes.data.windows import split_windows
    from opentrain.recipes.models import spec_template_kwargs

    kw = spec_template_kwargs(spec)
    log(f"chat template switches: {kw or 'none (the template has no thinking switch)'}")

    def render(row):
        return hf_supervised_tokens(tokenizer, hf_messages(row["messages"]), row.get("tools"), template=kw)

    out = []
    too_big: list[dict[str, Any]] = []
    for row in rows:
        for window in split_windows(row, spec.max_tokens, lambda r: len(render(r)[0]), too_big):
            tokens, weights = render(window)
            if not any(weights[1:]):
                continue
            out.append(tinker.Datum(model_input=tinker.ModelInput.from_ints(tokens[:-1]),
                                    loss_fn_inputs={"target_tokens": tokens[1:], "weights": weights[1:]}))
    _report_too_big(too_big, spec.max_tokens, log)
    return out



def normalize_batch(batch):
    """Normalize once across all supervised tokens, so short rows do not get extra weight."""
    import tinker

    def weights(d):
        w = d.loss_fn_inputs["weights"]
        return list(getattr(w, "data", w))

    total = sum(sum(weights(d)) for d in batch)
    if total <= 0:
        raise ValueError("batch has no supervised tokens")
    return [tinker.Datum(model_input=d.model_input, loss_fn_inputs={
        **d.loss_fn_inputs, "weights": [float(w) / total for w in weights(d)]}) for d in batch]


def lora_layers(extra: dict[str, Any]) -> dict[str, bool]:
    """Tinker's switches for ``extra.lora_target`` (``gpu_train.lora_switches``): "attention" trains the attention
    projections only (MLP, experts and the output layer as they were); a list of modules, the nearest switches;
    otherwise Tinker's default, every layer. A value no switch covers is refused, not trained as every layer."""
    from opentrain.recipes.backends.gpu_train import lora_switches

    out = lora_switches(extra.get("lora_target"))
    if out is None:
        raise ValueError(f"lora_target {extra.get('lora_target')!r}: Tinker trains by switches (attention, MLP, the "
                         "output layer); give all, attention or a list of attention/MLP module names")
    return out


class StateSaves:
    """Resumable saves on Tinker (weights and optimizer, ``save_state``) every few steps or minutes. Tinker
    bills stored checkpoints, so only the newest ``keep`` stay; older ones are deleted. The job record's
    ``resume`` says where the newest is, for ``extra.resume_from`` to go on from."""

    def __init__(self, store: JobStore, jid: str, training: Any, extra: dict[str, Any], service: Any = None):
        from opentrain.recipes.backends.checkpoints import Cadence, plan

        every = plan(extra)
        self.store, self.jid, self.training, self.service = store, jid, training, service
        self.extra, self.keep, self.paths = extra, every["keep"], []
        self.cadence = Cadence(every["every_steps"], every["every_minutes"])

    def maybe(self, step: int, rounds: int = 0) -> None:
        if self.cadence.due(step):
            self.save(step, rounds)

    def save(self, step: int, rounds: int = 0) -> str:
        from opentrain.recipes.backends.checkpoints import save_record, saved_note

        path = self.training.save_state(name=f"{self.jid}-step{step}").result().path
        self.paths.append(path)
        for old in self.paths[:-self.keep]:
            self._delete(old)
        self.paths = self.paths[-self.keep:]
        self.cadence.mark(step)
        self.store.log(self.jid, f"{saved_note(step)} ({path})")
        self.store.update(self.jid, **save_record(step, path, self.extra, rounds))
        return path

    def _delete(self, path: str) -> None:
        try:
            rest = (self.service or __import__("tinker").ServiceClient()).create_rest_client()
            rest.delete_checkpoint_from_tinker_path(path).result()
        except Exception as exc:  # noqa: BLE001 - an old save left behind costs storage, never the run
            self.store.log(self.jid, f"could not delete the old save {path} ({type(exc).__name__}); it stays billed "
                                     "for storage until removed in the Tinker console")


def resume_point(store: JobStore, extra: dict[str, Any]) -> tuple[int, str] | None:
    """The newest save of ``extra.resume_from`` (a job id), as (step, tinker path), if there is one."""
    job_id = extra.get("resume_from")
    if not job_id:
        return None
    try:
        r = store.load(job_id).get("resume") or {}
    except (OSError, ValueError, KeyError):
        return None
    return (int(r["step"]), r["path"]) if r.get("path") else None


def resume_rounds(store: JobStore, extra: dict[str, Any]) -> int:
    """The rejection rounds the save of ``extra.resume_from`` had finished (0 when none were recorded)."""
    try:
        return int((store.load(extra["resume_from"]).get("resume") or {}).get("rounds") or 0)
    except (OSError, ValueError, KeyError):
        return 0


def _clients(spec, log, resume: str | None = None):
    import tinker

    service = tinker.ServiceClient()
    layers = lora_layers(spec.extra)
    if resume:  # go on from a save: its weights and its optimizer
        training = service.create_training_client_from_state_with_optimizer(resume).result()
        log(f"training client ready: {spec.base_model}, from the save {resume}")
        return service, training
    training = service.create_lora_training_client(base_model=spec.base_model, rank=spec.lora_rank,
                                                   **layers).result()
    log(f"training client ready: {spec.base_model}, LoRA rank {spec.lora_rank}"
        + (" (" + ", ".join(f"{k} {v}" for k, v in layers.items()) + ")" if layers else ""))
    try:
        log(f"console: {training.get_console_url()}")
    except Exception:  # noqa: BLE001 - a missing console link must not stop training
        pass
    return service, training


def run(store: JobStore, job: dict[str, Any]) -> None:
    if spec_from_dict(job["spec"]).extra.get("environment") == "attempts":  # rl_update: one batch of scored attempts
        from opentrain.recipes.backends.harbor_rl import run_update

        return run_update(store, job)
    if spec_from_dict(job["spec"]).method == "sft":
        return run_sft(store, job)
    return run_loop(store, job)


def run_sft(store: JobStore, job: dict[str, Any]) -> None:
    import tinker

    jid = job["job_id"]
    spec = spec_from_dict(job["spec"])
    price = float(job["usd_per_mtok"])

    def log(line: str) -> None:
        store.log(jid, line)

    point = resume_point(store, spec.extra)
    service, training = _clients(spec, log, point[1] if point else None)
    saves = StateSaves(store, jid, training, spec.extra, service)
    start = point[0] if point else 0
    if point:
        saves.cadence.mark(start)
        log(f"resuming from the save at step {start}: those steps are not trained again")
    from opentrain.recipes.data.diagnostics import validation_split

    rows, validation = validation_split(read_examples(spec.data),
                                        float(spec.extra.get("validation_fraction", .05)),
                                        int(spec.extra.get("seed", 0)))
    if tml_model(spec.base_model):  # Tinker has no tokenizer for these: get_tokenizer() raises
        tokenizer, build = None, _tml_datums
    else:
        tokenizer = training.get_tokenizer()
        build = _hf_datums if missing_modules("tinker_cookbook") else _cookbook_datums
    datums = build(rows, tokenizer, spec, log)
    validation_datums = build(validation, tokenizer, spec, log) if validation else []
    log(f"validation: {len(validation)} conversations, {len(validation_datums)} windows; split before windowing")
    def trains(d) -> bool:
        w = d.loss_fn_inputs["weights"]
        return any(float(x) for x in getattr(w, "data", w))

    kept = [d for d in datums if trains(d)]
    if len(kept) < len(datums):
        log(f"left out {len(datums) - len(kept)} example(s) whose answers start after max_tokens ({spec.max_tokens})")
    if not kept:
        raise RuntimeError(f"every example's answers start after max_tokens ({spec.max_tokens}): "
                           "raise max_tokens or shorten the examples")
    datums = kept
    log(f"{len(datums)} examples, {sum(d.model_input.length for d in datums)} tokens per epoch")

    rng = random.Random(spec.extra.get("seed", 0))
    steps_per_epoch = math.ceil(len(datums) / spec.batch_size)
    total = steps_per_epoch * spec.epochs
    tokens_done, step = 0, 0
    recent_losses = []
    for epoch in range(spec.epochs):
        order = list(datums)
        rng.shuffle(order)
        for b in range(steps_per_epoch):
            if step < start:  # the same seed gives the same order: a resumed run skips what it already trained
                step += 1
                continue
            if store.cancel_requested(jid):
                cost = round(tokens_done * price / 1e6, 4)
                log(f"cancelled at step {step}/{total}")
                store.update(jid, state="cancelled", cost_usd=cost,
                             detail=f"cancelled at step {step}/{total}; ~${cost} accrued (estimate)")
                return
            batch = order[b * spec.batch_size:(b + 1) * spec.batch_size]
            batch = normalize_batch(batch)
            fwd = training.forward_backward(batch, "cross_entropy")
            opt = training.optim_step(tinker.AdamParams(learning_rate=spec.learning_rate))
            result = fwd.result()
            opt.result()
            step += 1
            tokens_done += sum(d.model_input.length for d in batch)
            cost = round(tokens_done * price / 1e6, 4)
            loss = result.metrics.get("loss:sum")
            if loss is not None:
                recent_losses.append(float(loss))
                recent_losses = recent_losses[-20:]
            smoothed = sum(recent_losses) / len(recent_losses) if recent_losses else None
            every = max(1, int(spec.extra.get("validation_every", 20)))
            if validation_datums and (step % every == 0 or step == total):
                losses = []
                counts = []
                for v in range(0, len(validation_datums), spec.batch_size):
                    vb = validation_datums[v:v + spec.batch_size]
                    counts.append(sum(sum(d.loss_fn_inputs["weights"].data) for d in vb))
                    vr = training.forward(normalize_batch(vb), "cross_entropy").result()
                    losses.append(float(vr.metrics["loss:sum"]))
                val_loss = sum(a * b for a, b in zip(losses, counts)) / sum(counts)
                log(f"validation step {step}: per-token loss={val_loss}")
                store.update(jid, validation_loss=val_loss, metrics={"val_loss": round(val_loss, 5)})
            log(f"epoch {epoch + 1} step {step}/{total} loss:sum={loss} tokens={tokens_done} ~${cost}")
            store.update(jid, progress=round(step / total, 4), cost_usd=cost, tokens=tokens_done,
                         loss=smoothed, detail=f"step {step}/{total}; ~${cost} from {tokens_done} tokens "
                                           f"x ${price}/Mtok (estimate; Tinker billing is authoritative)")
            if step < total:
                saves.maybe(step)

    cost = round(tokens_done * price / 1e6, 4)
    _finish(store, jid, training, cost, f"done: {total} steps, {tokens_done} tokens, ~${cost} (estimate; Tinker "
                                        "billing is authoritative)")


def _finish(store: JobStore, jid: str, training: Any, cost: float, detail: str, **fields: Any) -> None:
    """Save the adapter where Tinker serves it (the checkpoint) and as downloadable files, and close the job."""
    saved = training.save_weights_for_sampler(name=jid).result()
    store.log(jid, f"sampler weights saved: {saved.path}")
    weights = None
    try:  # the adapter as files you can take anywhere: tinker checkpoint download <path>, or push-hf
        weights = training.save_weights_external(name=jid).result().path
        store.log(jid, f"downloadable weights saved: {weights} (tinker checkpoint download {weights})")
    except Exception as exc:  # noqa: BLE001 - the model is trained and served either way
        store.log(jid, f"could not save downloadable weights ({type(exc).__name__}: {exc}); the model still serves "
                       "on Tinker")
    store.update(jid, state="succeeded", progress=1.0, checkpoint=saved.path, weights=weights, cost_usd=cost,
                 detail=detail, **fields)


# ---------------------------------------------------------------- rejection sampling, OPD and RL

PROBE = "Natalia sold 48 clips in April. <|im_end|> 12 + 7 = 19 ✓"
"""Text two tokenizers must split the same way for a teacher's logprobs to line up with the student's tokens."""


class Prompter:
    """How one model family turns a conversation into prompt tokens, where its turns stop, and what its
    tokens say: the same renderer SFT on Tinker uses, so a model is sampled the way it is trained and
    served. Inkling (tml-renderers), else tinker-cookbook's renderer, else the HF chat template."""

    def __init__(self, base_model: str, tokenizer: Any, spec, log):
        family = base_model.split(":")[0]
        self.tokenizer, self.kind = tokenizer, "hf"
        if tml_model(base_model):
            from tml_renderers import renderers

            self.renderer = renderers.Inkling2() if family.split("/")[-1].startswith("Inkling-2") else renderers.Inkling()
            self.kind = "tml"
        elif not missing_modules("tinker_cookbook"):
            from tinker_cookbook import renderers

            name = renderer_name(spec, family)  # the renderer SFT on Tinker trains with: same thinking switch
            self.renderer = renderers.get_renderer(name, tokenizer, model_name=family)
            self.kind = "cookbook"
        self.thinking = bool(spec.extra.get("thinking"))
        log(f"prompts rendered with {self.kind}"
            + (f" ({type(self.renderer).__name__})" if self.kind != "hf"
               else f" (HF chat template, thinking {'on' if self.thinking else 'off'})"))

    def prompt(self, messages: list[dict[str, Any]]) -> list[int]:
        if self.kind == "tml":
            from tml_renderers import chat
            from tml_renderers.tinker import token_spans_to_tinker_model_input

            spans, _ = self.renderer.render_for_completion(chat.OpenAIMessage.from_openai_chat_dicts(messages))
            return list(token_spans_to_tinker_model_input(spans).to_ints())
        if self.kind == "cookbook":
            msgs = [{"role": m["role"], "content": m.get("content") or ""} for m in messages]
            return list(self.renderer.build_generation_prompt(msgs).to_ints())
        from opentrain.recipes.backends.gpu_train import render

        return render(self.tokenizer, messages, generation=True, thinking=self.thinking)

    def stop(self) -> list:
        if self.kind == "tml":
            return list(self.renderer.stop())
        if self.kind == "cookbook":
            return list(self.renderer.get_stop_sequences())
        return [self.tokenizer.eos_token_id]

    def decode(self, ids: list[int]) -> str:
        if self.kind == "tml":
            stops = set(self.stop())
            return self.renderer.tokenizer.decode([t for t in ids if t not in stops])
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def probe(self) -> list[int]:
        if self.kind == "tml":
            return list(self.renderer.tokenizer.encode_ordinary(PROBE))
        return list(self.tokenizer.encode(PROBE, add_special_tokens=False))


class TinkerPolicy:
    """The policy operations ``algorithm`` runs on (see its docstring), on Tinker's clients.

    * ``sample``: the current sampling client, with each token's logprob kept for the step that trains on it.
    * ``step``: an advantage of 1 on every completion is supervised learning on those tokens (rejection
      sampling): ``cross_entropy`` with each token weighted ``1 / tokens``. Otherwise (RL, OPD) the
      ``importance_sampling`` loss with the sampler's logprobs, its per-token advantages divided by the
      batch's completion tokens. Both are the GPU loop's ``-sum(adv * logprob) / tokens``: one step per
      sampled batch is on-policy, so the importance ratio is 1. Adam as the GPU loop runs it (betas 0.9,
      0.99, gradients clipped at norm 1). Then a fresh sampling client follows the new weights.
    * ``token_logprobs``: the sampler's own logprobs for the student, ``compute_logprobs`` on the teacher.
    """

    def __init__(self, service: Any, training: Any, spec, prompter: Prompter, stop: Any, log: Any):
        from opentrain.recipes.backends.algorithm import settings

        self.service, self.training, self.prompter, self.log = service, training, prompter, log
        self.s = settings({"method": spec.method, "extra": spec.extra})
        self.spec = {"learning_rate": spec.learning_rate, "batch_size": spec.batch_size, "base_model": spec.base_model}
        self.stop = stop
        self.lr = spec.learning_rate
        self.usage = {"prefill": 0, "sample": 0, "train": 0, "teacher_prefill": 0}
        self.teacher: Any = None
        self.teacher_id: str | None = None
        self._lp: dict[tuple, list[float]] = {}
        self.saves: StateSaves | None = None  # set by run_loop: resumable saves every few steps
        self.done = 0  # optimizer steps taken (a resumed run starts at its save's step)
        self.rounds_done = 0  # rejection rounds finished, kept with each save (``StateSaves``)
        self.sampler = training.save_weights_and_get_sampling_client().result()

    # -- sampling

    def sample(self, prompts: list[list[int]], n: int, temperature: float, max_new: int) -> list[list[list[int]]]:
        import tinker

        params = tinker.SamplingParams(max_tokens=max_new, temperature=temperature, stop=self.prompter.stop())
        futures = [self.sampler.sample(prompt=tinker.ModelInput.from_ints(list(p)), num_samples=n,
                                       sampling_params=params) for p in prompts]
        out = []
        for p, f in zip(prompts, futures):
            group = []
            for q in f.result().sequences:
                c = list(q.tokens)
                self._lp[(tuple(p), tuple(c))] = [float(v) for v in (q.logprobs or [0.0] * len(c))][:len(c)]
                self.usage["sample"] += len(c)
                group.append(c)
            self.usage["prefill"] += len(p)
            out.append(group)
        return out

    def decode(self, ids: list[int]) -> str:
        return self.prompter.decode(ids)

    # -- logprobs

    def token_logprobs(self, seqs: list[tuple[list[int], list[int]]], teacher: bool = False) -> list[list[float]]:
        import tinker

        if not teacher and all((tuple(p), tuple(c)) in self._lp for p, c in seqs):
            return [self._lp[(tuple(p), tuple(c))] for p, c in seqs]
        client = self.teacher if teacher else self.sampler
        futures = [client.compute_logprobs(tinker.ModelInput.from_ints(list(p) + list(c)),
                                           prompt_logprobs_last_n=len(c)) for p, c in seqs]
        out = []
        for (p, c), f in zip(seqs, futures):
            lps = list(f.result())[-len(c):] if c else []
            out.append([float(v) if v is not None else 0.0 for v in lps])
            self.usage["teacher_prefill" if teacher else "prefill"] += len(p) + len(c)
            if not teacher:  # the step that trains on it reads them again
                self._lp[(tuple(p), tuple(c))] = out[-1]
        return out

    def load_teacher(self, teacher_id: str) -> None:
        teacher = self.service.create_sampling_client(base_model=teacher_id).result()
        if self.prompter.kind == "tml":
            same = tml_model(teacher_id) and (teacher_id.split("/")[-1].startswith("Inkling-2")
                                              == self.spec["base_model"].split("/")[-1].startswith("Inkling-2"))
        else:
            same = list(teacher.get_tokenizer().encode(PROBE, add_special_tokens=False)) == self.prompter.probe()
        if not same:
            raise ValueError(f"teacher {teacher_id} tokenizes differently from {self.spec['base_model']}; "
                             "on-policy distillation needs a teacher of the same family")
        self.teacher, self.teacher_id = teacher, teacher_id

    def drop_teacher(self) -> None:
        self.teacher = None

    # -- training

    def set_lr(self, lr: float) -> None:
        self.lr = lr

    def step(self, seqs: list[tuple[list[int], list[int]]], advantages: list[Any]) -> float:
        import tinker

        seqs = [(list(p), list(c)) for p, c in seqs if c]
        tokens = sum(len(c) for _, c in seqs) or 1
        supervised = all(not isinstance(a, list) and a == 1.0 for a in advantages)
        data = []
        for (p, c), adv in zip(seqs, advantages):
            full, pad = p + c, [0.0] * (len(p) - 1)
            inputs: dict[str, Any] = {"target_tokens": full[1:]}
            if supervised:
                inputs["weights"] = pad + [1.0 / tokens] * len(c)
            else:
                per = adv if isinstance(adv, list) else [adv] * len(c)
                lp = self._lp.get((tuple(p), tuple(c))) or self.token_logprobs([(p, c)])[0]
                inputs["logprobs"] = pad + lp
                inputs["advantages"] = pad + [float(a) / tokens for a in per]
            data.append(tinker.Datum(model_input=tinker.ModelInput.from_ints(full[:-1]), loss_fn_inputs=inputs))
            self.usage["train"] += len(full)
        fwd = self.training.forward_backward(data, "cross_entropy" if supervised else "importance_sampling")
        opt = self.training.optim_step(tinker.AdamParams(learning_rate=self.lr, **ADAM))
        loss = fwd.result().metrics.get("loss:sum")
        opt.result()
        self.sampler = self.training.save_weights_and_get_sampling_client().result()  # sample the new weights
        self._lp.clear()
        self.done += 1
        if self.saves:
            self.saves.maybe(self.done, self.rounds_done)
        return float(loss or 0.0)


def loop_items(rows: list[dict[str, Any]], prompter: Prompter, method: str) -> list[dict[str, Any]]:
    """Single-turn prompts with their reference answers, as ``algorithm`` takes them."""
    from opentrain.recipes.backends.gpu_train import text_of

    items = []
    for row in rows:
        msgs = row["messages"]
        tool_use = row.get("tools") or any(m.get("tool_calls") or m.get("role") == "tool" for m in msgs)
        if tool_use or sum(m.get("role") == "assistant" for m in msgs) > 1:
            raise ValueError(f"{method} samples single-turn answers; agent traces and tool-calling examples train "
                             "with sft")
        answered = msgs[-1].get("role") == "assistant"
        prompt = msgs[:-1] if answered else msgs
        ref = (msgs[-1].get("content") or "") if answered else ""
        items.append({"p": prompter.prompt(hf_messages(prompt)), "text": text_of(prompt), "reference": ref})
    return items


def loop_grader(spec: Any) -> Any:
    """The grader the sampling loop runs here, beside the sealed rows (sandboxed); rejection and RL need one."""
    from opentrain.recipes.backends.gpu_train import grader_fn

    grade = grader_fn(spec.extra.get("grader"), inprocess=False)
    if grade is None and spec.method in ("rejection", "rl"):
        raise RuntimeError(f"{spec.method} needs a grader that runs in the loop (exact, contains, regex, json, number, "
                           "python)")
    return grade


def run_policy(store: JobStore, jid: str, spec: Any, pol: Any, items: list[dict[str, Any]], grade: Any,
               cost: Any, provider: str, finish: Any, start: int = 0) -> None:
    """Run ``algorithm`` on a remote policy (Tinker, River): each step logged and stored with its cost, the
    usage kept if sampling fails, then cancelled or ``finish(cost, detail, usage=, summary=)``."""
    from opentrain.recipes.backends import algorithm
    from opentrain.recipes.backends.algorithm import facts_of, metrics_of
    from opentrain.recipes.backends.runtime import fold

    def log(line: str) -> None:
        store.log(jid, line)

    def emit(ev: dict[str, Any]) -> None:
        if ev["event"] == "log":
            log(ev["note"])
            store.update(jid, cost_usd=cost(), **facts_of(ev))
            if ev.get("match"):
                store.update_with(jid, lambda j: {"runtime": fold(j.get("runtime") or {}, ev)})
            return
        if ev["event"] != "step":
            return
        extra = {k: ev[k] for k in ("reward", "kl") if k in ev}
        log(f"step {ev['step']}/{ev['total']} loss={ev['loss']}"
            + "".join(f" {k}={v}" for k, v in extra.items()) + f" ~${cost()}")
        store.update(jid, progress=round(ev["step"] / max(1, ev["total"]), 4), loss=ev["loss"], cost_usd=cost(),
                     usage=dict(pol.usage), **({"reward": ev["reward"]} if "reward" in ev else {}),
                     metrics=metrics_of(ev),
                     detail=f"step {ev['step']}/{ev['total']}"
                            + (f" · reward {ev['reward']:.0%}" if "reward" in ev else "")
                            + f" · ~${cost()} (estimate; {provider} billing is authoritative)")

    rng = random.Random(int(pol.s.get("seed", 0)))
    try:
        summary = algorithm.run(spec.method, pol, items, emit, grade, rng, time.time(), start=start)
    except RuntimeError as exc:
        # the sampling was paid for; after a collapse the job's last save may be collapsed too: nothing resumes from it
        store.update(jid, cost_usd=cost(), usage=dict(pol.usage),
                     **({"resume": None} if isinstance(exc, algorithm.NothingKept) else {}))
        raise
    if store.cancel_requested(jid):
        log("cancelled")
        store.update(jid, state="cancelled", cost_usd=cost(), usage=dict(pol.usage),
                     detail=f"cancelled; ~${cost()} accrued (estimate)")
        return
    finish(cost(), f"done: {spec.method}, {summary.get('steps')} steps, ~${cost()} (estimate; "
                   f"{provider} billing is authoritative)", usage=dict(pol.usage),
           summary={k: v for k, v in summary.items() if k != "method"})


def run_loop(store: JobStore, job: dict[str, Any]) -> None:
    """Rejection sampling, on-policy distillation or RL on Tinker, through ``algorithm``."""
    jid = job["job_id"]
    spec = spec_from_dict(job["spec"])
    prices = job.get("prices") or {"train": float(job["usd_per_mtok"])}

    def log(line: str) -> None:
        store.log(jid, line)

    grade = loop_grader(spec)
    point = resume_point(store, spec.extra)
    service, training = _clients(spec, log, point[1] if point else None)
    tokenizer = None if tml_model(spec.base_model) else training.get_tokenizer()
    prompter = Prompter(spec.base_model, tokenizer, spec, log)
    items = loop_items(read_examples(spec.data), prompter, spec.method)
    log(f"{len(items)} prompts; {spec.method}")
    pol = TinkerPolicy(service, training, spec, prompter, lambda: store.cancel_requested(jid), log)
    pol.saves = StateSaves(store, jid, training, spec.extra, service)
    if point:
        pol.done = point[0]
        pol.rounds_done = resume_rounds(store, spec.extra)  # rejection: the rounds finished are not run again
        pol.saves.cadence.mark(point[0])
        log(f"resuming from the save at step {point[0]}")

    def cost() -> float:
        u = pol.usage
        return round((u["train"] * prices.get("train", 0) + u["sample"] * prices.get("sample", 0)
                      + u["prefill"] * prices.get("prefill", 0)
                      + u["teacher_prefill"] * prices.get("teacher_prefill", 0)) / 1e6, 4)

    run_policy(store, jid, spec, pol, items, grade, cost, "Tinker",
               lambda c, detail, **fields: _finish(store, jid, training, c, detail, **fields),
               start=point[0] if point else 0)


if __name__ == "__main__":
    raise SystemExit(worker_main(sys.argv[1:], run))

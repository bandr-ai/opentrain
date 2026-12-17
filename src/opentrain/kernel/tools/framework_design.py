"""Finding a way to train a model when no built-in loop covers it: training asks, a subagent researches, a spec runs.

``framework_design`` is training's call, when ``recipe fit`` says the chat's model or the recipe's settings do not
run on any loop here (too large for one GPU, an architecture newer than OpenTrain's pins, a setting nothing
applies). It hands the framework agent a brief: the model as the Hub describes it, what the recipe wants, why
nothing here runs it, and the contract a framework must meet to run on OpenTrain (the training set it is given,
the adapter it must leave, the GPUs and the packages). The agent reads the model's card, its official repo and the
frameworks that support it, and files one spec with ``framework_file``, every choice with a source it read. The
spec then trains like any framework (``frameworks/specs.py``), after a smoke run of it passes.
"""

from __future__ import annotations

import json
import time
from typing import Any

from opentrain.kernel.tool import Tool, ToolError, ToolResult, schema
from opentrain.kernel.tools.research import FRAMEWORK_AGENT, seen_by


def _is_framework_agent(ctx) -> bool:
    return getattr(getattr(ctx, "agent", None), "name", "") == FRAMEWORK_AGENT


def _chat(ctx) -> str:
    from opentrain.kernel.plan import root_session

    return root_session(ctx.project, ctx.session_id)


def _meta(ctx, sid: str) -> dict[str, Any]:
    return dict((ctx.project.session(sid) or {}).get("metadata") or {})


def brief(ctx, base_model: str, method: str, needs: dict[str, Any], why: str) -> str:
    """What the framework agent needs: the model, what the recipe asks of it, why nothing here runs it, and the
    contract. Never the person's code, repos or data: only the model id, settings and sizes."""
    from opentrain.kernel import trainfile
    from opentrain.recipes.backends import caps
    from opentrain.recipes.frameworks import specs
    from opentrain.recipes.frameworks.remote import CUDA
    from opentrain.recipes.models import SERVE_VLLM, cached
    from opentrain.recipes.support import pinned_transformers, support

    tf = trainfile.for_chat(ctx.project, _chat(ctx))
    sup = support(base_model, "modal", method)
    hub = cached(base_model) or {}
    have = specs.for_model(base_model)
    limit = caps.cap_seconds("modal", method, "trl")
    facts = ", ".join(x for x in (
        f"{sup.size_b:g}B parameters" if sup.size_b else "size unknown",
        f"architecture {sup.architecture}" if sup.architecture else "",
        f"saved with transformers {hub['transformers_version']}" if hub.get("transformers_version") else "",
        "ships its own modelling code (auto_map)" if hub.get("custom_code") else "",
        f"context {hub['context']}" if hub.get("context") else "") if x)
    lines = [
        "Framework brief",
        f"Model: {base_model} ({facts}).",
        f"Train it with: {method}" + (f", with these recipe settings: {json.dumps(needs)}" if needs else "") + ".",
        f"Why no loop here runs it: {why or sup.said()}",
        f"The chat's trainer is {tf.trainer}; researched frameworks run on Modal.",
        "",
        "The contract a framework must meet to run on OpenTrain:",
        "- It gets the training set at {data}: JSONL, `messages` (OpenAI chat format with tool calls and tool "
        "results, one conversation a line) or `prompt_completion`.",
        "- It trains LoRA and leaves a PEFT adapter (adapter_config.json and the weights) under {out}: OpenTrain's "
        f"eval and vLLM {SERVE_VLLM} serve that adapter on the base model.",
        "- Placeholders in the command, files and setup: {model} {data} {out} {workdir} {epochs} {lr} {lora_rank} "
        "{batch_size} {max_tokens} {gpus} {seed}, and {setting.<name>} for a recipe setting it lists in applies.",
        f"- It runs in a Modal container: a registry image with a fixed tag (default {CUDA}, Python 3.12), every pip "
        "package pinned to an exact version or git commit, GPUs one of L40S, A100-80GB, H100, H200, B200, 1 to 8 "
        f"of them, at most {limit / 3600:g} hours. Hugging Face downloads use the person's token.",
        f"- OpenTrain's own images pin transformers {pinned_transformers()}, peft 0.22.0, trl 1.19.0, torch 2.14.0, "
        f"vllm {SERVE_VLLM}: a start, not a rule; the model may need newer.",
    ]
    if have:
        lines += ["", "Already researched for this model: " + "; ".join(
            f"{s.name} ({'smoke passed' if s.smoke else 'no smoke run yet'}, {s.gpus} x {s.gpu})" for s in have)
            + ". Improve one under its own name, or file another only for a reason."]
    lines += ["", "File one framework with `recipe framework_file`, every choice with a source you read, then "
              "reply: what it runs, on which GPUs, what is least certain, and what the smoke run should show."]
    return "\n".join(lines)


async def framework_design(ctx, base_model: str | None = None, method: str = "sft",
                           settings: dict[str, Any] | None = None, why: str = "") -> ToolResult:
    """Training's call when no loop here runs the chat's model or recipe: a subagent researches a framework that
    does and files it as a spec that runs on Modal after a smoke run."""
    from opentrain.kernel import trainfile
    from opentrain.kernel.tools.general import _subagent

    chat = _chat(ctx)
    tf = trainfile.for_chat(ctx.project, chat)
    model = " ".join((base_model or tf.base_model or "").split())
    if not model:
        raise ToolError("base_model: the model to find a way to train (this chat has none yet)")
    if settings is None:  # the recipe's settings that do not apply on any loop here are what the framework is for
        filed = _meta(ctx, chat).get("recipe_design") or {}
        lost = (filed.get("fit") or {}).get("not_applied") or []
        settings = {x["setting"]: x["value"] for x in lost if not str(x.get("why", "")).startswith("not a number")}
    started = time.time()
    res = await _subagent(ctx, FRAMEWORK_AGENT, brief(ctx, model, method, settings or {}, why),
                          description=f"framework: {model}"[:60])
    filed = _meta(ctx, chat).get("framework_design") or {}
    if not filed or filed.get("at", 0) < started:
        return ToolResult(res.output + "\n\nNo framework was filed: these are notes. Say so; train without the "
                          "settings that need one, or ask the person.", title="framework: none filed",
                          metadata=res.metadata)
    from opentrain.recipes.frameworks import specs

    sp = specs.load(filed["name"])
    on_modal = tf.trainer == "modal"
    out = {"framework": sp.public() if sp else filed, "next": (
        ("" if on_modal else "Switch the chat's trainer to modal (`recipe trainer trainer=modal`): researched "
                             "frameworks run there. ")
        + f"Train with it: `extra={{framework: {filed['name']}}}`. Nothing has run it yet, so a smoke run "
          "(`smoke=true`) is the cheap first look before a big spend; your call. Tell the person in a line what it "
          "runs and on which GPUs.")}
    return ToolResult(json.dumps(out, indent=1, default=str), title=f"framework: {filed['name']}",
                      metadata=res.metadata)


def framework_file(ctx, **payload: Any) -> ToolResult:
    if not _is_framework_agent(ctx):
        raise ToolError("only the framework agent files a framework: use `recipe framework`")
    from opentrain.recipes.frameworks import specs
    from opentrain.recipes.research import link_key

    try:
        sp = specs.check(payload)
    except specs.SpecError as exc:
        raise ToolError(f"Not filed: {exc}. Fix every point and file again.") from None
    seen = set(seen_by(ctx).get("links") or [])
    unseen = [s["url"] for s in sp.sources if s["url"].startswith(("http://", "https://"))
              and link_key(s["url"]) not in seen]
    if unseen or not any(s["url"].startswith(("http://", "https://")) for s in sp.sources):
        raise ToolError("Not filed: every source is a page you read or a search returned in this research "
                        + (f"({', '.join(unseen[:3])} was not)" if unseen else "(none was)")
                        + ". Read it with `research page` (a raw GitHub file reads best), then file again.")
    from opentrain.recipes import deps

    resolved = deps.resolve(sp.pip)
    if resolved.get("ok") is False:  # a build that cannot succeed: say why before anyone pays for it
        raise ToolError(f"Not filed: {deps.said(resolved)}. Pick versions that fit together (`recipe deps` checks a "
                        "set for free) and file again.")
    old = specs.load(sp.name)
    specs.save(sp)
    chat = _chat(ctx)
    meta = _meta(ctx, chat)
    meta["framework_design"] = {"name": sp.name, "at": time.time()}
    ctx.project.store.update("session", chat, {"metadata": meta})
    kept = " Its earlier smoke run still counts: what runs did not change." if old and old.smoke and \
        specs.load(sp.name).smoke else ""
    checked = "" if resolved.get("ok") else f" Packages {deps.said(resolved)}."
    return ToolResult(f"Filed framework {sp.name}: {', '.join(sp.methods)} on {sp.gpus} x {sp.gpu}, "
                      f"{len(sp.pip)} pinned packages, for {', '.join(sp.models)}.{kept}{checked} Now reply: what it runs, on "
                      "which GPUs, what is least certain, and what the smoke run should show.",
                      title=f"framework filed: {sp.name}")


def deps_check(ctx, packages: list[str], python: str = "3.12") -> ToolResult:
    """Whether these packages install together on a Linux GPU image, for free, before any build."""
    from opentrain.recipes import deps

    if not packages:
        raise ToolError("packages: the pins to check, e.g. [\"torch==2.14.0\", \"transformers==5.22.2\"]")
    r = deps.resolve(list(packages), python=python)
    return ToolResult(json.dumps(r, indent=1), title="deps: " + ("install together" if r.get("ok") else
                                                                 "conflict" if r.get("ok") is False else "unchecked"))


def frameworks_list(ctx, base_model: str | None = None) -> Any:
    """The researched frameworks: each one's models, method, GPUs, whether a smoke run proved it, and its sources."""
    from opentrain.recipes.frameworks import specs

    items = specs.for_model(base_model) if base_model else specs.all_specs()
    return [{"name": s.name, "models": s.models, "methods": s.methods, "gpus": f"{s.gpus} x {s.gpu}",
             "smoke": s.smoke or "none passed yet", "applies": s.applies, "sources": s.sources[:4]} for s in items]


def tools() -> list[Tool]:
    S = schema
    T = lambda *a, **k: Tool(*a, group="train", **k)  # noqa: E731
    obj, arr, strs = {"type": "object"}, {"type": "array", "items": {"type": "object"}}, \
        {"type": "array", "items": {"type": "string"}}
    return [
        T("framework_design", "Find a way to train a model no loop here runs, or a recipe setting none applies. A "
          "subagent reads the model's card, its official repo and the frameworks that support it, and files a "
          "framework that runs on Modal once a smoke run of it passes. Use it when `recipe fit` says so. "
          "`base_model` defaults to the chat's model; `settings` to the recipe's settings that do not apply here; "
          "`why`: what failed or what is missing, in a line.",
          S({"base_model": {"type": "string"}, "method": {"type": "string"}, "settings": obj,
             "why": {"type": "string"}}, []), framework_design,
          title=lambda a: "framework: " + (a.get("base_model") or "the chat's model")[:50]),
        T("framework_file", "File the researched framework; only the framework agent files one. Fields: name, models [ids or patterns], "
          "methods [sft, rl, opd], pip [pinned packages], command (reads {data}, leaves a PEFT adapter under {out}; "
          "rl scores with {reward}, opd learns from {teacher}), "
          "setup [shell lines, optional], files {name: text, optional}, gpu, gpus, base_image (fixed tag, "
          "optional), data_format (messages or prompt_completion), applies [recipe settings the command uses as "
          "{setting.<name>}], adapter_glob (optional), sources [{claim, url}] (pages you read), notes. Refused, "
          "listing every problem, when a package is not pinned, the command does not use {data} and {out}, a "
          "placeholder is unknown, or a source was not read.",
          S({"name": {"type": "string"}, "models": strs, "methods": strs, "pip": strs, "command": {"type": "string"},
             "setup": strs, "files": obj, "gpu": {"type": "string"}, "gpus": {"type": "integer"},
             "base_image": {"type": "string"}, "data_format": {"type": "string"}, "applies": strs,
             "adapter_glob": {"type": "string"}, "sources": arr, "notes": {"type": "string"}},
            ["name", "models", "pip", "command", "sources"]), framework_file),
        T("deps_check", "Free: whether these pinned packages install together on a Linux GPU image (uv's resolver, "
          "for Python `python`, default 3.12): every version it picks, or what caps what. Check a stack before a "
          "paid build: a framework to file, extra packages for a run, an image of your own.",
          S({"packages": strs, "python": {"type": "string"}}, ["packages"]), deps_check,
          title=lambda a: "deps: " + ", ".join((a.get("packages") or [])[:3])[:60]),
        T("frameworks_list", "The researched frameworks: models, method, GPUs, whether a smoke run proved each, and "
          "its sources. `base_model`: only the ones that train it.",
          S({"base_model": {"type": "string"}}, []), frameworks_list),
    ]

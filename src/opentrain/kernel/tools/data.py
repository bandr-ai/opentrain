"""Dataset tools: bring any data, say how answers are checked, evaluate any model, train, gate.

This is the general path. The coding-session pipeline (``traces_import``, ``tasks_mine``, ...) is
one specialised source next to it, used when the user asks for it.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import re
import threading
from pathlib import Path
from typing import Any

from opentrain import jsonl
from opentrain.data.datasets import KAGGLE_FILETYPES
from opentrain.kernel.jobs import JobContext
from opentrain.kernel.tool import Tool, ToolContext, ToolError, ToolResult, schema
from opentrain.kernel.tools.train import _plan_link, _plan_step
from opentrain.recipes.defaults import METHODS, canonical
from opentrain.recipes.fit import NAMES


def _ds(ctx: ToolContext):
    from opentrain.data.datasets import Datasets

    return Datasets(ctx.project.state)


def _err(fn):
    from opentrain.data.datasets import DatasetError
    from opentrain.evals.frozen import FrozenError
    from opentrain.evals.graders import GraderError

    def wrapped(*a, **kw):
        try:
            return fn(*a, **kw)
        except (DatasetError, GraderError, FrozenError) as exc:
            raise ToolError(str(exc)) from None
    return wrapped


def _tf(ctx: ToolContext):
    from opentrain.kernel import trainfile

    return trainfile.for_chat(ctx.project, getattr(ctx, "session_id", None))


def _base_model(ctx: ToolContext) -> str | None:
    """The chat's base model, or None when no Trainfile names one."""
    try:
        return _tf(ctx).base_model or None
    except Exception:  # noqa: BLE001 - no Trainfile: no model is the base
        return None


def _engine_model(ctx: ToolContext) -> str:
    s = ctx.project.session(ctx.session_id)
    from opentrain.kernel.engines import default_model

    return s.get("model") or default_model()


# ---------------------------------------------------------------------- what a job costs, and its plan step

FREE_LOCAL = ("scripted", "fake", "local", "ollama", "lmstudio")
"""Providers that cost no dollars besides the agent logins (``engines.agents.AGENTS``, on plan limits): local
servers and tests. ``vllm`` joins them when its address is this machine (``_served_here``)."""


def _served_here(provider: str) -> bool:
    """A ``vllm`` server on this machine: it answers for nothing. One at another address may bill for its GPU."""
    from urllib.parse import urlsplit

    from opentrain.kernel.engines import OPENAI_COMPATIBLE, custom_providers

    if provider != "vllm":
        return False
    url = (custom_providers().get(provider) or {}).get("base_url") or OPENAI_COMPATIBLE[provider][2]
    return urlsplit(url).hostname in ("127.0.0.1", "localhost", "::1")


def usd_estimate(state: Path, target: str, rows: int, max_tokens: int = 2048, prompt_tokens: int = 800,
                 gpus: list[str] | None = None) -> float | None:
    """Dollars ``rows`` answers from ``target`` may cost: 0 for a free model, None when it cannot be priced
    before it runs (an API model with no list price). Rough on purpose: it is what the person approves.
    ``gpus``: the chat's ``serve gpu``, for a model answering on Modal."""
    from opentrain.kernel.complete import VERSION

    m = VERSION.match(target or "")
    if m:
        from opentrain.evals.registry import Registry, RegistryError

        try:
            v = Registry(state).get(m.group(1))
        except RegistryError:
            return None
        if v.is_prompt:
            return usd_estimate(state, v.checkpoint, rows, max_tokens, prompt_tokens, gpus) \
                if "/" in v.checkpoint or VERSION.match(v.checkpoint) else None
        if v.backend in ("fake", "local"):
            return 0.0
        if v.backend in ("modal", "runpod", "tinker"):
            return _hosted_usd(v.backend, v.base_model, rows, max_tokens, prompt_tokens, gpus)
        return None
    from opentrain.kernel.engines.agents import AGENTS

    provider, _, mid = (target or "").partition("/")
    if provider in AGENTS or provider in FREE_LOCAL or _served_here(provider):
        return 0.0
    if provider in ("modal", "runpod", "tinker"):
        return _hosted_usd(provider, mid, rows, max_tokens, prompt_tokens, gpus)
    try:
        from opentrain.kernel.engines import model_info

        info = model_info(target)
    except Exception:  # noqa: BLE001 - an unknown model is priced as unknown, never free
        return None
    if not (info.input_price or info.output_price):
        return None
    return round(rows * (prompt_tokens * info.input_price + max_tokens * info.output_price) / 1e6, 4)


def _hosted_usd(host: str, base: str, rows: int, max_tokens: int, prompt_tokens: int,
                gpus: list[str] | None = None) -> float:
    """A model on the person's own GPU or Tinker account: Modal and RunPod bill GPU time (RunPod's GPUs cost
    less than Modal's, so Modal's estimate is the upper figure for both); Tinker bills tokens at its list price, the
    dearest listed one for a model not on the list."""
    if host == "tinker":
        from opentrain.recipes.backends.tinker import PREFILL_USD_PER_MTOK as P
        from opentrain.recipes.backends.tinker import SAMPLE_USD_PER_MTOK as S

        sample, prefill = S.get(base, max(S.values())), P.get(base, max(P.values()))
        return round(rows * (prompt_tokens * prefill + max_tokens * sample) / 1e6, 4)
    from opentrain.recipes.backends.modal_backend import eval_estimate, serve_gpu

    return eval_estimate(base, rows, max_tokens, serve_gpu(base, gpus) if gpus else None)


def _plus(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else round(a + b, 4)


def _pick_step(ctx: ToolContext, kind: str, usd: float | None, about: str | None = None,
               planned: bool = True) -> str:
    """The plan step a dataset job runs under. Free work (``usd`` 0) joins an open approved step of its kind if
    there is one, so that step completes when the job ends, and otherwise needs nothing. Paid work must be an
    approved plan step (or an approved proposal) of ``kind``. ``planned=False``: a quick paid look (an eval on
    training rows) that takes no step. A rung of a ladder runs under the ladder's step ("")."""
    from opentrain.kernel import plan

    if getattr(ctx, "under_ladder", False):
        return ""  # the ladder's own step and approval cover its rungs
    if usd == 0:
        from opentrain.kernel import worklist

        prefer = worklist.step_for(ctx.project, ctx.session_id, getattr(ctx, "for_item", None))
        return plan.attach(ctx.project, ctx.session_id, kind, about, prefer) if planned else ""
    return _plan_step(ctx, kind, about=about) if planned else ""


def _paid_step(ctx: ToolContext, kind: str, usd: float | None, what: str, about: str | None = None,
               planned: bool = True) -> str:
    """The plan step a dataset job runs under (``_pick_step``), and the person's yes to its spend: checked against
    that step's estimate, asking once with the real figure when the step had none; with no step, its spend fits
    the approved plan's room or the person is asked."""
    step = _pick_step(ctx, kind, usd, about, planned)
    if usd != 0 and not getattr(ctx, "under_ladder", False):
        _ask_now(ctx, "spend", [what if usd is None else f"~${usd:.2f}: {what}"],
                 {"usd": usd, "what": what, "kind": kind})
    return step


def _ask_now(ctx: ToolContext, action: str, resources: list[str], metadata: dict[str, Any]) -> None:
    """``ctx.ask`` from a tool that runs in a worker thread (the event loop is free meanwhile)."""
    perms = (getattr(ctx.project, "services", None) or {}).get("permissions")
    if perms is None:
        return  # no permission service (a script, a test): nothing to ask
    loop = getattr(ctx, "loop", None)
    if loop is None:
        raise ToolError(f"Not run: this needs the person's yes ({action}: {', '.join(resources)}) and cannot ask "
                        "from here")
    asyncio.run_coroutine_threadsafe(ctx.ask(action, resources, metadata=metadata), loop).result()


def summarize(state: Path, name: str) -> dict[str, Any]:
    from opentrain.data.datasets import Datasets
    from opentrain.evals.datasets import list_evals
    from opentrain.evals.graders import describe

    m = Datasets(state).meta(name)
    evs = [e for e in list_evals(state, name) if e["split"] == "heldout"]
    best: dict[str, Any] = {}
    for e in evs:  # newest first: keep the latest per target
        sm = e["summary"]
        best.setdefault(e["target"], {"eval": e["id"], "score": sm["mean_score"], "pass_rate": sm["pass_rate"],
                                      "rows": sm["rows"], "median_seconds": sm.get("median_seconds"),
                                      "cost_per_1k_usd": round((sm.get("cost_usd") or 0.0) / max(1, sm["rows"]) * 1000,
                                                               4)})
    return {"name": name, "description": m.get("description"), "counts": m.get("counts"),
            "grader": describe(m.get("grader") or {"type": "judge"}), "system": (m.get("system") or "")[:300],
            **({"system_chars": len(m["system"])} if len(m.get("system") or "") > 300 else {}),
            "sources": [{k: v for k, v in s.items() if k != "time"} for s in m.get("sources", [])][-5:],
            **({"sources_total": len(m["sources"])} if len(m.get("sources") or []) > 5 else {}),
            "latest_scores": best}


# ---------------------------------------------------------------------- reading


def datasets_list(ctx: ToolContext) -> Any:
    ds = _ds(ctx)
    return [summarize(ctx.project.state, n) for n in ds.mine()] or "no datasets yet: dataset_import or dataset_add"


def dataset_show(ctx: ToolContext, name: str, offset: int = 0, limit: int = 10, row_id: str | None = None) -> Any:
    ds = _ds(ctx)
    rows = _err(ds.rows)(name)
    if row_id:  # one row with its history: the reference it came with, and who labelled it since, when
        row = next((r for r in rows if r["id"] == row_id), None)
        if row is None:
            raise ToolError(f"no training row {row_id} in {name} (held-out rows are sealed)")
        return {"row": row, "history": [{**x, "at": _when(x.get("at"))} for x in row.get("labels") or []]
                or "never relabelled: the reference is the one it came with"}
    limit = max(1, min(int(limit), 50))
    page = rows[int(offset): int(offset) + limit]
    for r in page:
        for m in r["messages"]:
            if len(m["content"]) > 3000:
                m["content"] = m["content"][:3000] + "…"
    return {**summarize(ctx.project.state, name), "showing": f"{offset}-{offset + len(page)} of {len(rows)} training rows",
            "rows": page, "note": "held-out rows are sealed; only evals read them"}


def data_sample(ctx: ToolContext, name: str | None = None, n: int = 6) -> Any:
    """A few rows spread evenly across a dataset's training rows, or across this chat's built training set when no
    dataset is named; each turn clipped. Held-out rows are never read."""
    from opentrain.data.datasets import _text
    from opentrain.kernel.runspace import training_set
    from opentrain.kernel.tools.train import tf_run_id

    if name:
        rows, where = _err(_ds(ctx).rows)(name), f"training rows of {name} (held-out rows are sealed)"
    else:
        path = training_set(ctx.project.state, tf_run_id(ctx))[0]
        if not path.is_file():
            raise ToolError("this chat has no training set yet; name a dataset (`data list`)")
        rows = jsonl.loads(path.read_text())
        where = "this chat's training set"
    n = max(1, min(int(n), 12))
    picked = sorted({round(i * (len(rows) - 1) / max(1, n - 1)) for i in range(n)}) if len(rows) > n \
        else list(range(len(rows)))

    def clip(m: dict[str, Any]) -> dict[str, Any]:
        text = _text(m.get("content")) or json.dumps(m.get("tool_calls") or "", default=str)
        return {"role": m.get("role"), "content": text[:1200] + ("…" if len(text) > 1200 else "")}

    examples = [{**({"id": rows[i]["id"]} if rows[i].get("id") else {}),
                 "messages": [clip(m) for m in rows[i].get("messages") or []]} for i in picked]
    from opentrain.kernel.tools.research import is_recipe_agent, rows_seen

    if is_recipe_agent(ctx):  # what it read stays here: its searches are checked against these
        rows_seen(ctx, [m["content"] for e in examples for m in e["messages"] if m["content"]])
    return {"from": where, "rows": len(rows), "positions": picked, "examples": examples}


def _when(t: Any) -> Any:
    import time

    return time.strftime("%Y-%m-%d %H:%M", time.localtime(t)) if isinstance(t, (int, float)) else t


# ---------------------------------------------------------------------- building


async def dataset_import(ctx: ToolContext, name: str, path: str | None = None, hf: str | None = None,
                         split: str | None = None, config: str | None = None, limit: int | None = None,
                         input_key: str | None = None, output_key: str | None = None, description: str | None = None,
                         system: str | None = None, kaggle: str | None = None, file: str | None = None,
                         input_template: str | None = None, output_template: str | None = None,
                         heldout: float | None = None, group_by: list[str] | str | None = None) -> Any:
    from opentrain.data import sources
    from opentrain.data.datasets import DatasetError, apply_template, read_hf, read_kaggle, spread

    if sum(map(bool, (path, hf, kaggle))) != 1:
        raise ToolError("give exactly one of path (a file, folder or archive here, a URL, or s3:// / gs://), hf (a "
                        "Hugging Face dataset id) or kaggle (owner/name, or competitions/<name>)")
    tf = _tf(ctx)
    remote_limit = max(1, min(int(limit or 2000), 50_000))
    if heldout is not None and not 0 <= float(heldout) <= 1:
        raise ToolError("heldout is a fraction from 0 to 1 (1: every row is for evaluation only)")
    heldout = _heldout_side(ctx, name, heldout)
    cache = ctx.project.state / "tmp" / "sources"
    if path and sources.is_remote(path):
        await ctx.ask("download", [path], metadata={"url": path})
        raws, source = await asyncio.to_thread(_err(sources.read), path, cache, file=file, limit=remote_limit,
                                               spread=True)
    elif path:
        p = Path(path).expanduser()
        p = p if p.is_absolute() else ctx.project.directory / p
        from opentrain.kernel.tools.paths import guard

        guard(ctx.project, p)
        if ctx.agent.name != "outside":  # an outside agent reads files under its own permissions
            await ctx.ask("read", [str(p)], metadata={"path": str(p)})  # the user's read rules (.env, keys)
        raws, got = await asyncio.to_thread(_err(sources.read), str(p), cache, file=file, limit=10**9)
        source = {"file": str(p) if p.is_file() and got["file"] == p.name else f"{p}:{got['file']}"}
    elif kaggle:
        await ctx.ask("download", [f"kaggle.com/datasets/{kaggle}"], metadata={"dataset": kaggle})
        raws, source = await asyncio.to_thread(_err(read_kaggle), kaggle, file=file, limit=remote_limit, cache=cache)
    else:
        await ctx.ask("download", [f"huggingface.co/datasets/{hf}"], metadata={"dataset": hf})
        raws, source = await asyncio.to_thread(_err(read_hf), hf, split=split, config=config, limit=remote_limit)
    total = len(raws)
    if limit and len(raws) > int(limit):  # spread across the file, not its head (often sorted by label or source)
        raws = spread(raws, int(limit), seed=str(path))[0]
    if input_template or output_template:
        try:
            raws = [apply_template(r, input_template, output_template) for r in raws]
        except DatasetError as exc:
            raise ToolError(str(exc)) from None
        input_key = "prompt" if input_template else input_key
        output_key = "completion" if output_template else output_key
    r = await asyncio.to_thread(_err(_ds(ctx).add), name, raws, description=description, source=source,
                                input_key=input_key, output_key=output_key, system=system,
                                heldout=tf.heldout_fraction if heldout is None else float(heldout), group_by=group_by)
    if heldout == 0.0 and _evaluated(ctx, name):
        r = {**r, "note_heldout": "every new row went to training: this dataset's held-out rows are fixed since its "
                                  "first held-out eval"}
    sample_cols = sorted(raws[0].keys())[:20] if raws and isinstance(raws[0], dict) else []
    out = {**r, "columns_seen": sample_cols}
    remote = bool(hf or kaggle or (path and sources.is_remote(path)))
    if source.get("rows_total"):
        out["note"] = (f"sampled {total} of the source's {source['rows_total']} rows, spread across it (the same rows "
                       "each time it is imported); pass limit to take more (up to 50,000)")
    elif remote and total >= remote_limit:  # a URL or bucket is read up to the cap as a hub dataset is
        out["note"] = (f"took the first {remote_limit} rows of the source; it may have more"
                       + (f" (limit={limit} asked; at most 50,000 are read)" if limit and int(limit) > 50_000
                          else "; pass limit to take more (up to 50,000)"))
    elif path and limit and total > int(limit):
        out["note"] = f"sampled {limit} of the file's {total} rows, spread across it"
    dropped = r.get("dropped") or {}
    if dropped:  # every row not kept, by reason, whatever the count; dropped_rows lists each
        out["dropped"] = dropped_said(dropped)
    grader = _ds(ctx).meta(name).get("grader") or {}
    if grader.get("type", "judge") == "judge" and len(grader) <= 1:  # still the default judge
        hint = suggest_grader(_ds(ctx).rows(name))
        if hint:
            out["suggested_grader"] = hint
    return out


GROUP_BY = ("row fields (a class or category column, or a key beside a row's messages) that every eval of this "
            "dataset reports pass rate and mean for, per value, beside the whole-set score, with per-value changes "
            "when two evals are compared; grader controls also try a reference taken from a row with another value. "
            "Kept in each imported row's fields")


def dropped_said(dropped: dict[str, int]) -> str:
    """The rows an import did not keep, by reason, in one sentence (``Datasets.add``'s ``dropped``)."""
    return ("; ".join(x for x in (
        f"{dropped['same_row_in_training']} the same whole row (model input and answer) as a training row"
        if dropped.get("same_row_in_training") else "",
        f"{dropped['same_input_held_out']} with the same whole model input (system text, tools, every turn) as a "
        "held-out row (one held-out row per input; never trained on)" if dropped.get("same_input_held_out") else "",
        f"{dropped['question_already_held_out']} whose prompt words are a held-out row's, in an import that adds "
        "training rows only (never trained on)" if dropped.get("question_already_held_out") else "") if x)
        + ". Several answers to one training question are all kept, and rows whose words match but whose tools or "
          "system text differ are separate rows"
        + (". If fields outside the prompt and answer tell rows apart, input_template can name them"
           if dropped.get("same_row_in_training") else "")
        + ". dropped_rows lists each dropped row with its other fields.")


def _evaluated(ctx: ToolContext, name: str) -> bool:
    from opentrain.evals.datasets import heldout_evaluated

    return _ds(ctx).exists(name) and heldout_evaluated(ctx.project.state, name)


def _heldout_side(ctx: ToolContext, name: str, heldout: float | None) -> float | None:
    """Once a dataset has a held-out eval, its held-out rows are fixed: new rows go to training, and asking
    for held-out rows is refused (adding them would change what every score on it measures)."""
    if not _evaluated(ctx, name):
        return heldout
    if heldout is not None and float(heldout) > 0:
        from opentrain.evals.datasets import scored_line

        raise ToolError(f"{name}'s held-out rows are fixed: adding some would change what its scores measure. "
                        + scored_line(ctx.project.state, name) + " The seal follows the rows: the same held-out rows "
                        "under another name carry it and its eval history, while rows not scored yet can go in a new "
                        "dataset (heldout=1). heldout=0 adds training rows here.")
    return 0.0


def suggest_grader(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """A check that fits the references, when one plainly does: final numbers (GSM8K's ``#### 72``)."""
    from opentrain.data.datasets import reference_of
    from opentrain.evals.graders import _last_number

    refs = [x for x in (reference_of(r) for r in rows[:200]) if x]
    if len(refs) >= 5 and all(re.fullmatch(r"\s*\(?[A-Ja-j][).:]?\s*", x) for x in refs):
        return {"type": "regex", "pattern": r"\b(?P<answer>[A-H])\b(?!.*\b[A-H]\b)", "ignore_case": False,
                "why": "every reference is an option letter: the last capital option letter in the answer must "
                       "match it (ask for the letter only in the system prompt)"}
    if len(refs) >= 5 and all(re.fullmatch(r"\s*\d{4}-\d\d-\d\d(?:[T ][\d:.]+Z?)?\s*", x) for x in refs):
        return {"type": "exact", "why": "every reference is a date (YYYY-MM-DD): the answer must be that exact "
                                        "string; a number grader would compare only the day"}
    if len(refs) >= 5 and sum(_last_number(x) is not None for x in refs) >= 0.95 * len(refs):
        tail = sum(bool(re.search(r"(####|\\boxed\{|answer is)\s*-?[\d$]", x, re.I)) for x in refs)
        if tail >= 0.8 * len(refs) or max(map(len, refs)) <= 20:
            return {"type": "number", "why": "every reference ends in a final number"}
    return None


def dataset_add(ctx: ToolContext, name: str, rows: list[dict[str, Any]], description: str | None = None,
                system: str | None = None, heldout: float | None = None,
                group_by: list[str] | str | None = None) -> Any:
    if not rows:
        raise ToolError("rows is empty")
    if heldout is not None and not 0 <= float(heldout) <= 1:
        raise ToolError("heldout is a fraction from 0 to 1 (1: evaluation rows; 0: training rows)")
    heldout = _heldout_side(ctx, name, heldout)
    r = _err(_ds(ctx).add)(name, rows, description=description, source={"agent": ctx.agent.name},
                           system=system, heldout=_tf(ctx).heldout_fraction if heldout is None else float(heldout),
                           group_by=group_by)
    return {**r, "dropped_note": dropped_said(r["dropped"])} if r.get("dropped") else r


def dataset_edit(ctx: ToolContext, name: str, description: str | None = None, system: str | None = None,
                 grader: dict[str, Any] | None = None, remove_ids: list[str] | None = None,
                 inference: dict[str, Any] | None = None,
                 label: dict[str, str] | None = None, delete: bool = False,
                 group_by: list[str] | str | None = None) -> Any:
    from opentrain.data.datasets import clean_fields
    from opentrain.evals.graders import check, describe

    ds = _ds(ctx)
    out: dict[str, Any] = {}
    if delete:  # a wrong import goes away instead of staying as a dataset marked "do not use"
        if _evaluated(ctx, name):
            raise ToolError(f"{name} has a held-out eval on record, so it stays: scores on it must stay checkable")
        _err(ds.delete)(name)
        return {"deleted": name}
    if grader is not None:
        if _evaluated(ctx, name):
            from opentrain.evals.datasets import scored_line

            raise ToolError(f"{name}'s grader is fixed: a grader is never changed once its held-out rows have been "
                            "scored. " + scored_line(ctx.project.state, name) + " The seal follows the rows: the same "
                            "held-out rows under another name carry it and its eval history. The person can change "
                            "the grader in the OpenTrain app.")
        grader = {k: v for k, v in grader.items() if k not in ("source", "modules")}  # its code lives in its files
        _err(check)(grader, ctx.project.directory)
        seen = _controls(ctx, name, grader)
        _err(ds.update_meta)(name, grader=grader)
        out["grader"] = describe(grader)
        if seen:
            out["grader_controls"] = seen
    if inference is not None:  # how every model answers this dataset: evals, training, RL sampling, serving
        from opentrain.evals.datasets import frozen_message, sealed_scoring, settings

        thinking = bool(inference.get("thinking", False))
        # a thinking answer needs room for its reasoning: 2048 tokens cut most of them off before the answer
        asked = int(inference.get("max_tokens") or (THINKING_MAX_TOKENS if thinking else 2048))
        if not 1 <= asked <= 32768:
            raise ToolError(f"inference.max_tokens must be from 1 to 32768; got {asked}")
        # greedy decoding loops a thinking model (its card advises sampling), so with thinking on evals sample by
        # default; a dataset already scored keeps how it decoded unless asked otherwise
        was = (_err(ds.meta)(name).get("inference") or {}).get("decoding") if _evaluated(ctx, name) else None
        decoding = inference.get("decoding", was if _evaluated(ctx, name) else "sampled" if thinking else "greedy")
        if not (decoding in (None, "greedy", "sampled") or (
                isinstance(decoding, dict) and decoding and set(decoding) <= {"temperature", "top_p", "top_k", "min_p",
                                                                              "seed"}
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in decoding.values()))):
            raise ToolError("inference.decoding is greedy, sampled, or {temperature, top_p, top_k, min_p, seed}; got "
                            f"{decoding!r}")
        clean = {"thinking": thinking, "max_tokens": asked,
                 **({"decoding": decoding} if decoding not in (None, "greedy") else {})}
        if _evaluated(ctx, name) and settings(clean) != settings(_err(ds.meta)(name).get("inference")):
            raise ToolError(frozen_message(name, "inference settings", sealed_scoring(ctx.project.state, name)))
        _err(ds.update_meta)(name, inference=clean)
        out["inference"] = clean
    if system is not None and _evaluated(ctx, name) and (system or None) != (_err(ds.meta)(name).get("system") or None):
        from opentrain.evals.datasets import frozen_message

        raise ToolError(frozen_message(name, "system prompt"))
    if description is not None or system is not None:
        _err(ds.update_meta)(name, description=description, system=system)
    if group_by is not None:  # which fields scores are broken down by: arithmetic on the rows, never the grade
        _err(ds.update_meta)(name, group_by=clean_fields(group_by))
        out["group_by"] = clean_fields(group_by)
        have = {k for r in ds.rows(name) for k in (r.get("meta") or {})}
        if (absent := [f for f in out["group_by"] if f not in have]) and ds.rows(name):
            out["group_by_absent"] = (f"no training row has {', '.join(absent)} in its fields (rows imported before "
                                      "a field was named keep only their other fields; import them again with "
                                      "group_by to keep it)")
    if remove_ids:
        out["removed"] = _err(ds.remove_rows)(name, remove_ids)
    for rid, answer in (label or {}).items():
        _err(ds.label)(name, rid, answer, by=ctx.agent.name, how="edit")
    out["counts"] = ds.meta(name)["counts"]
    return out


def _controls(ctx: ToolContext, name: str, spec: dict[str, Any]) -> str | None:
    """Try a grader on a few rows (local and free; a judge is not tried): refused only when it fails a row's own
    reference, which no task's grader may do. What else it did (an empty answer or another row's reference
    passing, which is right for some tasks) comes back as a note for the agent. Training rows first; held-out rows
    only when too few have a reference, graded in the confined sandbox and never named."""
    from opentrain.data.datasets import groups_of, prompt_text, reference_of
    from opentrain.evals.frozen import spanning
    from opentrain.evals.graders import OWN_REFERENCE, control_findings, control_lines

    ds = _ds(ctx)
    fields = _err(ds.meta)(name).get("group_by") or []

    def case(label: str, r: dict[str, Any]) -> tuple[str, ...]:
        g = ", ".join(f"{k}={v}" for k, v in groups_of(r, fields).items())
        return (label, prompt_text(r), reference_of(r), *((g,) if g else ()))

    # how many rows the controls try: 3, or one per group value when the dataset names group_by fields (up to 8)
    n = max(3, min(8, len({(k, v) for r in ds.rows(name) for k, v in groups_of(r, fields).items()})))
    labelled = [r for r in _err(ds.rows)(name) if reference_of(r) is not None]
    cases = [case(r["id"], r) for r in spanning(labelled, fields, n)]
    held = None
    if len(cases) < 2:
        held = ctx.project.state
        sealed = [r for r in ds.heldout_rows(name) if reference_of(r) is not None]
        cases = [case("a held-out row", r) for r in spanning(sealed, fields, n)]
    found = control_findings(spec, cases, directory=ctx.project.directory, heldout_state=held)
    wrong = {k: v for k, v in found.items() if k.startswith(OWN_REFERENCE)}
    if wrong:
        raise ToolError(f"this grader fails its controls on {name}: " + "; ".join(control_lines(wrong, len(cases)))
                        + ". A grader that fails the right answer scores nothing it is meant to. Fix it "
                        "(dataset_grade tries one answer) and set it again.")
    seen = control_lines({k: v for k, v in found.items() if k not in wrong}, len(cases))
    return ("Grader controls: " + "; ".join(seen) + " (right for some tasks, such as abstaining or any valid "
            "answer; wrong for others)") if seen else None


def _scorer_check(ctx: ToolContext, name: str, spec: dict[str, Any]) -> dict[str, Any] | None:
    """How this dataset's grader treats a reference, its case changed and its spacing changed, on a few training
    rows (``graders.variants``): free, recorded with the eval, never a refusal. None for a judge, or without
    training rows that have a reference."""
    from opentrain.data.datasets import prompt_text, reference_of
    from opentrain.evals.graders import variants

    cases = [(r["id"], prompt_text(r), reference_of(r)) for r in _ds(ctx).rows(name) if reference_of(r)][:5]
    return variants(spec, cases, directory=ctx.project.directory) if cases else None


def dataset_label(ctx: ToolContext, name: str, teacher: str | None = None, only_missing: bool = True,
                  limit: int = 500, parallel: int = 4) -> ToolResult:
    """Fill reference answers on training rows with a teacher model (distillation), several rows at a time."""
    from opentrain.data.datasets import prompt_of, reference_of, with_system
    from opentrain.data.generate import run_parallel
    from opentrain.kernel.complete import complete

    ds = _ds(ctx)
    rows = _err(ds.rows)(name)
    todo = [r for r in rows if not only_missing or reference_of(r) is None][: max(1, int(limit))]
    if not todo:
        raise ToolError(f"every training row in {name} already has a reference answer")
    model = teacher or _engine_model(ctx)
    state = ctx.project.state
    step = _paid_step(ctx, "teach", usd_estimate(state, model, len(todo)),
                      f"{model} writes reference answers for {len(todo)} training rows of {name} (the rows' prompts "
                      "go to it)")
    meter = _meter(ctx, f"label {name} with {model}")

    system = ds.meta(name).get("system")

    def call(r: dict[str, Any]) -> Any:
        rid = meter.hold()
        c = None
        try:
            c = complete(model, prompt_of(with_system(r, system)), state=state)
            return c
        finally:  # the teacher's answer is paid for once it came back, whatever happens next
            meter.settle(rid, c.cost if c is not None else 0.0)

    def work(job: JobContext) -> Any:
        tally = {"done": 0, "failed": 0, "cost": 0.0}

        def on_result(i: int, c: Any) -> None:
            ds.label(name, todo[i]["id"], c.text, by=model, how="teacher")
            tally["cost"] += c.cost
            tally["done"] += 1
            job.progress((tally["done"] + tally["failed"]) / len(todo),
                         f"{tally['done']} labelled, {tally['failed']} failed")
            job.cost(tally["cost"], "measured")

        def on_error(i: int, exc: Exception) -> None:
            tally["failed"] += 1
            job.log(f"{todo[i]['id']}: {exc}")

        run_parallel(todo, call, parallel=parallel, on_result=on_result, on_error=on_error, check=job.check)
        return {"labelled": tally["done"], "failed": tally["failed"], "teacher": model,
                "cost_usd": round(tally["cost"], 4)}

    job = ctx.project.services["jobs"].start_local(
        ctx.session_id, "label", f"label {name} with {model}", work,
        summarize=lambda r: f"{r['labelled']} rows labelled by {r['teacher']}, {r['failed']} failed, "
                            f"${r['cost_usd']:.2f}.")
    _plan_link(ctx, step, job)
    return ToolResult(f"Started run {job['id']} (labelling {len(todo)} rows of {name} with {model}). You will get "
                      "a system reminder when it ends.", title=f"label {name}", metadata={"job_id": job["id"]})


def dataset_generate(ctx: ToolContext, into: str, instruction: str, mode: str = "rows", teacher: str | None = None,
                     source: str | None = None, seeds: list[Any] | None = None, template: str | None = None,
                     calls: int | None = None, per_call: int = 5, shots: int = 3, limit: int = 500,
                     parallel: int = 4, max_tokens: int = 4096, heldout: float = 0.0,
                     description: str | None = None, system: str | None = None) -> ToolResult:
    """Synthetic data from a teacher, by instructions the agent writes (``data/generate.py``)."""
    import math
    import random

    from opentrain.data.datasets import prompt_of
    from opentrain.data.generate import answer_requests, missing_fields, parse_rows, row_requests, run_parallel
    from opentrain.kernel.complete import complete

    if mode not in ("rows", "answers"):
        raise ToolError("mode is rows (the teacher writes new rows) or answers (it answers a dataset's training "
                        "prompts into a new dataset)")
    if not (instruction or "").strip():
        raise ToolError("instruction is what the teacher is told to do: the method, the style, what to vary. Write "
                        "it from what you found works for this kind of task")
    if not 0 <= float(heldout) <= 1:
        raise ToolError("heldout is a fraction from 0 to 1")
    ds = _ds(ctx)
    src_rows: list[dict[str, Any]] = []
    src_meta: dict[str, Any] = {}
    if source:
        src_rows = _err(ds.rows)(source)  # training rows only: sealed rows never reach a teacher
        src_meta = ds.meta(source)
    if mode == "answers":
        if not source:
            raise ToolError("answers mode needs source: the dataset whose training prompts the teacher answers")
        if into == source:
            raise ToolError("answers go into a new dataset (into), so the original answers stay and the two can be "
                            "compared by training on each")
        src_rows = src_rows[: max(1, int(limit))]
        if not src_rows:
            raise ToolError(f"{source} has no training rows")
        requests = answer_requests(src_rows, instruction=instruction, system=src_meta.get("system"))
    else:
        if seeds is not None and not isinstance(seeds, list):
            raise ToolError("seeds is a list: topics, personas, failure cases, document chunks, or objects whose "
                            "keys the template names")
        if gap := missing_fields(template, seeds):
            ex = gap["example"]
            names = ", ".join("{" + f + "}" for f in gap["fields"])
            head = f"the template names {names}, each filled from a seed's key of that name"
            if gap["seeds"]:
                has = f"keys {', '.join(ex['keys'])}" if ex["keys"] else "no keys (it is not an object)"
                raise ToolError(f"{head}; {gap['seeds_lacking']} of {gap['seeds']} seeds lack one or more: seed "
                                f"{ex['seed']} has {has} and lacks {', '.join(ex['missing'])}. Nothing was run. "
                                "seeds is the list of seeds itself: a file named inside one is not read")
            raise ToolError(f"{head}, and no seeds were given. Nothing was run")
        n = int(calls) if calls else (len(seeds) if seeds else math.ceil(max(1, int(limit)) / max(1, int(per_call))))
        requests = row_requests(instruction=instruction, template=template, seeds=seeds or None, calls=n,
                                per_call=max(1, int(per_call)), examples=src_rows or None, shots=max(0, int(shots)),
                                rng=random.Random(len(into)))
    heldout = _heldout_side(ctx, into, float(heldout))
    model = teacher or _engine_model(ctx)
    _model_ok(ctx, model)
    state = ctx.project.state
    out_tokens = max(256, int(max_tokens))
    step = _paid_step(ctx, "teach", usd_estimate(state, model, len(requests), out_tokens),
                      f"{model} {'writes new rows' if mode == 'rows' else 'answers training prompts'} for {into} in "
                      f"{len(requests)} calls" + (f" (from {source})" if source else ""))
    meter = _meter(ctx, f"generate {into} with {model}")
    is_new = not ds.exists(into)
    if is_new or system or description:
        keep_system = system if system is not None else src_meta.get("system")
        desc = description or (f"{mode} from {model}" + (f" on {source}" if source else ""))
    else:
        keep_system, desc = None, None
    origin = {"agent": getattr(getattr(ctx, "agent", None), "name", "train"), "generated": mode, "teacher": model, **({"from": source} if source else {})}

    def call(req: list[dict[str, str]]) -> Any:
        rid = meter.hold()
        c = None
        try:
            c = complete(model, req, state=state, max_tokens=out_tokens)
            return c
        finally:
            meter.settle(rid, c.cost if c is not None else 0.0)

    def work(job: JobContext) -> Any:
        tally = {"calls": 0, "failed": 0, "rows": 0, "duplicates": 0, "unparsed": 0, "cost": 0.0}
        buffer: list[dict[str, Any]] = []
        first = [True]

        def flush() -> None:
            if not buffer:
                return
            res = ds.add(into, list(buffer), description=desc if first[0] else None, source=origin,
                         system=keep_system if first[0] else None, heldout=heldout)
            if first[0] and is_new and src_meta.get("grader"):
                ds.update_meta(into, grader=src_meta["grader"])  # same check as the data it came from
            first[0] = False
            tally["rows"] += res["added_train"] + res["added_heldout"]
            tally["duplicates"] += res["duplicates"]
            buffer.clear()

        def on_result(i: int, c: Any) -> None:
            tally["calls"] += 1
            tally["cost"] += c.cost
            if mode == "answers":
                r = src_rows[i]
                if not c.text.strip():
                    tally["unparsed"] += 1
                    return
                buffer.append({"messages": [*prompt_of(r), {"role": "assistant", "content": c.text}],
                               "meta": {"from_row": r["id"], "teacher": model}})
            else:
                got = parse_rows(c.text)
                if not got:
                    tally["unparsed"] += 1
                    job.log(f"call {i + 1}: no rows in the reply: {c.text[:200]!r}")
                for row in got:
                    row.setdefault("meta", {})["teacher"] = model
                buffer.extend(got)
            if len(buffer) >= 25:
                flush()
            done = tally["calls"] + tally["failed"]
            job.progress(done / len(requests), f"{done}/{len(requests)} calls, {tally['rows'] + len(buffer)} rows")
            job.cost(tally["cost"], "measured")

        def on_error(i: int, exc: Exception) -> None:
            tally["failed"] += 1
            job.log(f"call {i + 1}: {exc}")

        try:
            run_parallel(requests, call, parallel=parallel, on_result=on_result, on_error=on_error, check=job.check)
        finally:
            flush()
        return {"into": into, "mode": mode, "teacher": model, "calls": tally["calls"], "failed": tally["failed"],
                "rows_added": tally["rows"], "duplicates": tally["duplicates"], "unparsed": tally["unparsed"],
                "cost_usd": round(tally["cost"], 4)}

    job = ctx.project.services["jobs"].start_local(
        ctx.session_id, "label", f"generate {into} with {model}", work,
        summarize=lambda r: f"{r['rows_added']} rows into {r['into']} from {r['calls']} {r['teacher']} calls "
                            f"({r['failed']} failed, {r['unparsed']} gave no rows, {r['duplicates']} duplicates), "
                            f"${r['cost_usd']:.2f}.")
    _plan_link(ctx, step, job)
    return ToolResult(f"Started run {job['id']} ({len(requests)} {model} calls into {into}). You will get a system "
                      "reminder when it ends.", title=f"generate {into}", metadata={"job_id": job["id"]})


# ---------------------------------------------------------------------- evals


def _ledger(ctx: ToolContext):
    from opentrain.kernel.spend import Ledger

    return Ledger(ctx.project.state)


def _run_id(ctx: ToolContext) -> str | None:
    """The run this chat spends under (opened on its first spend), so the chat's spend counts dataset costs."""
    from opentrain.kernel.tools.train import _server

    try:
        return _server(ctx).run.run_id
    except KeyError:  # no chat behind this call: the spend still counts, under no run
        return None


def _meter(ctx: ToolContext, what: str, estimate: float = 0.0):
    """API calls row by row (labels, judges, an API model scored), recorded in the chat's spend. A served
    model's GPU time is recorded on its own (``evals.datasets``)."""
    from opentrain.kernel.spend import API, Meter

    return Meter(_ledger(ctx), what, _run_id(ctx), estimate, kind=API)


def _charge(ctx: ToolContext, usd: float, what: str) -> None:
    """Record what a call already spent."""
    if usd > 0:
        from opentrain.kernel.spend import API

        _ledger(ctx).charge(usd, what, _run_id(ctx), kind=API)


def _model_ok(ctx: ToolContext, model: str) -> None:
    """A model name no request can be sent to is refused now, with what to pass, not after a job starts."""
    from opentrain.kernel.complete import CompletionError, check_target

    try:
        check_target(model, ctx.project.state)
    except CompletionError as exc:
        raise ToolError(str(exc)) from None


_HELDOUT_SLOTS = threading.Lock()


def _heldout_slot_free(ctx: ToolContext, name: str, model: str) -> None:
    """Refuse a held-out eval past the cap: one budget per model on each dataset, whatever settings or system
    prompt each eval ran with (a change of settings never buys fresh looks at the sealed rows). Saved results
    count, and so do held-out evals of the same model still running or queued: each would reveal a score when it
    ends. One that fails or is cancelled saves no result and shows no score, so its slot comes back."""
    from opentrain import scope
    from opentrain.evals.datasets import heldout_eval_cap, latest, list_evals, twins

    state = ctx.project.state
    # the same held-out rows under another name are the same looks: their evals count here too
    made = [e for n in [name, *twins(state, name)] for e in list_evals(state, n, model)
            if e["split"] == "heldout" and not e.get("cancelled")]
    cap = heldout_eval_cap()
    going = [j for j in ctx.project.services["jobs"].list(active=True)
             if j.get("kind") == "eval" and scope.ours(j.get("session_id")) and j.get("split") == "heldout" and j.get("dataset") == name
             and j.get("target") == model]
    if len(made) + len(going) < cap:
        return
    if not made:
        raise ToolError(f"{model} already has {len(going)} held-out eval(s) on {name} running ({going[0]['id']}); "
                        f"the most is {cap}. Wait for it: the first full one is what the gate uses. To learn "
                        "more meanwhile, evaluate on training rows (split=train).")
    speaks = latest(state, name, model)
    raise ToolError(f"{model} already has {len(made)} held-out evals on {name}"
                    + (f" and {len(going)} running" if going else "")
                    + f" (the most is {cap}, whatever settings each ran with)"
                    + (f"; the gate uses the first full one ({speaks['id']}), so another run changes nothing"
                       if speaks else "; none of them can speak at the gate now (the dataset's grader, held-out "
                       "rows or system prompt changed since), so the gate cannot score it on this dataset until "
                       "the person allows more held-out evals (OPENTRAIN_HELDOUT_EVALS); say so to them")
                    + ". To learn more, evaluate on training rows (split=train).")


def dataset_eval(ctx: ToolContext, name: str, model: str, limit: int | None = None,
                 split: str | None = None, ids: list[str] | None = None, batched: bool | None = None,
                 predictions: str | None = None, command: str | None = None, base: list[str] | None = None,
                 base_command: str | None = None, untrained: bool | None = None, picks: list[str] | None = None,
                 commands: dict[str, str] | None = None, data: Any = None) -> ToolResult:
    from opentrain.evals import frozen
    from opentrain.evals.datasets import admit, run

    sub = bool((ctx.project.session(ctx.session_id) or {}).get("parent_id"))
    if sub and split in ("heldout", "final"):
        # a held-out eval pins the judge and takes one of the few slots the gate reads: the chat's own agent
        # decides when to spend them, not a subagent checking the data it built
        raise ToolError("a subagent evaluates on training rows or the practice slice; held-out and final evals "
                        "are the chat's own agent's to run")
    test = frozen.test_of(ctx.project.state, name)
    if test and test.get("kind") == frozen.SCORER:  # a scoring command, not rows and a grader
        if split not in (None, "practice", "final"):
            raise ToolError(f"{name} is a scorer test: split=practice (any data, data=) or split=final (once)")
        if split == "final":
            return _final(ctx, name, model, test, base, command, base_command, batched, picks, commands)
        return _scored(ctx, name, model, command, data, bool(untrained))
    split = split or ("train" if sub else "practice" if test else "heldout")
    if split not in ("heldout", "train", "practice", "final"):
        raise ToolError("split is heldout, train, practice or final")
    if test and split == "heldout":
        raise ToolError(f"{name} is frozen as {test['id']}, so its held-out rows are split: split=practice returns "
                        "scores with answers, split=final scores your pick and the base once")
    if split in ("practice", "final") and not test:
        raise ToolError(f"{name} has no practice or final slice yet: `eval freeze name={name}` checks the grader "
                        "and splits its held-out rows into the two")
    if ids and split not in ("train", "practice"):
        raise ToolError("ids pick training or practice rows (split=train or practice); held-out and final rows "
                        "are scored as a whole set")
    if split == "final":
        return _final(ctx, name, model, test, base, command, base_command, batched, picks, commands)
    if predictions or command:
        return _predicted(ctx, name, model, split, predictions, command, bool(untrained))
    meta = _err(_ds(ctx).meta)(name)
    _model_ok(ctx, model)
    state, directory, judge = ctx.project.state, ctx.project.directory, _engine_model(ctx)
    seen_controls = None
    if split == "heldout":
        from opentrain.evals.datasets import pin_judge

        if not _evaluated(ctx, name):  # the grader is fixed from the first held-out eval: check it first
            seen_controls = _controls(ctx, name, meta.get("grader") or {"type": "judge"})
        pin_judge(state, name, judge)
    meter = _meter(ctx, f"eval {model} on {name}")
    admitted = _err(admit)(state, directory, name, split)  # what the job runs with, however long it waits
    now = admitted["inference"]
    from opentrain.kernel.complete import is_version

    n = len(ids) if ids else (limit or (len(_ds(ctx).heldout_ids(name)) if split == "heldout" else
                                        len(test["practice"]) if split == "practice" else
                                        len(_err(_ds(ctx).rows)(name))))
    mt = int((now or {}).get("max_tokens") or 2048)
    sg = _tf(ctx).serve_gpus  # the chat's `serve gpu`: a batch on Modal starts there
    usd = usd_estimate(state, model, n, mt, gpus=sg)
    if (meta.get("grader") or {"type": "judge"}).get("type") == "judge":
        usd = _plus(usd, usd_estimate(state, (meta.get("grader") or {}).get("model") or judge, n, 300, 2000))
    # which planned step: the untrained model (a provider/model) or a trained or prompt version, by structure
    step = _paid_step(ctx, "eval", usd, f"{model} answers {n} {'held-out' if split == 'heldout' else split} "
                      f"rows of {name}, graded", about="version" if is_version(model) else "base",
                      planned=split == "heldout")

    trained = _learned_from(state, model)  # a base model saw none of this chat's data: no overlap is claimed

    def work(job: JobContext) -> Any:
        job.progress(0.0, f"running {model} on {split} rows of {name}")
        rec = run(state, directory, name, model, split=split, limit=limit, ids=ids, judge_model=judge,
                  admitted=admitted, meter=meter,  # each row is recorded before it runs and settled after: none goes unrecorded
                  progress=lambda d, n: job.progress(d / n, f"{d}/{n} rows done"), batched=batched,
                  cancelled=lambda: job.cancel_event.is_set(), session_id=ctx.session_id, serve_gpus=sg)
        out = {"eval": rec["id"], "model": model, "dataset": name, "split": split, **rec["summary"]}
        _facts(state, rec, trained, out)
        from opentrain.evals.datasets import paired_with_others

        # every other model scored on these rows
        _derive(state, rec, out, "compared", lambda: paired_with_others(state, rec, _base_model(ctx)))
        _derive(state, rec, out, "scorer_check",
                lambda: _scorer_check(ctx, name, meta.get("grader") or {"type": "judge"}))
        if split in ("train", "practice"):  # held-out results are aggregate only: which rows fail is sealed
            out["failed_ids"] = [r["id"] for r in rec["rows"] if r["passed"] is False][:40]
        return out

    def summary(r: Any) -> str:
        from opentrain.evals.datasets import groups_line, paired_said
        from opentrain.evals.overlap import provenance_said, said

        before = r.get("scored_before") or {}
        return (f"{r['model']} on {r['dataset']} ({r['split']}): mean score {r['mean_score']:.3f}, "
                f"{r['passed']}/{r['graded']} graded rows passed, pass rate {r['pass_rate']:.3f}"
                + (f" ({r['errors_note']})" if r.get("errors_note") else "") + f", "
                f"${r['cost_usd']:.2f}. Eval id {r['eval']}." + _not_computed(r)
                + (f" Per group, {groups_line(r['groups'])}" if r.get("groups") else "")
                + (f" Before this eval these held-out rows were scored in {before['evals']} held-out evals, under "
                   + ("; ".join(before["graders"]) or "other graders") + "." if before.get("evals") else "")
                + said(r.get("overlap")) + provenance_said(r.get("provenance"))
                + (f" {paired_said(r['compared'])}" if r.get("compared") else "")
                + (" Grader on variants of the reference: " + ", ".join(f"{k} {v}" for k, v in r["scorer_check"].items())
                   + " (whether case or spacing should count is the task's rule)." if r.get("scorer_check") else ""))

    with _HELDOUT_SLOTS:  # counted and started together: two calls at once cannot both take the last slot
        if split == "heldout":
            _heldout_slot_free(ctx, name, model)
        job = ctx.project.services["jobs"].start_local(ctx.session_id, "eval", f"eval {model} on {name}", work,
                                                       summarize=summary)
        ctx.project.store.update("job", job["id"], {"dataset": name, "target": model, "split": split,
                                                    "settings": now, "eval_hash": admitted.get("heldout_sha")})
    _plan_link(ctx, step, job)
    return ToolResult(f"Started run {job['id']} (evaluating {model} on {name}, {split}). You will get a system "
                      "reminder with the score when it ends." + (f" {seen_controls}." if seen_controls
                                                                             else ""), title=f"eval {model}",
                      metadata={"job_id": job["id"]})


def _learned_from(state: Path, model: str) -> dict[str, Any] | None:
    """``trained_on`` for an eval's target when it names a version, else None (a base model or an API model)."""
    from opentrain.evals.registry import Registry, RegistryError
    from opentrain.kernel.complete import VERSION

    m = VERSION.match(model or "")
    if not m:
        return None
    try:
        return trained_on(state, Registry(state).get(m.group(1)))
    except RegistryError:
        return None


def _facts(state: Path, rec: dict[str, Any], seen: dict[str, Any] | None, out: dict[str, Any]) -> None:
    """The overlap and shared-source facts of a finished eval, put in ``out``."""
    from opentrain.evals.overlap import for_eval, provenance_for_eval

    for key, fn in (("overlap", for_eval), ("provenance", provenance_for_eval)):
        _derive(state, rec, out, key, lambda fn=fn: fn(state, rec, seen))


DERIVED = {"overlap": "the overlap with what the model learned from",
           "provenance": "the sources shared with what the model learned from",
           "compared": "the comparison with other models on these rows",
           "scorer_check": "the grader's check on variants of the reference",
           "behind_top": "how far it is behind the top version",
           "model_folder": "the link to the model folder it names"}


def _derive(state: Path, rec: dict[str, Any], out: dict[str, Any], key: str, fn: Any) -> None:
    """Something worked out from the saved eval ``rec``, put in ``out[key]``. The eval is what was measured and is
    already on its record, so an error here is a fact of its own, kept on the job's result and the eval's record
    (``not_computed``) and said right after the score (``_not_computed``): it never changes how the job ended."""
    from opentrain.app import telemetry
    from opentrain.evals.datasets import annotate

    try:
        if got := fn():
            out[key] = got
    except Exception as e:  # noqa: BLE001 - whatever it is, the eval was measured
        logging.getLogger("opentrain").exception("%s: %s not computed", rec["id"], key)
        telemetry.exception("job", e)
        out.setdefault("not_computed", {})[key] = f"{type(e).__name__}: {e}"
        with contextlib.suppress(OSError, ValueError):  # the job's result says it either way
            annotate(state, rec["id"], not_computed=out["not_computed"])


def _not_computed(r: dict[str, Any]) -> str:
    """What could not be worked out from a saved eval, and why (empty when all of it was)."""
    failed = r.get("not_computed") or {}
    return (" Not computed (the score itself is complete and saved): "
            + "; ".join(f"{DERIVED.get(k, k)} ({why})" for k, why in failed.items()) + ".") if failed else ""


BASE_COMMAND = "base (base_command)"


def _answerable(ctx: ToolContext, m: str) -> str | None:
    """None when OpenTrain can ask ``m`` itself, else why not (``_model_ok``'s reason)."""
    try:
        _model_ok(ctx, m)
        return None
    except ToolError as exc:
        return str(exc)


def _final(ctx: ToolContext, name: str, pick: str, test: dict[str, Any], base: list[str] | None,
           command: str | None, base_command: str | None, batched: bool | None, picks: list[str] | None = None,
           commands: dict[str, str] | None = None) -> ToolResult:
    """The final slice, once: the base(s) and the pick(s) in one job, each recorded; the picks' scores are the
    result. Any model kind: one OpenTrain asks itself, or a command that predicts for it (``commands``, else the
    command that scored it on practice)."""
    import time as _time

    from opentrain.evals import frozen
    from opentrain.evals.datasets import admit, compare_paired, get, run
    from opentrain.kernel.complete import is_version
    from opentrain.kernel.jobs import TERMINAL

    state, directory, judge = ctx.project.state, ctx.project.directory, _engine_model(ctx)
    scorer = test.get("kind") == frozen.SCORER
    chosen = list(dict.fromkeys([pick, *(picks or [])]))
    cmds = {str(k): str(v) for k, v in (commands or {}).items() if str(v or "").strip()}
    if command:
        cmds[pick] = command
    named = bool(base)
    bases = list(dict.fromkeys(base or [s["model"] for s in frozen.base_screen(state, name)]))
    if base_command:
        bases.append(BASE_COMMAND)
        cmds[BASE_COMMAND] = base_command
    for t in [*bases, *chosen]:  # a model scored on practice by a command is scored on the final the same way
        if t not in cmds and (run_was := frozen.practice_command(state, name, t)):
            cmds[t] = run_was
    skipped: list[str] = []
    if not scorer:  # a scorer test hands any model id to the scoring command: nothing to check here
        for t in list(bases):
            if t not in cmds and (why := _answerable(ctx, t)):
                if named:
                    raise ToolError(_no_route(t, why))
                bases.remove(t)
                skipped.append(t)
        for t in chosen:
            if t not in cmds and (why := _answerable(ctx, t)):
                raise ToolError(_no_route(t, why))
    if not bases:
        raise ToolError("the final slice scores your pick and the base together: name the base (base=[model], with "
                        "commands={name: command} for one OpenTrain does not ask itself, or base_command); by default "
                        "it is the untrained models already scored on practice"
                        + (f" ({', '.join(skipped)} had no command to predict with)" if skipped else ""))
    if both := [t for t in chosen if t in bases]:
        raise ToolError(f"{both[0]} is both a pick and a base; name the base model(s) separately")
    jobs = ctx.project.services["jobs"]

    def alive(jid: str) -> bool:
        try:
            return jobs.get(jid).get("state") not in TERMINAL
        except KeyError:
            return False

    # what each version learned from: read before anything is scored, as the eval tool does
    learned = {} if scorer else {t: _learned_from(state, t) for t in [*bases, *chosen]}
    claim = _err(frozen.claim_final)(state, name, pick, bases, alive, chosen)
    asked = [m for m in [*bases, *chosen] if m not in cmds and m not in claim["evals"]]
    usd: float | None = 0.0
    sg = _tf(ctx).serve_gpus  # the chat's `serve gpu`: a batch on Modal starts there
    if not scorer:
        n = len(test["final"])
        mt = int((_ds(ctx).meta(name).get("inference") or {}).get("max_tokens") or 2048)
        for m in asked:
            usd = _plus(usd, usd_estimate(state, m, n, mt, gpus=sg))
    where = "scoring command" if scorer else f"{len(test['final'])} rows"
    step = _paid_step(ctx, "eval", usd, f"final slice of {name} ({where}): {', '.join(chosen)} and {', '.join(bases)}",
                      about="version" if is_version(pick) else "base")
    meter = _meter(ctx, f"final slice of {name}")
    admitted = None if scorer else _err(admit)(state, directory, name, "final")

    def score(job: JobContext, target: str) -> dict[str, Any]:
        cmd = cmds.get(target)
        if scorer:
            return frozen.score_command(state, directory, name, "final", label=target, untrained=target not in chosen,
                                        candidate=None if cmd else target, command=cmd, session_id=ctx.session_id,
                                        source={"command": hashlib.sha256(cmd.encode()).hexdigest()[:12]} if cmd
                                        else None)
        if cmd:
            answers, sha = frozen.predict(state, directory, name, "final", cmd)
            return frozen.score_predictions(state, directory, name, answers, which="final", label=target,
                                            untrained=target not in chosen, source={"command": sha},
                                            judge_model=judge, meter=meter, session_id=ctx.session_id)
        return run(state, directory, name, target, split="final", judge_model=judge, admitted=admitted, meter=meter,
                   batched=batched, cancelled=lambda: job.cancel_event.is_set(), session_id=ctx.session_id,
                   serve_gpus=sg)

    def work(job: JobContext) -> Any:
        evals = dict(claim["evals"])
        order = [*bases, *chosen]
        try:
            for i, target in enumerate(order):
                if target in evals:
                    continue
                job.progress(i / len(order), f"scoring {target} on the final slice")
                rec = score(job, target)
                evals[target] = rec["id"]
                frozen.note_final(state, name, evals={target: rec["id"]})
        finally:
            done = any(p in evals for p in chosen)
            frozen.note_final(state, name, job=None, **({"scored": _time.time()} if done else {}))
        recs = {t: get(state, e) for t, e in evals.items()}
        facts: dict[str, dict[str, Any]] = {t: {} for t in recs}
        if not scorer:  # what each scored version learned from, against these rows: the eval tool's facts
            for t, r in recs.items():
                _facts(state, r, learned.get(t), facts[t])
        keys = ("mean_score", "pass_rate", "passed", "graded", "errors", "metric", "value", "higher_is_better",
                "groups")
        compared = []
        against = _metric_against if scorer else compare_paired
        for p in chosen:
            for b in bases:
                got: dict[str, Any] = {}
                _derive(state, recs[p], got, f"{p} against {b}", lambda p=p, b=b: against(recs[p], recs[b], b))
                if got.get("not_computed"):
                    facts[p].setdefault("not_computed", {}).update(got["not_computed"])
                else:
                    compared.append(("" if scorer or len(chosen) == 1 else f"{p}: ") + got[f"{p} against {b}"])
        return {"test": test["id"], "dataset": name, "pick": pick, "picks": chosen,
                "final": {t: {"eval": r["id"], **{k: r["summary"].get(k) for k in keys if k in r["summary"]},
                              **facts.get(t, {})} for t, r in recs.items()},
                "compared": compared, **({"skipped": skipped} if skipped else {}),
                **({"scored_earlier": sorted(claim["evals"])} if claim["evals"] else {})}

    def summary(r: Any) -> str:
        def one(t: str, s: dict[str, Any]) -> str:
            mark = " (pick)" if t in r.get("picks", [r["pick"]]) else ""
            if s.get("metric"):
                return f"{t}{mark} {frozen.said(s)} (eval {s['eval']})" + _not_computed(s)
            from opentrain.evals.datasets import groups_line
            from opentrain.evals.overlap import provenance_said, said

            return (f"{t}{mark} {s['mean_score']:.3f} ({s['passed']}/{s['graded']} passed, eval {s['eval']}"
                    + (f"; {groups_line(s['groups']).rstrip('.')}" if s.get("groups") else "") + ")" + _not_computed(s)
                    + said(s.get("overlap")) + provenance_said(s.get("provenance")))

        said = "; ".join(one(t, s) for t, s in r["final"].items())
        left = (f" Not scored as a base: {', '.join(r['skipped'])} (no command predicts for it; pass "
                "commands={name: command} next time)." if r.get("skipped") else "")
        if r.get("scored_earlier"):
            left += (f" Scored by the earlier run that died, and kept: {', '.join(r['scored_earlier'])}; a command given "
                     "now was not run for them.")
        return f"Final slice of {r['test']} ({r['dataset']}), scored once: {said}. " + " ".join(r["compared"]) + left

    job = jobs.start_local(ctx.session_id, "eval", f"final slice of {name}: {', '.join(chosen)}", work,
                           summarize=summary)
    frozen.note_final(state, name, job=job["id"])
    ctx.project.store.update("job", job["id"], {"dataset": name, "target": pick, "split": "final",
                                                **({"settings": admitted["inference"],
                                                    "eval_hash": admitted.get("heldout_sha")} if admitted else {})})
    _plan_link(ctx, step, job)
    return ToolResult(f"Started run {job['id']} (the final slice of {name}: {', '.join(bases)} and your "
                      f"pick{'s' if len(chosen) > 1 else ''} {', '.join(chosen)}). You will get a system reminder "
                      "with the scores when it ends.", title=f"final {pick}",
                      metadata={"job_id": job["id"]})


def _no_route(model: str, why: str) -> str:
    """No way to score ``model`` on the final: what OpenTrain says about the name, and the command route."""
    route = (f"a model run by your own code is scored with commands={{\"{model}\": \"<a command that reads "
             "$OPENTRAIN_INPUTS and writes $OPENTRAIN_PREDICTIONS>\"}} (or command= for the pick)")
    return f"{why}. Or {route}" if "/" in model else f"{model} is not a model OpenTrain asks itself: {route}"


def _metric_against(a: dict[str, Any], b: dict[str, Any], label: str) -> str:
    """A scorer test's pick against a base: the values, and which is better in the direction both records carry
    (``kernel.metric``). Two metrics, or a run marked not comparable, are said to be so and not compared."""
    from opentrain.kernel import metric

    sa, sb = a["summary"], b["summary"]
    head = f"{a['target']} against {label}: {sa['metric']} {sa['value']:.4g} vs {sb['metric']} {sb['value']:.4g}"
    off = [s["mismatch"] for s in (sa, sb) if s.get("mismatch")]
    if sa["metric"] != sb["metric"] or off:
        return f"{head} (not comparable: {'; '.join(off) or 'different metrics'})."
    ha, hb = metric.higher_better(a), metric.higher_better(b)
    d = sa["value"] - sb["value"]
    if ha is None or ha != hb:
        return f"{head} ({d:+.4g}; no shared direction recorded, so neither is called better)."
    verdict = "the same" if d == 0 else "better" if metric.meets(sa["value"], sb["value"], ha) else "worse"
    return f"{head} ({d:+.4g}, {verdict}, {'higher' if ha else 'lower'} is better)."


def _scored(ctx: ToolContext, name: str, label: str, command: str | None, data: Any, untrained: bool) -> ToolResult:
    """A scorer test's frozen command on a candidate (a model id, or a command) on practice data: any slice."""
    from opentrain.evals import frozen

    state, directory = ctx.project.state, ctx.project.directory
    paths = [str(x) for x in ([data] if isinstance(data, str) else data or [])]
    step = _paid_step(ctx, "eval", 0.0, f"score {label} with {name}'s scoring command (practice)", planned=False)

    def work(job: JobContext) -> Any:
        job.progress(0.0, f"scoring {label} with {name}")
        src = {"command": hashlib.sha256(command.encode()).hexdigest()[:12], "run": command} if command else None
        rec = frozen.score_command(state, directory, name, "practice", label=label, candidate=None if command
                                   else label, command=command, data=paths or None, untrained=untrained, source=src,
                                   session_id=ctx.session_id)
        return {"eval": rec["id"], "model": label, "dataset": name, "split": "practice", **rec["summary"],
                "data": rec.get("data") or []}

    def summary(r: Any) -> str:
        return (f"{r['model']} with {r['dataset']}'s scoring command (practice"
                + (f", on {', '.join(r['data'])}" if r.get("data") else "") + f"): {frozen.said(r)}"
                + (f" over {r['graded']} items" if r.get("graded") else "") + f". Eval id {r['eval']}.")

    job = ctx.project.services["jobs"].start_local(ctx.session_id, "eval", f"score {label} with {name}", work,
                                                   summarize=summary)
    _plan_link(ctx, step, job)
    return ToolResult(f"Started run {job['id']} (scoring {label} with {name}'s scoring command, practice). You will "
                      "get a system reminder with the score when it ends.", title=f"eval {label}",
                      metadata={"job_id": job["id"]})


def _predicted(ctx: ToolContext, name: str, label: str, split: str, predictions: str | None, command: str | None,
               untrained: bool) -> ToolResult:
    """A predictions file (or a command that writes one) graded with the dataset's grader on practice or training
    rows: for a model OpenTrain does not answer itself (any output type)."""
    from opentrain.evals import frozen
    from opentrain.kernel.tools.paths import guard

    state, directory, judge = ctx.project.state, ctx.project.directory, _engine_model(ctx)
    if split not in ("practice", "train"):
        raise ToolError("a predictions file is scored on split=practice or train; the final slice takes a command "
                        "(command=) that runs on its inputs, or a model")
    if command and split != "practice":
        raise ToolError("command runs on a frozen test's slice inputs: use split=practice, or pass predictions=")
    path = None
    if predictions:
        path = Path(predictions).expanduser()
        path = path if path.is_absolute() else directory / path
        guard(ctx.project, path)
        if not path.is_file():
            raise ToolError(f"no predictions file {predictions}")
    meter = _meter(ctx, f"score predictions {label} on {name}")
    spec = _err(_ds(ctx).meta)(name).get("grader") or {"type": "judge"}
    rows = len(frozen.slice_ids(state, name, "practice")) if split == "practice" else len(_ds(ctx).rows(name))
    usd = usd_estimate(state, spec.get("model") or judge, rows, 300, 2000) if spec.get("type") == "judge" else 0.0
    step = _paid_step(ctx, "eval", usd, f"grade {label}'s predictions on {name} ({split})", planned=False)

    def work(job: JobContext) -> Any:
        import hashlib

        if path is not None:
            answers = frozen.read_predictions(path)
            source = {"predictions": path.name, "sha": hashlib.sha256(path.read_bytes()).hexdigest()[:12]}
        else:
            answers, sha = frozen.predict(state, directory, name, "practice", command or "")
            source = {"command": sha, "run": command}  # the final scores this model with the same command
        rec = frozen.score_predictions(state, directory, name, answers, which=split, label=label,
                                       untrained=untrained, source=source, judge_model=judge, meter=meter,
                                       session_id=ctx.session_id)
        from opentrain.evals.candidates import from_eval
        from opentrain.evals.datasets import paired_with_others

        out = {"eval": rec["id"], "model": label, "dataset": name, "split": split, **rec["summary"],
               "failed_ids": [r["id"] for r in rec["rows"] if r["passed"] is False][:40]}
        # a model folder a job wrote, named as this eval's model: its score
        _derive(state, rec, out, "model_folder", lambda: from_eval(state, rec, directory) and None)
        _derive(state, rec, out, "compared", lambda: paired_with_others(state, rec, _base_model(ctx)))
        return out

    def summary(r: Any) -> str:
        from opentrain.evals.datasets import paired_said

        return (f"{r['model']} on {r['dataset']} ({r['split']}, predictions): mean score {r['mean_score']:.3f}, "
                f"{r['passed']}/{r['graded']} passed, {r['missing']} rows had no prediction (counted wrong), "
                f"{r['extra_ids']} ids not in the set. Eval id {r['eval']}; `eval results eval_id=` shows each row."
                + _not_computed(r)
                + (f" {paired_said(r['compared'])}" if r.get("compared") else ""))

    job = ctx.project.services["jobs"].start_local(ctx.session_id, "eval", f"score {label} on {name}", work,
                                                   summarize=summary)
    _plan_link(ctx, step, job)
    return ToolResult(f"Started run {job['id']} (grading {label}'s predictions on {name}, {split}). You will get a "
                      "system reminder with the score when it ends.", title=f"eval {label}",
                      metadata={"job_id": job["id"]})


def test_freeze(ctx: ToolContext, name: str, final_share: float = 0.5, known: list[dict[str, Any]] | None = None,
                replaces: str | None = None, scorer: dict[str, Any] | None = None) -> Any:
    """Check the grader on known answers, then freeze the dataset's held-out rows as a test with a hash; or, with
    ``scorer``, freeze a scoring command and its data files as a test named ``name``."""
    from opentrain.evals import frozen

    sub = bool((ctx.project.session(ctx.session_id) or {}).get("parent_id"))
    if sub:
        raise ToolError("freezing a test is the chat's own agent's call")
    meter = _meter(ctx, f"setup check of {name}'s grader")
    if scorer:
        if not isinstance(scorer, dict):
            raise ToolError('scorer is {"command": ..., "files": [...], "metric": ..., "higher_is_better": ..., '
                            '"practice_files": [...]}')
        out = _err(frozen.freeze)(ctx.project.state, ctx.project.directory, name, replaces=replaces,
                                  session_id=ctx.session_id, scorer=scorer)
        out["next"] = (f"score candidates on practice: `eval dataset name={name} model=<model id> split=practice` "
                       "(or command=, data= for any slice); when you have your pick(s), `split=final` scores them "
                       "and the base once on the frozen files")
        return out
    out = _err(frozen.freeze)(ctx.project.state, ctx.project.directory, name, final_share=final_share, known=known,
                              replaces=replaces, judge_model=_engine_model(ctx), meter=meter,
                              session_id=ctx.session_id)
    from opentrain.evals.overlap import at_freeze, provenance_said

    if line := provenance_said(at_freeze(ctx.project.state, name), "this project's training rows").strip():
        out["sources"] = line  # whatever trains on them: a script, a built-in run
    out["next"] = (f"screen the untrained base model(s) on practice: `eval dataset name={name} model=<base> "
                   "split=practice` (scores, answers and mistakes come back; they also go to `recipe design`). "
                   "Compare candidates on practice; when you have your pick, `split=final` scores it and the base once")
    return out


def tests_show(ctx: ToolContext, name: str | None = None, offset: int = 0, limit: int = 20) -> Any:
    """Frozen tests; with name, that test and its practice rows (the final rows are never shown)."""
    from opentrain.data.datasets import prompt_text, reference_of
    from opentrain.evals import frozen

    state = ctx.project.state
    if not name:
        from opentrain import scope

        return {"tests": [frozen.public(t) for t in frozen.tests(state) if scope.ours(t.get("session_id"))],
                "base_screen": frozen.base_screen(state)}
    t = frozen.test_of(state, name)
    if t is None:
        raise ToolError(f"{name} is not frozen (`eval freeze name={name}`)")
    rows = [] if t.get("kind") == frozen.SCORER else frozen.practice_rows(state, name, int(offset),
                                                                          max(1, min(int(limit), 100)))
    return {**frozen.public(t), "final": frozen.final_of(state, name) and
            {k: v for k, v in (frozen.final_of(state, name) or {}).items() if k != "job"},
            "base_screen": frozen.base_screen(state, name),
            "practice": [{"id": r["id"], "prompt": prompt_text(r)[:3000], "reference": (reference_of(r) or "")[:1500]}
                         for r in rows]}


def data_check(ctx: ToolContext, name: str | None = None, path: str | None = None, n: int = 20,
               model: str | None = None) -> ToolResult:
    """Job: a separate model call samples rows of a training set and judges whether each answer is correct."""
    from opentrain.evals import datacheck
    from opentrain.kernel.tools.paths import guard

    if bool(name) == bool(path):
        raise ToolError("give name (a dataset's training rows) or path (a JSONL training file)")
    file = None
    if path:
        file = Path(path).expanduser()
        file = file if file.is_absolute() else ctx.project.directory / file
        guard(ctx.project, file)
        if not file.is_file():
            raise ToolError(f"no file {path}")
    else:
        _err(_ds(ctx).meta)(name)
    checker = model or _engine_model(ctx)
    _model_ok(ctx, checker)
    n = max(1, min(int(n), 200))
    state = ctx.project.state
    usd = usd_estimate(state, checker, n, 200, 2000)
    step = _paid_step(ctx, "eval", usd, f"{checker} checks {n} sampled rows of {name or path}", planned=False)
    meter = _meter(ctx, f"data check of {name or path}")

    def work(job: JobContext) -> Any:
        rows, source = datacheck.rows_of(state, name, file)
        rec = datacheck.run(state, rows, source=source, n=n, model=checker, meter=meter, session_id=ctx.session_id,
                            cancelled=lambda: job.cancel_event.is_set())
        return {k: rec[k] for k in ("id", "source", "model", "of_rows", "checked", "correct", "wrong", "unsure",
                                    "errors", "wrong_ids", "cost_usd")}

    def summary(r: Any) -> str:
        return (f"Data check {r['id']} of {r['source']} by {r['model']}: of {r['checked']} sampled rows (of "
                f"{r['of_rows']}), {r['correct']} correct, {r['wrong']} wrong, {r['unsure']} unsure, {r['errors']} "
                f"errored. Wrong: {', '.join(r['wrong_ids'][:10]) or 'none'}. Recorded; the report shows it.")

    job = ctx.project.services["jobs"].start_local(ctx.session_id, "check", f"data check of {name or path}", work,
                                                   summarize=summary)
    _plan_link(ctx, step, job)
    return ToolResult(f"Started run {job['id']} (checking {n} sampled rows of {name or path}). You will get a system "
                      "reminder with the result.", title="data check", metadata={"job_id": job["id"]})


def evals_list(ctx: ToolContext, dataset: str | None = None, eval_id: str | None = None) -> Any:
    from opentrain.evals.datasets import get, list_evals

    if eval_id:
        from opentrain.evals.datasets import answers

        rec = _err(get)(ctx.project.state, eval_id)
        out = {k: rec[k] for k in ("id", "dataset", "target", "split", "summary", "overlap", "compared",
                                  "not_computed")
               if k in rec}
        if rec["split"] == "heldout":  # aggregate only: which held-out rows pass is part of the seal
            out["rows"] = "held-out rows are sealed: only the summary is shown"
        else:  # training rows are yours to read: show each answer next to its score
            said = {a["id"]: a.get("answer") for a in answers(ctx.project.state, eval_id)}
            out["rows"] = [{**r, "answer": (said.get(r["id"]) or "")[:1500]} for r in rec["rows"]]
        return out
    return list_evals(ctx.project.state, dataset)[:30]


def dataset_grade(ctx: ToolContext, name: str, answer: str, row_id: str | None = None, prompt: str | None = None,
                  reference: str | None = None) -> Any:
    """Grade an answer you give with the dataset's grader: check a grader or reward on controls (the
    reference, an empty answer, a stuffed one) before anything spends money."""
    from opentrain.data.datasets import prompt_text, reference_of
    from opentrain.evals.graders import GraderError, grade

    ds = _ds(ctx)
    spec = _err(ds.meta)(name).get("grader") or {"type": "judge"}
    from opentrain.data.datasets import LOCAL_GRADERS
    from opentrain.kernel.review import AGENT as REVIEWER

    if getattr(getattr(ctx, "agent", None), "name", "") == REVIEWER and spec.get("type") not in LOCAL_GRADERS:
        # the data review is free by design: a grader that calls a model is a measurement it reports, not runs
        raise ToolError(f"the {spec.get('type')} grader costs a call: not run in review. Report it as can't tell "
                        "and name what grading would cost.")
    if row_id:
        row = next((r for r in ds.rows(name) if r["id"] == row_id), None)
        if row is None:
            raise ToolError(f"no training row {row_id} in {name} (held-out rows cannot be graded here)")
        prompt, reference = prompt_text(row), reference if reference is not None else reference_of(row)
    try:
        g = grade(spec, prompt or "", answer, reference, directory=ctx.project.directory,
                  default_model=_engine_model(ctx))
    except GraderError as exc:
        raise ToolError(str(exc)) from None
    _charge(ctx, g.cost, f"grade on {name}")
    return {"score": g.score, "passed": g.passed, "reason": g.reason, "grader": spec.get("type")}


def model_try(ctx: ToolContext, model: str, prompt: str, system: str | None = None) -> Any:
    _model_ok(ctx, model)
    from opentrain.kernel.complete import CompletionError, complete

    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    try:
        # a quick check: a model we host gets two minutes to start, not the half hour a job may wait
        c = complete(model, msgs, state=ctx.project.state, ready_timeout=120)
    except CompletionError as exc:
        msg = str(exc)
        if "still starting" in msg:
            msg = (f"{model} is still starting: a cold start can take 10 minutes or more, and this look waits 2. "
                   "Nothing is wrong with it. Start the eval now (it waits as long as it takes), or try again "
                   "in a few minutes. Server log:\n" + msg.split(": ", 1)[-1][-1500:])
        raise ToolError(msg) from None
    _charge(ctx, c.cost, f"try {model}")
    return {"model": model, "answer": c.text, "seconds": round(c.seconds, 2), "cost_usd": round(c.cost, 5)}


# ---------------------------------------------------------------------- training and the gate


def data_recipe_for(ctx: ToolContext):
    """The data recipe a dataset's training set is built with: the one this run declared (``recipe set`` with
    ``data.recipe``), else the ``clean`` preset. Returns the recipe and where it came from."""
    from opentrain.recipes.data.recipe import DataRecipe
    from opentrain.recipes.recipe import declared_data

    declared = declared_data(ctx.project, ctx.session_id)
    try:
        if declared:
            return DataRecipe.parse(declared, "dataset"), "declared"
        return DataRecipe.parse({"preset": "clean"}, "dataset"), "default"
    except ValueError as exc:
        raise ToolError(f"this run's declared data recipe does not fit a dataset: {exc}. Declare one that does "
                        "with recipe set data={recipe: {...}}") from None


def _row_grader(ctx: ToolContext, name: str):
    """The dataset's grader as ``(row, answer, reference) -> passed | None``, each grading metered."""
    from opentrain.data.datasets import prompt_text
    from opentrain.evals.graders import GraderError, grade

    spec = _ds(ctx).meta(name).get("grader") or {"type": "judge"}
    meter = _meter(ctx, f"grading training rows of {name}")
    directory, judge = ctx.project.directory, _engine_model(ctx)

    def one(row: dict[str, Any], answer: str, reference: str | None) -> bool | None:
        rid = meter.hold()
        cost = 0.0
        try:
            g = grade(spec, prompt_text(row), answer, reference, directory=directory, default_model=judge)
            cost = g.cost
            return g.passed
        except GraderError:
            return None
        finally:
            meter.settle(rid, cost)
    return one


def refuse_custom(t: dict[str, Any], method: str | None, what: str) -> None:
    """A custom recipe runs its own script: a built-in run on it stops once, unless the call names the method."""
    if t.get("method") == "custom" and not method:
        raise ToolError(f"Not started: this chat's recipe {t.get('variant') or t.get('design') or t.get('name') or ''} "
                        "is custom: it runs its own script, not a built-in method (see `recipe show`, its `how`). Run "
                        "it with `run command` or as the custom rung of `run ladder`, or pass method (sft, rejection, "
                        f"rl, opd, prompt) to train a built-in one on {what} instead (a difference from the design, "
                        "shown on the plan).")


def refuse_unimported(ctx: ToolContext, name: str) -> None:
    """The data recipe mixes datasets in by name: one not imported yet stops the run with how to import it (from
    the link the designed recipe gave), rather than 'not a dataset'."""
    import re as _re

    from opentrain.recipes.recipe import get as chat_recipe

    recipe, _ = data_recipe_for(ctx)
    ds = _ds(ctx)
    missing = [n for n in (recipe.mix or {}) if n != name and not ds.exists(n) and not (n == "traces" and ds.traces())]
    if not missing:
        return
    try:
        listed = (chat_recipe(ctx.project, ctx.session_id).get("data") or {}).get("datasets") or []
    except Exception:  # noqa: BLE001
        listed = []
    how = []
    for n in missing:
        url = next((str(x)[len(n) + 2:-1] for x in listed if str(x).startswith(f"{n} (") and str(x).endswith(")")), "")
        hf = _re.search(r"huggingface\.co/datasets/([^/?#\s]+/[^/?#\s]+|[^/?#\s]+)", url)
        kg = _re.search(r"kaggle\.com/datasets/([^/?#\s]+/[^/?#\s]+)", url)
        cmd = (f"`data import name={n} hf={hf.group(1)}`" if hf else f"`data import name={n} kaggle={kg.group(1)}`"
               if kg else f"import it as {n} ({url})" if url else f"import or add a dataset named {n}")
        how.append(f"{n}: {cmd}")
    raise ToolError(f"Not started: the data recipe mixes in {', '.join(missing)}, not imported yet. "
                    + "; ".join(how) + ". Or change the mix with `recipe set`.")


def build_training_set(ctx: ToolContext, name: str, exclude: list[str] | None = None) -> dict[str, Any]:
    """This chat's training set from a dataset, built through the run's data recipe (declared with ``recipe set``,
    else the clean preset). The manifest says what the recipe was, its hash and what each step dropped."""
    from opentrain.evals.datasets import contaminations
    from opentrain.kernel.runspace import training_set
    from opentrain.kernel.tools.train import _server

    recipe, origin = data_recipe_for(ctx)
    grades = any(f.split(":")[0] in ("grader", "teacher", "rejection") for f in recipe.filters)
    state = ctx.project.state
    out, mpath = training_set(state, _server(ctx).run.run_id)  # this chat's own training set
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = _err(_ds(ctx).training_file)(name, out, recipe, grade=_row_grader(ctx, name) if grades else None,
                                           exclude=exclude or (), directory=ctx.project.directory)
    manifest["recipe_from"] = origin
    found = contaminations(state, _ds(ctx).names(), out)  # every sealed row in the project
    if leaks := len(found):  # counts only: which held-out rows matched is never said
        from collections import Counter

        by = ", ".join(f"{c} by {r or 'overlap'}" for r, c in Counter(x.get("rule") for x in found).items())
        out.unlink(missing_ok=True)
        raise ToolError(f"{leaks} held-out rows overlap the training set this data recipe built ({by}), so it was not "
                        "written. The decontaminate step takes such rows out: keep it in the data recipe (recipe set "
                        "data={recipe: ...}), then run again.")
    mpath.write_text(json.dumps(manifest, indent=1))
    return manifest


def warned_first(ctx: ToolContext, manifest: dict[str, Any]) -> None:
    """Before the first paid launch on a training set with warnings (``recipe.warnings_of``), say them and start
    nothing: the same call again, on the same data, trains as asked. Advice, so no reason or approval is asked
    for; it only makes sure what the recipe did is seen before money is spent on it."""
    warned = manifest.get("warnings") or []
    if not warned:
        return
    seen = [manifest.get("sha256"), warned]
    meta = ctx.project.session(ctx.session_id).get("metadata") or {}
    if meta.get("data_warning_seen") == seen:
        return
    ctx.project.store.update("session", ctx.session_id, {"metadata": {"data_warning_seen": seen}})
    raise ToolError(f"Not started yet: check the data first. {'; '.join(warned)}. {manifest.get('examples')} "
                    "examples would be trained on. Call dataset_train again to train on it as it is, or change the "
                    "data recipe (recipe set data=...) first.")


def _steps_said(manifest: dict[str, Any]) -> list[str]:
    return [f"{s['step']}: -{s['dropped']} ({s['why']})" for s in manifest.get("recipe_steps") or [] if s.get("dropped")]


async def dataset_train(ctx: ToolContext, name: str, epochs: int | None = None, lora_rank: int | None = None,
                        learning_rate: float | None = None, method: str | None = None,
                        settings: dict[str, Any] | None = None, smoke: bool = False, skip_reason: str | None = None,
                        exclude: list[str] | None = None) -> ToolResult:
    """``exclude``: training rows kept out of training (a ladder's dev slice); not an argument the agent sees."""
    from opentrain.kernel.tools.train import job_start, need_model

    t = chat_training(ctx)  # the designed recipe's method and settings are this run's, unless the call says otherwise
    refuse_custom(t, method, name)
    method = canonical(method) or (canonical(t.get("method")) if canonical(t.get("method")) in METHODS else None)
    if (method or recipe_for(ctx, name, None, settings)["method"]) == "prompt":
        p = with_design(recipe_for(ctx, name, "prompt", settings), t)  # the recipe's budget, models: then the call's
        designed = {k: v for k, v in (p.get("extra") or {}).items() if k in (t.get("settings") or {})}
        res = await prompt_optimize(ctx, name, {**designed, **(settings or {})}, exclude=exclude)
        if p.get("design_unused"):
            res.output += f" Not used, the prompt method has no place for them: {', '.join(p['design_unused'])}."
        return res
    refuse_unimported(ctx, name)  # a prompt run builds no training set: only training reads the mix
    r = with_design(recipe_for(ctx, name, method, settings), t)  # the designed settings: this rung's starting points
    if r.get("from_design"):  # the recipe options this run's loop applies, and the context length it designed
        opts = designed_options(ctx, t, r["method"], settings)
        if opts:
            r = {**r, "extra": {**r["extra"], **opts},
                 "design_unused": [k for k in r.get("design_unused") or [] if _SETTING.get(k.lower(), k) not in opts]}
        if (mt := designed_args(t)[0].get("max_tokens")) is not None:
            r = {**r, "design_max_tokens": mt,
                 "design_unused": [k for k in r.get("design_unused") or [] if _SETTING.get(k.lower(), k) != "max_tokens"]}
    if not (skip_reason or "").strip() and r.get("from_design"):  # the recipe's sources are its reason to start here
        skip_reason = f"the designed recipe {r['from_design']} starts at {r['method']}"
    r = with_overrides(r, epochs, lora_rank, learning_rate, settings)
    r = with_inference(r, _ds(ctx).meta(name).get("inference"), _tf(ctx).base_model, name, settings)
    need_model(ctx)
    step = _plan_step(ctx, "train", smoke=smoke)  # refused, or the step taken, before the minutes a build can take
    manifest = await asyncio.to_thread(build_training_set, ctx, name, exclude)
    warned_first(ctx, manifest)
    epochs, lora_rank, learning_rate, extra = r["epochs"], r["lora_rank"], r["learning_rate"], r["extra"]
    chosen = {*(r.get("overridden") or []), *(r.get("designed") or [])}  # set by the call or the chat's design
    res = await job_start(ctx, epochs, lora_rank, learning_rate, r["method"], extra, r["batch_size"], smoke=smoke,
                          skip_reason=skip_reason, credit=False, max_tokens=r.get("design_max_tokens"),
                          defaulted={k: v for k, v in (r.get("defaulted") or {}).items() if k not in chosen}, step=step)
    jid = res.metadata.get("job_id")
    from opentrain.kernel.tools.train import after_launch
    from opentrain.recipes.recipe import used

    notes = ""
    if jid and not smoke:
        ran = (("epochs", epochs), ("lora_rank", lora_rank), ("learning_rate", learning_rate),
               ("batch_size", r.get("batch_size")))
        # only what this call set counts, as `recipe set` counts it: the method's defaults are not a change, so a
        # run on another method is scored as the variant the chat announced for it
        call = {k: v for k, v in ran if v is not None and k in (r.get("overridden") or [])}
        notes += after_launch(ctx, jid, "the recipe credit", record_credit, ctx, jid, r["method"],
                              {**call, **(settings or {})})
    from opentrain.data.datasets import made_of

    steps = _steps_said(manifest)
    warned = manifest.get("warnings") or []
    data_said = {"dataset": name, "examples": manifest.get("examples"), "recipe": manifest["recipe"],
                 "recipe_hash": manifest["recipe_hash"], "recipe_from": manifest["recipe_from"],
                 "sources": manifest.get("sources"), "steps": steps or None, "warnings": warned or None}
    if jid and r.get("inference"):
        from opentrain.kernel.tools.train import _jobs
        from opentrain.recipes.models import describe_thinking

        inf = r["inference"]
        notes += after_launch(ctx, jid, "the scoring note", _jobs(ctx).append_log, jid,
                              f"{name} is scored with thinking {describe_thinking(_tf(ctx).base_model, inf['thinking'])}"
                              f" and up to {inf['max_tokens']} tokens per answer: the same settings as this run")
    if jid:
        notes += after_launch(ctx, jid, "the data recipe", used, ctx.project, ctx.session_id, "data", data_said)
        notes += after_launch(ctx, jid, "the run's dataset", ctx.project.store.update, "job", jid, {
            "dataset": name, "title": f"{r['method']} on {name}", "method": r["method"],
            "recipe_hash": manifest["recipe_hash"],
            "data_recipe": {"recipe": manifest["recipe"], "from": manifest["recipe_from"], "steps": steps},
            **({"skip_reason": skip_reason.strip()[:300]} if (skip_reason or "").strip() else {}),
            "recipe": {**r, "epochs": epochs, "lora_rank": lora_rank, "learning_rate": learning_rate,
                       "extra": extra}})
    else:
        used(ctx.project, ctx.session_id, "data", data_said)
    unused = r.get("design_unused") or []
    res.output = ((f"Trained as asked, after these warnings: {'; '.join(warned)}. " if warned else "")
                  + f"{made_of(manifest)} (data recipe {manifest['recipe_hash']}, "
                  f"{manifest['recipe_from']}{': ' + '; '.join(steps) if steps else ''}); recipe: {r['why']} (used: "
                  f"rank {lora_rank}, lr {learning_rate:g}, {epochs} epochs). "
                  + (f"Not used, this trainer has no place for them: {', '.join(unused)}; say so if the recipe "
                     "counted on them. " if unused else "")
                  + (f"{r['thinking_answers']['note']}. " if r.get("thinking_answers") else "") + res.output + notes)
    return res


def prompt_model(tf: Any) -> str | None:
    """How the Trainfile's base model is called for inference, when it can be: the ``prompt`` step needs it."""
    if tf.trainer in ("modal", "runpod", "tinker") and tf.base_model:
        return f"{tf.trainer}/{tf.base_model}"
    return None


def recipe_for(ctx: ToolContext, name: str, method: str | None = None,
               settings: dict[str, Any] | None = None) -> dict[str, Any]:
    from opentrain.kernel.tools.train import need_model

    need_model(ctx)
    from opentrain.data.datasets import reference_of
    from opentrain.recipes.defaults import recipe, task_kind

    ds = _ds(ctx)
    rows = _err(ds.rows)(name)
    refs = [reference_of(r) for r in rows]
    grader = ds.meta(name).get("grader")
    if (grader or {}).get("type") == "python":  # the reward's code goes to the GPU with the job
        from opentrain.evals.graders import GraderError, reward_modules, reward_source

        try:
            grader = {**grader, "source": reward_source(grader, ctx.project.directory),
                      "modules": reward_modules(grader, ctx.project.directory)}
        except GraderError as exc:
            raise ToolError(str(exc)) from None
    kind = task_kind(grader, [x for x in refs if x])
    try:
        tf = _tf(ctx)
        s = settings or {}

        pm = s.get("model") or prompt_model(tf)
        from opentrain.recipes.ledger import priors
        from opentrain.recipes.models import size_b

        past = priors(kind, size_b(tf.base_model))  # every project's measured runs of similar work
        lengths, whose = answer_lengths(ctx.project.state, name, tf.base_model, refs)

        def make(m: str | None) -> dict[str, Any]:
            reflect = s.get("reflection_model") or (_engine_model(ctx) if pm and m in (None, "prompt") else None)
            return recipe(kind, len(rows), tf.base_model, labelled=sum(1 for x in refs if x), method=m,
                          grader=grader, trainer=tf.trainer, prompt_model=pm, reflection_model=reflect, priors=past,
                          answer_tokens=lengths, answers_from=whose)

        r = make(method)
        if method is None and r["method"] == "prompt" and len(r["plan"]) > 1 and prompt_done(ctx.project.state, name):
            r = {**make(r["plan"][1]), "prompt_step": "done: a prompt version exists for this dataset; it is the bar"}
        r = _thinking_fit(r, rows, ds.meta(name).get("inference"), tf.base_model, name)
        return with_inference(r, ds.meta(name).get("inference"), tf.base_model, name, settings)
    except ValueError as exc:
        raise ToolError(str(exc)) from None


def answer_lengths(state: Path, name: str, base: str, refs: list[Any]) -> tuple[list[int], str | None]:
    """How long answers to ``name`` run, in tokens, and whose they are: the base model's own answers in its latest
    eval on the dataset (what it actually writes, often longer than a reference), else the reference answers (about
    four characters a token). ``([], None)`` when there are neither."""
    from opentrain.evals.datasets import _records
    from opentrain.kernel.complete import is_version

    for rec in _records(state, name):
        target = str(rec.get("target") or "")
        if is_version(target) or not (target == base or target.endswith("/" + base)):
            continue
        got = [int(r["tokens"]) for r in rec.get("rows") or [] if not r.get("error") and (r.get("tokens") or 0) > 0]
        if got:
            return got, f"{base}'s own answers on {name}"
    got = [max(1, len(str(x)) // 4) for x in refs if x]
    return got, (f"the reference answers of {name}" if got else None)


IMITATES = ("sft",)
"""Methods that train on the rows' own answers; the others train on what the model samples itself."""


def _reasons(row: dict[str, Any]) -> bool:
    """The row's answer carries its reasoning (a think block, or a reasoning field the template renders)."""
    m = (row.get("messages") or [{}])[-1]
    return m.get("role") == "assistant" and bool(m.get("reasoning_content") or "</think>" in (m.get("content") or ""))


def _thinking_fit(r: dict[str, Any], rows: list[dict[str, Any]], inference: dict[str, Any] | None, base: str,
                  name: str) -> dict[str, Any]:
    """With thinking on and a method that imitates the rows, how many answers carry no reasoning block (a fact on
    the recipe and the launch result, ``thinking_answers``; never a refusal: what to do about it is the agent's)."""
    from opentrain.evals.datasets import settings as eval_settings
    from opentrain.recipes.models import thinking_for

    if r.get("method") not in IMITATES or not thinking_for(base, eval_settings(inference)["thinking"]):
        return r
    labelled = [x for x in rows if (x.get("messages") or [{}])[-1].get("role") == "assistant"]
    bare = sum(1 for x in labelled if not _reasons(x))
    if not bare:
        return r
    note = (f"{name} is scored with thinking on; {bare} of its {len(labelled)} answers carry no reasoning "
            "(no </think> or reasoning_content)")
    return {**r, "thinking_answers": {"without_reasoning": bare, "answers": len(labelled), "note": note}}


THINKING_MAX_TOKENS = 8192
"""``inference.max_tokens`` when a dataset turns thinking on and names none."""


def with_inference(r: dict[str, Any], inference: dict[str, Any] | None, base: str, name: str,
                   settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """The recipe with the dataset's inference settings, so a model is trained as it is scored and served.
    Thinking is the dataset's (``models.thinking_for``); a recipe asking otherwise is refused. A sampling method
    samples up to ``inference.max_tokens`` with thinking on (a cut-off thinking answer has nothing to grade),
    and keeps the recipe's shorter length with it off (that length sets the price and the steps)."""
    if r.get("method") == "prompt":
        return r
    from opentrain.evals.datasets import settings as eval_settings
    from opentrain.recipes.models import describe_thinking, thinking_for

    inf = eval_settings(inference)
    t = thinking_for(base, inf["thinking"])
    asked = (settings or {}).get("thinking")
    if asked is not None and t is not None and bool(asked) != t:
        raise ToolError(
            f"thinking {'on' if asked else 'off'} differs from how {name} is scored (thinking "
            f"{'on' if t else 'off'}): a model trained one way and scored and served another says nothing. "
            f"Thinking is the dataset's setting: change it with `data edit` {name} inference={{thinking: "
            f"{str(bool(asked)).lower()}, max_tokens: ...}} (before its held-out rows are scored, or score the base "
            "again), and leave it out of the recipe.")
    extra = {k: v for k, v in (r.get("extra") or {}).items() if k != "thinking"}
    if t:
        extra["thinking"] = True
    cap, note = inf["max_tokens"], ""
    if "max_new_tokens" in extra:
        cur = int(extra["max_new_tokens"])
        new = cap if t and "max_new_tokens" not in (settings or {}) else min(cur, cap)
        extra["max_new_tokens"] = new
        note = f"; samples up to {new} new tokens" + (f" (asked {cur}: capped)" if new < cur else "")
    used = {"thinking": t, "max_tokens": cap, **({"max_new_tokens": extra["max_new_tokens"]}
                                                 if "max_new_tokens" in extra else {})}
    why = f"thinking {describe_thinking(base, inf['thinking'])} and up to {cap} tokens per answer, as {name} is scored"
    base_why = str(r.get("why") or "").split("; thinking ")[0]
    return {**r, "extra": extra, "inference": used, "why": f"{base_why}; {why}{note}" if base_why else why + note}


async def dataset_search(ctx: ToolContext, query: str | None = None, queries: list[str] | None = None,
                         source: str = "both", limit: int = 8, task: str | None = None, license: str | None = None,
                         language: str | None = None, size: str | None = None, author: str | None = None,
                         filetype: str | None = None) -> Any:
    from opentrain.data.datasets import kaggle_license, rank_candidates, search_github, search_hf, search_kaggle
    from opentrain.kernel.tools.research import leaves

    qs = [x for x in [query, *(queries or [])] if isinstance(x, str) and x.strip()]
    if not qs:
        raise ToolError("give a query (or several in queries)")
    if why := leaves(ctx, qs):
        raise ToolError(why)
    limit = max(1, min(int(limit), 20))
    out: dict[str, Any] = {"queries": qs[:4]}
    filters = {"task": task, "license": license, "language": language, "size": size, "author": author}
    if any(filters.values()):
        out["filters"] = {k: v for k, v in filters.items() if v}

    def hf() -> Any:
        errors: list[str] = []
        found = search_hf(qs, limit, **filters, errors=errors)
        return {"results": found, "partial": errors} if errors else found

    jobs = {"hf": hf, "kaggle": lambda: search_kaggle(qs, limit, filetype=filetype, license=license),
            "github": lambda: search_github(qs, limit)}
    # Kaggle filters by file type and license family only; a filter it cannot apply is said, not dropped
    unsupported = [k for k in ("task", "language", "size", "author") if filters.get(k)]
    if license and not kaggle_license(license):
        unsupported.append(f"license {license} (Kaggle knows cc, gpl, odb, other)")
    wanted = {"both": ("hf", "kaggle"), "all": ("hf", "kaggle", "github")}.get(source, (source,))
    if not set(wanted) <= set(jobs):
        raise ToolError(f"source is one of hf, kaggle, github, both (hf and kaggle) or all, not {source!r}")
    if "kaggle" in wanted and unsupported:
        out["kaggle"] = {"skipped": f"Kaggle cannot filter on {', '.join(unsupported)}; search it without them"}
        wanted = tuple(w for w in wanted if w != "kaggle")

    async def one(name: str) -> Any:
        try:
            return await asyncio.to_thread(jobs[name])
        except Exception as exc:  # noqa: BLE001 - one source down must not hide the others
            return {"error": f"{type(exc).__name__}: {exc}"}

    found = dict(zip(wanted, await asyncio.gather(*(one(n) for n in wanted))))  # every source at once
    for name, res in found.items():
        if isinstance(res, dict) and "results" in res:  # Hugging Face answered in part
            out[name] = {"partial": res["partial"]}
            found[name] = res["results"]
        elif not isinstance(res, list):
            out[name] = res
    out["candidates"] = await asyncio.to_thread(rank_candidates, qs[:4], found, limit)
    if "github" in wanted:
        out["note"] = "A GitHub repo is not imported by id: its data files import from a local copy (`data import` path=)."
    return out


async def dataset_peek(ctx: ToolContext, hf: str | None = None, config: str | None = None, split: str | None = None,
                       query: str | None = None, where: str | None = None, stats: bool = True,
                       kaggle: str | None = None) -> Any:
    from opentrain.data.datasets import peek_hf, peek_kaggle
    from opentrain.kernel.tools.research import leaves

    if bool(hf) == bool(kaggle):
        raise ToolError("give one dataset: hf=<owner/name> or kaggle=<owner/name>")
    if why := leaves(ctx, [x for x in (query, where) if x]):
        raise ToolError(why)
    if kaggle:
        return await asyncio.to_thread(_err(peek_kaggle), kaggle)

    return await asyncio.to_thread(_err(peek_hf), hf, config=config, split=split, query=query, where=where,
                                   stats=stats)


_SETTING = NAMES
"""Every name a setting goes by, to the one runs read (``fit.NAMES``)."""


def chat_training(ctx: ToolContext) -> dict[str, Any]:
    """The chat's training recipe, as `recipe design` filed it or `recipe set` changed it: method, settings, design."""
    from opentrain.recipes.recipe import get as chat_recipe

    try:
        t = chat_recipe(ctx.project, ctx.session_id).get("training") or {}
    except Exception:  # noqa: BLE001 - no chat behind this call
        return {}
    return t if t.get("method") else {}


def _canon(settings: dict[str, Any] | None) -> dict[str, Any]:
    return {_SETTING.get(str(k).lower(), str(k)): v for k, v in (settings or {}).items() if v is not None}


def _same(a: Any, b: Any) -> bool:
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return a == b


def _norm_data(d: Any, kind: str | None) -> Any:
    from opentrain.recipes.data.recipe import DataRecipe

    try:
        return DataRecipe.parse(d or None, "coding" if kind == "coding" else "dataset").to_dict()
    except ValueError:
        return d


def recipe_changes(pub: dict[str, Any], method: str | None, settings: dict[str, Any] | None,
                   data_recipe: Any) -> dict[str, Any]:
    """What a run (or the chat's recipe) does differently from the recipe as designed, like a diff: another method,
    a setting with another value, another data recipe. Empty when it is the design itself. After a change of method
    only the settings given for the new method count (the old method's do not carry over)."""
    t = pub.get("training") or {}
    out: dict[str, Any] = {}
    if method and method != t.get("method"):
        out["method"] = method
    a = _canon(t.get("settings")) if not out.get("method") else {}
    b = _canon(settings)
    for k in sorted(set(a) | set(b)):
        if not _same(a.get(k), b.get(k)):
            out[k] = b.get(k)
    if _norm_data(data_recipe, pub.get("kind")) != _norm_data(pub.get("data_recipe"), pub.get("kind")):
        out["data_recipe"] = data_recipe or "OpenTrain's default"
    return out


def changed_settings(changes: dict[str, Any]) -> dict[str, Any]:
    """A variant's changed settings: everything in ``recipe_changes`` but the method and the data recipe (an older
    record kept them under ``settings``)."""
    nested = changes.get("settings") if isinstance(changes.get("settings"), dict) else {}
    return {**{k: v for k, v in changes.items() if k not in ("method", "data_recipe", "settings")}, **nested}


def with_settings(settings: dict[str, Any] | None, changed: dict[str, Any]) -> dict[str, Any]:
    """The design's settings with a variant's changes in, one key per setting (``lr`` and ``learning_rate`` are
    one)."""
    out = {k: v for k, v in (settings or {}).items() if _SETTING.get(str(k).lower(), str(k)) not in changed}
    return {**out, **changed}


def credit_id(pub: dict[str, Any], changes: dict[str, Any]) -> str:
    """The recipe a run is scored as: the design itself, or its variant named by a hash of what changed (the same
    change is always the same variant, in any project)."""
    import hashlib

    if not changes:
        return pub["id"]
    return f"{pub['id']}-{hashlib.sha1(json.dumps(changes, sort_keys=True, default=str).encode()).hexdigest()[:6]}"


def filed_design(ctx: ToolContext) -> dict[str, Any] | None:
    """The recipe this chat designed, as filed (the design, before any change)."""
    from opentrain.kernel.plan import root_session

    try:
        meta = (ctx.project.session(root_session(ctx.project, ctx.session_id)) or {}).get("metadata") or {}
    except Exception:  # noqa: BLE001 - no chat behind this call
        return None
    return (meta.get("recipe_design") or {}).get("recipe") or None


def designed_method(ctx: ToolContext) -> tuple[str | None, str]:
    """The filed design's method and, for a custom one, its ``how``: (None, "") with nothing filed."""
    pub = filed_design(ctx) or {}
    return (pub.get("training") or {}).get("method") or None, str(pub.get("how") or "")


def run_credit(ctx: ToolContext, method: str, call: dict[str, Any] | None = None) -> tuple[str | None, dict[str, Any]]:
    """The recipe a run starting now is scored as, from what it actually trains with: the chat's recipe (its
    method, settings and data recipe) and the call's own overrides, compared with the design. None without one."""
    from opentrain.recipes.recipe import get as chat_recipe

    pub = filed_design(ctx)
    if not pub:
        return None, {}
    r = chat_recipe(ctx.project, ctx.session_id)
    t = r.get("training") or {}
    if t.get("design") != pub.get("id"):
        return None, {}
    settings = {**(t.get("settings") or {} if t.get("method") == method else {}), **(call or {})}
    changes = recipe_changes(pub, method, settings, (r.get("data") or {}).get("recipe"))
    return credit_id(pub, changes), changes


def differs_from_design(ctx: ToolContext, method: str, base_model: str | None, ran: dict[str, Any] | None,
                        manifest: dict[str, Any] | None) -> list[str]:
    """What a run about to start does differently from the recipe this chat filed, one plain line each: the base
    model, method, settings and data recipe (``recipe_changes``), one plain
    line each. Empty with nothing filed."""
    from opentrain.recipes.recipe import declared_data

    pub = filed_design(ctx)
    if not pub:
        return []
    t, m = pub.get("training") or {}, manifest or {}
    designed = _canon(t.get("settings"))
    settings = ({**designed, **{k: v for k, v in _canon(ran).items() if k in designed}}
                if method == t.get("method") else None)
    data = m.get("recipe") or declared_data(ctx.project, ctx.session_id)
    changes = recipe_changes(pub, method, settings, data)
    out = []
    if pub.get("base_model") and base_model and pub["base_model"] != base_model:
        out.append(f"base model: {pub['base_model']} in the design, {base_model} in the run")
    if "method" in changes:
        out.append(f"method: {t.get('method')} in the design, {method} in the run")
    out += [f"{k}: {designed.get(k)} in the design, {v} in the run" for k, v in changes.items()
            if k not in ("method", "data_recipe")]
    if "data_recipe" in changes:
        out.append(f"data recipe: {json.dumps(pub.get('data_recipe') or 'the default', default=str)[:160]} in the "
                   f"design, {json.dumps(data or 'the default', default=str)[:160]} in the run")
    return out


def plan_differs(ctx: ToolContext, steps: list[dict[str, Any]]) -> list[dict[str, str]]:
    """How a plan about to be set differs from the recipe this chat filed, ``{part, design, plan}`` each: the
    method its steps train with (a train step's ``method``, else the chat's recipe; a ladder step's ``rungs``; a
    command step that ``implements`` the method runs the design's own), the base model, the data recipe, and
    designed datasets or parts left out. Empty with nothing filed. A record for the plan, never a refusal."""
    from opentrain.recipes.recipe import get as chat_recipe

    pub = filed_design(ctx)
    if not pub:
        return []
    designed = (pub.get("training") or {}).get("method")
    r = chat_recipe(ctx.project, ctx.session_id)
    chat_method, data = (r.get("training") or {}).get("method"), r.get("data") or {}
    methods: list[str] = []
    unnamed = False
    for s in (s for s in steps or [] if isinstance(s, dict)):
        kind = s.get("kind")
        if kind == "train":
            methods.append(str(s.get("method") or chat_method or "sft"))
        elif kind == "prompt":
            methods.append("prompt")
        elif kind == "ladder":
            rungs = s.get("rungs")
            rungs = [rungs] if isinstance(rungs, str) else rungs if isinstance(rungs, list) else []
            methods += ["prompt" if x in ("prompt", "gepa") else str(x) for x in rungs]
            unnamed = unnamed or not rungs
        elif kind == "command":
            parts = s.get("implements")
            if "method" in ([parts] if isinstance(parts, str) else parts or []):
                methods.append(str(designed))
    out = []
    trains = methods or unnamed
    if designed and trains and designed not in methods:
        said = ", ".join(dict.fromkeys(methods))
        if unnamed:
            said = (f"{said}; " if said else "") + "a ladder step whose rungs are not named"
        out.append({"part": "method", "design": designed, "plan": said})
    elif designed and not trains and any(isinstance(s, dict) and s.get("kind") == "command" for s in steps or []):
        out.append({"part": "method", "design": designed, "plan": "no step says it runs it (a command step's "
                    "implements)"})
    try:
        base = _tf(ctx).base_model
    except Exception:  # noqa: BLE001 - no Trainfile yet: nothing to compare
        base = None
    if pub.get("base_model") and base and pub["base_model"] != base:
        out.append({"part": "base model", "design": pub["base_model"], "plan": base})
    kind = pub.get("kind")
    if _norm_data(data.get("recipe"), kind) != _norm_data(pub.get("data_recipe"), kind):
        out.append({"part": "data recipe", "design": json.dumps(pub.get("data_recipe") or "the default",
                                                                default=str)[:200],
                    "plan": json.dumps(data.get("recipe") or "the default", default=str)[:200]})
    named = [d["name"] for d in pub.get("datasets") or [] if isinstance(d, dict) and d.get("name")]
    listed = " ".join(str(x) for x in data.get("datasets") or [])
    if data.get("datasets") is not None and (gone := [n for n in named if n not in listed]):
        out.append({"part": "datasets", "design": ", ".join(named), "plan": "left out: " + ", ".join(gone)})
    if left := data.get("leave_out"):
        out.append({"part": "left out", "design": "kept in the design",
                    "plan": (left if isinstance(left, str) else json.dumps(left, default=str))[:200]})
    return out


def eval_against_design(ctx: ToolContext, manifest: dict[str, Any] | None) -> str | None:
    """The design's own words for its eval next to the grader the eval dataset actually has, for the agent to
    compare (a judge in the design can end up an exact match in the data). None with nothing filed or no eval."""
    pub = filed_design(ctx)
    if not pub or not (designed := " ".join(str(pub.get("eval") or "").split())):
        return None
    m = manifest or {}
    ds = _ds(ctx)
    named = [d for d in pub.get("datasets") or [] if isinstance(d, dict) and d.get("name")]
    evals = [d["name"] for d in named if str(d.get("use") or "").strip().lower() == "eval" and ds.exists(d["name"])]
    graded = evals[0] if evals else m.get("dataset") if m.get("dataset") and ds.exists(m["dataset"]) else None
    if graded:
        kind = (ds.meta(graded).get("grader") or {"type": "judge"}).get("type")
        return f"the design's eval is \"{designed[:200]}\"; {graded} grades with {kind}"
    return None


def record_credit(ctx: ToolContext, job_id: str | None, method: str, call: dict[str, Any] | None = None) -> str | None:
    """Score this run as the recipe it actually ran: the design, or its variant (shown on the Live page and kept in
    the library for its own score)."""
    vid, changes = run_credit(ctx, method, call)
    if vid is None:
        return None
    if job_id:
        ctx.project.store.update("job", job_id, {"credit": vid, **({"credit_changes": changes} if changes else {})})
    from opentrain.kernel.tools.recipe_design import show_variant

    show_variant(ctx, vid, changes)  # the Live page says what is running now: a variant, or the design itself again
    return vid


def designed_args(t: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """The designed recipe's settings as a training call's own arguments (epochs, lora_rank, learning_rate,
    batch_size, max_tokens), and the ones no argument takes."""
    top: dict[str, Any] = {}
    rest: list[str] = []
    for k, v in (t.get("settings") or {}).items():
        key = _SETTING.get(str(k).lower())
        try:
            if key in ("epochs", "lora_rank", "batch_size", "max_tokens"):
                if isinstance(v, bool) or float(v) != int(float(v)):
                    raise ValueError
                top[key] = int(float(v))
            elif key == "learning_rate":
                top[key] = float(v)
            else:
                rest.append(str(k))
        except (TypeError, ValueError):
            rest.append(str(k))
    return top, rest


def designed_options(ctx: ToolContext, t: dict[str, Any], method: str, extra: dict[str, Any] | None) -> dict[str, Any]:
    """The designed settings this run's training loop applies as recipe options (``lora_target`` on OpenTrain's
    own SFT, a researched framework's own settings), under the name the loop reads; the rest stay unused."""
    from opentrain.recipes import frameworks as F

    tf = _tf(ctx)
    asked = str((extra or {}).get("framework") or "")
    fw = "" if asked else designed_framework(t)  # the recipe's framework trains unless the call names another
    from opentrain.recipes.fit import _default

    name = str(asked or fw or getattr(tf, "framework", "") or _default(tf.trainer, method))
    try:
        cap = F.capabilities(name, tf.trainer)
    except ValueError:
        if fw:  # never dropped quietly: the recipe chose it, so the run either uses it or says why it cannot
            raise ToolError(f"the recipe trains with framework {fw!r}, which OpenTrain has no spec for "
                            f"(known: {', '.join(F.known())}). `recipe framework` researches and files one, or "
                            "write the training script yourself and run it with `run command`; pass "
                            "settings={framework: ...} to train with another") from None
        return {}
    if cap is None and fw:
        raise ToolError(f"the recipe's framework {fw!r} does not run on trainer {tf.trainer}; it runs on "
                        f"{', '.join(c.trainer for c in F.everywhere() if c.framework == fw) or 'no trainer here'}. "
                        "Switch with `recipe trainer`, or pass settings={framework: ...} to train with another")
    ok = set(cap.options.get(method, ())) if cap else set()
    opts = {_SETTING.get(str(k).lower(), str(k)): v for k, v in (t.get("settings") or {}).items()
            if _SETTING.get(str(k).lower(), str(k)) in ok}
    return {**opts, "framework": fw} if fw else opts


def designed_framework(t: dict[str, Any]) -> str:
    """The framework the designed recipe names among its settings (``framework: unsloth``), else ''."""
    for k, v in (t.get("settings") or {}).items():
        if str(k).lower() == "framework" and isinstance(v, str) and v.strip():
            return v.strip().lower()
    return ""


def with_design(r: dict[str, Any], t: dict[str, Any]) -> dict[str, Any]:
    """The method's recipe with the chat's designed settings in it, when the design is for this method: the run
    trains with what the recipe says, not the defaults. Settings the method has no place for are listed
    (``design_unused``), never passed to the trainer."""
    if not t or t.get("method") != r.get("method"):
        return r
    top: dict[str, Any] = {}
    extra: dict[str, Any] = {}
    unused: list[str] = []
    for k, v in (t.get("settings") or {}).items():
        key = _SETTING.get(str(k).lower())
        try:
            if key in ("epochs", "lora_rank", "batch_size"):
                top[key] = int(v)
            elif key == "learning_rate":
                top[key] = float(v)
            elif k in (r.get("extra") or {}):
                extra[k] = v
            else:
                unused.append(str(k))
        except (TypeError, ValueError):
            unused.append(str(k))
    name = t.get("variant") or t.get("design") or t.get("name") or "this chat's recipe"
    return {**r, **top, "extra": {**(r.get("extra") or {}), **extra},
            "why": f"the recipe {name}: {t.get('why') or r.get('why', '')}".strip(),
            "from_design": t.get("variant") or t.get("design"), "designed": sorted(top) + sorted(extra),
            **({"design_unused": unused} if unused else {})}


def dataset_recipe(ctx: ToolContext, name: str, method: str | None = None, epochs: int | None = None,
                   lora_rank: int | None = None, learning_rate: float | None = None,
                   settings: dict[str, Any] | None = None) -> Any:
    """The recipe, with any overrides you plan to pass to dataset_train applied, priced as it would run."""
    t = chat_training(ctx)
    method = canonical(method) or (canonical(t.get("method")) if canonical(t.get("method")) in METHODS else None)
    r = with_design(recipe_for(ctx, name, method, settings), t)
    dr, origin = data_recipe_for(ctx)
    r = {**r, "data_recipe": {**dr.to_dict(), "hash": dr.hash(), "from": origin}}
    if r["method"] == "prompt":
        from opentrain.recipes.prompt_opt import estimate

        x = {**r["extra"], **(settings or {})}
        return {**r, "extra": x, "cost": estimate(int(x["budget"]), int(x["minibatch"]), x["model"],
                                                  x["reflection_model"])}
    if isinstance((r.get("extra") or {}).get("grader"), dict):  # the reward's code is sent with the job, not shown
        r = {**r, "extra": {**r["extra"], "grader": {k: v for k, v in r["extra"]["grader"].items()
                                                if k not in ("source", "modules")}}}
    r = with_overrides(r, epochs, lora_rank, learning_rate, settings)
    r = with_inference(r, _ds(ctx).meta(name).get("inference"), _tf(ctx).base_model, name, settings)
    from opentrain.recipes.models import turn_end_fact

    tf = _tf(ctx)
    fact = turn_end_fact(tf.base_model or "", tf.trainer)  # measured: a base model that may never stop
    return {**r, "cost": recipe_cost(ctx, name, r), **({"model_note": fact} if fact else {})}


def with_overrides(r: dict[str, Any], epochs: int | None, lora_rank: int | None, learning_rate: float | None,
                   settings: dict[str, Any] | None) -> dict[str, Any]:
    """The recipe with the caller's overrides in it, so it is priced as it will run."""
    over = {k: v for k, v in (("epochs", epochs), ("lora_rank", lora_rank), ("learning_rate", learning_rate))
            if v is not None}
    if not (over or settings):
        return r
    return {**r, **over, "extra": {**r["extra"], **(settings or {})}, "overridden": sorted(over) + sorted(settings or {})}


def recipe_cost(ctx: ToolContext, name: str, r: dict[str, Any]) -> dict[str, Any]:
    """What training with this recipe would cost on the Trainfile's trainer (nothing is uploaded), and why: an
    estimate for the person to approve, never a reason to change the recipe."""
    from opentrain.kernel.tools.train import need_model

    need_model(ctx)
    import tempfile

    from opentrain.kernel.plugs import TrainSpec
    from opentrain.recipes.backends import get_backend

    tf = _tf(ctx)
    out: dict[str, Any] = {"trainer": tf.trainer, "base_model": tf.base_model}
    backend = get_backend(tf.trainer, ctx.project.state)
    ok, why = backend.available()
    if not ok:
        return {**out, "available": False, "detail": why}
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "train.jsonl"
        try:  # the run's data recipe, its grading steps taken as passing: an upper bound on the rows
            built = _err(_ds(ctx).training_file)(name, data, data_recipe_for(ctx)[0], grade=lambda *a: True,
                                                 directory=ctx.project.directory)
            out["examples"] = built.get("examples")
            if built.get("warnings"):  # seen before anything is paid for, so the recipe can change first
                out["data_warnings"] = built["warnings"]
            from opentrain.recipes.frameworks import split_choice

            framework, settings = split_choice(r["extra"], getattr(tf, "framework", ""))
            spec = TrainSpec(base_model=tf.base_model, data=data, method=r["method"], lora_rank=r["lora_rank"],
                             epochs=r["epochs"], learning_rate=r["learning_rate"], batch_size=r["batch_size"],
                             name="estimate", extra=settings, framework=framework)
            if hasattr(backend, "quote"):
                from opentrain.kernel.tools.train import last_smoke

                q = backend.quote(spec, last_smoke(ctx, spec))
                out.update(usd=round(q["usd"], 2), gpu=" or ".join(q["gpus"]), minutes=round(q["minutes"]),
                           estimate=q["note"], basis=q["basis"])
            else:
                out["usd"] = round(backend.estimate(spec), 2)
                if tf.trainer == "runpod":
                    from opentrain.recipes.backends.modal_backend import _rows, gpu_seconds, loop_gpu

                    out["gpu"] = " or ".join(loop_gpu(spec.base_model, spec.method, spec.extra.get("teacher")))
                    out["minutes"] = round(gpu_seconds(spec, _rows(data)) / 60 + 5)
        except (ToolError, ValueError, RuntimeError) as exc:
            return {**out, "error": str(exc)}
    return out


def prompt_done(state: Path, dataset: str) -> bool:
    from opentrain import scope
    from opentrain.evals.registry import Registry

    return any(v.is_prompt and v.dataset == dataset for v in scope.own_versions(Registry(state).versions()))


def gepa_series(scores: list[float]) -> dict[str, list[list[float]]]:
    """GEPA's candidates in the order it tried them: each one's validation score, and the best so far."""
    n, best, cand, top = len(scores), float("-inf"), [], []
    for i, v in enumerate(scores):
        x = round(i / max(1, n - 1), 4)
        best = max(best, v)
        cand.append([x, v, {"candidate": i + 1}])
        top.append([x, best, {"candidate": i + 1}])
    return {"candidate": cand, "best": top} if n else {}


async def prompt_optimize(ctx: ToolContext, name: str, settings: dict[str, Any],
                          exclude: list[str] | None = None) -> ToolResult:
    """The ``prompt`` method: GEPA on training rows (less ``exclude``), the result registered as a prompt version."""
    from opentrain.kernel.tools.train import need_model

    need_model(ctx)
    import time

    from opentrain.evals.registry import Registry
    from opentrain.recipes.prompt_opt import PromptOptError, estimate, optimize

    r = recipe_for(ctx, name, "prompt", settings)
    x = {**r["extra"], **settings}
    if int(x["budget"]) == 0:  # a hand-written prompt: the cheap baseline, no GEPA, nothing spent
        if not x.get("system"):
            raise ToolError("budget 0 means no optimization: give settings.system, the prompt to measure")
        out = prompt_version(ctx, x["model"], system=x["system"], dataset=name)
        return ToolResult(json.dumps(out), title=f"prompt on {name}")
    est = estimate(int(x["budget"]), int(x["minibatch"]), x["model"], x["reflection_model"])
    from opentrain.kernel.spend import API

    free = all(usd_estimate(ctx.project.state, m, 1) == 0 for m in (x["model"], x["reflection_model"]))
    step = _pick_step(ctx, "prompt", 0 if free else None)
    if not free and not getattr(ctx, "under_ladder", False):  # GEPA on paid models: a paid run, asked under its step
        await ctx.ask("spend", [f"~${est['usd']:.2f}: GEPA rewrites the prompt on {name}'s training rows "
                                f"(they go to {x['model']} and {x['reflection_model']})"],
                      metadata={"dataset": name, "usd": est["usd"], **est})
    state, directory, judge, tf = ctx.project.state, ctx.project.directory, _engine_model(ctx), _tf(ctx)
    ledger = _ledger(ctx)
    # the estimate counts as running work from the start, and settles to what it really cost
    rid = ledger.reserve(est["usd"], f"prompt optimization on {name}", _run_id(ctx), kind=API)

    def work(job: JobContext) -> Any:
        t0 = time.time()
        job.progress(0.0, f"GEPA on {name}: {x['budget']} metric calls with {x['model']}")
        try:
            res = optimize(state, directory, name, task_model=x["model"], reflection_model=x["reflection_model"],
                           seed_prompt=x.get("system"), budget=int(x["budget"]), minibatch=int(x["minibatch"]),
                           val_rows=int(x["val_rows"]), judge_model=judge,
                           cancelled=job.cancel_event.is_set, log=job.log, exclude=exclude)
        except BaseException as exc:  # what it spent before failing is unknown: count the estimate it held
            ledger.settle(rid, est["usd"])
            if isinstance(exc, PromptOptError):
                raise ToolError(str(exc)) from None
            raise
        ledger.settle(rid, res["cost_usd"])
        job.jobs.store.update("job", job.job_id, {"series": gepa_series(res.get("candidate_scores") or [])})
        reg = Registry(state)
        v = reg.add_prompt(x["model"], res["prompt"], base_model=tf.base_model, dataset=name, how="gepa")
        reg.update(v.version, serving={"how": "gepa", "minutes": round((time.time() - t0) / 60, 1),
                                       "cost_usd": res["cost_usd"]})
        job.note(version=v.version, method="prompt", dataset=name)
        job.cost(res["cost_usd"], "measured")
        return {**res, "version": v.version, "dataset": name}

    def summary(res: Any) -> str:
        return (f"Prompt version {res['version']} ({res['candidates']} candidates, validation on training rows "
                f"{res['seed_val_score']} -> {res['val_score']}, ${res['cost_usd']:.2f}).")

    try:
        job = ctx.project.services["jobs"].start_local(ctx.session_id, "train", f"prompt on {name}", work,
                                                       summarize=summary)
    except Exception:
        ledger.release(rid)
        raise
    ctx.project.store.update("job", job["id"], {"dataset": name, "method": "prompt", "recipe": {**r, "extra": x}})
    _plan_link(ctx, step, job)
    return ToolResult(f"Started run {job['id']} (GEPA prompt optimization on {name}'s training rows, ~"
                      f"${est['usd']:.2f}). You will get a system reminder when it ends.",
                      title=f"prompt on {name}", metadata={"job_id": job["id"]})


def prompt_version(ctx: ToolContext, model: str, system: str | None = None, path: str | None = None,
                   dataset: str | None = None) -> Any:
    """A version that is ``model`` with a hand-written system prompt (or a file such as the repo's CLAUDE.md):
    a baseline. No GEPA, nothing spent."""
    from opentrain.evals.registry import Registry, RegistryError

    if bool(system) == bool(path):
        raise ToolError("give exactly one of system (the prompt text) or path (a file in the project, e.g. CLAUDE.md)")
    if path:
        from opentrain.kernel.tools.paths import guard

        p = Path(path).expanduser()
        p = p if p.is_absolute() else ctx.project.directory / p
        guard(ctx.project, p)
        if not p.is_file():
            raise ToolError(f"{path}: no such file")
        system = p.read_text(errors="replace")[:20000]
    if dataset:
        _err(_ds(ctx).meta)(dataset)
    reg = Registry(ctx.project.state)
    try:
        inner = reg.get(model)
    except RegistryError:
        inner = None
    # the model it wraps: the chat's, else a version's own base, else a target's own id (modal/<base>)
    base = _tf(ctx).base_model or (inner.base_model if inner else None) or \
        (model.split("/", 1)[-1] if model != "base" else None)
    if not base:
        from opentrain.kernel.trainfile import NO_BASE_MODEL

        raise ToolError(f"'base' names the chat's base model, and {NO_BASE_MODEL}")
    try:
        v = reg.add_prompt(model, system or "", base_model=base, dataset=dataset, how="file" if path else "hand")
    except RegistryError as exc:
        raise ToolError(str(exc)) from None
    nxt = (f"dataset_eval {dataset} with model {v.version}" if dataset else f"eval_request {v.version}")
    return {"version": v.version, "wraps": v.checkpoint, "prompt_chars": len(v.system_prompt or ""),
            "next": f"{nxt}: it is scored, gated and served like any version"}


def best_prompt_version(state: Path, dataset: str, exclude: str | None = None, scan: Any = None,
                        on: str | None = None) -> str | None:
    """The best prompt version on ``dataset``: the bar for training runs. Picked on training rows when every
    candidate was scored on the same ones (``dataset_eval split=train``, a ladder's dev slice), so the sealed rows
    only confirm it; otherwise the best held-out score, which overstates the bar a little (best of N on the same
    rows), never the candidate. ``on``: the dataset they are scored on, when it is not ``dataset`` itself (a
    separate evaluation dataset, ``dataset_promote on=``)."""
    from opentrain.evals.datasets import Scan, latest
    from opentrain.evals.registry import Registry

    judged = on or dataset
    scan = scan or Scan(state, judged)
    held: dict[str, float] = {}
    for v in Registry(state).versions():
        if not v.is_prompt or v.dataset not in (dataset, judged) or v.version == exclude:
            continue
        ev = latest(state, judged, v.version, scan=scan)
        if ev:
            held[v.version] = ev["summary"]["mean_score"]
    if len(held) > 1:
        dev: dict[str, dict[str, float]] = {}
        for version in held:
            ev = next((r for r in scan.records if r["target"] == version and r["split"] == "train"), None)
            if ev:
                dev[version] = {r["id"]: r["score"] for r in ev["rows"] if r.get("score") is not None}
        shared = set.intersection(*(set(d) for d in dev.values())) if len(dev) == len(held) else set()
        if shared:
            return max(dev, key=lambda v: (sum(dev[v][i] for i in shared) / len(shared), held[v]))
    return max(held, key=held.get) if held else None


def _launches(state: Path, run_id: str | None) -> list[dict[str, Any]]:
    from opentrain.kernel.record import RunRecord

    if not run_id:
        return []
    try:
        return [e["data"] for e in RunRecord(state).get(run_id).events()
                if e["kind"] == "job" and e["data"].get("state") == "launched"]
    except Exception:  # noqa: BLE001 - no record of the run: nothing to read
        return []


def _resumed(launch: dict[str, Any]) -> str | None:
    """The job a launch went on from (``extra.resume_from``): its weights carry that job's data too."""
    extra = (launch.get("spec") or {}).get("extra")
    if isinstance(extra, dict):
        return str(extra["resume_from"]) if extra.get("resume_from") else None
    m = re.search(r"['\"]resume_from['\"]\s*:\s*['\"]([^'\"]+)['\"]", str(extra or ""))
    return m.group(1) if m else None


def _began(launch: dict[str, Any]) -> str | None:
    """The job whose finished adapter a launch went on from (``extra.init_from``): what that learned is in it too."""
    extra = (launch.get("spec") or {}).get("extra")
    if isinstance(extra, dict):
        return str(extra["init_from"]) if extra.get("init_from") else None
    m = re.search(r"['\"]init_from['\"]\s*:\s*['\"]([^'\"]+)['\"]", str(extra or ""))
    return m.group(1) if m else None


def _with_parents(state: Path, files: list[Path], texts: list[str], parents: list[Any]) -> dict[str, Any] | None:
    """``trained_on`` of a version made from others (it went on from one, or averages several): its own ``files`` and
    ``texts`` with all of theirs. None when what one of them learned from cannot be found."""
    out: dict[str, Any] = {"files": list(files), "text": "\n".join(texts), "outside": None, "inherited": True}
    for p in parents:
        found = trained_on(state, p) if p is not None else None
        if found is None:
            return None
        out["files"] += [f for f in found["files"] if f not in out["files"]]
        out["text"] = "\n".join(x for x in (out["text"], found["text"]) if x)
        out["outside"] = out["outside"] or found.get("outside")
        if found.get("declared"):
            out["declared"] = found["declared"]
    return out


def _descends(state: Path, v: Any) -> bool:
    """Whether ``v`` was made from other versions: it averages some, or its job went on from one."""
    if (v.origin or {}).get("kind") == "average":
        return True
    job = v.training_job_id or (v.checkpoint or "").removeprefix("modal://")
    return any(_began(x) for x in _launches(state, v.run_id) if job and x.get("job_id") == job)


def trained_on(state: Path, v: Any) -> dict[str, Any] | None:
    """What version ``v`` learned from, to check evaluation rows against: ``files``, the frozen training sets of
    its own job and of every job it resumed or went on from, of every version it averages, and of the trained version a prompt version wraps; ``text``,
    the system prompts of the prompt versions on the way (few-shot examples are learned from too); ``outside``,
    the version whose weights came from outside OpenTrain, whose data is not known here; ``declared``, such a
    version whose training files were declared when it was registered (``origin.data``, in ``files``). None when a
    version was trained here, or declared its data, but what it learned from cannot be found."""
    from opentrain.evals.registry import Registry, RegistryError
    from opentrain.kernel.integrity import _sha, _snapshot

    reg, files, texts, seen = Registry(state), [], [], set()
    while v is not None and v.version not in seen:
        seen.add(v.version)
        if v.system_prompt:
            texts.append(v.system_prompt)
        if v.is_prompt:
            try:
                v = reg.get(v.checkpoint)
            except RegistryError:  # it wraps a base model or an endpoint: nothing trained
                break
            continue
        if v.origin and v.origin.get("kind") == "average":
            return _with_parents(state, files, texts, [reg.with_checkpoint(c) for c in v.origin.get("checkpoints") or [None]])
        if v.origin and v.origin.get("kind") != "rl_update":
            declared = v.origin.get("data") or {}
            if not declared:
                return {"files": files, "text": "\n".join(texts), "outside": v.version}
            frozen = Path(declared.get("snapshot") or "")
            if not frozen.is_file() or _sha(frozen) != declared.get("sha256"):
                return None
            return {"files": [*files, frozen], "text": "\n".join(texts), "outside": None, "declared": v.version}
        launches = _launches(state, v.run_id)
        job = v.training_job_id or (v.checkpoint.removeprefix("modal://") if (v.checkpoint or "").startswith(
            "modal://") else None)
        jobs_seen: set[str] = set()
        began: list[str] = []
        if (v.origin or {}).get("learned"):  # an RL update: the attempts it learned from, and the version before it
            data = Path(v.origin["learned"])
            if not data.is_file() or _sha(data) != v.origin.get("learned_sha256"):
                return None
            before = v.origin.get("from_checkpoint")
            return _with_parents(state, [*files, data], texts, [reg.with_checkpoint(before)] if before else [])
        snap = _snapshot(state, v.run_id, v.training_job_id, v.checkpoint or "")
        while True:
            data = Path(snap["data"]) if snap and snap.get("data") else None
            if data is None or not data.exists():
                return None
            files.append(data)
            launch = next((x for x in launches if job and x.get("job_id") == job), None)
            if launch is None and len([x for x in launches if x.get("data_snapshot")]) == 1:
                launch = launches[-1]
            if launch and (first := _began(launch)) and first not in began:
                began.append(first)
            prev = _resumed(launch) if launch else None
            if not prev or prev in jobs_seen:
                break
            jobs_seen.add(prev)
            job = prev
            snap = _snapshot(state, v.run_id, prev)
        if began:
            return _with_parents(state, files, texts, [reg.with_checkpoint(f"modal://{j}") for j in began])
        v = None
    return {"files": files, "text": "\n".join(texts), "outside": None}


def judged_elsewhere(state: Path, v: Any, on: str,
                     seen: dict[str, Any] | None = None) -> tuple[str | None, str, set[str]]:
    """(why ``on``'s held-out rows cannot judge ``v`` at all, or None; a note to show with the verdict; the held-out
    rows that appear in what ``v`` learned from, ``trained_on``, which the gate leaves out of both sides). The
    measure is the build's and every eval fact's (``evals.datasets.leaked``). Weights from outside OpenTrain are
    checked against the training files declared when they were registered, or judged as on any dataset with the
    unknown said. Held-out rows are counted, never named. ``seen``: what ``trained_on`` found, when already read."""
    from opentrain.data.datasets import Datasets
    from opentrain.evals.datasets import leaked

    ds = Datasets(state)
    if not ds.exists(on):
        return f"there is no dataset {on!r}", "", set()
    if not ds.heldout_ids(on):
        return f"{on} has no held-out rows to judge by", "", set()
    seen = seen or trained_on(state, v)
    if seen is None:
        return (f"the training set behind {v.version} cannot be found, so {on}'s rows cannot be checked against it. "
                f"Train it again in this project (its data is then kept with the run), or give {v.dataset} held-out "
                f"rows of its own and judge it there", "", set())
    out = set(leaked(state, on, seen))
    notes = [f"{len(out)} of {on}'s {len(ds.heldout_ids(on))} held-out rows appear in what {v.version} learned "
             "from (its training data or a system prompt) and are left out of both sides"] if out else []
    if seen["outside"]:
        notes.append(f"{seen['outside']} was trained outside OpenTrain, so whether it saw {on}'s rows is not known here")
    elif seen.get("declared"):
        notes.append(f"{seen['declared']} was trained outside OpenTrain; {on}'s rows were checked against the "
                     "training files declared when it was registered")
    return None, "; ".join(notes), out


def gate_and_promote(state: Path, v: Any, baseline: str | None, *, where: str = "",
                     rule: Any = None, on: str | None = None) -> dict[str, Any] | None:
    """The dataset gate for version ``v``, the one rule the agent and the web app both promote by: it must beat
    the baseline (``baseline``, else what is live, else the best prompt-only version), and what is live whatever
    baseline was named. A trained version's comparison with the best prompt-only version is reported, not gated. Records the verdict and
    promotes a pass. None when there is nothing to compare with.

    ``on``: judge on another dataset's held-out rows (a separate evaluation set the person brought) instead of
    the training dataset's own, once ``judged_elsewhere`` finds them honest evidence: none of them in what ``v``
    learned from. Where the rows are stored is not what makes them held out; that they were never trained on is."""
    from opentrain.evals.datasets import Scan, decide
    from opentrain.evals.registry import Registry

    reg = Registry(state)
    cur = reg.current()
    judged = on or v.dataset
    caveat = ""
    # its own dataset was checked when its training set was built here; outside weights were built elsewhere
    seen = trained_on(state, v) if judged == v.dataset else None
    out: set[str] = set()
    if judged != v.dataset or (seen and (seen["outside"] or seen.get("declared") or seen.get("inherited"))) \
            or (seen is None and ((v.origin or {}).get("data") or _descends(state, v))):
        why, caveat, out = judged_elsewhere(state, v, judged, seen)
        if why:
            d = {"promote": False, "reasons": [why], "judged_on": judged}
            reg.record_gate(v.version, "rejected: " + why, d)
            return d
    scan = Scan(state, judged)
    live = cur.version if cur and cur.version != v.version else None
    bar = None if v.is_prompt else best_prompt_version(state, v.dataset, exclude=v.version, scan=scan, on=judged)
    base = baseline or live or bar
    if not base:
        return None
    d = decide(state, judged, v.version, base, rule=rule, scan=scan, exclude=out)
    if judged != v.dataset:
        d["judged_on"] = judged
    if caveat:
        d["caveat"] = caveat
    if live and live != base:  # a weaker baseline named by hand never lets a version past what is live
        b2 = decide(state, judged, v.version, live, rule=rule, scan=scan, exclude=out)
        d["live"] = {"version": live, "score": b2.get("baseline_score"), "beaten": b2["promote"]}
        if not b2["promote"]:
            d["promote"] = False
            d["reasons"] = [*d["reasons"], f"does not beat the live {live}: " + "; ".join(b2["reasons"])]
    if bar and bar != base:  # a fact for the agent: a trained model can be worth it at the prompt's score
        b2 = decide(state, judged, v.version, bar, rule=rule, scan=scan, exclude=out)
        d["prompt_bar"] = {"version": bar, "score": b2.get("baseline_score"), "beaten": b2["promote"]}
    reg.record_gate(v.version, "promoted" if d["promote"] else "rejected: " + "; ".join(d["reasons"]), d)
    if d["promote"]:
        reg.promote(v.version, f"beat {base} on {judged}: {d['candidate_score']} vs {d['baseline_score']}{where}")
    return d


def judging_set(state: Path, v: Any, on: str | None) -> tuple[str | None, str]:
    """Which dataset the gate judges ``v`` on, and a note when it was not said: the one asked for; else the
    training dataset when it has held-out rows; else the one other dataset ``v`` was evaluated on held-out (the
    person's own evaluation set), said so. Several such datasets, or none: the agent says which."""
    from opentrain.data.datasets import Datasets
    from opentrain.evals.datasets import latest, no_rows_said, with_heldout

    ds = Datasets(state)
    if on:  # checked here, so a typo is an answer to fix, not a rejection on the version's record
        if not ds.exists(on):
            raise ToolError(f"there is no dataset {on!r}" + (f"; have: {', '.join(ds.names())}" if ds.names() else ""))
        if not ds.heldout_ids(on):
            raise ToolError(no_rows_said(state, on, "heldout"))
        return on, ""
    if v.dataset and ds.exists(v.dataset) and ds.heldout_ids(v.dataset):
        return v.dataset, ""
    from opentrain.evals.general import is_general

    # the general check says what training cost, not whether the version does its task
    scored = [n for n, _ in with_heldout(state, v.dataset) if not is_general(n) and latest(state, n, v.version)]
    mine = f"{v.dataset} has no held-out rows" if v.dataset else f"{v.version} names no training dataset"
    if len(scored) == 1:
        return scored[0], (f"Judged on {scored[0]}: {mine}, and {scored[0]} is the one dataset {v.version} was "
                           "evaluated on held-out.")
    if scored:
        raise ToolError(f"{mine} and {v.version} was evaluated on several datasets that do "
                        f"({', '.join(scored)}): say which to judge by with on=<dataset>")
    if not v.dataset:
        raise ToolError(f"{mine} and has no held-out eval on any dataset yet (an eval recorded under another name "
                        "counts once that name is the version's: version_register scored_as=[...]); evaluate it, or "
                        "say which dataset to judge by with on=<dataset>")
    raise ToolError(no_rows_said(state, v.dataset, "heldout"))


def dataset_promote(ctx: ToolContext, version: str, baseline: str | None = None, on: str | None = None) -> Any:
    from opentrain.evals.registry import Registry, RegistryError

    reg = Registry(ctx.project.state)
    try:
        v = reg.get(version)
    except RegistryError as exc:
        raise ToolError(str(exc)) from None
    from opentrain import scope

    if scope.others_version(v):
        raise ToolError(f"{version} is another chat's model: only that chat, or the person on its page, decides on it")
    if not v.dataset and not v.origin:
        raise ToolError(f"{version} was not trained on a dataset, so this gate does not apply; a coding "
                        "version ships with version_propose")
    on, note = judging_set(ctx.project.state, v, on)
    d = gate_and_promote(ctx.project.state, v, baseline, rule=_tf(ctx).gate, on=on)
    if d is not None and note:
        d = {**d, "note": note}
    if d is None:
        raise ToolError("nothing is live to compare with: name a baseline model you evaluated on the same dataset "
                        "(for example the base model's endpoint or the engine model)")
    if not v.is_prompt:  # a fact beside the verdict, never part of it
        from opentrain.evals.general import of_version, said

        checked = of_version(ctx.project.state, v.version, [f"modal/{v.base_model}", prompt_model(_tf(ctx)) or ""])
        d = {**d, "general_ability": said(checked) if checked else f"not checked: `eval general version={v.version}` "
             "shows whether training on this task cost it general ability; tell the person either way"}
    for k in ("fixed", "regressed", "ungraded_for_candidate"):  # held-out rows are counted, never named
        if isinstance(d.get(k), list):
            d = {**d, k: len(d[k])}
    try:
        d["ledger"] = ledger_row(ctx, v, d["baseline"], (d.get("prompt_bar") or {}).get("version"))
    except Exception as exc:  # noqa: BLE001 - the gate's decision stands even if the ledger cannot be written
        d["ledger"] = f"not recorded: {exc}"
    return d


def design_credit(planned: dict[str, Any], method: str) -> str | None:
    """The designed recipe a scored run is credited to: only a run with the recipe's own method, and to the variant
    when the recipe was changed after it was designed (``recipe.vary``): each variant has its own score. The prompt
    rung's gain, or another method tried in the same chat, is not the designed recipe's result."""
    if not planned.get("design") or planned.get("method") != method:
        return None
    return planned.get("variant") or planned.get("design")


def design_of(project: Any, v: Any, job: dict[str, Any], method: str, sid: str | None) -> str | None:
    """The designed recipe a model version came from, whatever made it (a training job, a prompt, an import): the
    recipe its chat had when it was made (the job's start, else the version's creation), credited only when the
    version was made with that recipe's method."""
    from datetime import datetime

    from opentrain.recipes.recipe import training_at

    if job.get("smoke"):
        return None
    if "credit" in job:  # what the run actually trained with, compared with the design when it started
        return job["credit"]
    chat = job.get("session_id") or sid
    t = job.get("time") or {}
    when = t.get("started") or t.get("created")
    if when is None and getattr(v, "created_at", None):
        try:
            when = datetime.fromisoformat(v.created_at).timestamp()
        except ValueError:
            when = None
    if not chat or when is None or job.get("smoke"):  # a smoke run calibrates; it is not the recipe's result
        return None
    try:
        return design_credit(training_at(project, chat, float(when)), method)
    except Exception:  # noqa: BLE001 - no chat behind this version: nothing to credit
        return None


def ledger_row(ctx: ToolContext, v: Any, baseline: str, bar: str | None = None) -> dict[str, Any] | None:
    """Record how this version's recipe did: against the baseline it was gated on (and against the prompt bar)."""
    from opentrain.data.datasets import reference_of
    from opentrain.evals.datasets import latest
    from opentrain.kernel.tools.train import _chat_goal
    from opentrain.recipes.defaults import task_kind
    from opentrain.recipes.ledger import paired, recipe_of, record, trained_with

    state = ctx.project.state
    cand = latest(state, v.dataset, v.version)
    if cand is None:
        return None
    jobs = [j for j in ctx.project.store.find("job") if j.get("version") == v.version]
    job = jobs[-1] if jobs else {}
    t = job.get("time") or {}
    minutes = (v.serving or {}).get("minutes")
    if minutes is None and t.get("started") and t.get("ended"):
        minutes = round((t["ended"] - t["started"]) / 60, 1)
    cost = (v.serving or {}).get("cost_usd", job.get("cost_usd"))
    meta = _ds(ctx).meta(v.dataset)
    kind = task_kind(meta.get("grader"), [x for x in (reference_of(r) for r in _ds(ctx).rows(v.dataset)) if x])
    method = "prompt" if v.is_prompt else (job.get("method") or "sft")
    how = trained_with(state, v)
    # made outside OpenTrain's trainers (a custom recipe's own script, then imported): it can only be a custom recipe
    made_by = method if job or v.is_prompt else "custom"
    design = design_of(ctx.project, v, job, made_by, ctx.session_id)
    if job.get("recipe"):  # the recipe dataset_train chose, with its real values
        how["recipe"] = recipe_of({}, {**(how.get("recipe") or {}), **job["recipe"]})
    out = None
    for b in [baseline, bar] if bar else [baseline]:
        base = latest(state, v.dataset, b)
        if base is None:
            continue
        p = paired({r["id"]: r["score"] for r in cand["rows"] if r.get("score") is not None},  # errored: ungraded
                   {r["id"]: r["score"] for r in base["rows"] if r.get("score") is not None})
        row = record(state, {"version": v.version, "dataset": v.dataset, "goal": _chat_goal(ctx), "task_kind": kind,
                             "method": method + (f":{(v.serving or {}).get('how')}" if v.is_prompt else ""),
                             "base_model": v.base_model, **how, "baseline": b, **p,
                             "candidate_score": cand["summary"]["mean_score"],
                             "baseline_score": base["summary"]["mean_score"],
                             "cost_usd": cost, "minutes": minutes,
                             **({"skip_reason": job["skip_reason"]} if job.get("skip_reason") else {}),
                             "recipe_hash": v.recipe_hash or job.get("recipe_hash"),
                             **({"design": design} if design and b == baseline else {})})  # vs base only
        out = out or row
    return out


def tools() -> list[Tool]:
    from opentrain.kernel.tools.research import noting

    S = schema
    T = lambda *a, **k: Tool(*a, group="data", **k)  # noqa: E731
    obj = {"type": "object"}
    return [
        T("dataset_search", "Find public datasets for a use case on Hugging Face (dataset cards searched in full, "
          "and names) and Kaggle, both at once. One ranked list of candidates, each with its relevance, license "
          "('none declared' when the card names none), size, downloads, and for the best Hugging Face ones a sample "
          "row and its format match (prompt+answer imports as is; prompt only needs labels). Several phrasings in one call "
          "(queries: the task, the domain, benchmark names); filters narrow Hugging Face results by tag. "
          "source github (or all) also searches GitHub repositories that hold datasets: for data that lives with "
          "a paper's code or is on neither hub.",
          S({"query": {"type": "string"}, "queries": {"type": "array", "items": {"type": "string"},
                                                       "description": "up to 4 phrasings searched together"},
             "source": {"type": "string", "enum": ["both", "hf", "kaggle", "github", "all"]}, "limit": {"type": "integer"},
             "task": {"type": "string", "description": "a Hugging Face task category, e.g. text-generation, "
                      "question-answering, text-classification, summarization, translation"},
             "license": {"type": "string", "description": "e.g. mit, apache-2.0, cc-by-4.0"},
             "language": {"type": "string", "description": "e.g. en, fr"},
             "size": {"type": "string", "description": "a size category, e.g. 1K<n<10K, 10K<n<100K"},
             "author": {"type": "string", "description": "the owner, e.g. nebius"},
             "filetype": {"type": "string", "enum": list(KAGGLE_FILETYPES),
                          "description": "Kaggle only"}}),
          noting(dataset_search, "data"), title=lambda a: a.get("query") or ", ".join(a.get("queries") or [])),
        T("dataset_peek", "Look at a Hugging Face (hf=) or Kaggle (kaggle=) dataset before importing it, and search or "
          "filter its rows. kaggle=: license, size, description, tags and files. hf=: "
          "license, gated, the start of its card, "
          "configs and splits with row counts, columns, whether rows can be searched and filtered, three example "
          "rows and the common values of small categorical columns. query: search the rows' text; where: a filter "
          "such as \"resolved\"=1 AND \"lang\"='en' (column names in double quotes); each returns how many rows "
          "match and a few of them.",
          S({"hf": {"type": "string"}, "config": {"type": "string"}, "split": {"type": "string"},
             "query": {"type": "string"}, "where": {"type": "string"}, "stats": {"type": "boolean"},
             "kaggle": {"type": "string"}}),
          noting(dataset_peek), title=lambda a: a.get("hf") or a.get("kaggle") or "", verbatim=True),
        T("dataset_recipe", "OpenTrain's default settings for a dataset (rules of thumb, not measured on this data), with "
          "the cost on the Trainfile's trainer. It gives the task kind, the methods that can run on this data "
          "(prompt = GEPA on the base model's system prompt, no training; sft, opd = on-policy distillation, "
          "rl = GRPO, rejection = rejection sampling) and the settings for one method. dataset_train uses them for "
          "any setting the designed recipe and the call leave out.",
          S({"name": {"type": "string"}, "method": {"type": "string", "enum": ["prompt", "sft", "rejection", "opd", "rl"]},
             "epochs": {"type": "integer"}, "lora_rank": {"type": "integer"}, "learning_rate": {"type": "number"},
             "settings": {"type": "object", "description": "the same overrides you will pass to `run dataset`, "
                          "so the price matches the run"}},
            ["name"]), dataset_recipe),
        T("datasets", "Every dataset: rows (training, held out, labelled), how answers are graded, latest scores per "
          "model.", S(), datasets_list),
        T("dataset_show", "Training rows of a dataset (held-out rows are sealed). row_id: one row with its history "
          "(the reference it came with, who labelled it since and when).",
          S({"name": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"},
             "row_id": {"type": "string"}}, ["name"]),
          dataset_show, verbatim=True),
        T("data_sample", "A few rows spread across a dataset's training rows, or across this chat's training set "
          "when no name is given: what an example looks like, turns clipped. Held-out rows are sealed.",
          S({"name": {"type": "string"}, "n": {"type": "integer", "description": "rows, up to 12 (default 6)"}}),
          data_sample, verbatim=True),
        T("dataset_import", "Create or extend a dataset from a table here, at a URL, in s3:// or gs://, on Hugging Face "
          "or on Kaggle. Tables: CSV, TSV, JSON, JSONL, Parquet or Excel, gzipped or in an archive, with chat "
          "'messages' or prompt/completion-like columns; Kaggle also takes competitions/<name>. Rows are split "
          "train/held-out by the Trainfile.",
          S({"name": {"type": "string", "description": "lowercase, e.g. support-replies"},
             "path": {"type": "string", "description": "a file, folder or archive here, an https:// URL, or "
                                                       "s3:// / gs:// (your own aws or gcloud login)"},
             "hf": {"type": "string", "description": "e.g. openai/gsm8k"},
             "kaggle": {"type": "string", "description": "owner/name (uciml/sms-spam-collection-dataset), or "
                                                         "competitions/<name> once its rules are accepted"},
             "file": {"type": "string", "description": "which table in a folder, archive or Kaggle dataset (default: "
                                                       "the largest)"},
             "split": {"type": "string"}, "config": {"type": "string"},
             "limit": {"type": "integer", "description": "rows to take from a remote source (default 2,000, at "
                       "most 50,000; the result says when the source has more)"},
             "input_key": {"type": "string"}, "output_key": {"type": "string"},
             "input_template": {"type": "string", "description": "build the prompt from columns, e.g. "
                                "\"{question}\\n\\n{options_lettered}\" (a list/dict column as A. B. C. lines)"},
             "output_template": {"type": "string", "description": "build the answer, e.g. \"{answer_idx}\" or "
                                 "\"{cop_letter}\" (an index column as a letter)"},
             "heldout": {"type": "number", "description": "share of new rows sealed for evaluation (default: the "
                         "Trainfile's); 1 makes an eval-only dataset, e.g. a benchmark's test split"},
             "group_by": {"type": "array", "items": {"type": "string"}, "description": GROUP_BY},
             "description": {"type": "string"}, "system": {"type": "string"}}, ["name"]),
          dataset_import, permission=lambda a: [("import", a["path"])] if a.get("path") else [], changes_state=True),
        T("dataset_add", "Add rows you wrote or generated: objects with 'messages' (chat) or prompt and completion. "
          "Rows can come from the user's description, from documents, or from examples they paste.",
          S({"name": {"type": "string"}, "rows": {"type": "array", "items": obj},
             "description": {"type": "string"}, "system": {"type": "string"},
             "heldout": {"type": "number", "description": "share sealed for evaluation (default: the Trainfile's); "
                         "1 for evaluation rows you wrote first, 0 for training rows written after them"},
             "group_by": {"type": "array", "items": {"type": "string"}, "description": GROUP_BY},},
            ["name", "rows"]), dataset_add, changes_state=True),
        T("dataset_edit", "Change a dataset: its description, system prompt, grader, rows, reference answers, or how "
          "every model answers it in evals. grader: {type: exact|contains|regex|json|"
          "number|judge|command|python, rubric, pattern, model, command, path, threshold}; python: a .py file "
          "with reward(prompt, answer, reference) -> 0..1, which also runs inside RL; command: prints a 0-1 score, "
          "or set exit_code: true; a grader that passes an empty or wrong answer is refused. remove_ids: rows to "
          "remove; label: reference answers ({row_id: answer}); `inference` ({thinking: bool, max_tokens, decoding}): how "
          "every model answers this dataset in evals, the same for the base and each trained version; decoding is "
          "greedy, sampled (the model's own generation_config sampling, fixed seed; the default with thinking on) "
          "or {temperature, top_p, top_k, min_p, seed}. delete: true removes "
          "a dataset made by mistake (one with no held-out eval on record).",
          S({"name": {"type": "string"}, "description": {"type": "string"}, "system": {"type": "string"},
             "grader": obj, "remove_ids": {"type": "array", "items": {"type": "string"}}, "inference": obj,
             "delete": {"type": "boolean"}, "group_by": {"type": "array", "items": {"type": "string"}, "description": GROUP_BY},
             "label": {"type": "object", "additionalProperties": {"type": "string"}}}, ["name"]),
          dataset_edit, permission=lambda a: [], changes_state=True),
        T("dataset_label", "Background run: write reference answers for training rows with a teacher model (distillation). "
          "Each row keeps the reference it came with and records the teacher and when (dataset_show row_id=); the "
          "data recipe's teacher step keeps a teacher's answer only where the grader passes it. Costs model tokens.",
          S({"name": {"type": "string"}, "teacher": {"type": "string", "description": "provider/model"},
             "only_missing": {"type": "boolean"}, "limit": {"type": "integer"},
             "parallel": {"type": "integer", "description": "teacher calls at once (default 4)"}}, ["name"]),
          dataset_label, permission=lambda a: []),  # paid labelling is a plan step; its spend is checked inside
        T("dataset_generate", "Background run: a teacher model's calls at volume, for data the recipe's data steps say to "
          "generate. You write what it does (`instruction`, `template`): the method is the recipe's, from its sources. "
          "mode rows: one call per seed (any strings or objects, their keys named in `template` as {key}), or `calls` "
          "calls each shown a few training rows of `source` ({examples}); the reply's JSON rows {prompt, answer} or "
          "{messages} are added to `into`. mode answers: the teacher answers every training prompt of `source` into a "
          "new dataset `into`. Only training rows reach the teacher; new rows go to training (heldout 0) unless you "
          "set it; `into` takes the source's system prompt and grader when new. Calls run `parallel` at a time and a "
          "stopped run keeps what it made. `claude-code/*` is free on the person's login; an API teacher is a paid "
          "`teach` step. Generation at volume with an open model on GPUs is a script through `run command`, "
          "then `data import`.",
          S({"into": {"type": "string", "description": "the dataset the rows go into"},
             "instruction": {"type": "string", "description": "the teacher's system prompt: the method and what to "
                             "vary, from what you found works"},
             "mode": {"type": "string", "enum": ["rows", "answers"]},
             "teacher": {"type": "string", "description": "provider/model, e.g. claude-code/sonnet"},
             "source": {"type": "string", "description": "a dataset: example rows (rows) or prompts to answer (answers)"},
             "seeds": {"type": "array", "description": "one call per seed: strings or objects"},
             "template": {"type": "string", "description": "the user message per call; {seed}, {n}, {examples}, "
                          "{i} and a seed object's keys are filled in"},
             "calls": {"type": "integer"}, "per_call": {"type": "integer", "description": "rows asked per call (default 5)"},
             "shots": {"type": "integer", "description": "example rows shown per call (default 3)"},
             "limit": {"type": "integer", "description": "rows mode: rows wanted when no calls or seeds are given; "
                       "answers mode: prompts answered (default 500)"},
             "parallel": {"type": "integer"}, "max_tokens": {"type": "integer"},
             "heldout": {"type": "number", "description": "share sealed for evaluation (default 0: training rows)"},
             "description": {"type": "string"}, "system": {"type": "string"}}, ["into", "instruction"]),
          dataset_generate, permission=lambda a: [], changes_state=True),  # paid teachers are a plan step, checked inside
        T("dataset_eval", "In the background: run a model (provider/model, or a trained version like v3) on a dataset's held-out "
          "rows and grade every answer, at most 3 held-out evals per model and dataset. Held-out results are "
          "aggregate only (no row ids, no content). The gate uses each model's first full held-out eval. split=train is a quick look you may read: limit "
          "samples across the set, ids picks rows (e.g. a batch you just added), and evals eval_id= shows "
          "each answer. Score versions on the same tasks with the same settings, or the comparison means nothing; ungraded attempts (infrastructure) are not the model failing. "
          "An open model on Modal (modal/<id>, a version trained there or registered with ship register) answers "
          "every row in one batch on a Modal GPU (vLLM loaded once); batched=false sends rows to its server one "
          "request each instead. local/<hugging face id> is the untrained model on this machine; its server, and that of a "
          "version trained here, starts for the eval and stops after it. A server that stops answering fails the run at k/n rows instead of hanging. "
          "On a frozen test (`eval freeze`): split=practice (the default) returns each row's score and answer; "
          "split=final scores your pick (model, more in picks) and the base once, and that is the reported result. "
          "A model OpenTrain does not answer: predictions= a JSONL of {id, answer} (any JSON answer; a missing row "
          "counts wrong), or command= that reads $OPENTRAIN_INPUTS and writes $OPENTRAIN_PREDICTIONS (on final it "
          "runs sandboxed, offline, its output not shown; a model scored by a command on practice is scored the "
          "same way on final); model is then its name, untrained=true for a base. On a scorer test, model is "
          "handed to its scoring command (or command= is), data= any practice data.",
          S({"name": {"type": "string"}, "model": {"type": "string"}, "limit": {"type": "integer"},
             "split": {"type": "string", "enum": ["heldout", "train", "practice", "final"]},
             "ids": {"type": "array", "items": {"type": "string"}}, "batched": {"type": "boolean"},
             "predictions": {"type": "string", "description": "a JSONL file of {id, answer}"},
             "command": {"type": "string", "description": "writes predictions for the slice's inputs"},
             "base": {"type": "array", "items": {"type": "string"},
                      "description": "final: the base model(s) (default: the untrained ones scored on practice)"},
             "base_command": {"type": "string", "description": "final: a command that predicts as the base"},
             "picks": {"type": "array", "items": {"type": "string"},
                       "description": "final: more picks scored in the same single final (e.g. small vs accurate)"},
             "commands": {"type": "object", "description": "final: {pick or base name: its predict command}"},
             "data": {"type": "array", "items": {"type": "string"},
                      "description": "scorer test, practice: the data paths to score on (default its practice files)"},
             "untrained": {"type": "boolean", "description": "predictions: from an untrained model (base screen)"}},
            ["name", "model"]),
          dataset_eval, permission=lambda a: []),  # a paid held-out eval is a plan step; its spend is checked inside
        T("test_freeze", "Freeze a dataset's held-out rows and grader as the test before training: a setup check, a "
          "hash, a practice and a final slice. The check: references pass, empty and wrong answers fail. "
          "known: examples whose verdict you know ({answer, expect: right|wrong, prompt or row_id, reference}), "
          "needed when rows have no reference; a grader you or a model wrote is fine once it passes. After the "
          "freeze the test does not change: a new test is a new dataset frozen with replaces=<test id>, recorded "
          "on both. Training with no frozen test is allowed; its scores show as UNVERIFIED in the report. Any "
          "metric that is not a per-row answer: scorer={command, files, metric, higher_is_better, unit?, code?, practice_files?} "
          "freezes a scoring command, its data (hashed) and the metric's name, direction and unit (what the value is "
          "counted in: fraction, percent, seconds; shown with every score, and needed for the person's checks to be compared); code: the scoring script and modules it imports when the command does not name them as files (`python -m score`); it gets $OPENTRAIN_DATA, $OPENTRAIN_SLICE and the candidate ($OPENTRAIN_CANDIDATE, "
          "$OPENTRAIN_CANDIDATE_COMMAND or {candidate}) and prints, last, {\"metric\", \"value\", "
          "\"higher_is_better\"} (optional items: {id: score}); a run printing another metric or direction is "
          "recorded as not comparable.",
          S({"name": {"type": "string"}, "final_share": {"type": "number", "description": "share of test rows for "
                                                                                           "the final (default 0.5)"},
             "known": {"type": "array", "items": obj}, "replaces": {"type": "string"},
             "scorer": {"type": "object", "description": "a scorer test: {command, files (the final's data), "
                        "metric, higher_is_better, unit, code, practice_files}"}}, ["name"]),
          test_freeze, changes_state=True),
        T("tests_show", "Frozen tests, each with its base screen; with name, the test and its practice rows to read "
          "(final rows are never shown).",
          S({"name": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}}), tests_show,
          verbatim=True),
        T("evals", "Past evals (a dataset's, or one eval's per-row scores and answers on split=train; a held-out "
          "eval shows its summary only).",
          S({"dataset": {"type": "string"}, "eval_id": {"type": "string"}}), evals_list, verbatim=True),
        T("data_check", "Background run: a separate model call samples rows of a training set (a dataset, or a JSONL file "
          "of yours) and judges whether each answer or label is correct for its input. The result is recorded "
          "and shown in the report; it decides nothing.",
          S({"name": {"type": "string"}, "path": {"type": "string"},
             "n": {"type": "integer", "description": "rows sampled (default 20, at most 200)"},
             "model": {"type": "string", "description": "the checker (default: the chat's judge model)"}}),
          data_check, permission=lambda a: []),
        T("dataset_grade", "Grade an answer you give with the dataset's grader, against a training row "
          "(row_id) or a prompt and reference.",
          S({"name": {"type": "string"}, "answer": {"type": "string"}, "row_id": {"type": "string"},
             "prompt": {"type": "string"}, "reference": {"type": "string"}}, ["name", "answer"]), dataset_grade),
        T("model_try", "Ask one model one prompt and see its answer (a version like v3, or provider/model).",
          S({"model": {"type": "string"}, "prompt": {"type": "string"}, "system": {"type": "string"}},
            ["model", "prompt"]), model_try, verbatim=True),
        T("dataset_train", "Train the Trainfile's base model on a dataset's training rows with one method (prompt, sft, "
          "rejection, opd, rl; default: the designed recipe's method). It runs on the Trainfile's trainer with the recipe's settings. "
          "prompt trains nothing: GEPA rewrites the system prompt on training rows (settings: model, "
          "reflection_model, budget in metric calls (0: no GEPA, measure settings.system as written), minibatch, system = "
          "the seed) and registers a prompt version. "
          "`settings` overrides the method's own (steps, samples, rounds, teacher, max_new_tokens...); init_from (a "
          "version, v3) goes on from that version's adapter, on the same base model, instead of the base (Modal). The training "
          "set is built through this run's data recipe (recipe set data={recipe}; default: the clean preset) and the "
          "result says what each step dropped and the recipe's hash. Checks held-out contamination, then asks before uploading and spending. Before it: the pre-flight is in the plan step (model, data and split, input length, metric, where it runs, minutes with the cold start, cost) and nothing on it is a guess. "
          "`run ladder` runs several methods.",
          S({"name": {"type": "string"}, "method": {"type": "string", "enum": ["prompt", "sft", "rejection", "opd", "rl"]},
             "epochs": {"type": "integer"}, "lora_rank": {"type": "integer"}, "learning_rate": {"type": "number"},
             "settings": obj, "smoke": {"type": "boolean", "description": "about 5 steps on the same GPU, batch "
                                        "and sequence length"}},
            ["name"]), dataset_train, permission=lambda a: []),
        T("prompt_version", "A version that is a model with a hand-written system prompt (system), or a file such as "
          "the repo's CLAUDE.md (path), as a baseline. model: a target (modal/<base>), "
          "'base' (the coding base model) or a version. Scored, gated and served like any version; spends nothing.",
          S({"model": {"type": "string"}, "system": {"type": "string"}, "path": {"type": "string"},
             "dataset": {"type": "string"}}, ["model"]), prompt_version,
          permission=lambda a: [("read", a["path"])] if a.get("path") else [], changes_state=True),
        T("dataset_promote", "The gate for a version trained on a dataset, which decides whether it ships. It must beat the baseline (what is live, or "
          "the model you name) on the same held-out rows, with no regressions unless the Trainfile allows them; the "
          "result also gives how it compares with the best prompt version. Records the run in the recipe ledger. on: judge "
          "on another dataset's held-out rows (your own evaluation set) when they share nothing with what the "
          "version was trained on; by default the training dataset's own, or the one other you evaluated it on. "
          "Held-out rows of a dataset and sealed rows never train; if rows you held out yourself to choose the recipe "
          "went back into training, the report says which.",
          S({"version": {"type": "string"}, "baseline": {"type": "string"}, "on": {"type": "string"}}, ["version"]),
          dataset_promote,
          permission=lambda a: [("promote", a["version"])], changes_state=True),
    ]

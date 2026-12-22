"""`eval pick`: score several versions on the same practice rows, average the ones the agent names, and compare them.
`eval general`: the base model and a version on public questions, before and after training (``evals.general``).

Each is one job under one plan step (kind ``eval``) that starts the ordinary evals (``dataset_eval``: their checks and
records). They report; the agent picks and the gate stays ``ship promote``.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import fields
from typing import Any

from opentrain.kernel.jobs import UNDER, JobCancelled, JobContext
from opentrain.kernel.tool import Tool, ToolContext, ToolError, ToolResult, schema
from opentrain.kernel.tools.ladder import _Climb, _Rung

MOST = 8
"""The most versions one pick scores."""


class _Evals(_Climb):
    """Evals started from one job, under its approval (the ladder's way: ``wait``, ``spent``)."""

    other_usd = 0.0
    """What the job itself spent besides its evals (a container that averages adapters)."""

    def spent(self) -> float:
        return round(super().spent() + self.other_usd, 4)

    def start(self, job: JobContext) -> None:
        self.job = job
        UNDER.set(job.job_id)

    def score(self, dataset: str, model: str, split: str) -> dict[str, Any]:
        from opentrain.evals.datasets import get
        from opentrain.kernel.tools.data import dataset_eval

        done = self.wait(dataset_eval(self.ctx, dataset, model, split=split).metadata["job_id"])
        self.job.cost(self.spent(), "evals")
        return {**get(self.ctx.project.state, done["result"]["eval"]), "overlap": done["result"].get("overlap")}


def _evals(ctx: ToolContext) -> _Evals:
    return _Evals(_Rung(**{f.name: getattr(ctx, f.name) for f in fields(ctx)}), getattr(ctx, "loop", None))


def _trained(ctx: ToolContext, version: str) -> Any:
    from opentrain.evals.registry import Registry, RegistryError

    try:
        return Registry(ctx.project.state).get(version)
    except RegistryError as exc:
        raise ToolError(str(exc)) from None


def _can_average(vs: list[Any]) -> None:
    """Refuse what cannot be averaged: other weights than LoRA adapters on the volume, on one base model."""
    if len(vs) < 2:
        raise ToolError("average names at least two versions")
    if odd := [v.version for v in vs if v.is_prompt or not (v.checkpoint or "").startswith("modal://")]:
        raise ToolError(f"{', '.join(odd)}: only LoRA adapters trained on Modal can be averaged")
    if len({v.base_model for v in vs}) > 1:
        raise ToolError("only versions of one base model can be averaged: "
                        + ", ".join(f"{v.version} is on {v.base_model}" for v in vs))
    if len({(v.serving or {}).get("thinking") for v in vs}) > 1:
        raise ToolError("these versions were trained with different thinking settings, so their average has none")
    if len({(v.serving or {}).get("trained_system") for v in vs}) > 1:
        raise ToolError("these versions were trained under different system prompts, so their average has none")


def _average(ctx: ToolContext, vs: list[Any], dataset: str, job: JobContext, runs: _Evals) -> tuple[Any, float]:
    """``(version, lost)``: the average of ``vs`` registered as a version, its lineage every one of theirs; and the
    share of it that fitting the server's largest rank cut away."""
    from opentrain.evals.registry import Registry
    from opentrain.recipes.backends import modal_backend

    reg, checkpoints = Registry(ctx.project.state), sorted(v.checkpoint for v in vs)
    have = next((v for v in reg.versions() if (v.origin or {}).get("kind") == "average"
                 and v.origin.get("checkpoints") == checkpoints), None)
    if have is not None:
        return have, float(have.origin.get("lost") or 0.0)
    name = f"avg-{job.job_id}"
    t0 = time.time()
    try:
        made = modal_backend.average_adapters([c.removeprefix("modal://") for c in checkpoints], name)
    finally:
        runs.other_usd += (time.time() - t0) * modal_backend.AVERAGE_RATE
        job.cost(runs.spent(), "evals")
    serving = {k: x for k, x in (vs[0].serving or {}).items() if k in ("thinking", "trained_system")}
    v = reg.add(run_id=None, base_model=vs[0].base_model, backend="modal", checkpoint=f"modal://{name}",
                serving={**serving, "lora_rank": made["rank"]}, dataset=dataset, session_id=ctx.session_id,
                origin={"kind": "average", "source": "average of " + ", ".join(v.version for v in vs),
                        "of": [v.version for v in vs], "checkpoints": checkpoints, "lost": made["lost"]})
    return v, float(made["lost"])


def _means(rec: dict[str, Any]) -> dict[str, float]:
    return {r["id"]: float(r["score"]) for r in rec["rows"] if r.get("score") is not None}


def versions_pick(ctx: ToolContext, name: str, versions: list[str], average: list[str] | None = None) -> ToolResult:
    from opentrain.evals import frozen
    from opentrain.kernel.tools import data as D
    from opentrain.kernel.tools.train import _plan_link

    state = ctx.project.state
    chosen = list(dict.fromkeys(str(v).strip() for v in versions or [] if str(v).strip()))
    to_average = [_trained(ctx, v) for v in dict.fromkeys(average or [])]
    if to_average:
        _can_average(to_average)
        if ctx.project.session(ctx.session_id or "") and (ctx.project.session(ctx.session_id) or {}).get("parent_id"):
            raise ToolError("a subagent scores versions; making a new one is the chat's own agent's to do")
    chosen += [v.version for v in to_average if v.version not in chosen]
    if not chosen or len(chosen) + bool(to_average) < 2:
        raise ToolError("name at least two versions to compare")
    if len(chosen) > MOST:
        raise ToolError(f"at most {MOST} versions in one pick")
    test = frozen.test_of(state, name)
    if not test or test.get("kind") == frozen.SCORER:
        raise ToolError(f"picking needs rows no version trained on that are not the ones the result is reported on: "
                        f"`eval freeze name={name}` splits its held-out rows into a practice slice (picks read it) and "
                        "a final slice (scored once)" + ("; this test is a scoring command, so score each version "
                                                         "with `eval dataset split=practice`" if test else ""))
    meta = D._err(D._ds(ctx).meta)(name)
    mt = int((meta.get("inference") or {}).get("max_tokens") or 2048)
    n, usd = len(test["practice"]), 0.0
    for v in [*chosen, *chosen[:1 if to_average else 0]]:  # the average costs what a version does
        D._model_ok(ctx, v)
        usd = D._plus(usd, D.usd_estimate(state, v, n, mt, gpus=D._tf(ctx).serve_gpus))
    what = f"{len(chosen)} versions" + (f" and the average of {len(to_average)}" if to_average else "")
    step = D._paid_step(ctx, "eval", usd, f"{what} answer {n} practice rows of {name}, graded", about="version")
    runs = _evals(ctx)

    def work(job: JobContext) -> dict[str, Any]:
        from opentrain.recipes.ledger import paired

        runs.start(job)
        table: list[dict[str, Any]] = []
        scores: dict[str, dict[str, float]] = {}
        note = {}

        def one(v: str) -> None:
            try:
                rec = runs.score(name, v, "practice")
            except RuntimeError as exc:  # one that cannot be scored is a line in the table
                table.append({"version": v, "error": str(exc)[:300]})
                return
            scores[v] = _means(rec)
            table.append({"version": v, "mean": rec["summary"]["mean_score"], "eval": rec["id"],
                          **({"overlap": rec["overlap"]} if rec.get("overlap") else {})})

        for i, v in enumerate(chosen):
            job.progress(i / (len(chosen) + 1), f"scoring {v}")
            one(v)
        if to_average:
            job.progress(len(chosen) / (len(chosen) + 1), "averaging " + ", ".join(v.version for v in to_average))
            try:
                made, lost = _average(ctx, to_average, name, job, runs)
                note = {"average": made.version, "of": [v.version for v in to_average], "lost": lost}
                one(made.version)
            except JobCancelled:  # the person, or their spend limit: it ends stopped, not done
                raise
            except Exception as exc:  # noqa: BLE001 - the scores already paid for are the result either way
                note = {**note, "average_failed": (str(exc) or type(exc).__name__)[:300]}
        ranked = sorted(scores, key=lambda v: -(sum(scores[v].values()) / max(len(scores[v]), 1)))
        for row in table:
            if ranked and row["version"] in scores and row["version"] != ranked[0]:
                p = paired(scores[ranked[0]], scores[row["version"]], chance=0.025)
                row["behind_top"] = {k: p[k] for k in ("delta", "ci", "rows")}
        table.sort(key=lambda r: ranked.index(r["version"]) if r["version"] in ranked else len(ranked))
        if not scores:
            raise RuntimeError("no version could be scored: " + "; ".join(r.get("error", "") for r in table))
        return {"dataset": name, "split": "practice", "rows": n, "top": ranked[0], "versions": table, **note,
                "cost_usd": runs.spent()}

    job = ctx.project.services["jobs"].start_local(ctx.session_id, "eval", f"compare {what} on {name}", work,
                                                   summarize=_pick_said)
    ctx.project.store.update("job", job["id"], {"dataset": name, "split": "practice", "versions": chosen})
    _plan_link(ctx, step, job)
    return ToolResult(f"Started job {job['id']}: {what} on the practice rows of {name}. You are woken once, with them "
                      "side by side.", title=f"compare {what}", metadata={"job_id": job["id"]})


def _pick_said(r: dict[str, Any]) -> str:
    from opentrain.evals.overlap import said

    lines = []
    for x in r["versions"]:
        if x.get("error"):
            lines.append(f"{x['version']}: not scored ({x['error']})")
            continue
        b = x.get("behind_top")
        lines.append(f"{x['version']}: mean {x['mean']:.3f}"
                     + (f" (average of {', '.join(r['of'])})" if x["version"] == r.get("average") else "")
                     + (f"; {r['top']} is ahead by {b['delta']:+.3f} [{b['ci'][0]:+.3f}, {b['ci'][1]:+.3f}] on "
                        f"{b['rows']} rows: " + ("beyond noise" if b["ci"][0] > 0 else "within noise") if b else "")
                     + said(x.get("overlap")))
    if r.get("average_failed"):
        lines.append(f"the average was not made and scored: {r['average_failed']}")
    if r.get("lost"):
        lines.append(f"{r['average']} is cut to the largest rank the server loads, which dropped {100 * r['lost']:.1f}% "
                     "of the average")
    return (f"Versions on the {r['rows']} practice rows of {r['dataset']}, best first (${r['cost_usd']:.2f}):\n"
            + "\n".join(lines) + "\nThe best of several reads a little high on the rows it was picked on: "
            f"`eval dataset name={r['dataset']} split=final` scores your pick on rows no pick has seen.")


async def general_check(ctx: ToolContext, version: str) -> ToolResult:
    from opentrain.evals import general as G
    from opentrain.evals.datasets import latest
    from opentrain.kernel.tools import data as D
    from opentrain.kernel.tools.train import _plan_link
    from opentrain.recipes.models import thinking_for

    if (ctx.project.session(ctx.session_id) or {}).get("parent_id"):
        raise ToolError("the general check runs held-out evals, which are the chat's own agent's to run")
    state, v = ctx.project.state, _trained(ctx, version)
    if v.is_prompt:
        raise ToolError(f"{version} is a prompt on an unchanged model: no training could have cost it anything")
    base = f"modal/{v.base_model}" if v.backend == "modal" else D.prompt_model(D._tf(ctx))
    if not base:
        raise ToolError(f"the base model {v.base_model} cannot be asked here, so there is no before to compare with")
    D._model_ok(ctx, base)
    D._model_ok(ctx, v.version)
    try:
        name = await asyncio.to_thread(G.ensure, state, thinking_for(v.base_model, (v.serving or {}).get("thinking")))
    except Exception as exc:  # noqa: BLE001 - the network or the source, said as it is
        raise ToolError(f"the general check's questions could not be fetched from Hugging Face: {exc}") from None
    todo = [m for m in (base, v.version) if latest(state, name, m) is None]
    if not todo:
        return ToolResult(G.said(G.compared(state, name, v.version, base)), title="general ability")
    ds = D._ds(ctx)
    n, usd = len(ds.heldout_ids(name)), 0.0
    for m in todo:
        usd = D._plus(usd, D.usd_estimate(state, m, n, int(ds.meta(name)["inference"]["max_tokens"]),
                                          gpus=D._tf(ctx).serve_gpus))
    ctx.loop = getattr(ctx, "loop", None) or asyncio.get_running_loop()
    step = await asyncio.to_thread(D._paid_step, ctx, "eval", usd, f"{' and '.join(todo)} answer {n} general questions",
                                   "version")
    runs = _evals(ctx)

    def work(job: JobContext) -> dict[str, Any]:
        runs.start(job)
        overlap = None
        for i, m in enumerate(todo):
            job.progress(i / len(todo), f"{m} on general questions")
            overlap = runs.score(name, m, "heldout").get("overlap") or overlap
        found = G.compared(state, name, v.version, base)
        if found is None:
            raise RuntimeError("no general question was graded for both models")
        return {**found, **({"overlap": overlap} if overlap else {}), "cost_usd": runs.spent()}

    def summary(r: dict[str, Any]) -> str:
        from opentrain.evals.overlap import said

        return G.said(r) + said(r.get("overlap")) + f" ${r['cost_usd']:.2f}."

    job = ctx.project.services["jobs"].start_local(ctx.session_id, "eval", f"general ability of {v.version}", work,
                                                   summarize=summary)
    ctx.project.store.update("job", job["id"], {"dataset": name, "split": "heldout", "general": v.version})
    _plan_link(ctx, step, job)
    return ToolResult(f"Started job {job['id']}: {' and '.join(todo)} on {n} general questions (MMLU knowledge, IFEval "
                      "instruction following). You are woken once, with before and after.",
                      title=f"general ability of {v.version}", metadata={"job_id": job["id"]})


def tools() -> list[Tool]:
    names = {"type": "array", "items": {"type": "string"}}
    return [
        Tool("versions_pick", "Job: score several versions on a frozen test's practice slice, side by side. "
             "average: versions whose LoRA adapters are averaged into a new version (their mean effect on the weights, "
             "not of the A and B matrices), scored with the rest; often steadier than any one of them, for no "
             "training. Each is compared with the best on the same rows, with a 95% interval. Nothing is chosen or "
             "shipped for you. Needs an approved plan step of kind eval.",
             schema({"name": {"type": "string", "description": "the dataset, frozen with eval freeze"},
                     "versions": {**names, "description": "e.g. [v2, v3, v5]"},
                     "average": {**names, "description": "versions to average into a new one: Modal LoRA adapters on "
                                 "one base model"}}, ["name", "versions"]),
             versions_pick, permission=lambda a: [], group="data"),
        Tool("general_check", "Job: did training cost general ability? The base and a version on 300 public questions. "
             "150 of MMLU (knowledge) and 150 of IFEval (following instructions, graded by the rules each prompt "
             "states), the same rows and settings for both, never trained on. Reports the change per skill with a 95% "
             "interval. The base is scored once per project. A fact to weigh before shipping, never a gate. Needs an "
             "approved plan step of kind eval.",
             schema({"version": {"type": "string", "description": "a trained version, e.g. v3"}}, ["version"]),
             general_check, permission=lambda a: [], group="data")]

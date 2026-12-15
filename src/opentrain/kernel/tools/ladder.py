"""`run ladder`: climb the rungs the agent planned on a dataset, in its order, measured on a dev slice.

One plan step (kind ``ladder``), approved once with its estimate as the cap for every rung. The ladder is a job
that starts each rung as the ordinary job it would be on its own (``prompt_version``, ``prompt_optimize``,
``dataset_train``, ``dataset_eval``: their budget holds, checks and records), scores it on the dev slice and
decides with the rules in ``opentrain.recipes.ladder``. The chat is woken once per rung with the table, not
once per job; only the winner is scored on the held-out rows, and the gate stays ``ship promote``.
"""

from __future__ import annotations

import asyncio
import contextvars
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from typing import Any

from opentrain.kernel.jobs import TERMINAL, UNDER, JobCancelled, JobContext
from opentrain.kernel.tool import Tool, ToolContext, ToolError, ToolResult, schema

POLL = 1.0
"""Seconds between looks at a running rung's job."""


@dataclass
class _Rung(ToolContext):
    """The chat's context for a rung the ladder starts: the ladder's one approval covers the rung's asks, and its
    plan step covers the rung's job."""

    under_ladder = True

    async def ask(self, *args: Any, **kwargs: Any) -> None:
        return None


class _Capped(Exception):
    """The ladder's spend reached its cap while a rung ran: that rung was stopped."""


def _estimates(ctx: ToolContext, name: str, climb: list[str], pm: str, gepa: dict[str, Any],
               settings: dict[str, Any], dev: int) -> dict[str, float | None]:
    """Each rung's price: its job and its dev eval. None when a training rung cannot be priced here."""
    from opentrain.kernel.tools import data as D
    from opentrain.recipes.prompt_opt import estimate

    mt = int((D._ds(ctx).meta(name).get("inference") or {}).get("max_tokens") or 2048)
    usd = D.usd_estimate(ctx.project.state, pm, dev, mt)
    ev = None if usd is None else round(usd, 2)
    out: dict[str, float | None] = {"base": ev}
    for rung in climb:
        if rung == "prompt":
            out[rung] = ev
        elif rung == "gepa":
            x = {**D.recipe_for(ctx, name, "prompt", gepa)["extra"], **gepa}
            out[rung] = D._plus(estimate(int(x["budget"]), int(x["minibatch"]), x["model"],
                                         x["reflection_model"])["usd"], ev)
        else:
            r = D.recipe_for(ctx, name, rung)
            r = {**r, **_train_args(settings.get(rung)), "extra": {**r["extra"], **_train_settings(settings.get(rung))}}
            out[rung] = D._plus(D.recipe_cost(ctx, name, r).get("usd"), ev)
    return out


TRAIN_ARGS = ("epochs", "lora_rank", "learning_rate")


def _train_args(s: dict[str, Any] | None) -> dict[str, Any]:
    return {k: v for k, v in (s or {}).items() if k in TRAIN_ARGS}


def _train_settings(s: dict[str, Any] | None) -> dict[str, Any]:
    return {k: v for k, v in (s or {}).items() if k not in TRAIN_ARGS}


def _cap(ctx: ToolContext, max_usd: float | None) -> tuple[float, dict[str, Any] | None, dict[str, Any]]:
    """(the cap, the plan's ladder step it comes from, the plan): the approved step's estimate, or less."""
    from opentrain.kernel.plan import show

    shown = show(ctx.project, ctx.session_id) or {}
    ladders = [s for s in shown.get("steps", []) if s["kind"] == "ladder" and not s.get("skipped")]
    step = next((s for s in ladders if not s.get("job_id")), ladders[-1] if ladders else None)
    caps = [c for c in (max_usd, (step or {}).get("estimate_usd")) if c]
    return (min(float(c) for c in caps) if caps else 0.0), step, shown


ON_NO_GAIN = ("stop", "continue")


async def dataset_ladder(ctx: ToolContext, name: str, rungs: list[str] | None = None, why: str = "",
                         model: str | None = None, system: str | None = None, goal: float | None = None,
                         max_usd: float | None = None, dev_rows: int | None = None,
                         settings: dict[str, Any] | None = None, skip_reason: str | None = None,
                         on_no_gain: str = "stop") -> ToolResult:
    from opentrain.kernel.budget import budget_left
    from opentrain.kernel.tools import data as D
    from opentrain.kernel.tools.train import _plan_link, _plan_step
    from opentrain.recipes import ladder as L
    from opentrain.recipes.prompt_opt import SEED

    # what would fail anyway is said before any spend: a recipe that runs its own script, data not imported yet
    D.refuse_custom(D.chat_training(ctx), None, name)
    D.refuse_unimported(ctx, name)
    tf = D._tf(ctx)
    pm = model or D.prompt_model(tf)
    if not pm:
        raise ToolError(f"the ladder starts from the base model with a prompt, so it needs the base callable for "
                        f"inference: pass model (e.g. modal/{tf.base_model}); trainer {tf.trainer} does not serve it")
    D._model_ok(ctx, pm)
    settings = dict(settings or {})
    if bad := [k for k in settings if k not in L.ORDER]:
        raise ToolError(f"settings is per rung ({', '.join(L.ORDER)}): {', '.join(bad)} is not one")
    rows = D._err(D._ds(ctx).rows)(name)
    plan = D.recipe_for(ctx, name, "sft", {"model": pm})["plan"]
    try:
        climb = L.rungs(plan, rungs)
        dev = L.dev_slice([r["id"] for r in rows], dev_rows)
    except L.LadderError as exc:
        raise ToolError(str(exc)) from None
    if not (why or "").strip():
        raise ToolError(f"say why these rungs ({', '.join(climb)}) suit {name}, its base model and the budget: it is "
                        "recorded with the climb and shown to the person")
    training = [r for r in climb if r not in L.PROMPT]
    for rung in training:  # a rung that would teach the model to skip its thinking: the agent chooses first
        D.refuse_thinking_conflict(D.recipe_for(ctx, name, rung))
    if training:  # the first training rung needs its cheaper rungs, here or scored before
        t = D.chat_training(ctx)
        if not (skip_reason or "").strip() and t.get("design") and t.get("method") == training[0]:
            skip_reason = f"the designed recipe {t.get('variant') or t['design']} starts at {training[0]}"
        covered = set(climb) | ({"prompt"} if set(L.PROMPT) & set(climb) else set())
        D.refuse_untried(ctx, name, training[0], [m for m in plan if m not in covered], skip_reason)
    hand = (system or SEED).strip()
    gepa = {"model": pm, "system": hand, **(settings.get("gepa") or {})}
    ests = await asyncio.to_thread(_estimates, ctx, name, climb, pm, gepa, settings, len(dev))
    cap, planned, shown = _cap(ctx, max_usd)
    total = sum(v or 0.0 for v in ests.values())
    priced = ", ".join(f"{k} ${v:.2f}" if v is not None else f"{k} not priced" for k, v in ests.items())
    if planned is not None and cap <= 0:
        raise ToolError(f"the plan's ladder step has no estimate, and it is the ladder's cap. Set it (`plan set`) to "
                        f"what the rungs cost ({priced}; ${total:.2f} in all) and ask the person to approve it")
    step = _plan_step(ctx, "ladder")
    cap = cap or float(max_usd or total)
    goal = goal if goal is not None else L.goal_from((shown.get("brief") or {}).get("done"))
    if training and tf.trainer not in ("local", "fake"):
        await ctx.ask("upload", [tf.trainer], metadata={"what": f"training rows of {name}", "trainer": tf.trainer},
                      always=[tf.trainer])
    await ctx.ask("spend", [f"up to ${cap:.2f} on a recipe ladder on {name}"],
                  metadata={"usd": cap, "rungs": ests, "dataset": name}, always=[])
    if training:
        await ctx.ask("job.start", [tf.trainer], metadata={"base_model": tf.base_model})

    climber = _Climb(_Rung(**{**{f.name: getattr(ctx, f.name) for f in fields(ctx)}, "abort": asyncio.Event()}),
                     asyncio.get_running_loop(), name=name, pm=pm, hand=hand, gepa=gepa, climb=climb, dev=dev,
                     ests=ests, cap=cap, goal=goal, settings=settings, skip_reason=skip_reason,
                     on_no_gain=on_no_gain,
                     kind=D.recipe_for(ctx, name, "sft")["kind"], left=lambda: budget_left(ctx.project, ctx.session_id))
    job = ctx.project.services["jobs"].start_local(ctx.session_id, "ladder", f"recipe ladder on {name}", climber.run,
                                                   summarize=climber.summary)
    ctx.project.store.update("job", job["id"], {"dataset": name, "method": "ladder", "dev_ids": dev, "cap_usd": cap,
                                                "goal": goal, "estimates": ests, "planned": climb, "why": why.strip(),
                                                "on_no_gain": on_no_gain})
    _plan_link(ctx, step, job)
    return ToolResult(
        f"Started job {job['id']}: the recipe ladder on {name}, rungs {', '.join(climb)} (estimates: {priced}), cap "
        f"${cap:.2f}, goal {goal if goal is not None else 'none'}, "
        f"{'stopping at' if on_no_gain == 'stop' else 'going on past'} a training rung that adds nothing, dev slice of "
        f"{len(dev)} training rows kept out of every rung's training"
        + ("" if dev_rows else f" (the default size, a quarter of the rows within {L.DEV_ROWS[0]}-{L.DEV_ROWS[1]}: "
           "pass dev_rows to size it yourself)")
        + ". You are woken once per rung with the table; "
        "the ladder starts each rung itself, so start none of them yourself. End your turn.",
        title=f"ladder on {name}", metadata={"job_id": job["id"]})


class _Climb:
    """One climb of the ladder, run in its job's thread."""

    def __init__(self, ctx: _Rung, loop: asyncio.AbstractEventLoop, **kw: Any):
        self.ctx, self.loop = ctx, loop
        self.__dict__.update(kw)
        self.jobs = ctx.project.services["jobs"]
        self.rows: list[dict[str, Any]] = []
        self.job: JobContext | None = None

    # ------------------------------------------------------------------ running rungs

    def spent(self) -> float:
        lid = self.job.job_id if self.job else None
        return round(sum(float(j.get("cost_usd") or 0.0) for j in self.ctx.project.store.find("job")
                         if lid and j.get("under") == lid), 4)

    def room(self) -> float:
        """What the next rung may spend: the cap less what the ladder spent, and never more than the budget left."""
        return max(0.0, min(self.cap - self.spent(), self.left()))

    def call(self, make: Any) -> Any:
        """Run a rung's async operation on the server's loop, its jobs marked as the ladder's."""
        lid = self.job.job_id

        async def go() -> Any:
            UNDER.set(lid)
            return await make()

        return asyncio.run_coroutine_threadsafe(go(), self.loop).result()

    def wait(self, jid: str) -> dict[str, Any]:
        while True:
            j = self.jobs.get(jid)
            if j["state"] in TERMINAL:
                break
            if self.job.cancel_event.is_set():
                self.jobs.cancel(jid)
                raise JobCancelled()
            if self.spent() > self.cap:
                self.jobs.cancel(jid)
                raise _Capped(f"the ladder reached its ${self.cap:.2f} cap while this rung ran; it was stopped")
            time.sleep(POLL)
        if j["state"] != "succeeded":
            raise RuntimeError(f"job {jid} {j['state']}: {(j.get('error') or '')[:300]}")
        return j

    def rung(self, rung: str) -> dict[str, Any]:
        """Run one rung to its dev score: {rung, version, scores, cost_usd, minutes} or {..., error}."""
        from opentrain.evals.datasets import get
        from opentrain.kernel.tools import data as D

        t0, ids = time.time(), []
        row: dict[str, Any] = {"rung": rung}
        try:
            if rung == "base":
                v = self.pm
            elif rung == "prompt":
                v = D.prompt_version(self.ctx, self.pm, system=self.hand, dataset=self.name)["version"]
            else:
                s = self.settings.get(rung) or {}
                if rung == "gepa":
                    res = self.call(lambda: D.prompt_optimize(self.ctx, self.name, {**self.gepa, "max_usd": self.room()},
                                                              exclude=self.dev))
                else:
                    res = self.call(lambda: D.dataset_train(self.ctx, self.name, method=rung,
                                                            settings=_train_settings(s) or None,
                                                            skip_reason=self.skip_reason, exclude=self.dev,
                                                            **_train_args(s)))
                ids.append(res.metadata["job_id"])
                j = self.wait(ids[-1])
                v = (j.get("result") or {}).get("version") or j.get("version")
                if not v:
                    raise RuntimeError(f"job {ids[-1]} ended without a version")
            row["version"] = v
            ids.append(D.dataset_eval(self.ctx, self.name, v, split="train", ids=self.dev).metadata["job_id"])
            rec = get(self.ctx.project.state, self.wait(ids[-1])["result"]["eval"])
            row["scores"] = {r["id"]: r["score"] for r in rec["rows"] if r.get("score") is not None}
            if not row["scores"]:
                raise RuntimeError("no dev row was graded (every row errored)")
            row["score"] = round(sum(row["scores"].values()) / len(row["scores"]), 4)
            row["rows"] = len(row["scores"])
        except JobCancelled:
            raise
        except _Capped as exc:
            row.update(error=str(exc), capped=True)
        except Exception as exc:  # noqa: BLE001 - a failed rung is a row in the table, read by the agent
            row["error"] = str(exc)[:400]
        row["jobs"] = ids
        row["cost_usd"] = round(sum(float(self.jobs.get(i).get("cost_usd") or 0.0) for i in ids), 4)
        row["minutes"] = round((time.time() - t0) / 60, 1)
        return row

    # ------------------------------------------------------------------ deciding

    def judge(self, row: dict[str, Any], bar: dict[str, Any]) -> tuple[bool, bool]:
        """Decide ``row`` against the best so far; (new best, stop). Records it in the recipe ledger."""
        from opentrain.recipes import ladder as L
        from opentrain.recipes.ledger import paired

        if row.get("error"):
            row["decision"] = f"failed: {row['error']}"
            return False, row["rung"] not in L.PROMPT
        row["vs"], row["bar"] = paired(row["scores"], bar["scores"]), bar["version"]
        row["decision"], new, stop = L.judge(row["rung"], row["score"], row["vs"], bar["version"], self.goal,
                                             self.on_no_gain)
        self.ledger(row, bar)
        return new, stop

    def ledger(self, row: dict[str, Any], bar: dict[str, Any]) -> None:
        """One row per rung in the recipe ledger, through its plain ``record`` (minimal fields, dev slice)."""
        from opentrain.recipes.ledger import record

        try:
            record(self.ctx.project.state, {
                "version": row["version"], "dataset": self.name, "task_kind": self.kind, "method": row["rung"],
                "base_model": _base_model(self.ctx), "baseline": bar["version"],
                "split": "dev", "ladder": self.job.job_id, **row["vs"], "candidate_score": row["score"],
                "baseline_score": bar["score"], "cost_usd": row["cost_usd"], "minutes": row["minutes"],
                "decision": row["decision"]})
        except Exception:  # noqa: BLE001 - the decision stands even if the ledger cannot be written
            pass

    def note(self) -> None:
        self.job.note(rungs=[{k: v for k, v in r.items() if k != "scores"} for r in self.rows])
        self.job.cost(self.spent(), "rungs")

    def report(self, what: str) -> None:
        from opentrain.recipes.ladder import table

        self.note()
        self.jobs.report(self.job.job_id, f"Recipe ladder on {self.name}: {what}. It goes on by itself: start no "
                                          f"rung yourself; end your turn unless the person asked something.\n"
                                          f"{table(self.rows)}")

    # ------------------------------------------------------------------ the climb

    def run(self, job: JobContext) -> dict[str, Any]:
        from opentrain.recipes import ladder as L

        self.job = job
        UNDER.set(job.job_id)
        job.progress(0.0, "base, prompt and GEPA on the dev slice")
        first, free = ["base"], self.room() - (self.ests["base"] or 0.0)
        for r in [r for r in self.climb if r in L.PROMPT]:
            why = L.fits(r, self.ests[r], free)
            if why:
                self.rows.append({"rung": r, "decision": why.replace(": stop climbing", "")})
                continue
            first.append(r)
            free -= self.ests[r] or 0.0
        with ThreadPoolExecutor(len(first)) as pool:  # the cheap rungs run at once
            done = [f.result() for f in [pool.submit(contextvars.copy_context().run, self.rung, r) for r in first]]
        base, tier = done[0], done[1:]
        if base.get("error"):
            raise RuntimeError(f"the base model {self.pm} could not be scored on the dev slice: {base['error']}")
        base["decision"] = "the bar"
        self.rows[:0] = [base, *tier]
        best, winner, stopped = base, None, None
        if self.goal is not None and base["score"] >= self.goal:
            stopped = f"the base already meets the goal {self.goal:g}: nothing to climb"
        for row in tier:
            new, _ = self.judge(row, base)
            if new and row["score"] > best["score"]:
                best = row
            if self.goal is not None and row.get("score") is not None and row["score"] >= self.goal:
                if winner is None:
                    winner = row
                else:
                    row["decision"] = f"meets the goal too; {winner['rung']} is cheaper"
        if winner:
            stopped = f"{winner['rung']} meets the goal {self.goal:g}"
        training = [r for r in self.climb if r not in L.PROMPT]
        for i, rung in enumerate([] if stopped else training):
            if why := L.fits(rung, self.ests[rung], self.room()):
                stopped = why
                break
            self.report(f"{', '.join(r['rung'] for r in self.rows if r.get('version'))} scored; starting {rung}"
                        if i == 0 else f"starting {rung}")
            job.progress((i + 1) / (len(training) + 1), f"{rung} on {self.name}")
            row = self.rung(rung)
            self.rows.append(row)
            new, stop = self.judge(row, best)
            if new:
                best = row
            if self.goal is not None and row.get("score") is not None and row["score"] >= self.goal:
                winner, stopped = row, f"{rung} meets the goal {self.goal:g}"
                break
            if stop:
                stopped = row["decision"]
                break
        winner = winner or (best if best is not base else None)
        out = {"dataset": self.name, "base": self.pm, "goal": self.goal, "stopped": stopped or "every rung ran",
               "winner": winner and {"rung": winner["rung"], "version": winner["version"], "dev_score": winner["score"]}}
        if winner:
            job.progress(0.95, f"held-out eval of {winner['version']}")
            out["heldout"] = self.heldout(winner["version"])
        self.note()
        return {**out, "rungs": [{k: v for k, v in r.items() if k != "scores"} for r in self.rows],
                "cost_usd": self.spent()}

    def heldout(self, version: str) -> dict[str, Any]:
        """The winner (and the base, if it has none yet) on the sealed held-out rows, and what the gate would say."""
        from opentrain.evals.datasets import decide, latest
        from opentrain.kernel.tools import data as D

        state = self.ctx.project.state
        targets = [version] + ([self.pm] if latest(state, self.name, self.pm) is None else [])
        try:
            ids = [D.dataset_eval(self.ctx, self.name, t).metadata["job_id"] for t in targets]
            for i in ids:
                self.wait(i)
        except (RuntimeError, ToolError, _Capped) as exc:
            return {"error": str(exc)[:400]}
        d = decide(state, self.name, version, self.pm, rule=D._tf(self.ctx).gate)
        return {"candidate_score": d.get("candidate_score"), "baseline_score": d.get("baseline_score"),
                "gate_would_pass": bool(d.get("promote")), "reasons": d.get("reasons") or []}

    def summary(self, res: dict[str, Any]) -> str:
        from opentrain.recipes.ladder import table

        lines = [f"Recipe ladder on {self.name}: {res['stopped']}. ${res['cost_usd']:.2f} spent of the ${self.cap:.2f} cap.",
                 table(res["rungs"])]
        w, h = res.get("winner"), res.get("heldout") or {}
        undecided = [r["rung"] for r in res["rungs"] if str(r.get("decision") or "").startswith("undecided")]
        if not w and undecided:
            lines.append(f"No rung beat {self.pm} beyond noise on the dev slice of {len(self.dev)} rows, and "
                         f"{', '.join(undecided)} came back undecided: the slice is too small to tell, not a sign of no "
                         "gain. Nothing was scored on the held-out rows. Add training rows or pass a larger dev_rows "
                         "before reading this as a failure.")
        elif not w:
            lines.append(f"No rung beat {self.pm} beyond noise on the dev slice, so nothing was scored on the held-out "
                         "rows. Run `eval doctor`, or `recipe design` with `tried` before another rung.")
        elif h.get("error"):
            lines.append(f"Winner {w['version']} ({w['rung']}); its held-out eval failed: {h['error']}")
        else:
            lines.append(f"Winner {w['version']} ({w['rung']}, dev {w['dev_score']:.3f}); held-out {h['candidate_score']} "
                         f"against {self.pm} at {h['baseline_score']}: the gate would "
                         + ("pass. Next: `ship promote` " + w["version"] + f" with baseline {self.pm}."
                            if h["gate_would_pass"] else "refuse it: " + "; ".join(h["reasons"])))
        return "\n".join(lines)


def _base_model(ctx: ToolContext) -> str:
    from opentrain.kernel.tools.data import _tf

    return _tf(ctx).base_model


def tools() -> list[Tool]:
    S = schema
    return [Tool(
        "dataset_ladder", "Job: climb the rungs you planned on a dataset, measured. You choose the rungs and their "
        "order (rungs) and say why they suit this data, base model and budget (why): the base model with a "
        "hand-written system prompt (prompt), GEPA on that prompt (gepa), sft, then opd, rejection and rl where the "
        "recipe has them. The prompt rungs, when asked for, run first and together as the bar; the training rungs "
        "run in your order. Each rung is an ordinary job scored on a dev slice of training rows kept out of every "
        "rung's training (never the held-out rows; size it with dev_rows). The climb stops when a rung meets the "
        "goal or the next rung costs more than the cap has left; a training rung that does not beat the best so "
        "far stops it too unless on_no_gain is continue. Only the winner is scored on the held-out rows. Needs an "
        "approved plan step of kind ladder whose estimate is the cap for all rungs. You are woken once per rung.",
        S({"name": {"type": "string"},
           "model": {"type": "string", "description": "how the base model is called (default modal/<base> on Modal)"},
           "system": {"type": "string", "description": "the hand-written prompt: rung prompt, and GEPA's seed"},
           "rungs": {"type": "array", "items": {"type": "string", "enum": ["prompt", "gepa", "sft", "opd",
                                                                          "rejection", "rl"]},
                     "description": "the rungs to climb, training rungs in the order to run them"},
           "why": {"type": "string", "description": "why these rungs, in this order, suit this dataset, base model "
                   "and budget"},
           "on_no_gain": {"type": "string", "enum": list(ON_NO_GAIN), "description": "a training rung that adds "
                          "nothing: stop the climb (default) or continue to the next"},
           "goal": {"type": "number", "description": "mean dev score that is good enough (default: from the plan's "
                    "done line)"},
           "max_usd": {"type": "number", "description": "a lower cap than the plan step's estimate"},
           "dev_rows": {"type": "integer", "description": "training rows in the dev slice (default a quarter, 30-100; "
                        "fewer rows decide less)"},
           "settings": {"type": "object", "description": "per rung overrides, e.g. {\"gepa\": {\"budget\": 80}, "
                        "\"sft\": {\"epochs\": 1}}"},
           "skip_reason": {"type": "string", "description": "why rungs below the first one you ask for are skipped "
                           "(the person's words, or what was measured); recorded with each run"}},
          ["name", "rungs", "why"]),
        dataset_ladder, permission=lambda a: [], group="data")]

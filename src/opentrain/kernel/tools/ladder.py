"""`run ladder`: climb the rungs the agent planned on a dataset, in its order, measured on a dev slice.

One plan step (kind ``ladder``), approved once with its estimate (every rung's price added up). The ladder is a job
that starts each rung as the ordinary job it would be on its own (``prompt_version``, ``prompt_optimize``,
``dataset_train``, ``dataset_eval``: their spend, checks and records), scores it on the dev slice and
decides with the rules in ``opentrain.recipes.ladder``. The chat is woken once per rung with the table, not
once per job; only the winner is scored on the held-out rows, and the gate stays ``ship promote``.

A ``custom`` rung (the chat's filed design is a method OpenTrain has no built-in for) runs the design's own script
as a ``run command`` job: it gets the training rows without the dev slice, and the weights it writes are registered
as a version (``ship register``) and scored on the same dev slice as every other rung.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from typing import Any

from opentrain.kernel.jobs import TERMINAL, UNDER, JobCancelled, JobContext
from opentrain.kernel.tool import Tool, ToolContext, ToolError, ToolResult, schema

WAITS = "waiting: you stopped this run; it goes on when you write or turn autonomous mode on"
"""What a job that starts others says while it waits (``_Climb.clear``)."""
POLL = 1.0
"""Seconds between looks at a running rung's job."""


@dataclass
class _Rung(ToolContext):
    """The chat's context for a rung the ladder starts: the ladder's one approval covers the rung's asks, and its
    plan step covers the rung's job."""

    under_ladder = True

    async def ask(self, *args: Any, **kwargs: Any) -> None:
        return None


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
        elif rung == CUSTOM:
            usd = (settings.get(CUSTOM) or {}).get("cost_usd")
            out[rung] = D._plus(float(usd), ev) if isinstance(usd, (int, float)) else None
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


ON_NO_GAIN = ("stop", "continue")
CUSTOM = "custom"
COMMAND_ARGS = ("workdir", "cost_usd", "usd_per_hour", "cost_source", "expected_minutes", "timeout_minutes",
                "progress_regex", "progress_files", "total", "log_path", "cancel_command", "cost_command", "method", "view")
"""What ``settings.custom`` passes on to the command job (``run command``) besides its command."""


COMMAND_CHECKED = ("workdir", "cost_usd", "usd_per_hour", "progress_regex", "log_path", "cancel_command",
                   "cost_command", "expected_minutes")
"""The command job's settings ``command_checks`` reads."""


def _custom_settings(ctx: ToolContext, s: dict[str, Any] | None, how: str) -> dict[str, Any]:
    """The custom rung's ``{command, weights, ...}``: what runs the design's ``how``, and where its weights land;
    checked whole, as its command job and its registration will check them."""
    from opentrain.evals.registry import RegistryError, check_outside
    from opentrain.kernel.tools.command import command_checks, paid_launch

    s = dict(s or {})
    said = f" The design says how: {how[:300]}" if how else ""
    if not str(s.get("command") or "").strip() or not str(s.get("weights") or "").strip():
        raise ToolError("the custom rung runs the filed design's own script: give settings.custom {command: what runs "
                        "it, weights: the Hugging Face repo or /vol/adapters/<name> it writes, registered as a version "
                        "and scored on the dev slice; optional workdir, cost_usd, expected_minutes, kind, "
                        "base_model}." + said)
    if (launch := paid_launch(s["command"])) and not (s.get("cost_usd") and s.get("expected_minutes")):
        raise ToolError(f"settings.custom: `{launch}` starts work a provider bills: give cost_usd and "
                        "expected_minutes with it, as `run command` needs")
    if bad := sorted(set(s) - {"command", "weights", "kind", "base_model", *COMMAND_ARGS}):
        raise ToolError(f"settings.custom takes command, weights, kind, base_model and {', '.join(COMMAND_ARGS)}; "
                        f"not {', '.join(bad)}")
    try:  # all the command job and the registration would refuse, said now, before any rung spends
        command_checks(ctx, s["command"], **{k: s.get(k) for k in COMMAND_CHECKED})
        check_outside(s["weights"], s.get("kind") or "auto")
    except (ToolError, RegistryError) as exc:
        raise ToolError(f"settings.custom: {exc}") from None
    return s


async def dataset_ladder(ctx: ToolContext, name: str, rungs: list[str] | None = None, why: str = "",
                         model: str | None = None, system: str | None = None, goal: float | None = None,
                         dev_rows: int | None = None,
                         settings: dict[str, Any] | None = None, skip_reason: str | None = None,
                         on_no_gain: str = "continue") -> ToolResult:
    from opentrain.kernel import views
    from opentrain.kernel.plan import show
    from opentrain.kernel.tools import data as D
    from opentrain.kernel.tools.train import _plan_link, _plan_step
    from opentrain.recipes import ladder as L
    from opentrain.recipes.prompt_opt import SEED

    tf = D._tf(ctx)
    pm = model or D.prompt_model(tf)
    if not pm and not tf.base_model:
        from opentrain.kernel.trainfile import NO_BASE_MODEL

        raise ToolError(NO_BASE_MODEL)
    if not pm:
        raise ToolError(f"the ladder starts from the base model with a prompt, so it needs the base callable for "
                        f"inference: pass model (e.g. modal/{tf.base_model}); trainer {tf.trainer} does not serve it")
    D._model_ok(ctx, pm)
    settings = dict(settings or {})
    if bad := [k for k in settings if k not in L.ORDER]:
        raise ToolError(f"settings is per rung ({', '.join(L.ORDER)}): {', '.join(bad)} is not one")
    rows = D._err(D._ds(ctx).rows)(name)
    plan = D.recipe_for(ctx, name, "sft", {"model": pm})["plan"]
    designed, how = D.designed_method(ctx)
    try:
        climb = L.rungs(plan, rungs, custom=designed == CUSTOM)
        from opentrain.data.datasets import prompt_key

        dev = L.dev_slice([r["id"] for r in rows], dev_rows, {r["id"]: prompt_key(r) for r in rows})
    except L.LadderError as exc:
        raise ToolError(str(exc)) from None
    if not (why or "").strip():
        raise ToolError(f"say why these rungs ({', '.join(climb)}) suit {name} and its base model: it is "
                        "recorded with the climb and shown to the person")
    training = [r for r in climb if r not in L.PROMPT]
    built = [r for r in training if r != CUSTOM]  # a custom script reads its own data, not the data recipe's mix
    if CUSTOM in climb:
        settings[CUSTOM] = _custom_settings(ctx, settings.get(CUSTOM), how)
    if built:  # what would fail anyway is said before any spend; only training reads the data recipe's mix
        D.refuse_unimported(ctx, name)
    if training:  # the designed recipe's sources are its reason to start where it does
        t = D.chat_training(ctx)
        if not (skip_reason or "").strip() and t.get("design") and t.get("method") == training[0]:
            skip_reason = f"the designed recipe {t.get('variant') or t['design']} starts at {training[0]}"
    hand = (system or SEED).strip()
    gepa = {"model": pm, "system": hand, **(settings.get("gepa") or {})}
    ests = await asyncio.to_thread(_estimates, ctx, name, climb, pm, gepa, settings, len(dev))
    shown = show(ctx.project, ctx.session_id) or {}
    total = round(sum(v or 0.0 for v in ests.values()), 2)
    priced = ", ".join(f"{k} ${v:.2f}" if v is not None else f"{k} not priced" for k, v in ests.items())
    step = _plan_step(ctx, "ladder")
    goal = goal if goal is not None else L.goal_from(shown.get("brief"))
    if built and tf.trainer not in ("local", "fake"):
        await ctx.ask("upload", [tf.trainer], metadata={"what": f"training rows of {name}", "trainer": tf.trainer},
                      always=[tf.trainer])
    await ctx.ask("spend", [f"about ${total:.2f} on a recipe ladder on {name}"],
                  metadata={"usd": total, "rungs": ests, "dataset": name}, always=[])
    if training:
        await ctx.ask("job.start", [tf.trainer], metadata={"base_model": tf.base_model})

    climber = _Climb(_Rung(**{**{f.name: getattr(ctx, f.name) for f in fields(ctx)}, "abort": asyncio.Event()}),
                     asyncio.get_running_loop(), name=name, pm=pm, hand=hand, gepa=gepa, climb=climb, dev=dev,
                     ests=ests, estimate=total, goal=goal, settings=settings, skip_reason=skip_reason,
                     on_no_gain=on_no_gain, kind=D.recipe_for(ctx, name, "sft")["kind"],
                     designed=designed if designed in training else None, how=how,
                     unclimbed=designed if designed and designed not in climb else None)
    job = ctx.project.services["jobs"].start_local(ctx.session_id, "ladder", f"recipe ladder on {name}", climber.run,
                                                   summarize=climber.summary)
    ctx.project.store.update("job", job["id"], {"dataset": name, "method": "ladder", "dev_ids": dev, "estimate_usd": total,
                                                "goal": goal, "estimates": ests, "planned": climb, "why": why.strip(),
                                                "on_no_gain": on_no_gain,
                                                **({"designed": designed} if designed else {})})
    _plan_link(ctx, step, job)
    return ToolResult(
        f"Started job {job['id']}: the recipe ladder on {name}, rungs {', '.join(climb)} (estimates: {priced}; about "
        f"${total:.2f} in all), goal {goal if goal is not None else 'none'}, "
        f"{'stopping at' if on_no_gain == 'stop' else 'going on past'} a training rung whose interval rules out a gain "
        f"(an undecided one goes on), dev slice of {len(dev)} training rows kept out of every rung's training, "
        f"{len(rows) - len(dev)} left to train on"
        + f" ({len(dev)} rows tell apart rungs about {_smallest_gap(len(dev)):.0f} points apart at a 50% pass rate, "
          "95%/80%: closer rungs read as a tie that is not evidence they are equal)"
        + (f" ({dev_rows} asked for: {len(dev)} is the nearest split that keeps every answer to one prompt on one "
           "side)" if dev_rows and len(dev) != int(dev_rows) else "")
        + ("" if dev_rows else f" (defaulted, not chosen: a quarter of the rows within {L.DEV_ROWS[0]}-"
           f"{L.DEV_ROWS[1]}; pass dev_rows to size it yourself)")
        + (f". The filed design's rung {designed} runs even when a rung before it stops the climb"
           if designed in training[1:] else "")
        + (f". The filed design's method {designed} is not a rung of this climb" if designed and designed not in climb
           else "")
        + "."
        + (views.notes_text(views.drawable(settings[CUSTOM].get("view"), lambda j: ctx.project.store.get("job", j)
                                           is not None)[1], "The custom rung's") if CUSTOM in climb else "")
        + " You are woken once per rung with the table; "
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
        self.waited = 0.0
        self.approved = time.time()  # only a Stop after this holds it
        self.gate = threading.Lock()

    # ------------------------------------------------------------------ running rungs

    def spent(self) -> float:
        lid = self.job.job_id if self.job else None
        return round(sum(float(j.get("cost_usd") or 0.0) for j in self.ctx.project.store.find("job")
                         if lid and j.get("under") == lid), 4)

    def clear(self) -> None:
        """Before each job this one starts: while the person has the run stopped, wait. What was measured so far is
        kept and the climb goes on from here once they write or turn autonomous mode on."""
        from opentrain.kernel import autonomy

        with self.gate:  # the prompt rungs start together: one waits, and the others behind it
            t0, detail = time.time(), None
            while autonomy.stopped(self.ctx.project, self.ctx.session_id, self.approved):
                if self.job.cancel_event.is_set():
                    raise JobCancelled()
                if detail is None:
                    detail = self.jobs.get(self.job.job_id).get("detail") or ""
                    self.job.progress(detail=WAITS)
                self.jobs.moved[self.job.job_id] = time.time()  # waiting is not a job gone quiet
                time.sleep(POLL)
            if detail is not None:
                self.waited += time.time() - t0
                self.job.progress(detail=detail)

    def eval(self, name: str, model: str, **kw: Any) -> str:
        """Start an eval of ``model`` (``clear`` first); its job's id."""
        from opentrain.kernel.tools.data import dataset_eval

        self.clear()
        return dataset_eval(self.ctx, name, model, **kw).metadata["job_id"]

    def call(self, make: Any) -> Any:
        """Run a rung's async operation on the server's loop, its jobs marked as the ladder's (``clear`` first)."""
        self.clear()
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
            time.sleep(POLL)
        if j["state"] != "succeeded":
            raise RuntimeError(f"job {jid} {j['state']}: {(j.get('error') or '')[:300]}")
        return j

    def rung(self, rung: str) -> dict[str, Any]:
        """Run one rung to its dev score: {rung, version, scores, cost_usd, minutes} or {..., error}."""
        from opentrain.evals.datasets import get
        from opentrain.kernel.tools import data as D

        t0, ids = time.time() - self.waited, []
        row: dict[str, Any] = {"rung": rung}
        try:
            if rung == "base":
                v = self.pm
            elif rung == "prompt":
                v = D.prompt_version(self.ctx, self.pm, system=self.hand, dataset=self.name)["version"]
            elif rung == CUSTOM:
                v = self.custom(ids, row)
            else:
                s = self.settings.get(rung) or {}
                if rung == "gepa":
                    res = self.call(lambda: D.prompt_optimize(self.ctx, self.name, dict(self.gepa), exclude=self.dev))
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
            ids.append(self.eval(self.name, v, split="train", ids=self.dev))
            rec = get(self.ctx.project.state, self.wait(ids[-1])["result"]["eval"])
            row["scores"] = {r["id"]: r["score"] for r in rec["rows"] if r.get("score") is not None}
            if not row["scores"]:
                raise RuntimeError("no dev row was graded (every row errored)")
            row["score"] = round(sum(row["scores"].values()) / len(row["scores"]), 4)
            row["rows"] = len(row["scores"])
        except JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - a failed rung is a row in the table, read by the agent
            row["error"] = str(exc)[:400]
        row["jobs"] = ids
        row["cost_usd"] = round(sum(float(self.jobs.get(i).get("cost_usd") or 0.0) for i in ids), 4)
        row["minutes"] = round((time.time() - self.waited - t0) / 60, 1)
        return row

    def custom(self, ids: list[str], row: dict[str, Any]) -> str:
        """The filed design's own script as a command job, given the training rows without the dev slice, cleaned
        as a built-in rung's are (``_clean_rows``; ``OPENTRAIN_LADDER_TRAIN``, JSONL; the dev ids in
        ``OPENTRAIN_LADDER_DEV``); the weights it wrote become a version, its training file declared with it so the
        gate checks the held-out rows against what it read."""
        from opentrain.kernel.tools.command import job_command
        from opentrain.kernel.tools.train import version_register

        s = self.settings[CUSTOM]
        where = self.ctx.project.state / "ladder" / self.job.job_id
        where.mkdir(parents=True, exist_ok=True)
        dev = set(self.dev)
        rows, row["note"] = _clean_rows(self.ctx, self.name, dev)
        (where / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (where / "dev_ids.json").write_text(json.dumps(sorted(dev)))
        env = {"OPENTRAIN_LADDER_TRAIN": str(where / "train.jsonl"),
               "OPENTRAIN_LADDER_DEV": str(where / "dev_ids.json")}

        async def start() -> Any:
            return job_command(self.ctx, title=f"custom rung on {self.name}"[:120], command=s["command"], env=env,
                               **{k: s[k] for k in COMMAND_ARGS if s.get(k) is not None})

        ids.append(self.call(start).metadata["job_id"])
        self.wait(ids[-1])
        return version_register(self.ctx, s["weights"], base_model=s.get("base_model"), kind=s.get("kind") or "auto",
                                dataset=self.name, data=[str(where / "train.jsonl")])["version"]

    # ------------------------------------------------------------------ deciding

    def judge(self, row: dict[str, Any], bar: dict[str, Any]) -> tuple[bool, bool]:
        """Decide ``row`` against the best so far; (new best, stop). Records it in the recipe ledger."""
        from opentrain.kernel.tools.data import _tf
        from opentrain.recipes import ladder as L
        from opentrain.recipes.ledger import paired

        if row.get("error"):
            row["decision"] = f"failed: {row['error']}"
            return False, row["rung"] not in L.PROMPT
        row["vs"], row["bar"] = paired(row["scores"], bar["scores"], rule=_tf(self.ctx).gate), bar["version"]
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
        from opentrain.kernel import autonomy
        from opentrain.recipes import ladder as L

        self.job = job
        UNDER.set(job.job_id)
        job.progress(0.0, "base, prompt and GEPA on the dev slice")
        first = ["base", *(r for r in self.climb if r in L.PROMPT)]
        with ThreadPoolExecutor(len(first)) as pool:  # the prompt rungs run at once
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
                    row["decision"] = f"meets the goal too; {winner['rung']} met it first"
        if winner:
            stopped = f"{winner['rung']} meets the goal {self.goal:g}"
        training = [r for r in self.climb if r not in L.PROMPT]
        to_design = False  # a rung stopped the climb before the filed design's own rung: that one still runs
        for i, rung in enumerate([] if stopped else training):
            if to_design and rung != self.designed:
                continue
            starts = (f"{rung} waits, since the person stopped this run: it starts when they write or turn autonomous "
                      "mode on" if autonomy.stopped(self.ctx.project, self.ctx.session_id, self.approved)
                      else f"starting {rung}")
            self.report(f"{', '.join(r['rung'] for r in self.rows if r.get('version'))} scored; {starts}"
                        if i == 0 else starts)
            job.progress((i + 1) / (len(training) + 1), f"{rung} on {self.name}")
            row = self.rung(rung)
            self.rows.append(row)
            new, stop = self.judge(row, best)
            if new:
                best = row
            if self.goal is not None and row.get("score") is not None and row["score"] >= self.goal:
                winner, stopped = row, f"{rung} meets the goal {self.goal:g}"
                break
            if stop and not to_design and self.designed in training[i + 1:]:
                row["decision"] += f"; {self.designed}, the filed design's rung, still runs"
                to_design = True
                continue
            if stop or to_design:
                stopped = row["decision"] if stop else f"{rung}, the filed design's rung, ran after the climb stopped"
                break
        winner = winner or (best if best is not base else None)
        out = {"dataset": self.name, "base": self.pm, "goal": self.goal, "stopped": stopped or "every rung ran",
               "winner": winner and {"rung": winner["rung"], "version": winner["version"], "dev_score": winner["score"]}}
        if winner:
            job.progress(0.95, f"scoring {winner['version']} past the dev slice")
            out["heldout"] = self.heldout(winner["version"])
        self.note()
        return {**out, "rungs": [{k: v for k, v in r.items() if k != "scores"} for r in self.rows],
                "cost_usd": self.spent()}

    def heldout(self, version: str) -> dict[str, Any]:
        """The winner (and the base, if it has none yet) on the sealed held-out rows, and what the gate would say.
        On a frozen test, on its practice slice instead: the final is scored once, on the pick(s) the agent names,
        so the ladder never spends it on its own winner."""
        from opentrain.evals.datasets import decide, latest
        from opentrain.evals.frozen import test_of
        from opentrain.kernel.tools import data as D

        state = self.ctx.project.state
        if test_of(state, self.name):
            return self.practice(version)
        targets = [version] + ([self.pm] if latest(state, self.name, self.pm) is None else [])
        try:
            ids = [self.eval(self.name, t) for t in targets]
            for i in ids:
                self.wait(i)
        except (RuntimeError, ToolError) as exc:
            return {"error": str(exc)[:400]}
        d = decide(state, self.name, version, self.pm, rule=D._tf(self.ctx).gate)
        return {"candidate_score": d.get("candidate_score"), "baseline_score": d.get("baseline_score"),
                "gate_would_pass": bool(d.get("promote")), "reasons": d.get("reasons") or []}

    def practice(self, version: str) -> dict[str, Any]:
        """The winner and the base on the frozen test's practice slice (the base only if not screened there yet)."""
        from opentrain.evals.frozen import _evals

        state = self.ctx.project.state

        def newest(model: str) -> dict[str, Any] | None:
            return next((r for r in _evals(state, self.name) if r["target"] == model
                         and r.get("slice") == "practice"), None)

        targets = [version] + ([self.pm] if newest(self.pm) is None else [])
        try:
            for t in targets:
                self.wait(self.eval(self.name, t, split="practice"))
        except (RuntimeError, ToolError) as exc:
            return {"error": str(exc)[:400], "practice": True}
        c, b = newest(version), newest(self.pm)
        return {"practice": True, "candidate_score": c and c["summary"]["mean_score"],
                "baseline_score": b and b["summary"]["mean_score"]}

    def summary(self, res: dict[str, Any]) -> str:
        from opentrain.recipes.ladder import table

        lines = [f"Recipe ladder on {self.name}: {res['stopped']}. ${res['cost_usd']:.2f} spent (estimated "
                 f"${self.estimate:.2f}).",
                 table(res["rungs"])]
        if self.unclimbed:
            lines.append(f"The filed design's method {self.unclimbed} was not a rung of this climb.")
        w, h = res.get("winner"), res.get("heldout") or {}
        undecided = [r["rung"] for r in res["rungs"] if str(r.get("decision") or "").startswith("undecided")]
        if not w and undecided:
            lines.append(f"No rung beat {self.pm} beyond noise on the dev slice of {len(self.dev)} rows, and "
                         f"{', '.join(undecided)} came back undecided: this slice cannot tell them apart. Nothing was "
                         "scored on the held-out rows.")
        elif not w:
            lines.append(f"No rung beat {self.pm} beyond noise on the dev slice, so nothing was scored on the held-out "
                         "rows.")
        elif h.get("error"):
            lines.append(f"Winner {w['version']} ({w['rung']}); its {'practice' if h.get('practice') else 'held-out'} "
                         f"eval failed: {h['error']}")
        elif h.get("practice"):
            lines.append(f"Winner {w['version']} ({w['rung']}, dev {w['dev_score']:.3f}); practice slice "
                         f"{h['candidate_score']} against {self.pm} at {h['baseline_score']}. The final slice was "
                         f"not used: `eval dataset name={self.name} model={w['version']} split=final` scores your "
                         "pick(s) and the base once, when you choose.")
        else:
            lines.append(f"Winner {w['version']} ({w['rung']}, dev {w['dev_score']:.3f}); held-out {h['candidate_score']} "
                         f"against {self.pm} at {h['baseline_score']}: the gate would "
                         + ("pass; `ship promote` " + w["version"] + f" with baseline {self.pm} ships it."
                            if h["gate_would_pass"] else "refuse it: " + "; ".join(h["reasons"])))
        return "\n".join(lines)


def _clean_rows(ctx: ToolContext, name: str, dev: set[str]) -> tuple[list[dict[str, Any]], str]:
    """The custom rung's training rows: the dataset's without the dev slice, through the exact-duplicate and
    held-out overlap steps every built-in rung's data recipe runs (``recipes.data.recipe``: ``dedup``,
    ``decontaminate``), and what they dropped, in words for the table."""
    from opentrain.data.datasets import prompt_text, reference_of
    from opentrain.kernel.tools import data as D
    from opentrain.recipes.data.recipe import DataRecipe, apply

    ds = D._ds(ctx)
    held = [(prompt_text(r), reference_of(r) or "") for r in ds.heldout_rows(name)]
    rows = [(name, r) for r in ds.rows(name) if r["id"] not in dev]
    kept, report = apply(DataRecipe.parse({"filters": ["dedup", "decontaminate"]}, "dataset"), rows,
                         {"name": name, "heldout": held})
    gone = {s["step"]: s.get("dropped", 0) for s in report["steps"]}
    return [r for _, r in kept], (f"trained on {len(kept)} rows: dropped {gone['dedup']} exact duplicates and "
                                  f"{gone['decontaminate']} overlapping held-out rows")


def _base_model(ctx: ToolContext) -> str:
    from opentrain.kernel.tools.data import _tf

    return _tf(ctx).base_model


def tools() -> list[Tool]:
    from opentrain.recipes.ladder import ORDER as L_ORDER

    S = schema
    return [Tool(
        "dataset_ladder", "Job: climb the rungs you planned on a dataset, measured. You choose the rungs and their "
        "order (rungs) and say why they suit this data and base model (why): the base model with a "
        "hand-written system prompt (prompt), GEPA on that prompt (gepa), sft, then opd, rejection and rl where the "
        "recipe has them, and custom when the chat's filed design is custom (its own script: settings.custom {command, "
        "weights, workdir?, cost_usd?, expected_minutes?, kind?, base_model?}, run as a command job given the training "
        "rows without the dev slice in OPENTRAIN_LADDER_TRAIN, the weights it writes registered as a version). The "
        "prompt rungs, when asked for, run first and together as the bar; the training rungs run in your order. Each "
        "rung is an ordinary job scored on a dev slice of training rows kept out of every rung's training (never the "
        "held-out rows; size it with dev_rows). Each rung's result is reported and the climb goes on through your "
        "rungs; it stops early when a rung meets the goal, or, with on_no_gain stop, at a training rung whose paired "
        "interval against the best so far rules out a gain (one the dev rows cannot tell from noise goes on; the "
        "filed design's own rung still runs). Only the winner is scored on the held-out rows (on a frozen test: its practice slice; the final "
        "is your own call). Needs an approved plan step of kind ladder, its "
        "estimate every rung's price added up. You are woken once per rung.",
        S({"name": {"type": "string"},
           "model": {"type": "string", "description": "how the base model is called (default modal/<base> on Modal)"},
           "system": {"type": "string", "description": "the hand-written prompt: rung prompt, and GEPA's seed"},
           "rungs": {"type": "array", "items": {"type": "string", "enum": list(L_ORDER)},
                     "description": "the rungs to climb, training rungs in the order to run them"},
           "why": {"type": "string", "description": "why these rungs, in this order, suit this dataset and base "
                   "model"},
           "on_no_gain": {"type": "string", "enum": list(ON_NO_GAIN), "description": "a training rung whose "
                          "interval rules out a gain over the best so far: continue to the next (default) or stop "
                          "the climb (an undecided rung always goes on)"},
           "goal": {"type": "number", "description": "mean dev score that is good enough (default: the plan "
                    "brief's target score, if it set one)"},
           "dev_rows": {"type": "integer", "description": "training rows in the dev slice (default a quarter, 30-100; "
                        "fewer rows decide less)"},
           "settings": {"type": "object", "description": "per rung overrides, e.g. {\"gepa\": {\"budget\": 80}, "
                        "\"sft\": {\"epochs\": 1}}; the custom rung's command and weights"},
           "skip_reason": {"type": "string", "description": "why rungs below the first one you ask for are skipped "
                           "(the person's words, or what was measured); recorded with each run"}},
          ["name", "rungs", "why"]),
        dataset_ladder, permission=lambda a: [], group="data")]


def _smallest_gap(n: int, rate: float = 0.5) -> float:
    """The smallest gap in points ``n`` rows per side can tell from noise (95% two-sided, 80% power)."""
    from opentrain.evals.gate import Z_POWER

    return Z_POWER * (2 * rate * (1 - rate) / max(n, 1)) ** 0.5 * 100

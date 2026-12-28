"""`run recipe`: the chat's filed recipe, run end to end on a dataset after one approval.

Once a recipe is chosen nobody should have to chat each step through. One approved plan step (the recipe's training
step: kind ``train``, or ``prompt`` for a prompt recipe) covers the whole run, and the run is a job that does, in order:

1. score the base model on the held-out rows, or reuse the score the gate already reads (``evals.datasets.latest``);
2. train with the recipe's method and settings (``dataset_train``: its data recipe, checks and records);
3. score the new version on the same rows;
4. say what the gate would decide (``evals.datasets.decide``: nothing is promoted) and make the comparison page, whose
   "Ship it?" stays the person's.

Each step is the ordinary job it would be on its own, filed under the run (``UNDER``), so the chat is woken once:
when the run ends or a step fails. The plan's eval steps, if it has them, are bound to the run's evals, so the plan
board shows what the run did, not a second account of it.

The Run file (``recipe_runs/<job>.json`` in the project's state) records what ran: the recipe, base model and trainer, the
data recipe's hash, the method and the settings training really used, and each step's job, version and score.
``again=<job>`` runs that file again with the same method and settings, whatever the chat's recipe says now; a step
that already finished is reused (a trained version, a baseline the gate reads), so a run that failed at its eval goes
on from there.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import fields
from typing import Any

from opentrain.kernel.jobs import TERMINAL, UNDER, JobCancelled, JobContext
from opentrain.kernel.tool import Tool, ToolContext, ToolError, ToolResult, schema
from opentrain.kernel.tools.ladder import _Climb, _Rung

KIND = "recipe_run"
STEPS = (("baseline", "Score the base"), ("train", "Train"), ("eval", "Score the new version"),
         ("compare", "Compare and gate"))
LOCKED = ("epochs", "lora_rank", "learning_rate")
"""The settings ``dataset_train`` takes as arguments; the rest of what training used goes in ``settings``."""


def run_file(project: Any, job_id: str):
    return project.state / "recipe_runs" / f"{job_id}.json"


def read_run(project: Any, job_id: str) -> dict[str, Any]:
    p = run_file(project, job_id)
    if "/" in job_id or not p.exists():
        raise ToolError(f"no Run file for {job_id}: `jobs` lists this chat's runs (kind {KIND})")
    return json.loads(p.read_text())


def running(project: Any, sid: str) -> dict[str, Any] | None:
    """The chat's recipe run that is still going, if one is."""
    from opentrain.kernel.plan import root_session

    chat = root_session(project, sid)
    return next((j for j in project.store.find("job") if j.get("kind") == KIND and j.get("state") not in TERMINAL
                 and j.get("session_id") == chat), None)


def _estimate(ctx: ToolContext, name: str, method: str, pm: str, split: str | None, base_known: bool,
              kw: dict[str, Any]) -> float | None:
    """The run's price: training, and one eval of each model it scores. None when training cannot be priced here."""
    from opentrain.evals import frozen
    from opentrain.kernel.tools import data as D

    state = ctx.project.state
    meta = D._ds(ctx).meta(name)
    mt = int((meta.get("inference") or {}).get("max_tokens") or 2048)
    test = frozen.test_of(state, name)
    n = len(test["practice"]) if split == "practice" and test else len(D._ds(ctx).heldout_ids(name))
    ev = D.usd_estimate(state, pm, n, mt)
    if method == "prompt":
        from opentrain.recipes.prompt_opt import estimate

        x = D.recipe_for(ctx, name, "prompt", kw.get("settings"))["extra"]
        train = estimate(int(x["budget"]), int(x["minibatch"]), x["model"], x["reflection_model"])["usd"]
    else:
        r = D.recipe_for(ctx, name, method)
        r = {**r, **{k: kw[k] for k in LOCKED if kw.get(k) is not None},
             "extra": {**r["extra"], **(kw.get("settings") or {})}}
        train = D.recipe_cost(ctx, name, r).get("usd")
    if train is None or ev is None:
        return None
    return round(train + ev * (1 if base_known else 2), 2)


async def recipe_run(ctx: ToolContext, name: str | None = None, model: str | None = None, again: str | None = None,
                     skip_reason: str | None = None) -> ToolResult:
    from opentrain.evals import frozen
    from opentrain.evals.datasets import latest
    from opentrain.evals.registry import Registry, RegistryError
    from opentrain.kernel.tools import data as D
    from opentrain.kernel.tools.train import _plan_link, _plan_step

    if busy := running(ctx.project, ctx.session_id):
        raise ToolError(f"recipe run {busy['id']} is still going for this chat: it wakes you when it ends, or "
                        f"`jobs stop job_id={busy['id']}` stops it")
    tf = D._tf(ctx)
    lock = read_run(ctx.project, again) if again else None
    kw: dict[str, Any] = {}
    version = None
    if lock:  # the same run again: its method and settings, on the model and trainer it ran on
        if (lock.get("base_model"), lock.get("trainer")) != (tf.base_model, tf.trainer):
            raise ToolError(f"run {again} trained {lock.get('base_model')} on {lock.get('trainer')}; this chat "
                            f"trains {tf.base_model} on {tf.trainer} now. `recipe trainer` switches back, or start "
                            "a new `run recipe` for what the chat has now")
        name, method, model = lock["dataset"], lock["method"], model or lock.get("baseline_model")
        kw = {k: v for k, v in (lock.get("training") or {}).items() if k in (*LOCKED, "settings")}
        done = next((s for s in lock.get("steps") or [] if s["id"] == "train"), {})
        if not done.get("version") and done.get("job"):  # the run ended (a restart) while its training went on
            tj = ctx.project.store.get("job", done["job"]) or {}
            if tj.get("state") == "succeeded":
                done = {**done, "state": "done", "version": (tj.get("result") or {}).get("version") or tj.get("version")}
        if done.get("state") in ("done", "reused") and done.get("version"):
            try:
                version = Registry(ctx.project.state).get(done["version"]).version
            except RegistryError:
                version = None
    if not name:
        raise ToolError("name the dataset the recipe trains on (`data list` shows this project's); its data recipe "
                        "builds the training set")
    t = D.chat_training(ctx)
    if not lock:
        D.refuse_custom(t, None, name)
        method = (D.canonical(t.get("method")) if D.canonical(t.get("method")) in D.METHODS
                  else D.recipe_for(ctx, name, None, None)["method"])
    pm = model or D.prompt_model(tf)
    if not pm:
        raise ToolError(f"the run scores the base model first, so it needs the base callable for inference: pass "
                        f"model (e.g. modal/{tf.base_model}); trainer {tf.trainer} does not serve it")
    D._model_ok(ctx, pm)
    D._err(D._ds(ctx).meta)(name)
    if method != "prompt":
        D.refuse_unimported(ctx, name)
    split = "practice" if frozen.test_of(ctx.project.state, name) else None
    base_known = split is None and latest(ctx.project.state, name, pm) is not None
    usd = await asyncio.to_thread(_estimate, ctx, name, method, pm, split, base_known, kw)
    step = _plan_step(ctx, "prompt" if method == "prompt" else "train")
    if method != "prompt" and not version and tf.trainer not in ("local", "fake"):
        await ctx.ask("upload", [tf.trainer], metadata={"what": f"training rows of {name}", "trainer": tf.trainer},
                      always=[tf.trainer])
    await ctx.ask("spend", [f"about ${usd:.2f} on a recipe run on {name}" if usd is not None
                            else f"a recipe run on {name} (not priced here)"],
                  metadata={"usd": usd, "dataset": name}, always=[])
    if method != "prompt" and not version:
        await ctx.ask("job.start", [tf.trainer], metadata={"base_model": tf.base_model})
    if not (skip_reason or "").strip() and t.get("design") and t.get("method") == method:
        skip_reason = f"the designed recipe {t.get('variant') or t['design']} starts at {method}"
    locked = {"made": time.time(), "chat": ctx.session_id, "recipe": t.get("variant") or t.get("design"),
              "dataset": name, "base_model": tf.base_model, "trainer": tf.trainer, "baseline_model": pm,
              "method": method, "training": dict(kw), "eval": {"split": split or "heldout", "gate": tf.gate},
              "estimate_usd": usd, **({"again_of": again} if again else {}),
              **({"data_recipe_hash": lock["data_recipe_hash"]} if lock and lock.get("data_recipe_hash") else {})}
    runner = _Run(_Rung(**{**{f.name: getattr(ctx, f.name) for f in fields(ctx)}, "abort": asyncio.Event()}),
                  asyncio.get_running_loop(), name=name, pm=pm, method=method, kw=kw, split=split, lock=locked,
                  version=version, skip_reason=skip_reason, estimate=usd or 0.0)
    job = ctx.project.services["jobs"].start_local(ctx.session_id, KIND, f"recipe run on {name}", runner.run,
                                                   summarize=runner.summary)
    ctx.project.store.update("job", job["id"], {"dataset": name, "method": method, "estimate_usd": usd})
    _plan_link(ctx, step, job)
    reused = [x for x, on in (("the base's score", base_known), (f"version {version}", bool(version))) if on]
    return ToolResult(
        f"Started job {job['id']}: the recipe run on {name} ({method}"
        + (f", the settings of run {again}" if again else ", the chat's recipe") + "; "
        + (f"about ${usd:.2f}" if usd is not None else "not priced here") + "). It scores the base, trains, scores "
        "the new version on the same rows and makes the comparison page, whose Ship it? is the person's"
        + (f"; reused: {', '.join(reused)}" if reused else "") + f". Its Run file is recipe_runs/{job['id']}.json. You are "
        "woken once, when it ends or a step fails: start none of its steps yourself. Tell the person it runs and end "
        "your turn.", title=f"recipe run on {name}", metadata={"job_id": job["id"]})


class _Run(_Climb):
    """One recipe run, in its job's thread (the ladder's waiting, pausing and job starting: ``_Climb``)."""

    job_id = ""

    def save(self) -> None:
        """The Run file and the job's ``run`` record (what the app draws), current after every step."""
        if not getattr(self, "steps", None):
            self.steps = [{"id": i, "label": label, "state": "waiting"} for i, label in STEPS]
        self.lock["steps"] = self.steps
        p = run_file(self.ctx.project, self.job_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.lock, indent=1, default=str))
        self.ctx.project.store.update("job", self.job_id, {"run": {
            "dataset": self.name, "method": self.method, "base": self.pm, "steps": self.steps,
            "file": f"recipe_runs/{self.job_id}.json", **({"again_of": self.lock["again_of"]} if self.lock.get("again_of")
                                                    else {})}})

    def at(self, sid: str) -> dict[str, Any]:
        return next(s for s in self.steps if s["id"] == sid)

    def step(self, sid: str, work: Any) -> Any:
        s = self.at(sid)
        s.update(state="running", started=time.time())
        self.save()
        self.job.progress([i for i, _ in STEPS].index(sid) / len(STEPS), s["label"].lower())
        try:
            out = work(s)
        except JobCancelled:
            s["state"] = "cancelled"
            self.save()
            raise
        except Exception as exc:  # noqa: BLE001 - the step's own words, with what to do next
            s.update(state="failed", error=str(exc)[:400], ended=time.time())
            self.save()
            done = [x["label"].lower() for x in self.steps if x["state"] in ("done", "reused")]
            raise RuntimeError(f"{s['label']} failed: {str(exc)[:400]}. "
                               + (f"Done before it: {', '.join(done)}. " if done else "")
                               + f"`run recipe again={self.job_id}` goes on from here once it is fixed: finished "
                               "steps are reused.") from None
        if s["state"] == "running":
            s["state"] = "done"
        s["ended"] = time.time()
        self.save()
        return out

    def link(self, kind: str, jid: str, about: str | None = None) -> None:
        """Bind the plan's own step of ``kind`` to this job, when the approved plan has one: the board then shows the
        run's evals on the steps the person approved. A plan without one runs them under the run's step."""
        from opentrain.kernel.plan import PlanError, link, require

        try:
            sid = require(self.ctx.project, self.ctx.session_id, kind, about=about)
            if str(sid).startswith("a"):  # an added "run again" row, not a step the person planned
                return
            link(self.ctx.project, self.ctx.session_id, sid, jid)
        except PlanError:
            pass
        except Exception:  # noqa: BLE001 - where the board files a job never stops the run
            pass

    def scored(self, s: dict[str, Any], model: str, about: str = "base") -> None:
        """Score ``model`` on the run's rows into step ``s``."""
        jid = self.eval(self.name, model, **({"split": self.split} if self.split else {}))
        s["job"] = jid
        self.save()
        self.link("eval", jid, about)
        r = self.wait(jid).get("result") or {}
        s.update(eval=r.get("eval"), score=r.get("mean_score"), pass_rate=r.get("pass_rate"),
                 rows=r.get("graded"), cost_usd=r.get("cost_usd"))

    def reuse(self, s: dict[str, Any], model: str) -> bool:
        """The held-out score the gate already reads for ``model``, into ``s``: a second eval would not replace it
        (``latest``), and each one spends one of the dataset's held-out slots."""
        from opentrain.evals.datasets import latest

        rec = None if self.split else latest(self.ctx.project.state, self.name, model)
        if not rec:
            return False
        sm = rec.get("summary") or {}
        s.update(state="reused", eval=rec["id"], score=sm.get("mean_score"), pass_rate=sm.get("pass_rate"),
                 rows=sm.get("graded", sm.get("rows")))
        return True

    def baseline(self, s: dict[str, Any]) -> None:
        if not self.reuse(s, self.pm):
            self.scored(s, self.pm)

    def train(self, s: dict[str, Any]) -> str:
        from opentrain.kernel.tools import data as D

        if self.version:
            s.update(state="reused", version=self.version)
            return self.version
        kw = {k: self.kw[k] for k in LOCKED if self.kw.get(k) is not None}
        settings = dict(self.kw.get("settings") or {})
        if self.method == "prompt":  # GEPA tunes the prompt of the model the baseline scored
            settings.setdefault("model", self.pm)
        res = self.call(lambda: D.dataset_train(self.ctx, self.name, method=self.method, skip_reason=self.skip_reason,
                                                settings=settings or None, **kw))
        jid = (res.metadata or {}).get("job_id")
        if not jid:  # a hand-written prompt (budget 0) is a version at once, no job
            try:
                v = json.loads(res.output).get("version")
            except (ValueError, AttributeError):
                v = None
            if not v:
                raise RuntimeError(res.output[:400])
            s["version"] = v
            return v
        s["job"] = jid
        j = self.jobs.get(jid)
        used = j.get("recipe") or {}
        if used:  # what training really used: the Run file's settings, so `again` trains the same way
            self.lock["training"] = {**{k: used.get(k) for k in LOCKED if used.get(k) is not None},
                                     "settings": used.get("extra") or {}}
        if j.get("recipe_hash"):
            was = self.lock.get("data_recipe_hash")
            if was and was != j["recipe_hash"]:  # `again` on data whose recipe changed: same settings, not same data
                s["note"] = f"the data recipe changed since run {self.lock.get('again_of')} ({was} -> {j['recipe_hash']})"
            self.lock["data_recipe_hash"] = j["recipe_hash"]
        self.save()
        done = self.wait(jid)
        v = (done.get("result") or {}).get("version") or done.get("version")
        if not v:
            raise RuntimeError(f"job {jid} ended without a version")
        s.update(version=v, cost_usd=done.get("cost_usd"))
        return v

    def compare(self, s: dict[str, Any], version: str) -> dict[str, Any]:
        from opentrain.evals.datasets import decide
        from opentrain.kernel.tools import data as D

        if self.split:  # a frozen test: the final slice is scored once, on the pick the agent names
            s["verdict"] = {"practice": True}
            return s["verdict"]
        d = decide(self.ctx.project.state, self.name, version, self.pm, rule=D._tf(self.ctx).gate)
        s["verdict"] = {"candidate_score": d.get("candidate_score"), "baseline_score": d.get("baseline_score"),
                        "gate_would_pass": bool(d.get("promote")), "reasons": d.get("reasons") or []}
        try:
            from opentrain.kernel.tools.artifacts import eval_comparison

            page = eval_comparison(self.ctx, after=version, before=self.pm)
            s["page"] = page.get("id") if isinstance(page, dict) else None
        except Exception as exc:  # noqa: BLE001 - the verdict stands without its page; the agent can make it
            s["page_error"] = str(exc)[:300]
        return s["verdict"]

    def run(self, job: JobContext) -> dict[str, Any]:
        self.job, self.job_id = job, job.job_id
        UNDER.set(job.job_id)
        self.save()
        self.step("baseline", self.baseline)
        version = self.step("train", self.train)
        self.step("eval", lambda s: self.reuse(s, version) or self.scored(s, version, "version"))
        verdict = self.step("compare", lambda s: self.compare(s, version))
        b, a = self.at("baseline"), self.at("eval")
        job.cost(self.spent(), "steps")
        return {"dataset": self.name, "method": self.method, "base": self.pm, "version": version,
                "baseline_score": b.get("score"), "score": a.get("score"), "rows": a.get("rows"), "verdict": verdict,
                "page": self.at("compare").get("page"), "run_file": f"recipe_runs/{self.job_id}.json",
                "cost_usd": self.spent()}

    def summary(self, r: dict[str, Any]) -> str:
        b, a, v = r.get("baseline_score"), r.get("score"), r.get("verdict") or {}
        moved = (f"{self.pm} {b:.3f} -> {r['version']} {a:.3f} ({a - b:+.3f})" if isinstance(a, (int, float))
                 and isinstance(b, (int, float)) else f"{r['version']} scored {a}")
        where = "practice rows" if v.get("practice") else "held-out rows"
        gate = ("" if v.get("practice") else
                " The gate would pass it." if v.get("gate_would_pass") else
                " The gate would refuse it: " + "; ".join(v.get("reasons") or ["no reason given"]) + ".")
        page = (f" The comparison page ({r['page']}) asks the person whether to ship it: ship nothing yourself."
                if r.get("page") else " No comparison page was made (`eval compare` makes it)." if not v.get("practice")
                else " The final slice was not used: `eval dataset split=final` scores your pick once, when you choose.")
        return (f"Recipe run on {self.name} ({r['method']}): {moved} on {r.get('rows')} {where}, ${r['cost_usd']:.2f} "
                f"spent{f' (estimated ${self.estimate:.2f})' if self.estimate else ''}.{gate}{page} Tell the person "
                f"in two lines, with these numbers. Run file {r['run_file']}: `run recipe again={self.job_id}` runs it "
                "again with the same settings.")


def tools() -> list[Tool]:
    S = schema
    return [Tool(
        KIND, "Job: run the chat's filed recipe end to end on a dataset, after one approval. It scores the base model "
        "on the held-out rows (or reuses the score the gate already reads), trains with the recipe's method and "
        "settings, scores the new version on the same rows, says what the gate would decide (nothing is promoted) and "
        "makes the comparison page, whose Ship it? is the person's. Each step is an ordinary job filed under the run; "
        "you are woken once, when it ends or a step fails, so start none of its steps yourself. Needs an approved plan "
        "step of kind train (prompt for a prompt recipe) priced at the whole run. Its Run file records what ran; "
        "`again=<job>` runs that file again with the same method and settings, reusing finished steps.",
        S({"name": {"type": "string", "description": "the dataset to train on (from the run file with again)"},
           "model": {"type": "string", "description": "how the base model is called (default modal/<base> on Modal)"},
           "again": {"type": "string", "description": "a recipe run's job id: run its Run file again"},
           "skip_reason": {"type": "string", "description": "why the recipe starts at its method (default: the "
                           "filed design's own reason)"}}),
        recipe_run, permission=lambda a: [], group="data")]

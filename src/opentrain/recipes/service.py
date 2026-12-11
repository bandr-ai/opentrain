"""The training service: what a run does (sample, build data, train, score, promote, charge), for every
caller alike: the chat agent's tools and the evaluator process use it directly. It owns the run's inputs (each chat's
training set, frozen per job), score names (``opentrain.evals.scores``), job launch and status, provenance
and the budget; coding tasks and datasets keep their own graders.
"""

from __future__ import annotations

import dataclasses
import json
import os
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from opentrain.data.tasks import HeldoutStore, Store
from opentrain.evals import gate as gate_mod
from opentrain.evals.evaluator import EvalCapReached, Evaluator, summarise
from opentrain.evals.registry import Registry
from opentrain.kernel.budget import BudgetExceeded, Ledger
from opentrain.kernel.home import repo_of
from opentrain.kernel.plugs import TrainSpec
from opentrain.kernel.record import RunRecord
from opentrain.kernel.trainfile import Trainfile, for_project


class ToolError(Exception):
    """A refusal or failure the model should read (budget, sealed data, a stale training set)."""



def training_token_cap(base_model: str, trainer: str, requested: int | None = None, data: Path | None = None) -> int:
    """Use Inkling's actual training context by default; keep other backends' established default. A training
    set of one-request examples (``data``'s manifest says ``unit: request``) defaults to
    ``REQUEST_MAX_TOKENS`` (32k), capped at the model's context: most requests then train whole."""
    import re

    from opentrain.recipes.models import get

    peft = re.search(r":peft:(\d+)(?::|$)", base_model)
    model = get(base_model.split(":")[0])
    limit = int(peft.group(1)) if peft else (model.context if model else None)
    default = limit if trainer == "tinker" and base_model.startswith("thinkingmachines/") and limit else TrainSpec.max_tokens
    if data is not None and _unit(data) == "request":
        from opentrain.recipes.data.diagnostics import REQUEST_MAX_TOKENS

        default = max(default, min(REQUEST_MAX_TOKENS, limit or REQUEST_MAX_TOKENS))
    value = default if requested is None else requested
    if not isinstance(value, int) or isinstance(value, bool) or value < 2:
        raise ValueError("max_tokens must be an integer of at least 2")
    if limit and value > limit:
        raise ValueError(f"max_tokens={value} exceeds {base_model}'s context limit of {limit}")
    return value


def _manifest(data: Path) -> dict[str, Any]:
    try:
        m = json.loads(data.with_name("manifest.json").read_text())
    except (OSError, ValueError):
        return {}
    return m if isinstance(m, dict) else {}


def _unit(data: Path) -> str | None:
    """What one example of a built training set is (``request`` for the person's requests), from its manifest."""
    return _manifest(data).get("unit")


def _freeze_training_data(state: Path, data: Path, manifest: Path, run_id: str) -> tuple[Path, dict[str, Any]]:
    """A copy of the training set and its manifest for this job alone, with the hashes of the data and of
    the held-out set at launch. A later data_build replaces data/train.jsonl; the job, the version it
    makes and the checks on that version keep pointing at exactly what was trained on."""
    import hashlib
    import shutil

    body = data.read_bytes()
    sha = hashlib.sha256(body).hexdigest()
    folder = state / "data" / "runs" / f"{run_id}-{sha[:12]}"
    folder.mkdir(parents=True, exist_ok=True)
    frozen = folder / "train.jsonl"
    if not frozen.exists():
        shutil.copyfile(data, frozen)
    shutil.copyfile(manifest, folder / "manifest.json")
    held = sorted(HeldoutStore(state).ids())
    snap = {"data": str(frozen), "data_sha256": sha,
            "heldout_sha256": hashlib.sha256("\n".join(held).encode()).hexdigest(), "heldout_count": len(held)}
    (folder / "snapshot.json").write_text(json.dumps(snap, indent=1))
    return frozen, snap


def _smoke_cut(data: Path, kw: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    """A smoke run's training set and settings: only its length shrinks. SFT and rejection keep the longest
    rows, enough for a few optimizer steps at the real batch size, one epoch (the longest rows are the ones that
    find an out-of-memory); RL and distillation run a few steps of their own loop."""
    from opentrain.kernel.failures import SMOKE_STEPS

    method = kw.get("method") or "sft"
    if method in ("rl", "opd"):
        return data, {**kw, "extra": {**(kw.get("extra") or {}), "steps": SMOKE_STEPS}}
    rows = [ln for ln in data.read_text().splitlines() if ln.strip()]
    keep = sorted(rows, key=len, reverse=True)[: int(kw.get("batch_size") or TrainSpec.batch_size) * SMOKE_STEPS]
    out = data.with_name("smoke.jsonl")
    out.write_text("\n".join(keep) + "\n")
    return out, {**kw, "epochs": 1}


def _same_data(a: Any, b: Any) -> bool:
    """Two launches trained on the same examples (their frozen training sets hash the same)."""
    return bool(a and b and a.get("data_sha256") and a.get("data_sha256") == b.get("data_sha256"))


def _known(att: Any) -> bool:
    """Whether what an attempt did was kept: a diff or its messages. A container attempt that ended before
    writing its trajectory has neither, and is not evidence that the model made no edits."""
    return bool((att.patch or "").strip() or att.messages)


def _edited(att: Any) -> bool:
    """An attempt made in a container keeps its trajectory, not a diff: did it write or edit anything?"""
    return any(c.get("function", {}).get("name") in ("edit", "write", "edit_file", "write_file")
               for m in att.messages or [] for c in m.get("tool_calls") or [])


class _SerialRun:
    """A run record written from two scoring threads at once (a version and the base beside it): its events are
    a hash chain appended read-then-write, so writes take turns."""

    def __init__(self, run: Any):
        import threading

        self._run, self._lock = run, threading.Lock()

    def add(self, *a: Any, **k: Any) -> Any:
        with self._lock:
            return self._run.add(*a, **k)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._run, name)


def _sealed_event(e: dict[str, Any]) -> dict[str, Any]:
    """A run event as the chat may read it: an eval's per-task rows (which held-out task passed or failed) are
    left out, its counts and aggregate behavior kept. Which tasks fail could steer data and task choice toward
    the sealed set."""
    if e.get("kind") not in ("eval", "eval_stopped") or not isinstance(e.get("data"), dict) or "scores" not in e["data"]:
        return e
    data = {k: v for k, v in e["data"].items() if k != "scores"}
    return {**e, "data": {**data, "per_task": "withheld: held-out task ids stay with the evaluator"}}


class RunService:
    def __init__(self, state: Path, role: str, run_id: str | None, tf: Trainfile | None = None):
        self.state, self.role = state, role
        self.tf = tf or for_project(repo_of(state))
        self.record = RunRecord(state)
        self.run = self.record.get(run_id) if run_id else self.record.open(f"mcp:{role}", {"goal": self.tf.goal})
        self.ledger = Ledger(state, self.tf.budget)

    # ------------------------------------------------------------------ tools

    def t_record_query(self, run_id: str | None = None, last: int = 5) -> Any:
        if run_id:
            return [_sealed_event(e) for e in self.record.get(run_id).events()]
        out = []
        for i, r in enumerate(self.record.runs()):
            if i >= last:
                break
            ev = r.events()
            gate = next((e["data"] for e in reversed(ev) if e["kind"] == "gate"), None)
            out.append({"run_id": r.run_id, "trigger": ev[0]["data"].get("trigger") if ev else None,
                        "spent": r.spent(), "gate": gate, "closed": r.closed,
                        "notes": [e["data"].get("text") for e in ev if e["kind"] == "note"][-5:]})
        return out

    def t_tasks_list(self, family: str | None = None) -> Any:
        from opentrain.data.tier import mix, tier_of

        rows = []
        for t in Store(self.state):
            if family and t.family != family:
                continue
            rows.append({"task_id": t.task_id, "family": t.family, "created_at": t.created_at,
                         "tier": tier_of(t), "instruction": t.instruction[:300], "test_command": t.test_command})
        return {"tasks": rows, "heldout_count": len(HeldoutStore(self.state).ids()), "tiers": mix(self.state)}

    def t_tasks_mine(self, include_repairable: bool = False, say: Any = None, progress: Any = None) -> Any:
        """``say`` gets every line as it happens (the job's log); ``progress(fraction, detail)`` the job's bar.
        Counts are this run's; ``store`` holds the stores' totals by source and by repo."""
        from opentrain.data.mine import REJECTIONS, report
        from opentrain.evals.personal import report as personal_report
        from opentrain.evals.runners import mine_step

        out = mine_step(self.state, self.tf, self.run, say or (lambda line: None), include_repairable,
                        progress=progress)
        r = out["report"]
        return {"sessions": r["sessions"], "new_tasks": len(out["new"]), "new_sealed": len(out["new_sealed"]),
                "already_in_store": r["kept"], "rejected": r["rejected"], "rejected_reasons": out["rejected"],
                "skipped": r["skipped"], "skipped_reasons": out["skipped"], "store": out["store"],
                "split": out["split"], "rejections": report(r["rows"]),
                "rejections_log": str(self.state / REJECTIONS), "personal_eval": personal_report(self.state)}

    def t_sample_run(self, task_ids: list[str] | None = None, n: int = 4, teacher: str = "base",
                     cancelled: Any = None, where: str = "local") -> Any:
        """``teacher``: "frontier" (the user's Claude Code or Codex, headless), "base" (the untrained base
        model: through the Trainfile's provider, else served on its trainer) or a trained version (v1, v2...),
        served the way the evaluator serves it. Attempts on training tasks only."""
        from opentrain.evals.evaluator import eval_workers
        from opentrain.evals.runners import parse_provider, teacher_runner
        from opentrain.evals.sample import filter_tasks, sample

        store = Store(self.state)
        ids = task_ids or store.ids()
        missing = [i for i in ids if i not in store]
        if missing:
            raise ToolError(f"not training tasks: {', '.join(missing[:5])}")
        if teacher == "frontier":
            runner, who = teacher_runner(dataclasses.replace(self.tf, provider=None))
        elif teacher == "base":
            if parse_provider(self.tf.provider) is not None:
                runner, who = teacher_runner(self.tf)
            else:
                runner, who = self._base_runner(), f"base model ({self.tf.base_model})"
        else:
            reg = Registry(self.state)
            from opentrain.evals.registry import RegistryError

            try:
                version = reg.get(teacher)
            except RegistryError:
                raise ToolError(f"teacher must be frontier, base or a trained version; there is no version {teacher}") from None
            try:
                runner, who = self._runner_for(version), f"trained {teacher}"
            except Exception as exc:  # noqa: BLE001 - a version that cannot be served says why
                raise ToolError(f"could not serve {teacher}: {exc}") from None
        from collections import Counter

        with self._serving(runner, f"serving {who} for sampling") as charged:
            try:
                if where != "local":  # pi in each task's own container, through Harbor
                    from opentrain.evals.harbor import HarborError
                    from opentrain.evals.sample import sample_harbor

                    ep = getattr(runner, "endpoint", None)
                    if ep is None:
                        raise ToolError("only a served model (base or a trained version) runs in containers; "
                                        "frontier attempts run with where=local")
                    try:
                        atts = sample_harbor([store.get(i) for i in ids], ep, n, self.state, where=where,
                                             name=getattr(runner, "name", "") or who, run=self.run,
                                             instructions=getattr(runner, "instructions", None),
                                             base_model=self.tf.base_model)
                    except HarborError as exc:
                        raise ToolError(str(exc)) from None
                else:
                    atts = sample([store.get(i) for i in ids], runner, n, self.state, self.ledger, self.run,
                                  workers=eval_workers(), cancelled=cancelled)
            except BudgetExceeded as exc:
                raise ToolError(str(exc)) from None
        gpu = charged[0]
        fr = filter_tasks(atts)
        return {"teacher": who, "attempts": len(atts), "passed": sum(a.passed is True for a in atts),
                "ungraded": sum(not a.graded for a in atts),
                "ended": dict(Counter(a.end_reason or "?" for a in atts)),
                "model_errors": sorted({(a.error or "")[:200] for a in atts if a.end_reason == "model_error"})[:3],
                "no_edits": sum(1 for a in atts if _known(a) and not (a.patch or "").strip() and not _edited(a)),
                "no_record": sum(1 for a in atts if not _known(a)),
                "where": where,
                "gpu_cost_usd": gpu,
                "never_passed": fr.none_passed, "always_passed": fr.all_passed, "rates": fr.rates}

    HOLD_SECONDS = 1800  # reserved up front for serving: half an hour of the GPU, settled to what was used

    def _serving_rate(self, runner: Any) -> float:
        """$/s of the GPU serving ``runner``'s model on the person's own account (Modal or RunPod), else 0.
        Attempts on a served model report no token price, so without this the budget would not see the GPU."""
        ep = getattr(runner, "endpoint", None)
        url = (ep.base_url or "") if ep is not None else ""
        if ".modal.run" in url:
            from opentrain.recipes.backends.modal_backend import rate, serve_gpu

            return rate(serve_gpu(self.tf.base_model, self.tf.serve_gpus))
        if ".proxy.runpod.net" in url:
            from opentrain.recipes.backends.runpod_backend import hourly

            return hourly(self.tf.base_model) / 3600
        return 0.0

    @contextmanager
    def _serving(self, runner: Any, what: str):
        """Hold the budget for serving before the GPU is used (refused when the budget cannot cover it), and
        settle the real time afterwards, on success, failure or cancellation alike. Yields a list that gets
        the dollars charged. An upper bound: the whole wait (cold start included) at the GPU's list price."""
        per_s, t0, out = self._serving_rate(runner), time.time(), [0.0]
        rid = None
        if per_s > 0:
            hold = round(per_s * self.HOLD_SECONDS, 4)
            try:
                rid = self.ledger.reserve(min(hold, max(self.ledger.remaining(self.run.run_id), 0.0)) or hold,
                                          what, self.run.run_id)
            except BudgetExceeded as exc:
                raise ToolError(f"no budget left to serve the model: {exc}") from None
        try:
            yield out
        finally:
            if rid:
                seconds = max(0.0, time.time() - t0)
                usd = round(per_s * seconds, 4)
                self.ledger.settle(rid, usd)
                if usd > 0:
                    self.run.add("spend", usd=usd, what=what, seconds=round(seconds, 1))
                out[0] = usd

    def t_data_build(self, task_ids: list[str] | None = None, traces: str = "auto",
                     recipe: dict[str, Any] | None = None) -> Any:
        """Build trace SFT data independently; serialize only the data/split boundary with miners."""
        from opentrain.data.tasks import store_lock

        with store_lock(self.state):
            return self._data_build(task_ids, traces, recipe)

    def _data_build(self, task_ids: list[str] | None, traces: str, recipe: dict[str, Any] | None) -> Any:
        """``traces``: "auto" (imported trace examples scoring at or above the recipe's ``traces.min_score``,
        default 0.5, best first), "all" (every one, whatever its score), "themes" (only requests a chosen theme
        points at), or "none". Teacher passes on training tasks always come first."""
        from opentrain.evals.sample import load_attempts, shortest_per_model
        from opentrain.kernel.tools.coding import public_examples, request_training_examples
        from opentrain.recipes.data.recipe import DataRecipe
        from opentrain.recipes.data.sft import build_sft

        try:
            dr = DataRecipe.parse(recipe)
        except ValueError as exc:
            raise ToolError(str(exc)) from None
        chosen = shortest_per_model([a for a in load_attempts(self.state, task_ids) if dr.keeps(a)])
        floor = 0.0 if traces == "all" else dr.traces.get("min_score")
        extra, dropped = ([], {}) if traces == "none" else request_training_examples(
            self.state, themes_only=traces == "themes", min_score=floor, top=dr.traces.get("top"))
        public = public_examples(self.state) if traces != "none" and (dr.mix or {}).get("public", 0) > 0 else []
        for ex in extra:
            ex.setdefault("meta", {})["source"] = "traces"
        public = [{**ex, "meta": {"source": "public"}} for ex in public]
        extra = extra + public
        if not chosen and not extra:
            raise ToolError("no verified passes and no imported trace examples yet; run sample_run, or traces_import")
        from opentrain.kernel.runspace import training_set

        m = build_sft(chosen, self.state, training_set(self.state, self.run.run_id)[0], run=self.run, extra=extra,
                      recipe=dr)
        out = {k: m[k] for k in ("file", "examples", "sha256", "skipped", "diagnostics")}
        out["recipe_hash"], out["recipe_steps"], out["sources"] = m["recipe_hash"], m["recipe_steps"], m["sources"]
        # Count what is in the file, after the recipe's filters and dedup, by where each row came from.
        kept = m.get("sources") or {}
        out["from_teacher"], out["from_traces"] = kept.get("attempts", 0), kept.get("traces", 0)
        out["from_public"] = kept.get("public", 0)
        total = sum(kept.values())
        if total:  # what share of the file each source is: say it in the data card
            out["shares"] = {k: round(v / total, 3) for k, v in kept.items() if v}
        if public_examples(self.state) and traces != "none":
            from opentrain.kernel.tools.coding import public_sources

            out["public_sources"] = public_sources(self.state)
            if not public:
                out["public_note"] = ("public trajectories are imported but not in this build: the recipe's mix "
                                      "gives public no weight (set mix.public to include them)")
        capped = (m["diagnostics"].get("session_cap") or {}).get("left_out")
        if capped:
            dropped = {**dropped, f"over the {m['diagnostics']['session_cap']['max_share']:.0%} share of "
                                  "your requests beside teacher passes": capped}
        if dropped:
            out["traces_left_out"] = dropped
        return out

    def t_train_launch(self, epochs: int | None = None, lora_rank: int | None = None,
                       learning_rate: float | None = None, method: str | None = None,
                       extra: dict[str, Any] | None = None, batch_size: int | None = None,
                       smoke: bool = False, max_tokens: int | None = None,
                       measured: dict[str, Any] | None = None) -> Any:
        """``measured``: what a passed smoke run of these settings measured (its ``seconds_per_step`` and ``gpu``);
        a trainer that can (``quote``) prices the run from it instead of its throughput estimate."""
        from opentrain.data.tasks import store_lock

        with store_lock(self.state):
            return self._train_launch(epochs, lora_rank, learning_rate, method, extra, batch_size, smoke, max_tokens,
                                      measured)

    def _train_launch(self, epochs: int | None, lora_rank: int | None, learning_rate: float | None,
                      method: str | None, extra: dict[str, Any] | None, batch_size: int | None,
                      smoke: bool, max_tokens: int | None, measured: dict[str, Any] | None = None) -> Any:
        from opentrain.kernel.runspace import training_set
        from opentrain.recipes.backends import get_backend

        data, manifest = training_set(self.state, self.run.run_id)  # this chat's own training set
        if not data.exists() or not data.read_text().strip():
            raise ToolError("no training set in this chat yet; run data_build first")
        used = {t["task_id"] for t in json.loads(manifest.read_text()).get("tasks", [])} if manifest.exists() else set()
        leaked = used & set(HeldoutStore(self.state).ids())
        if leaked or not manifest.exists():
            raise ToolError("the training set is stale (built before the held-out split changed); run data_build again")
        backend = get_backend(self.tf.trainer, self.state)
        ok, why = backend.available()
        if not ok:
            raise ToolError(f"backend {self.tf.trainer} unavailable: {why}")
        from opentrain.kernel.plugs import trainer_defaults
        from opentrain.recipes.frameworks import split_choice

        framework, settings = split_choice(extra, getattr(self.tf, "framework", ""))
        kw = {**trainer_defaults(self.tf.trainer, method),
              **{k: v for k, v in {"epochs": epochs, "lora_rank": lora_rank, "learning_rate": learning_rate,
                                   "method": method, "extra": settings if extra is not None else None,
                                   "batch_size": batch_size}.items()
                 if v is not None}}
        manifest_data = data  # the built set beside its manifest, before the job's frozen copy
        data, snapshot = _freeze_training_data(self.state, data, manifest, self.run.run_id)
        name = f"opentrain-{self.run.run_id}"
        if smoke:  # the real run cut short: same GPU, batch and sequence length, a few steps
            data, kw = _smoke_cut(data, kw)
            name += "-smoke"
        spec = TrainSpec(base_model=self.tf.base_model, data=data, name=name, framework=framework,
                         max_tokens=training_token_cap(self.tf.base_model, self.tf.trainer, max_tokens, data=manifest_data),
                         **kw)
        resumed = None if smoke else self._resume_from(spec, snapshot)  # a smoke run always starts fresh
        if resumed:
            from dataclasses import replace

            spec = replace(spec, extra={**spec.extra, "resume_from": resumed})
        from opentrain.recipes.backends.caps import fits

        too_long = fits(self.tf.trainer, spec)
        if too_long:
            raise ToolError(too_long)
        note = None
        try:
            if hasattr(backend, "quote"):
                q = backend.quote(spec, measured)
                est, note = q["usd"], q["note"]
            else:
                est = backend.estimate(spec)
        except (ValueError, RuntimeError) as exc:
            raise ToolError(str(exc)) from None
        try:
            rid = self.ledger.reserve(est, f"training on {self.tf.trainer}", self.run.run_id)
        except BudgetExceeded as exc:
            raise ToolError(str(exc)) from None
        try:
            job_id = backend.launch(spec)
        except Exception as exc:  # noqa: BLE001 - nothing started: give the reserved budget back, then report
            self.ledger.release(rid)  # nothing started: the reserved budget is free again
            raise ToolError(f"could not start training: {exc}") from None
        from opentrain.recipes.frameworks import framework_of

        self.run.add("job", job_id=job_id, backend=self.tf.trainer, framework=framework_of(spec, self.tf.trainer),
                     state="launched", estimate_usd=est,
                     reservation=rid, spec={k: str(v) for k, v in asdict(spec).items()}, data_snapshot=snapshot)
        return {"job_id": job_id, "estimate_usd": est, **({"estimate": note} if note else {}),
                **({"smoke": True} if smoke else {}),
                **({"resumes": resumed} if resumed else {})}

    def _resume_from(self, spec: TrainSpec, snapshot: Any) -> str | None:
        """The job this launch goes on from: one named in ``extra.resume_from``, else this run's latest
        training job on the same trainer, base model, method and data when it ended without finishing
        (failed, cancelled) and left a save. A finished run is never resumed: training again is a new run."""
        if spec.extra.get("resume_from"):
            return str(spec.extra["resume_from"])
        from opentrain.recipes.backends import JobStore

        jobs = [e["data"] for e in self.run.events() if e["kind"] == "job" and e["data"].get("state") == "launched"]
        for prev in reversed(jobs):
            if prev.get("backend") != self.tf.trainer:
                continue
            p = prev.get("spec") or {}
            same = (p.get("base_model") == spec.base_model and p.get("method") == spec.method
                    and str(p.get("lora_rank")) == str(spec.lora_rank) and _same_data(prev.get("data_snapshot"), snapshot))
            try:
                rec = JobStore(self.state).load(prev["job_id"])
            except (OSError, ValueError, KeyError):
                return None
            if same and rec.get("state") in ("failed", "cancelled") and rec.get("resume"):
                return prev["job_id"]
            return None  # only the latest job of this trainer is a candidate
        return None

    def _job_event(self, job_id: str) -> dict[str, Any]:
        for e in self.run.events():
            if e["kind"] == "job" and e["data"].get("job_id") == job_id and e["data"].get("state") == "launched":
                return e["data"]
        raise ToolError(f"job {job_id} was not launched in this run")

    def t_train_status(self, job_id: str) -> Any:
        from opentrain.recipes.backends import get_backend

        launched = self._job_event(job_id)
        st = get_backend(launched["backend"], self.state).status(job_id)
        out: dict[str, Any] = {"state": st.state, "progress": st.progress, "cost_usd": st.cost_usd,
                               "detail": st.detail, "logs": st.logs[-10:], "loss": st.loss,
                               "reward": st.reward}
        why = self._note(job_id, "cancel")
        if why and st.done:
            out["why"] = why  # why the server ended it, for the agent and the user
        limit = launched["estimate_usd"] + self.ledger.remaining(self.run.run_id)
        if not st.done and st.cost_usd > limit:
            backend = get_backend(launched["backend"], self.state)
            asked = self._stop_asked(job_id)
            # first ask the job to end at its next step and keep its adapter; cancel only if it runs on
            if asked is None and hasattr(backend, "stop_early") and backend.stop_early(job_id):
                self._stop_asked(job_id, time.time())
                self._note(job_id, "cancel", f"the server asked it to stop early: it cost ${st.cost_usd:.2f}, past "
                                             f"what the budget had left for it (${limit:.2f})")
                out["stopping"] = "over budget: ending at the next step, keeping the adapter trained so far"
            elif asked is None or time.time() - asked > 900 or st.cost_usd > limit * 1.25 + 0.25:
                backend.cancel(job_id)
                out["cancelled"] = "over budget"
                self._note(job_id, "cancel", f"the server stopped it: it cost ${st.cost_usd:.2f}, past what the "
                                             f"budget had left for it (${limit:.2f})")
        if st.done and not any(e["kind"] == "job" and e["data"].get("job_id") == job_id
                               and e["data"].get("state") in ("succeeded", "failed", "cancelled")
                               for e in self.run.events()):
            self.ledger.settle(launched["reservation"], st.cost_usd)
            self.run.add("spend", usd=st.cost_usd, what=f"training job {job_id}")
            self.run.add("job", job_id=job_id, backend=launched["backend"], state=st.state)
            if st.state == "succeeded" and st.checkpoint:
                rank = int((launched.get("spec") or {}).get("lora_rank") or 32)
                v = Registry(self.state).add(run_id=self.run.run_id, base_model=self.tf.base_model,
                                             backend=launched["backend"], checkpoint=st.checkpoint,
                                             serving={"lora_rank": rank})
                self.run.add("checkpoint", version=v.version, checkpoint=st.checkpoint)
                out["version"] = v.version
        return out

    def _note(self, job_id: str, kind: str, text: str | None = None) -> str | None:
        """A short note kept beside a job (why the server stopped it)."""
        p = self.state / "jobs" / f"{job_id}.{kind}-why"
        if text is not None:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
            return text
        try:
            return p.read_text()
        except OSError:
            return None

    def _stop_asked(self, job_id: str, at: float | None = None) -> float | None:
        """When this job was asked to stop early (kept beside the job's own record)."""
        p = self.state / "jobs" / f"{job_id}.stop"
        if at is not None:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(str(at))
            return at
        try:
            return float(p.read_text())
        except (OSError, ValueError):
            return None

    def _runner_for(self, version):
        """Who attempts tasks as ``version``: a trained one served, or a prompt version (the base or a trained
        version, with the prompt's instructions after the agent's own system prompt)."""
        from opentrain.evals.runners import specialist_runner

        if version.is_prompt and version.checkpoint == "base":
            runner = self._base_runner()
            runner.instructions, runner.name = version.system_prompt, version.model_name
            return runner
        from opentrain.recipes.backends.modal_backend import serve_gpu

        # served on the GPU this run's Trainfile names (the chat's pick in a scoring process), as the base was
        return specialist_runner(version, state=self.state, gpus=serve_gpu(version.base_model, self.tf.serve_gpus))

    def _base_runner(self):
        """The untrained student (the Trainfile's base model) on its trainer's serving, as a coding agent."""
        from opentrain.evals.runtime import DirectRunner
        from opentrain.serve.serving import ServingError

        base, trainer = self.tf.base_model, self.tf.trainer
        try:
            if trainer in ("modal", "runpod"):
                from opentrain.recipes.backends.modal_backend import serve_gpu

                gpu = serve_gpu(base, self.tf.serve_gpus)  # the Trainfile's `serve gpu`, else by model size
            if trainer == "modal":
                from opentrain.recipes.backends import modal_backend

                ep = modal_backend.endpoint(base, gpu=gpu)
                modal_backend.wait_ready(ep)
            elif trainer == "runpod":
                from opentrain.recipes.backends import runpod_backend

                ep = runpod_backend.endpoint(base, gpu=gpu)
            elif trainer == "tinker":  # Tinker serves the base too: no GPU to start, nothing on Modal
                from opentrain.recipes.backends import tinker

                ep = tinker.base_endpoint(base, self.state)
            elif trainer == "river":  # River serves its base models too
                from opentrain.kernel.plugs import Endpoint
                from opentrain.recipes.backends import river

                ep = Endpoint(base_url=river.OPENAI_BASE, model=base, api_key_env=river.KEY_ENV)
            else:
                raise ToolError(f"scoring the untrained {base} needs it served on modal, runpod, tinker or river; the trainer is "
                                f"{trainer}")
        except (ServingError, RuntimeError) as exc:
            raise ToolError(f"could not serve {base}: {exc}") from None
        if ep.api_key_env and not os.environ.get(ep.api_key_env):
            raise ToolError(f"the Trainfile's trainer is {trainer}, so the base model is called on {trainer}, and there is "
                            f"no {trainer} key ({ep.api_key_env} is not set). Connect {trainer} (key_request), or change "
                            "the Trainfile's trainer to where the model actually runs (modal or runpod).")
        return DirectRunner(ep, max_steps=60, name=f"base:{base}")

    def _scores(self, version: str) -> list[gate_mod.Score]:
        from opentrain.evals.evaluator import EvalBroken
        from opentrain.evals.runners import baseline_name

        reg = Registry(self.state)
        if version == "base":
            ev = Evaluator(self.state, self.tf.eval_cap)
            name = f"base:{self.tf.base_model}"
            try:
                ev.check_tasks()  # before the model starts: the checks never call it
                runner = self._base_runner()
                with self._serving(runner, f"serving {name} for its held-out score"):
                    scores = ev.request(runner, name, self.run)
            except (EvalCapReached, EvalBroken) as exc:
                raise ToolError(str(exc)) from None
            ev.save_scores(name, scores)
            return scores
        if version == baseline_name(self.tf, reg):
            raise ToolError(f"{version} is the live version; its scores are the baseline and are not re-requested here")
        ev = Evaluator(self.state, self.tf.eval_cap)
        name = f"base:{self.tf.base_model}"
        beside = None
        try:
            ev.check_tasks()  # before the model starts: the checks never call it
            v = reg.get(version)
            runner = self._runner_for(v)
            with self._serving(runner, f"serving {version} for its held-out score"):
                if not v.is_prompt and ev.requests_used(self.run) < ev.cap:  # at the cap, request refuses first
                    self._canary(runner, version)  # training tasks first: a broken model never reaches the sealed set
                baseline = ev.scores_for(name)
                if baseline is None:  # no base score yet: score it at the same time, on the same containers
                    if ev.requests_used(self.run) + 2 > ev.cap:
                        # both requests are counted before either starts: two threads must not both pass the cap
                        raise ToolError(f"scoring {version} needs base scored too (2 eval requests) and the run's "
                                        f"eval cap ({ev.cap}) leaves fewer; raise eval_cap or score base first")
                    ev.share = 2
                    beside = self._score_base_beside(name)
                scores = ev.request(runner, f"opentrain/{version}", self.run,
                                    behavior_baseline=baseline if baseline is not None else beside["ev"].live,
                                    data_stats=self._data_stats(v))
        except (EvalCapReached, EvalBroken) as exc:
            self._join_base(beside)
            raise ToolError(str(exc)) from None
        except BaseException:
            self._join_base(beside)
            raise
        ev.save_scores(version, scores)
        self.last_probe = ev.last_probe
        self.base_beside = self._join_base(beside)
        return scores

    def _canary(self, runner: Any, version: str) -> dict[str, Any] | None:
        """Before the sealed eval of a trained version: the version and the base on the same few training tasks
        (``sample.canary_tasks``, never sealed), compared on edit rate and steps (``behavior.compare``). When the
        version edits less than half as often, or takes less than half the steps, the sealed eval is not started:
        it would only measure a broken model and use one of the run's evals. The base's canary is kept and reused."""
        from opentrain.evals.gate import Score
        from opentrain.evals.sample import behave, canary_tasks
        from opentrain.evals.scores import file_stem
        from opentrain.kernel.state import write_json
        from opentrain.recipes.data.behavior import compare

        tasks = canary_tasks(self.state)
        if not tasks:
            self.run.add("behavior_probe", model=version, pool="training", skipped="no training tasks")
            return None
        from opentrain.recipes.scaffolds import DEFAULT, get

        # both run in the agent the sealed eval serves them in (pi) and training data is written for: a model
        # trained on pi's tools, measured with other tools, calls ones that are not there and never edits
        sc = get(DEFAULT)
        if hasattr(runner, "scaffold"):
            runner.scaffold = sc
        base_name = f"base:{self.tf.base_model}"
        path = self.state / "canary" / f"{file_stem(base_name)}-{sc.name}.json"
        digests = {t.task_id: t.digest() for t in tasks}
        try:
            saved = [Score(**s) for s in json.loads(path.read_text())]
        except (OSError, ValueError, TypeError):
            saved = []
        base = [s for s in saved if digests.get(s.task_id) == s.task_digest and s.graded]
        todo = [t for t in tasks if t.task_id not in {s.task_id for s in base}]
        from opentrain.kernel.progress import log_line

        log_line(f"quick check before the sealed eval: {version} on {len(tasks)} training tasks, beside the base"
                 + (f" (the base's {len(base)} are saved from before)" if base and not todo else ""))
        if todo:
            base_runner = self._base_runner()
            if hasattr(base_runner, "scaffold"):
                base_runner.scaffold = sc
            with self._serving(base_runner, f"serving {base_name} for the canary"):
                base += behave(todo, base_runner, log=log_line, who="base",
                               keep=self.state / "canary" / "attempts" / file_stem(base_name))
            write_json(path, [asdict(s) for s in base])
        cand = behave(tasks, runner, log=log_line, who=version, keep=self.state / "canary" / "attempts" / version)
        log_line(f"quick-check transcripts: canary/attempts/{version}/ (training tasks, readable)")
        probe = compare(base, cand, keys=("median_tool_calls", "edit_share"))
        self.run.add("behavior_probe", model=version, pool="training", tasks=len(tasks), **probe)
        if probe.get("shared_tasks"):
            b, c = probe["base"], probe["candidate"]
            log_line(f"quick check done: {version} edited files in {c['edit_share']:.0%} of attempts (base "
                     f"{b['edit_share']:.0%}), median {c['median_tool_calls']} tool calls (base {b['median_tool_calls']})"
                     + ("; the sealed eval is not started" if probe["collapsed"] else "; starting the sealed eval"))
        if not probe["shared_tasks"]:
            raise ToolError(f"the canary could not run: none of {len(tasks)} training-task attempts by {version} and "
                            "the base reached a model (see the job log). The sealed eval was not started; check the "
                            "endpoint and try eval_request again.")
        if probe["collapsed"]:
            b, c = probe["base"], probe["candidate"]
            raise ToolError(
                f"{version} failed the canary, so the sealed eval was not started (no eval was used). On "
                f"{probe['shared_tasks']} training tasks it edited files in {c['edit_share']:.0%} of attempts "
                f"(base {b['edit_share']:.0%}) with a median of {c['median_tool_calls']} tool calls (base "
                f"{b['median_tool_calls']}): it stops before doing the work. Look at the training set "
                "(`run build` diagnostics: share ending in a verified edit, loss on talk vs edits), fix the data, "
                "train again, then score the new version.")
        return probe

    def _score_base_beside(self, name: str) -> dict[str, Any]:
        """Score the base model in a thread beside a version's score (the version's behavior check reads the base's
        attempts as they land). Its attempts stay out of the job's attempt record, which follows the version; its
        progress lines go to the job log."""
        import threading

        from opentrain.kernel.progress import carry, observing, say

        if not isinstance(self.run, _SerialRun):
            self.run = _SerialRun(self.run)
        base_ev = Evaluator(self.state, self.tf.eval_cap, share=2)
        out: dict[str, Any] = {"ev": base_ev, "name": name}
        say(f"{name} has no score on these sealed tasks yet: scoring it at the same time, sharing the containers")

        def work() -> None:
            try:
                with observing(None):
                    runner = self._base_runner()
                    with self._serving(runner, f"serving {name} for its held-out score"):
                        scores = base_ev.request(runner, name, self.run)
                base_ev.save_scores(name, scores)
                out["scores"] = scores
            except BaseException as exc:  # noqa: BLE001 - reported beside the version's score, never lost
                out["error"] = str(exc) or type(exc).__name__
                base_ev.live.failed(out["error"])

        out["thread"] = threading.Thread(target=carry(work), daemon=True, name="score base beside")
        out["thread"].start()
        return out

    @staticmethod
    def _join_base(beside: dict[str, Any] | None) -> dict[str, Any] | None:
        """Wait for the base scored beside a version (its containers must not outlive the evaluator process);
        its summary, or why it failed."""
        if not beside:
            return None
        from opentrain.kernel.progress import check

        while beside["thread"].is_alive():
            beside["thread"].join(2.0)
            check()
        if "scores" in beside:
            return {"name": beside["name"], **summarise(beside["scores"])}
        return {"name": beside["name"], "error": beside.get("error") or "did not finish"}

    def _data_stats(self, version: Any) -> dict[str, Any] | None:
        """How the version's training data behaves (tool calls per episode, edit share), from the training set
        frozen when its job launched, for the behavior check's "trained on X, did Y"."""
        if getattr(version, "is_prompt", False) or not getattr(version, "run_id", None):
            return None
        from opentrain.kernel.integrity import _snapshot
        from opentrain.recipes.data.behavior import data_stats

        snap = _snapshot(self.state, version.run_id)
        return data_stats(snap.get("data")) if snap else None

    def t_version_register(self, source: str, base_model: str | None = None, kind: str = "auto",
                           dataset: str | None = None) -> Any:
        """Weights made outside OpenTrain as a version: checked to be there first, with where they came from
        recorded, so `eval dataset` and the gate work on them like on a version trained here."""
        from opentrain.evals.registry import RegistryError, resolve_outside

        if dataset:
            from opentrain.data.datasets import DatasetError, Datasets

            try:
                Datasets(self.state).meta(dataset)
            except DatasetError as exc:
                raise ToolError(str(exc)) from None
        try:
            found = resolve_outside(source, base_model, kind)
        except RegistryError as exc:
            raise ToolError(str(exc)) from None
        v = Registry(self.state).add_outside(found, dataset=dataset)
        self.run.add("checkpoint", version=v.version, checkpoint=v.checkpoint, origin=v.origin)
        what = "LoRA adapter" if found["origin"]["kind"] == "adapter" else "model"
        return {"version": v.version, "base_model": v.base_model, "checkpoint": v.checkpoint, "origin": v.origin,
                "next": f"{what} registered as {v.version}: `eval dataset` with model {v.version} scores it on a "
                        "dataset's held-out rows (in one batch on Modal); then the gate compares it like any version"}

    def t_eval_request(self, version: str) -> Any:
        from opentrain.evals.personal import repo_scores

        self.last_probe, self.base_beside = None, None
        scores = self._scores(version)
        out = {**summarise(scores), **repo_scores(self.state, scores), "per_task": [asdict(s) for s in scores]}
        if self.last_probe:  # aggregates only: the check's medians and shares, never task ids
            out["behavior_check"] = {k: self.last_probe[k] for k in (
                "shared_tasks", "base", "candidate", "data", "collapsed", "trained_vs_did", "inconclusive")
                if k in self.last_probe}
        if self.base_beside:
            out["base_scored_beside"] = {k: v for k, v in self.base_beside.items() if k != "per_task"}
        return out

    def t_version_propose(self, version: str) -> Any:
        from opentrain.data.certify import lint

        reg = Registry(self.state)
        if reg.get(version).decision in ("promoted", "reverted"):
            raise ToolError(f"{version} was already {reg.get(version).decision}; propose a new version")
        ev = Evaluator(self.state, self.tf.eval_cap)
        cand = ev.scores_for(version)
        if cand is None:
            raise ToolError(f"{version} has no held-out scores; call eval_request first")
        from opentrain.evals.runners import baseline_name

        name = baseline_name(self.tf, reg)
        if not reg.current() and name.startswith("frontier:"):
            # Nothing is live: the bar is the base model's saved score. Claude or Codex is never run on the
            # sealed tasks to make one (it would eat the person's plan limits); the base is scored once, in the plan.
            name = f"base:{self.tf.base_model}"
            base = ev.scores_for(name)
            if base is None or {s.task_id for s in base} != set(HeldoutStore(self.state).ids()):
                raise ToolError("the base model has no score on the current sealed tasks: eval_request base "
                                "(an eval step of the plan) first, then propose again")
        cur_scores = ev.scores_for(name)
        if cur_scores is None or {s.task_id for s in cur_scores} != set(HeldoutStore(self.state).ids()):
            # The bar is re-measured here, server-side and outside the trainer's eval cap, whenever
            # the held-out set has moved since it was scored.
            from opentrain.evals.evaluator import EvalBroken
            from opentrain.evals.runners import baseline_runner

            cur = reg.current()
            try:
                cur_scores = ev.baseline(self._runner_for(cur) if cur else baseline_runner(self.tf), name)
            except EvalBroken as exc:
                raise ToolError(f"could not score the baseline {name}: {exc}") from None
        broken = [r["task_id"] for r in lint(self.state, only_heldout=True)["broken"]]
        d = gate_mod.decide(cur_scores, cand, self.tf.goal, allow_regressions=self.tf.allow_regressions,
                            broken_verifiers=broken)
        reg.record_gate(version, d.explain(), {**summarise(cand), "per_task": [asdict(s) for s in cand]})
        self.run.add("gate", promote=d.promote, version=version, reasons=d.reasons,
                     regressions=d.regressions, fixed=d.fixed, summary=d.summary)
        if d.promote:
            reg.promote(version, d.explain())
        self._ledger(reg.get(version), name, cand, cur_scores)
        return {"promoted": d.promote, "reasons": d.reasons, "regressed": d.regressions, "fixed": d.fixed}

    def _ledger(self, v, baseline: str, cand: list, base: list) -> None:
        """One recipe-ledger row for a coding version gated against its baseline (graded tasks both had)."""
        from opentrain.recipes.ledger import paired, record, trained_with

        try:
            p = paired({s.task_id: gate_mod.rate(s) for s in cand if s.graded},
                       {s.task_id: gate_mod.rate(s) for s in base if s.graded})
            spend = [e["data"] for e in self.run.events() if e["kind"] == "spend"]
            record(self.state, {"version": v.version, "goal": self.tf.goal or "coding", "task_kind": "coding",
                                "method": "prompt:" + str((v.serving or {}).get("how")) if v.is_prompt else "train",
                                "base_model": v.base_model, **trained_with(self.state, v), "baseline": baseline, **p,
                                "cost_usd": (v.serving or {}).get("cost_usd", round(sum(float(s.get("usd") or 0)
                                                                                        for s in spend), 4)),
                                "minutes": (v.serving or {}).get("minutes")})
        except (OSError, ValueError, KeyError, TypeError):
            pass  # the gate's decision stands without its ledger row

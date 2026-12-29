"""The training service: what a run does (sample, build data, train, score, promote, charge), for every
caller alike: the chat agent's tools and the evaluator process use it directly. It owns the run's inputs (each chat's
training set, frozen per job), score names (``opentrain.evals.scores``), job launch and status, provenance
and counts its spend; coding tasks and datasets keep their own graders.
"""

from __future__ import annotations

import dataclasses
import json
import os
import time
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from opentrain import jsonl
from opentrain.data.tasks import HeldoutStore, Store
from opentrain.evals import gate as gate_mod
from opentrain.evals.evaluator import EvalCapReached, Evaluator, summarise
from opentrain.evals.registry import Registry
from opentrain.kernel.home import repo_of
from opentrain.kernel.plugs import TrainSpec
from opentrain.kernel.record import RunRecord
from opentrain.kernel.spend import Ledger
from opentrain.kernel.trainfile import NO_BASE_MODEL, Trainfile, for_project


class ToolError(Exception):
    """A refusal or failure the model should read (sealed data, a stale training set)."""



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


def bind_spend(state: Path, job_id: str, run_id: str, rid: str) -> None:
    """Tell a trainer's own worker which chat and reservation its job spends under, so it holds the person's limit
    by itself too (``modal_backend._at_limit``), with or without this server."""
    from opentrain.recipes.backends import JobStore

    try:
        JobStore(state).update(job_id, spend={"run_id": run_id, "reservation": rid})
    except (KeyError, OSError):
        pass  # a backend that keeps no job file here


def _with_framework(spec: TrainSpec, trainer: str, chosen: dict[str, Any]) -> TrainSpec:
    """The spec with the framework its estimate settled on by default (``frameworks.resolved``), so the launch,
    the worker and the run's record all name the loop that trains."""
    from dataclasses import replace

    from opentrain.recipes.frameworks import NATIVE, named

    name = chosen.get("name")
    if named(spec) or not chosen.get("default") or not name or name == NATIVE.get(trainer, "own"):
        return spec
    return replace(spec, framework=name, extra={**spec.extra, "framework_default": chosen.get("why") or "default"})


def _manifest(data: Path) -> dict[str, Any]:
    try:
        m = json.loads(data.with_name("manifest.json").read_text())
    except (OSError, ValueError):
        return {}
    return m if isinstance(m, dict) else {}


def _trained_with(state: Path, meta: dict[str, Any]) -> dict[str, Any]:
    """The dataset a launch trains on and the system prompt its examples carry, recorded with the job so its
    version is served with the same prompt it learned under (``serving.trained_system``)."""
    name = meta.get("dataset")
    if not name:
        return {}
    try:
        from opentrain.data.datasets import Datasets

        system = (Datasets(state).meta(str(name)).get("system") or "").strip()
    except Exception:  # noqa: BLE001 - a record beside the launch, never a reason to fail it
        system = ""
    return {"dataset": str(name), **({"trained_system": system} if system else {})}


def _unit(data: Path) -> str | None:
    """What one example of a built training set is (``request`` for the person's requests), from its manifest."""
    return _manifest(data).get("unit")


def data_check(data: Path) -> str | None:
    """What a coding training set (built by ``run build``) holds (``diagnostics.check``), read from the file
    itself, for the launch result. A dataset's training set (``run dataset``) is not a coding set: None."""
    from opentrain.recipes.data.diagnostics import check, report

    if _manifest(data).get("format") != "openai-chat-tools":
        return None
    return check(report(jsonl.read(data)))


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


def _base_facts(v: Any, given: str | None) -> dict[str, str]:
    """What is said about a whole model's base beside the one recorded: by its config, and by this call."""
    from opentrain.evals.registry import UNKNOWN_BASE

    said = []
    if v.loaded_from:
        said.append(f"the config.json in these weights says they were loaded from {v.loaded_from}")
    if v.is_whole and given and given.lower() != v.base_model.lower():
        said.append(f"base_model={given} was given now; what was recorded first stays")
    if v.base_model == UNKNOWN_BASE:
        said.append("which model they come from is not known, so their thinking setting is not set: registering them "
                    "again with base_model records it")
    elif said:
        said.append(f"the base recorded is {v.base_model}")
    return {"base": "; ".join(said)} if said else {}


def _freeze_declared(state: Path, files: list[str]) -> dict[str, Any]:
    """The training data outside weights were made from, as their registration declared it (``data``): every row
    of each file read the way a dataset import reads it, frozen as one JSONL of messages under the state, so the
    gate checks held-out rows against what was declared then, however the files change after."""
    import hashlib

    from opentrain.data.datasets import DatasetError, normalize, read_file

    rows: list[str] = []
    for f in files:
        try:
            raw = read_file(Path(f))
        except (DatasetError, ValueError, OSError) as exc:
            raise ToolError(f"data {f}: {exc}") from None
        for n, r in enumerate(raw, 1):
            try:
                rows.append(json.dumps({"messages": normalize(r)["messages"]}))
            except DatasetError as exc:
                raise ToolError(f"data {f}, row {n}: {exc}. Give the training files as rows with messages, or "
                                "prompt and answer columns") from None
    if not rows:
        raise ToolError(f"data {', '.join(files)} holds no rows")
    body = "\n".join(rows) + "\n"
    sha = hashlib.sha256(body.encode()).hexdigest()
    frozen = state / "data" / "outside" / f"{sha[:16]}.jsonl"
    frozen.parent.mkdir(parents=True, exist_ok=True)
    frozen.write_text(body)
    return {"files": [str(f) for f in files], "snapshot": str(frozen), "sha256": sha, "rows": len(rows)}


def _smoke_cut(data: Path, kw: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    """A smoke run's training set and settings: only its length shrinks. SFT and rejection keep the longest
    rows, enough for a few optimizer steps at the real batch size, one epoch (the longest rows are the ones that
    find an out-of-memory); RL and distillation run a few steps of their own loop."""
    from opentrain.kernel.failures import SMOKE_STEPS

    method = kw.get("method") or "sft"
    if method in ("rl", "opd"):
        return data, {**kw, "extra": {**(kw.get("extra") or {}), "steps": SMOKE_STEPS}}
    rows = [ln for ln in jsonl.lines(data.read_text()) if ln.strip()]
    keep = sorted(rows, key=len, reverse=True)[: int(kw.get("batch_size") or TrainSpec.batch_size) * SMOKE_STEPS]
    out = data.with_name("smoke.jsonl")
    out.write_text("\n".join(keep) + "\n")
    return out, {**kw, "epochs": 1}


RESUME_FREE = ("resume_from", "runtime_hint", "checkpoint_every_steps", "checkpoint_every_minutes", "checkpoint_keep")
"""Settings a resumed job may change: where it goes on from, how often it saves, the measured micro-batch hint."""


def _recipe(spec: TrainSpec) -> str:
    """Everything a launch trains with except its data (compared by hash) and the settings a resume may change:
    an automatic resume goes on only when this is the same, so a new learning rate, batch, length, framework,
    seed or teacher is a new run and never continues the old adapter, optimizer and schedule."""
    d = {k: v for k, v in asdict(spec).items() if k not in ("data", "name", "extra")}
    d["extra"] = {k: v for k, v in (spec.extra or {}).items() if k not in RESUME_FREE}
    return json.dumps(d, sort_keys=True, default=str)


def _recipe_changes(old: str, new: str) -> list[str]:
    """The settings two ``_recipe`` keys differ in, by name."""
    a, b = json.loads(old), json.loads(new)
    flat = [(k, a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if k != "extra"]
    ea, eb = a.get("extra") or {}, b.get("extra") or {}
    flat += [(k, ea.get(k), eb.get(k)) for k in sorted(set(ea) | set(eb))]
    return [k for k, x, y in flat if x != y]


def _same_data(a: Any, b: Any) -> bool:
    """Two launches trained on the same examples (their frozen training sets hash the same)."""
    return bool(a and b and a.get("data_sha256") and a.get("data_sha256") == b.get("data_sha256"))


STOP_GRACE_S = 300  # an SFT step is seconds, plus saving the adapter
STOP_GRACE_SLOW_S = 900  # RL, rejection and distillation steps sample rollouts first: minutes each
SLOW_METHODS = ("rl", "rejection", "opd")
"""How long a training job asked to stop at its next step may take before it is cancelled outright."""


def _with_hints(spec: TrainSpec, breakdown: dict[str, Any]) -> TrainSpec:
    """An SFT spec whose micro-batch is left to the runtime ("auto") carries what earlier runs of this model
    measured to fit, per GPU (``measured.hints``), so the worker checks it first instead of probing every size. A micro-batch the
    agent or the person set is theirs and stays. Only runs of the same shape (``measured.shape``) share one, and the
    worker checks it on this run's longest examples before training with it."""
    if spec.method != "sft" or spec.extra.get("device_batch") not in (None, "auto"):
        return spec
    from opentrain.recipes import measured

    per_row = None
    if breakdown.get("trained_tokens") and breakdown.get("examples"):
        per_row = breakdown["trained_tokens"] / max(1, spec.epochs) / breakdown["examples"]
    found = measured.hints(spec.base_model, "sft", spec.batch_size, per_row, measured.shape(spec))
    return replace(spec, extra={**spec.extra, "runtime_hint": found}) if found else spec


def _smoke(launched: dict[str, Any]) -> bool:
    """Whether a launched job was a smoke run (launches before the flag was kept say it in the job's name)."""
    return bool(launched.get("smoke")) or str((launched.get("spec") or {}).get("name") or "").endswith("-smoke")


class RunService:
    def __init__(self, state: Path, role: str, run_id: str | None, tf: Trainfile | None = None):
        self.state, self.role = state, role
        self.tf = tf or for_project(repo_of(state))
        self.record = RunRecord(state)
        self.run = self.record.get(run_id) if run_id else self.record.open(f"mcp:{role}", {"goal": self.tf.goal})
        self.ledger = Ledger(state)

    # ------------------------------------------------------------------ tools

    def t_record_query(self, run_id: str | None = None, last: int = 5) -> Any:
        if run_id:
            return self.record.get(run_id).events()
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
                     cancelled: Any = None, where: str = "local", check_tasks: bool = True,
                     on_checked: Any = None) -> Any:
        """``teacher``: "frontier" (the user's Claude Code or Codex, headless), "base" (the untrained base
        model: through the Trainfile's provider, else served on its trainer) or a trained version (v1, v2...),
        served the way the evaluator serves it. Attempts on training tasks only. ``check_tasks``: in containers,
        run each task's own controls there first, once per task, and set aside those that fail
        (``sample.tasks_that_work``); ``on_checked`` is called when that is done and the model is next."""
        from opentrain.evals.evaluator import eval_workers
        from opentrain.evals.harbor import attempt_context
        from opentrain.evals.runners import parse_provider, teacher_runner
        from opentrain.evals.sample import filter_tasks, sample
        from opentrain.recipes.data.behavior import changed_files

        store = Store(self.state)
        ids = task_ids or store.ids()
        missing = [i for i in ids if i not in store]
        if missing:
            raise ToolError(f"not training tasks: {', '.join(missing[:5])}")
        from opentrain.data.tasks import is_public_task

        public = [i for i in ids if is_public_task(store.get(i))]
        if public and where == "local":
            raise ToolError(f"{len(public)} of these are public tasks ({public[0]}, ...): each runs in its own "
                            "published container, so sample them with where docker or a cloud environment")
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

        aside: dict[str, str] = {}
        if where != "local" and check_tasks:  # before the model is served: no GPU waits for it
            from opentrain.evals.harbor import HarborError
            from opentrain.evals.sample import tasks_that_work, with_reasons

            try:
                good, aside = tasks_that_work([store.get(i) for i in ids], self.state, where)
            except HarborError as exc:
                raise ToolError(f"could not check the tasks in {where}: {exc}") from None
            ids = [t.task_id for t in good]
            if not ids:
                raise ToolError(f"none of these {len(aside)} tasks works in {where} ("
                                + with_reasons(aside) + "): an attempt at them would say nothing about the model. Fix the tasks or their "
                                "environment, sample others, or run them anyway with check_tasks=false")
        if on_checked is not None:
            on_checked()
        # attempts made here record their own tokens; the ones in containers do not
        with self._serving(runner, f"serving {who} for sampling", tokens=where != "local") as charged:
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
        gpu = charged[0]
        fr = filter_tasks(atts)
        changed = [changed_files(a) for a in atts]
        context = Counter(attempt_context(a)[0] for a in atts)
        return {"teacher": who, "attempts": len(atts), "passed": sum(a.passed is True for a in atts),
                "ungraded": sum(not a.graded for a in atts),
                "ended": dict(Counter(a.end_reason or "?" for a in atts)),
                "model_errors": sorted({(a.error or "")[:200] for a in atts if a.end_reason == "model_error"})[:3],
                "no_edits": changed.count(False), "no_record": changed.count(None),
                **{name: context[state] for name, state in (("summarised", "split"), ("unplaced", "unplaced"),
                                                            ("context_unrecorded", "unrecorded")) if context[state]},
                "where": where, **({"set_aside": aside} if aside else {}),
                "gpu_cost_usd": gpu,
                "never_passed": fr.none_passed, "always_passed": fr.all_passed, "mixed": fr.mixed, "rates": fr.rates}

    HOLD_SECONDS = 1800  # recorded up front for serving: half an hour of the GPU, settled to what was used

    def _serving_rate(self, runner: Any) -> float:
        """$/s of the GPU serving ``runner``'s model on the person's own account (Modal or RunPod), else 0.
        Attempts on a served model report no token price, so without this the spend would not show the GPU."""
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
    def _serving(self, runner: Any, what: str, tokens: bool = True):
        """Record serving as running work before the GPU is used, and settle the real time afterwards, on
        success, failure or cancellation alike. Yields a list that gets the dollars charged: the whole wait
        (cold start included) at the GPU's list price. ``tokens``: also what a sampler that bills by the token was
        asked meanwhile, by its own count, for work that does not record it."""
        from opentrain.kernel.spend import API
        from opentrain.recipes.backends import fireworks

        per_s, t0, out = self._serving_rate(runner), time.time(), [0.0]
        rid = None
        if per_s > 0:
            rid = self.ledger.reserve(round(per_s * self.HOLD_SECONDS, 4), what, self.run.run_id)
        ep = getattr(runner, "endpoint", None)
        before = fireworks.billed(ep) if tokens else None
        asked = None if before is None else self.ledger.reserve(0.0, what, self.run.run_id, kind=API)
        try:
            yield out
        finally:
            if asked:
                usd = round((fireworks.billed(ep) or before) - before, 6)
                self.ledger.settle(asked, usd)
                if usd > 0:
                    self.run.add("spend", usd=usd, what=what)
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
        chosen = shortest_per_model(load_attempts(self.state, task_ids))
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
        if "learning_rate" not in kw and self.tf.trainer == "modal":  # none set: a framework may use its docs' rate
            kw["extra"] = {**(kw.get("extra") or {}), "learning_rate_default": True}
        meta = _manifest(data)
        if (kw.get("extra") or {}).get("thinking") and not meta.get("dataset"):
            raise ToolError("thinking is off for coding runs: their tasks are scored (pi, thinking off) and the "
                            "version served without a thinking block, so a model trained thinking would be "
                            "measured and used another way. Leave thinking out; on a dataset it is the dataset's "
                            "inference.thinking")
        if start := (kw.get("extra") or {}).get("init_from"):
            job, rank = self._start_from(str(start))
            kw["extra"] = {**kw["extra"], "init_from": job}
            if rank:  # its LoRA goes on, so its rank does
                kw["lora_rank"] = rank
        if source := (kw.get("extra") or {}).get("rollouts_from"):
            kw["extra"] = {**kw["extra"], "rollouts_from": self._scored_answers(str(source), backend, kw["extra"])}
        manifest_data = data  # the built set beside its manifest, before the job's frozen copy
        data, snapshot = _freeze_training_data(self.state, data, manifest, self.run.run_id)
        name = f"opentrain-{self.run.run_id}"
        if smoke:  # the real run cut short: same GPU, batch and sequence length, a few steps
            data, kw = _smoke_cut(data, kw)
            name += "-smoke"
        base = self._base_model()
        spec = TrainSpec(base_model=base, data=data, name=name, framework=framework,
                         max_tokens=training_token_cap(base, self.tf.trainer, max_tokens, data=manifest_data),
                         **kw)
        recipe = _recipe(spec)
        resumed, fresh_note = (None, None) if smoke else self._resume_candidate(spec, snapshot)  # smoke: fresh
        if resumed:
            from dataclasses import replace

            spec = replace(spec, extra={**spec.extra, "resume_from": resumed})
        from opentrain.recipes.backends.caps import fits

        too_long, long_note = fits(self.tf.trainer, spec)  # refused only when it cannot finish at all
        if too_long:
            raise ToolError(too_long)
        note = None
        minutes = None
        try:
            if hasattr(backend, "quote"):
                q = backend.quote(spec, measured)
                est, note, minutes = q["usd"], q["note"], q.get("minutes")
                spec = _with_hints(spec, q.get("breakdown") or {})
                if q.get("gpus") and not spec.extra.get("gpu"):  # launch starts where this quote (and hold) said
                    from dataclasses import replace

                    spec = replace(spec, extra={**spec.extra, "gpu_order": list(q["gpus"])})
                spec = _with_framework(spec, self.tf.trainer, q.get("framework") or {})
            else:
                est = backend.estimate(spec)
        except (ValueError, RuntimeError) as exc:
            raise ToolError(str(exc)) from None
        rid, left = self.ledger.reserve_budget(est, f"training on {self.tf.trainer}", self.run.run_id)
        # the person's limit: the run stops itself, adapter kept, when its real cost reaches what this chat had
        # left under it; never at its own estimate
        stops_at = left if left is not None and self.tf.trainer == "modal" else None
        if stops_at is not None:
            from dataclasses import replace

            spec = replace(spec, extra={**spec.extra, "spend_limit_usd": stops_at})
        try:
            job_id = backend.launch(spec)
        except Exception as exc:  # noqa: BLE001 - nothing started: nothing was spent, then report
            self.ledger.release(rid)  # nothing started: nothing was spent
            raise ToolError(f"could not start training: {exc}") from None
        if self.tf.trainer == "modal":
            # the run's chat and reservation: its spend guard checks the chat's live total against the person's
            # limit, so runs going at once never pass it together (modal_backend._at_limit)
            bind_spend(self.state, job_id, self.run.run_id, rid)
        from opentrain.recipes.frameworks import framework_of
        from opentrain.recipes.models import thinking_for

        self.run.add("job", job_id=job_id, backend=self.tf.trainer, framework=framework_of(spec, self.tf.trainer),
                     state="launched", estimate_usd=est,
                     # the one thinking setting it is trained with: its version is scored and served with it
                     thinking=thinking_for(spec.base_model, spec.extra.get("thinking")),
                     reservation=rid, spec={k: str(v) for k, v in asdict(spec).items()}, data_snapshot=snapshot,
                     recipe=recipe, **({"spend_limit_usd": stops_at} if stops_at is not None else {}),
                     **({"smoke": True} if smoke else {}), **_trained_with(self.state, meta))
        from opentrain.recipes.measured import shape

        return {"job_id": job_id, "estimate_usd": est, **({"estimate": note} if note else {}),
                "shape": shape(spec), "batch_size": spec.batch_size,
                **({"estimate_minutes": round(float(minutes), 1)} if minutes else {}),
                **({"smoke": True} if smoke else {}),
                **({"time_limit": long_note} if long_note else {}),
                **({"resumes": resumed} if resumed else {}),
                **({"fresh": fresh_note} if fresh_note else {})}

    def _start_from(self, start: str) -> tuple[str, int | None]:
        """``(job id, LoRA rank)`` of the trained version (or its job) a run goes on from: an adapter on the Modal
        volume, on the same base model."""
        from opentrain.evals.registry import RegistryError

        reg, base = Registry(self.state), self._base_model()
        try:
            v = reg.get(start)
        except RegistryError:
            v = reg.with_checkpoint(start if "://" in start else f"modal://{start}")
        if v is None:
            raise ToolError(f"init_from: no version {start!r} here; name a trained version (`ship versions`)")
        if not (v.checkpoint or "").startswith("modal://"):
            raise ToolError(f"init_from: {v.version} is not a LoRA adapter trained on Modal ({v.checkpoint}), so a run "
                            "cannot go on from it")
        if v.base_model != base:
            raise ToolError(f"init_from: {v.version} was trained on {v.base_model}, and this chat trains {base}")
        return v.checkpoint.removeprefix("modal://"), int((v.serving or {}).get("lora_rank") or 0) or None

    def _scored_answers(self, source: str, backend: Any, extra: dict[str, Any]) -> str:
        """The job whose scored answers a distillation run trains on again (``rollouts_from``: its version, or its job,
        which may have failed or collapsed after scoring them). Checked here, before a GPU starts."""
        from opentrain.evals.registry import RegistryError

        try:
            source = Registry(self.state).get(source).checkpoint or source
        except RegistryError:
            pass
        jid = source.removeprefix("modal://")
        try:
            was = backend.store.load(jid)
        except Exception:  # noqa: BLE001 - no such job here, or a trainer that keeps none
            raise ToolError(f"rollouts_from: no distillation run {source!r} here; name its version, or the job its log "
                            "says kept scored answers") from None
        spec, base = was.get("spec") or {}, self._base_model()
        mine = {"method": "opd", "base_model": base, "teacher": extra.get("teacher")}
        theirs = {"method": spec.get("method"), "base_model": spec.get("base_model"),
                  "teacher": (spec.get("extra") or {}).get("teacher")}
        if differs := [f"{k} {theirs[k]}, here {mine[k]}" for k in mine if theirs[k] != mine[k]]:
            raise ToolError(f"rollouts_from: {jid} scored other answers ({'; '.join(differs)})")
        return jid

    def _resume_from(self, spec: TrainSpec, snapshot: Any) -> str | None:
        return self._resume_candidate(spec, snapshot)[0]

    def _resume_candidate(self, spec: TrainSpec, snapshot: Any) -> tuple[str | None, str | None]:
        """``(job, note)``: the job this launch goes on from: one named in ``extra.resume_from``, else this run's
        latest training job on the same trainer when it ended without finishing (failed, cancelled), left a
        save, and trained the same data with the same recipe (``_recipe``). A finished run is never resumed:
        training again is a new run. ``note``: why a save that is there was not gone on from, and how to."""
        if spec.extra.get("resume_from"):
            return str(spec.extra["resume_from"]), None
        from opentrain.recipes.backends import JobStore

        jobs = [e["data"] for e in self.run.events() if e["kind"] == "job" and e["data"].get("state") == "launched"]
        for prev in reversed(jobs):
            if prev.get("backend") != self.tf.trainer:
                continue
            try:
                rec = JobStore(self.state).load(prev["job_id"])
            except (OSError, ValueError, KeyError):
                return None, None
            if rec.get("state") not in ("failed", "cancelled") or not rec.get("resume"):
                return None, None  # only the latest job of this trainer is a candidate
            if not _same_data(prev.get("data_snapshot"), snapshot):
                return None, None  # other examples: a new run, nothing to say
            old, new = prev.get("recipe"), _recipe(spec)
            if old == new:
                return prev["job_id"], None
            changed = _recipe_changes(old, new) if old else []
            step = (rec.get("resume") or {}).get("step")
            return None, (f"job {prev['job_id']} left a save{f' at step {step}' if step else ''}, but this launch "
                          + (f"changes {', '.join(changed)}" if changed else "may train with other settings")
                          + f", so it starts fresh. To go on from that save anyway, launch with "
                          f"resume_from={prev['job_id']}")
        return None, None

    def _job_event(self, job_id: str) -> dict[str, Any]:
        for e in self.run.events():
            if e["kind"] == "job" and e["data"].get("job_id") == job_id and e["data"].get("state") == "launched":
                return e["data"]
        raise ToolError(f"job {job_id} was not launched in this run")

    def t_train_status(self, job_id: str) -> Any:
        from opentrain.recipes.backends import JobStore, get_backend

        launched = self._job_event(job_id)
        st = get_backend(launched["backend"], self.state).status(job_id)
        out: dict[str, Any] = {"state": st.state, "progress": st.progress, "cost_usd": st.cost_usd,
                               "detail": st.detail, "logs": st.logs[-10:], "loss": st.loss,
                               "reward": st.reward, "metrics": dict(st.metrics or {}),
                               "runtime": dict(getattr(st, "runtime", None) or {}),
                               **({"spend_limit_usd": launched["spend_limit_usd"]}
                                  if launched.get("spend_limit_usd") is not None else {})}
        try:  # what the provider did to the job (Modal ran it again in a new container): facts for the chat
            events = JobStore(self.state).load(job_id).get("provider_events")
        except (OSError, ValueError, KeyError):
            events = None
        if events:
            out["provider_events"] = list(events)
        if st.done and st.state == "succeeded":  # a saved adapter that fell short of its planned steps says so
            try:
                part = JobStore(self.state).load(job_id).get("partial")
            except (OSError, ValueError, KeyError):
                part = None
            if part:
                out["partial"] = part
                at = f"step {part.get('step')}/{part.get('of')}" if part.get("step") and part.get("of") else \
                    f"step {part.get('step')}" if part.get("step") else "an early step"
                out["detail"] = (f"PARTIAL: stopped at {at}" + (f" ({part['why']})" if part.get("why") else "")
                                 + "; the adapter trained so far is kept and becomes a version marked partial. "
                                 + str(st.detail or ""))
        why = self._note(job_id, "cancel")
        if why and st.done:
            # who ended it and how, for the agent and the user: said only once the job has ended, so it is true
            kept = st.state == "succeeded" and bool(st.checkpoint)
            out["why"] = (f"stopped early by {why}: it ended at a step and kept the adapter trained so far" if kept
                          else f"stopped by {why}: it did not end at a step, so it was cancelled and nothing was kept")
        if not st.done and launched.get("reservation") and st.cost_usd and self._stop_asked(job_id) is None:
            from opentrain.kernel.spend import at_limit

            if seen := at_limit(self.state, launched["reservation"], st.cost_usd):
                by = f"the ${seen[1]:.2f} spend limit the person set"
                if not self.t_train_stop(job_id, by):  # a trainer that cannot end at a step: it stops now
                    if not self._note(job_id, "cancel"):
                        self._note(job_id, "cancel", by)
                    get_backend(launched["backend"], self.state).cancel(job_id)
        asked = self._stop_asked(job_id)
        method = str((launched.get("spec") or {}).get("method") or "")
        grace = STOP_GRACE_SLOW_S if method in SLOW_METHODS else STOP_GRACE_S
        if not st.done and asked is not None and time.time() - asked > grace:
            # asked to end at its next step and keep its adapter, and still running: stop it outright
            get_backend(launched["backend"], self.state).cancel(job_id)
            out["cancelled"] = "it did not stop at a step in time"
        if st.done and not any(e["kind"] == "job" and e["data"].get("job_id") == job_id
                               and e["data"].get("state") in ("succeeded", "failed", "cancelled")
                               for e in self.run.events()):
            self.ledger.settle(launched["reservation"], st.cost_usd)
            self.run.add("spend", usd=st.cost_usd, what=f"training job {job_id}")
            self.run.add("job", job_id=job_id, backend=launched["backend"], state=st.state)
            if st.state == "succeeded" and st.checkpoint and not _smoke(launched):  # a smoke run checks, it is no version
                spec = launched.get("spec") or {}
                rank = int(spec.get("lora_rank") or 32)
                thinking = launched.get("thinking")  # None: the model does not think (or a job from before)
                # the model this job trained, as its launch recorded it: the poller has no chat, so not self.tf's;
                # it may have been switched since launch, and an adapter served on another base is scored wrong
                v = Registry(self.state).add(run_id=self.run.run_id, base_model=spec.get("base_model") or self._base_model(),
                                             backend=launched["backend"], checkpoint=st.checkpoint, training_job_id=job_id,
                                             dataset=launched.get("dataset"),
                                             serving={"lora_rank": rank,
                                                      **({"thinking": thinking} if thinking is not None else {}),
                                                      **({"trained_system": launched["trained_system"]}
                                                         if launched.get("trained_system") else {}),
                                                      **({"partial": out["partial"]} if out.get("partial") else {})})
                self.run.add("checkpoint", version=v.version, checkpoint=st.checkpoint)
                out["version"] = v.version
        return out

    def t_train_stop(self, job_id: str, by: str = "the person") -> bool:
        """Stop a training job and keep what it trained: it ends at its next step and saves its adapter (a
        version like any finished run). False when its trainer cannot be asked to: cancel it instead. Asked
        once; if it is still running ``STOP_GRACE_S`` later, ``t_train_status`` cancels it."""
        from opentrain.recipes.backends import get_backend

        launched = self._job_event(job_id)
        backend = get_backend(launched["backend"], self.state)
        if self._stop_asked(job_id) is not None or not hasattr(backend, "stop_early") \
                or not backend.stop_early(job_id):
            return False
        self._stop_asked(job_id, time.time())
        self._note(job_id, "cancel", by)  # who asked; what came of it is said when the job ends
        return True

    def _note(self, job_id: str, kind: str, text: str | None = None) -> str | None:
        """A short note kept beside a job (who asked it to stop, and how)."""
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

    def _base_model(self) -> str:
        """The base model this run trains and scores; refuses, saying how to pick one, when none is chosen."""
        if not self.tf.base_model:
            raise ToolError(NO_BASE_MODEL[0].upper() + NO_BASE_MODEL[1:])
        return self.tf.base_model

    def _base_runner(self):
        """The untrained student (the Trainfile's base model) on its trainer's serving, as a coding agent."""
        from opentrain.evals.runtime import DirectRunner
        from opentrain.serve.serving import ServingError

        base, trainer = self._base_model(), self.tf.trainer
        try:
            if trainer in ("modal", "runpod"):
                from opentrain.recipes.backends.modal_backend import serve_gpu

                gpu = serve_gpu(base, self.tf.serve_gpus)  # the Trainfile's `serve gpu`, else the GPUs that hold it, highest published peak first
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
            elif trainer == "fireworks":  # the untrained model through the sampler its trained versions use
                from opentrain.recipes.backends import fireworks

                ep = fireworks.endpoint(base)
            else:
                raise ToolError(f"scoring the untrained {base} needs it served on modal, runpod, tinker, river or fireworks; the trainer is "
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
        try:
            ev.check_tasks()  # before the model starts: the checks never call it
            v = reg.get(version)
            runner = self._runner_for(v)
            with self._serving(runner, f"serving {version} for its held-out score"):
                if not v.is_prompt and ev.requests_used(self.run) < ev.cap:  # at the cap, request refuses first
                    self._canary(runner, version)
                scores = ev.request(runner, f"opentrain/{version}", self.run)
        except (EvalCapReached, EvalBroken) as exc:
            raise ToolError(str(exc)) from None
        ev.save_scores(version, scores)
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
        path = self.state / "canary" / f"{file_stem(base_name)}-{sc.name}-venv.json"  # runs before the task venv was on PATH are not comparable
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
                f"{b['median_tool_calls']}): it stops before doing the work. Look at the training set's data check "
                "(`run build` diagnostics: share ending in a verified edit, loss on talk vs edits), fix the data, "
                "train again, then score the new version.")
        return probe

    def t_version_register(self, source: str, base_model: str | None = None, kind: str = "auto",
                           dataset: str | None = None, data: list[str] | None = None,
                           scored_as: list[str] | None = None, session_id: str | None = None) -> Any:
        """Weights made outside OpenTrain as a version: checked to be there first, with where they came from
        recorded, so `eval dataset` and the gate work on them like on a version trained here. ``data``: the
        files they were trained on (what a job_command script read), frozen with the version (``origin.data``):
        the gate checks held-out rows against them. Without it the verdict says what was trained on is unknown.
        ``scored_as``: the names evals of these weights were recorded under before they were a version (a frozen
        final or practice eval scored by a command under a label): those evals become this version's. Weights
        already registered (the same checkpoint) keep their version, with the names added."""
        from opentrain.evals.registry import UNKNOWN_BASE, RegistryError, resolve_outside

        if dataset:
            from opentrain.data.datasets import DatasetError, Datasets

            try:
                Datasets(self.state).meta(dataset)
            except DatasetError as exc:
                raise ToolError(f"dataset: {exc}") from None
        try:
            found = resolve_outside(source, base_model, kind)
        except RegistryError as exc:
            raise ToolError(str(exc)) from None
        reg = Registry(self.state)
        names = [source, *(scored_as or [])]
        declared = _freeze_declared(self.state, list(data)) if data else None
        have = reg.with_checkpoint(found["checkpoint"])
        if have is not None:
            had = (have.origin or {}).get("data") or {}
            if declared and had and had.get("sha256") != declared["sha256"]:
                raise ToolError(f"data: these weights are {have.version}, registered with other training files "
                                f"({', '.join(had.get('files') or [])}); what a version was trained on is fixed")
            try:
                v = reg.bind(have.version, names)
            except RegistryError as exc:
                raise ToolError(f"scored_as: {exc}") from None
            if declared and not had:
                v = reg.update(v.version, origin={**(v.origin or {}), "data": declared})
            if v.base_model == UNKNOWN_BASE != found["base_model"]:
                v = reg.update(v.version, base_model=found["base_model"])
            return {"version": v.version, "base_model": v.base_model, "checkpoint": v.checkpoint, "names": v.names,
                    **_base_facts(v, base_model),
                    "next": f"these weights were already registered as {v.version}; the names given are its own now, "
                            "so evals recorded under them count as its"}
        if declared:
            found = {**found, "origin": {**found["origin"], "data": declared}}
        try:
            v = reg.add_outside(found, dataset=dataset, names=names, session_id=session_id)
        except RegistryError as exc:
            raise ToolError(f"scored_as: {exc}") from None
        self.run.add("checkpoint", version=v.version, checkpoint=v.checkpoint, origin=v.origin)
        what = "LoRA adapter" if found["origin"]["kind"] == "adapter" else "model"
        from opentrain.evals.datasets import _records

        bound = [r["id"] for r in _records(self.state) if r.get("target") in set(v.names or [])]
        return {"version": v.version, "base_model": v.base_model, "checkpoint": v.checkpoint, "origin": v.origin,
                "names": v.names, **({"evals_bound": bound} if bound else {}), **_base_facts(v, base_model),
                "next": f"{what} registered as {v.version}"
                        + (f"; {len(bound)} eval(s) recorded under {', '.join(scored_as or [source])} are its own now"
                           if bound else "")
                        + f": `eval dataset` with model {v.version} scores it on a dataset's held-out rows; then the "
                          "gate compares it like any version"
                        + (f", after checking its held-out rows against the {declared['rows']} training rows declared"
                           if declared else "; what it was trained on is not known here, so its verdict says so "
                           "(data=[its training files] has the gate check them)")}

    def t_eval_request(self, version: str) -> Any:
        from opentrain.evals.personal import repo_scores

        scores = self._scores(version)
        return {**summarise(scores), **repo_scores(self.state, scores), "per_task": [asdict(s) for s in scores]}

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
            name = f"base:{reg.get(version).base_model}"  # the model this version was trained from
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
        from opentrain.kernel.integrity import min_heldout

        d = gate_mod.decide(cur_scores, cand, self.tf.goal, rule=self.tf.gate, broken_verifiers=broken,
                            tries=ev.tries(cand, name), min_shared=min_heldout())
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
            p = paired({s.task_id: float(s.passed) for s in cand if s.graded},
                       {s.task_id: float(s.passed) for s in base if s.graded})
            spend = [e["data"] for e in self.run.events() if e["kind"] == "spend"]
            record(self.state, {"version": v.version, "goal": self.tf.goal or "coding", "task_kind": "coding",
                                "method": "prompt:" + str((v.serving or {}).get("how")) if v.is_prompt else "train",
                                "base_model": v.base_model, **trained_with(self.state, v), "baseline": baseline, **p,
                                "cost_usd": (v.serving or {}).get("cost_usd", round(sum(float(s.get("usd") or 0)
                                                                                        for s in spend), 4)),
                                "minutes": (v.serving or {}).get("minutes")})
        except (OSError, ValueError, KeyError, TypeError):
            pass  # the gate's decision stands without its ledger row

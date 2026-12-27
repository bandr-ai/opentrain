"""Sampling: attempts on training tasks, verified, and the keep-what-passes selection.

``sample`` runs each training task ``n`` times, each in a fresh worktree, then runs the task's
verifier on that same worktree after the runner has finished. The runner never verifies, so no
model grades itself. Every attempt is recorded in the chat's spend before it starts (at what attempts
have been costing) and settled with its real cost after.

Attempts are written to ``.opentrain/attempts/<task>/<n>.json``. Held-out tasks are refused:
their transcripts must never exist on disk where the trainer can read them.
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from opentrain.data import workspace as ws_mod
from opentrain.data.tasks import HeldoutStore, Task
from opentrain.kernel.plugs import AgentRunner, Attempt
from opentrain.kernel.record import Run
from opentrain.kernel.spend import API, Ledger


def fresh_checkout(task: Task):
    """Kept for callers; ``workspace.checkout`` serialises git's worktree calls itself."""
    return ws_mod.checkout(task)


def attempt_task(task: Task, runner: AgentRunner, *, timeout: float = 900, test_timeout: float = 900, stage=None) -> Attempt:
    """One attempt in a fresh box, then the task's verifier on that box. Sets ``passed`` and ``end_reason``."""
    with fresh_checkout(task) as ws:
        if stage:
            stage("agent-start")
        try:
            att = runner.attempt(task.instruction, ws, task_id=task.task_id, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - a crashing runner is an ungraded attempt, not a crashed run
            return Attempt(task_id=task.task_id, model=getattr(runner, "name", "?"), passed=None, seconds=0.0,
                           error=f"runner crashed: {type(exc).__name__}: {exc}", end_reason="crashed")
        if not att.end_reason:
            from opentrain.evals.evaluator import infra_error

            # a CLI that never reached the model (plan limit, not logged in, network) left the tree untouched:
            # grading it would score the endpoint as the model's fail
            att.end_reason = ("model_error" if infra_error(att.error) else "error") if att.error else "finished"
        if not att.graded:  # the endpoint failed it, not the model: no verdict, never a 0
            att.passed = None
            return att
        if stage:
            stage("verification-start")
        verdict = ws_mod.run_tests(task, ws, test_timeout)
        from opentrain.evals.judge import is_judged

        if is_judged(task.test_command) and verdict.exit_code == 127:  # the judge could not be reached: no verdict
            att.passed, att.end_reason = None, "environment"
            att.error = att.error or verdict.output[:300]
            return att
        att.passed = verdict.passed
        from opentrain.recipes.data.behavior import pytest_credit

        att.settings["partial_credit"] = pytest_credit(verdict.output)
        att.settings["verifier_output"] = verdict.output
    return att


CANARY_TASKS = 5


def canary_tasks(state: Path) -> list[Task]:
    """The training tasks the canary runs on (never sealed ones): the first ``CANARY_TASKS`` by id, so every
    version and the base are compared on the same ones."""
    from opentrain.data.tasks import Store

    store = Store(state)
    held = HeldoutStore(state)
    ids = [i for i in sorted(store.ids()) if i not in held]
    # tasks someone has solved (a verified pass), spread over the repos: a check on tasks nobody can solve, all
    # from one repo, says nothing about whether a model works
    solved = {a.task_id for a in load_attempts(state, ids) if a.passed}
    pool = [i for i in ids if i in solved] or ids
    by_repo: dict[str, list[str]] = {}
    for i in pool:
        by_repo.setdefault(str(store.get(i).repo), []).append(i)
    picked: list[str] = []
    while len(picked) < CANARY_TASKS and any(by_repo.values()):
        for repo in sorted(by_repo):
            if by_repo[repo] and len(picked) < CANARY_TASKS:
                picked.append(by_repo[repo].pop(0))
    return [store.get(i) for i in picked]


def behave(tasks: list[Task], runner: AgentRunner, *, timeout: float = 600, workers: int = CANARY_TASKS,
           log: Any = None, who: str = "", keep: Path | None = None) -> list[Any]:
    """How ``runner`` behaves on ``tasks``: one attempt each in a fresh worktree, as a ``Score`` with its tool
    calls, turns and whether it edited (``behavior.metrics``). No verifier runs and nothing is saved: this is the
    canary, a cheap look at behaviour, not a score and not training data."""
    from opentrain.evals.gate import Score
    from opentrain.recipes.data.behavior import changed_files, metrics

    say = log or (lambda _: None)

    def one(task: Task) -> Score:
        say(f"quick check · {who or 'model'} · {task.task_id}: started (up to {timeout / 60:.0f} min)")
        with fresh_checkout(task) as ws:
            try:
                att = runner.attempt(task.instruction, ws, task_id=task.task_id, timeout=timeout)
            except Exception as exc:  # noqa: BLE001 - a crashing runner says nothing about behaviour
                say(f"quick check · {who or 'model'} · {task.task_id}: could not run ({type(exc).__name__})")
                return Score(task.task_id, False, 0.0, graded=False)
        from opentrain.evals.evaluator import infra_error

        m = {**metrics(att.messages, att.patch), "edited": changed_files(att)}
        if keep is not None:  # training tasks only: the transcript, so a failed check can be read, not guessed at
            keep.mkdir(parents=True, exist_ok=True)
            (keep / f"{task.task_id}.json").write_text(json.dumps(asdict(att), default=str))
        say(f"quick check · {who or 'model'} · {task.task_id}: {'edited files' if m['edited'] else 'no edits'} · "
            f"{m['tool_calls']} tool calls · ended {att.end_reason or '?'} · {att.seconds:.0f}s")
        return Score(task.task_id, False, round(att.seconds, 3), graded=att.graded and not infra_error(att.error),
                     task_digest=task.digest(), **m)

    return _run_all(one, tasks, max(1, min(workers, len(tasks) or 1)))


def describe(att: Attempt) -> str:
    """One line on how an attempt went: the result, how it ended and what it changed (no task content)."""
    lines = len([x for x in (att.patch or "").splitlines() if x[:1] in "+-" and x[:3] not in ("+++", "---")])
    from opentrain.recipes.data.behavior import changed_files

    edits = f"{lines} changed lines" if lines else {True: "edited files", False: "no edits",
                                                    None: "changes not recorded"}[changed_files(att)]
    why = f": {att.error[:160]}" if att.error and att.end_reason not in ("finished",) else ""
    return (f"{'ungraded' if not att.graded else 'passed' if att.passed else 'failed'} · ended {att.end_reason or '?'}{why} · {att.steps} steps · "
            f"{edits} · {att.seconds:.0f}s")


def attempts_dir(state: Path) -> Path:
    return state / "attempts"


def _next_index(folder: Path) -> int:
    nums = [int(p.stem) for p in folder.glob("*.json") if p.stem.isdigit()]
    return max(nums, default=-1) + 1


def save_attempt(state: Path, att: Attempt, index: int) -> Path:
    from opentrain.kernel.progress import current_job, current_session

    att.session_id = att.session_id or current_session() or ""
    att.job_id = att.job_id or current_job() or ""
    path = attempts_dir(state) / att.task_id / f"{index}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(att), indent=1, default=str))
    return path


def load_attempts(state: Path, task_ids: list[str] | None = None, job_id: str | None = None) -> list[Attempt]:
    """Saved attempts, oldest first per task: ``task_ids`` only, and only one sampling job's (``job_id``)."""
    root = attempts_dir(state)
    if not root.is_dir():
        return []
    out = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        if task_ids is not None and folder.name not in task_ids:
            continue
        for p in sorted(folder.glob("*.json"), key=lambda p: int(p.stem) if p.stem.isdigit() else -1):
            att = Attempt(**json.loads(p.read_text()))
            if job_id is None or att.job_id == job_id:
                out.append(att)
    return out


def sample(tasks: list[Task], runner: AgentRunner, n: int, state: Path, ledger: Ledger, run: Run | None = None,
           est_usd_per_attempt: float = 0.0, *, workers: int = 1, timeout: float = 900,
           test_timeout: float = 900, cancelled: Any = None) -> list[Attempt]:
    """Every task ``n`` times, verified afterwards, priced, recorded, saved."""
    held = HeldoutStore(state)
    leaked = [t.task_id for t in tasks if t.task_id in held]
    if leaked:
        raise ValueError(f"refusing to sample held-out tasks: {', '.join(leaked)}")
    if n < 1:
        raise ValueError("n must be at least 1")

    lock = threading.Lock()  # the ledger and the run record are read-then-append files
    observed: list[float] = []
    jobs: list[tuple[Task, int]] = []
    for task in tasks:
        first = _next_index(attempts_dir(state) / task.task_id)
        jobs += [(task, first + i) for i in range(n)]
    run_id = run.run_id if run else None
    from opentrain.kernel.progress import event, say

    event({"event": "begin", "tasks": [t.task_id for t in tasks], "n": n})
    say(f"{len(jobs)} attempts ({len(tasks)} tasks × {n}) by {runner.name}, {max(1, workers)} at a time")
    finished = [0]

    def one(job: tuple[Task, int]) -> Attempt | None:
        task, index = job
        if cancelled and cancelled():  # cancelled: no new attempt starts
            return None
        with lock:
            # running work counts at what attempts have been costing, never less than the caller's estimate
            est = max(est_usd_per_attempt, max(observed, default=0.0))
            # the attempt's model calls (a served model's GPU time is recorded by whoever serves it)
            rid = ledger.reserve(est, f"attempt {task.task_id}#{index} ({runner.name})", run_id, kind=API)
        def stage(kind):
            with lock:
                event({"event": kind, "id": f"{task.task_id}:{index}", "task": task.task_id, "at": time.time()})
        stage("start")
        started = time.monotonic()
        try:
            att = attempt_task(task, runner, timeout=timeout, test_timeout=test_timeout, stage=stage)
        except BaseException:
            with lock:
                ledger.release(rid)
            raise
        with lock:
            ledger.settle(rid, att.cost_usd)
            observed.append(att.cost_usd)
            if run:
                run.add("spend", what="sample", task_id=task.task_id, index=index, model=att.model,
                        usd=att.cost_usd, tokens_in=att.tokens_in, tokens_out=att.tokens_out,
                        seconds=round(time.monotonic() - started, 3), passed=att.passed)
        save_attempt(state, att, index)
        with lock:
            event({"event": "end", "id": f"{task.task_id}:{index}", "task": task.task_id,
                   "at": time.time(), "reward": float(att.passed) if att.graded and att.passed is not None else None,
                   "error_type": None if att.graded else "InfrastructureError"})
            finished[0] += 1
            say(f"[{finished[0]}/{len(jobs)}] {task.task_id} #{index}: {describe(att)}")
        return att

    watcher_done = threading.Event()

    def watch() -> None:  # on cancel, stop the attempts already running too, not only the next ones
        while not watcher_done.wait(1.0):
            if cancelled and cancelled():
                if hasattr(runner, "abort"):
                    runner.abort.set()
                from opentrain.evals.runtime.headless import stop_running

                stop_running()
                return

    if cancelled:
        threading.Thread(target=watch, daemon=True).start()
    try:
        results = _run_all(one, jobs, workers)
    finally:
        watcher_done.set()
    return [a for a in results if a is not None]


PROOF = "container.json"


def task_proof(folder: Path, digest: str, where: str) -> dict[str, Any] | None:
    """The task's own controls as last run in ``where``, or None: never run there, or the task changed since."""
    try:
        got = json.loads((folder / PROOF).read_text())
    except (OSError, ValueError):
        return None
    return got if got.get("where") == where and got.get("digest", digest) == digest else None


def save_proof(folder: Path, digest: str, where: str, proof: Any) -> dict[str, Any]:
    out = {"where": where, "digest": digest, "reference": proof.reference, "noop": proof.noop, "ok": proof.ok,
           "detail": proof.detail}
    (folder / PROOF).write_text(json.dumps(out))
    return out


def control_reason(proof: dict[str, Any]) -> str:
    """Why a task's controls did not hold where they ran, in words; "" when they did."""
    if proof.get("noop"):
        return "doing nothing passes"
    if proof.get("reference") is False:
        return "the reference answer fails"
    return "" if proof.get("ok") else "its controls did not run" + (f": {proof['detail'][:80]}" if proof.get("detail") else "")


def with_reasons(why: dict[str, str], most: int = 20) -> str:
    """Tasks and what is wrong with each, in a line; past ``most`` the rest are counted by reason."""
    from collections import Counter

    rest = Counter(list(why.values())[most:])
    return "; ".join([*(f"{i}: {w}" for i, w in list(why.items())[:most]), *(f"{n} more: {w}" for w, n in rest.items())])


def tasks_that_work(tasks: list[Task], state: Path, where: str) -> tuple[list[Task], dict[str, str]]:
    """The tasks to give a model in ``where``, and those set aside with why. An attempt at a task whose reference
    answer fails there, or that passes with nothing done, says nothing about the model, and a reward from it teaches
    the wrong thing. Each task's controls run there once per content (no model is called) and are remembered. Only
    a control that ran and came out wrong sets a task aside: one that could not run is not evidence against it."""
    from opentrain.data.tasks import Store
    from opentrain.evals import harbor
    from opentrain.kernel.progress import observing, say

    store = Store(state)
    proofs = {t.task_id: task_proof(store.folder(t.task_id), t.digest(), where) for t in tasks}
    new = [t for t in tasks if proofs[t.task_id] is None and (store.folder(t.task_id) / "solution").is_dir()]
    if new:
        say(f"checking {len(new)} task(s) in {where} before the model starts, once per task: the reference answer must "
            "pass and doing nothing must fail. No model is called")
        work = state / "tmp" / "harbor"
        work.mkdir(parents=True, exist_ok=True)
        with observing(None):  # the controls' runs are not the model's attempts
            got = harbor.prove([store.folder(t.task_id) for t in new], env=where, work=work)
        for t in new:
            if p := got.get(t.task_id):
                proofs[t.task_id] = save_proof(store.folder(t.task_id), t.digest(), where, p)
    aside = {i: control_reason(p) for i, p in proofs.items() if p and (p.get("reference") is False or p.get("noop"))}
    if aside:
        say(f"set aside {len(aside)} of {len(tasks)} task(s) that do not work in {where}: "
            + with_reasons(aside))
    return [t for t in tasks if t.task_id not in aside], aside


def container_url(base_url: str, where: str) -> str:
    """An endpoint as an attempt's container reaches it: this machine's localhost is the host's from Docker."""
    if where == "docker":
        return re.sub(r"//(localhost|127\.0\.0\.1)(?=[:/])", "//host.docker.internal", base_url)
    return base_url


def unreachable(base_url: str, where: str) -> str | None:
    """Why no attempt in ``where`` could ask this endpoint, or None: a cloud box has a localhost of its own."""
    if where in ("local", "docker") or not re.search(r"//(localhost|127\.0\.0\.1)(?=[:/])", base_url):
        return None
    return f"this model answers on this machine only, which a box on {where} cannot reach; run the attempts in docker"


def sample_harbor(tasks: list[Task], endpoint: Any, n: int, state: Path, *, where: str = "docker",
                  name: str = "", run: Run | None = None, concurrent: int = 8,
                  instructions: str | None = None, base_model: str | None = None) -> list[Attempt]:
    """Every task ``n`` times by pi in the task's own container (Harbor), scored by the task's tests, each
    attempt saved with its trajectory in pi's format, ready to train on. ``base_model``: the model's Hugging
    Face id when the endpoint's name does not say it, so pi gets its real context window."""
    import os

    from opentrain.data.tasks import Store
    from opentrain.evals import harbor
    from opentrain.kernel.progress import say

    held = HeldoutStore(state)
    leaked = [t.task_id for t in tasks if t.task_id in held]
    if leaked:
        raise ValueError(f"refusing to sample held-out tasks: {', '.join(leaked)}")
    if why := unreachable(endpoint.base_url, where):
        raise ValueError(why)
    key_env = endpoint.api_key_env
    if not key_env:  # pi needs a key variable even for an endpoint that takes none
        key_env = "OPENTRAIN_ENDPOINT_KEY"
        os.environ.setdefault(key_env, "unused-" + uuid.uuid4().hex[:8])
    store = Store(state)
    folders = [store.folder(t.task_id) for t in tasks]
    say(f"{len(tasks) * n} attempts ({len(tasks)} tasks × {n}) by pi with {name or endpoint.model}, in {where}")
    work = state / "tmp" / "harbor"
    work.mkdir(parents=True, exist_ok=True)
    res = harbor.run(folders, agent="pi", env=where, work=work, model=endpoint.model,
                     base_url=container_url(endpoint.base_url, where), api_key_env=key_env, attempts=n,
                     concurrent=concurrent, agent_kwargs=harbor.model_context(state, endpoint.model, base_model),
                     instructions=instructions, load_url=endpoint.base_url)
    out: list[Attempt] = []
    for tr in res.trials:
        att = trial_attempt(tr, name or endpoint.model, where)
        save_attempt(state, att, _next_index(attempts_dir(state) / tr.task_id))
        if run:
            run.add("attempt", task_id=att.task_id, model=att.model, passed=att.passed, seconds=att.seconds,
                    via="harbor", where=where)
        out.append(att)
    ungraded = sum(not a.graded for a in out)
    say(f"{sum(a.passed is True for a in out)} of {len(out) - ungraded} passed"
        + (f"; {ungraded} ungraded (the endpoint or the box failed, not the model)" if ungraded else ""))
    return out


def trial_attempt(tr: Any, model: str, where: str) -> Attempt:
    """One Harbor trial of pi as an Attempt: graded by the task's own tests, its trajectory in pi's format."""
    ex = tr.example("pi")
    end = tr.end_reason() if tr.error else ("finished" if ex else "stopped")
    if not tr.graded and end not in ("model_error", "crashed", "environment"):
        end = "environment"  # missing/invalid verdict is never a graded model failure
    patch = tr.patch()
    context, windows = tr.context("pi")
    calls = sum(len(m.get("tool_calls") or []) for m in ex["messages"]) if ex else 0
    # Harbor's result says how long the agent ran, not how much of that was spent waiting on the model, and
    # may not say how many tokens came back: both stay unknown (None), never a measured 0
    return Attempt(task_id=tr.task_id, model=model, passed=tr.passed if tr.graded else None,
                   seconds=tr.seconds or 0.0, model_seconds=None,
                   tokens_in=tr.tokens_in or 0, tokens_out=tr.tokens_out, cost_usd=tr.cost_usd or 0.0,
                   tool_calls=calls, patch=patch or "", windows=windows,
                   messages=ex["messages"] if ex else [], error=tr.error, end_reason=end,
                   settings={"scaffold": "pi", "where": where, "trial": str(tr.trial_dir or ""),
                             "patch_recorded": patch is not None, "context": context})


def _run_all(one, jobs, workers: int):
    from opentrain.kernel.progress import carry

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(carry(one), jobs))
    return [one(j) for j in jobs]


def shortest(attempts: list[Attempt]) -> dict[str, Attempt]:
    """Per task, the verified pass with the fewest steps.

    Ties go to fewer tool calls, then fewer seconds. Unverified and failed attempts never qualify, nor a
    pass with no transcript (nothing to train on).
    """
    best: dict[str, Attempt] = {}
    for a in attempts:
        if a.passed is not True or not a.messages:
            continue
        cur = best.get(a.task_id)
        if cur is None or (a.steps, a.tool_calls, a.seconds) < (cur.steps, cur.tool_calls, cur.seconds):
            best[a.task_id] = a
    return best


def shortest_per_model(attempts: list[Attempt]) -> list[Attempt]:
    """The shortest verified pass per task from each model that passed it.

    A round on the trained model's own passes (keep what passes) adds its passes beside the teacher's,
    rather than losing to the teacher's shorter one on the same task."""
    by: dict[str, list[Attempt]] = defaultdict(list)
    for a in attempts:
        by[a.model].append(a)
    out: list[Attempt] = []
    for model in sorted(by):
        out += [a for _, a in sorted(shortest(by[model]).items())]
    return out


@dataclass
class FilterReport:
    """Tasks by how many of their ``n`` attempts passed."""

    none_passed: list[str] = field(default_factory=list)
    all_passed: list[str] = field(default_factory=list)
    mixed: list[str] = field(default_factory=list)
    rates: dict[str, tuple[int, int]] = field(default_factory=dict)


def filter_tasks(attempts: list[Attempt]) -> FilterReport:
    """Flag tasks that passed 0/n or n/n.

    RL (GRPO-style) needs variance within a task's group: when every attempt passes, or none does,
    the advantages are all zero and the task teaches nothing, so RL filtering drops both. For the
    speed goal with SFT on the shortest pass this differs: an n/n task is fine (it has passes to
    imitate, and ``shortest`` picks the quickest), while a 0/n task has nothing to imitate and is a
    candidate for the fix goal instead.
    """
    tally: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for a in attempts:
        if not a.graded:  # an endpoint or box failure says nothing about the task's difficulty
            continue
        tally[a.task_id][0] += a.passed is True
        tally[a.task_id][1] += 1
    rep = FilterReport(rates={t: (p, n) for t, (p, n) in tally.items()})
    for t, (p, n) in sorted(tally.items()):
        (rep.none_passed if p == 0 else rep.all_passed if p == n else rep.mixed).append(t)
    return rep

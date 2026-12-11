"""The evaluator role: the only reader of the held-out set.

The trainer asks for an evaluation and gets back numbers per held-out task: passed, seconds,
tokens. Never the instruction, the transcript, the patch or the test output, because anything more
would let the trainer fit the held-out set. Each attempt runs in a fresh worktree and is judged by
the task's own verifier afterwards, never by the runner.

Requests are capped per run (``eval cap`` in the Trainfile). The count is the number of ``eval``
events already in the run record, so it survives restarts and cannot be reset by the engine.

Baselines (the base model, the frontier, each served endpoint) are stored under
``.opentrain/heldout/scores/<name>.json``, inside the folder only the evaluator reads.
"""

from __future__ import annotations

import json
import os
import re
import statistics
import sys
import threading
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from opentrain.data.tasks import HeldoutStore
from opentrain.evals.gate import Score, rate
from opentrain.evals.sample import attempt_task
from opentrain.kernel.plugs import AgentRunner
from opentrain.kernel.record import Run
from opentrain.kernel.state import write_json


class EvalBroken(RuntimeError):
    """Attempts errored (CLI not logged in, endpoint down, rate limit). Their failures say nothing
    about the model, so they are never kept as scores."""


class EvalCapReached(RuntimeError):
    pass


OUT_OF_ROOM = ("timed out after", "stopped after", "stopped:", "error_max_turns")  # ran out of room, not the endpoint
"""Errors that are the model's own failure (it ran out of time or steps without finishing): the
attempt is a fail, and says nothing about whether the model was reachable."""


STOP_AFTER = 3  # attempts that all fail to reach the model before a scoring run stops
MAX_SET_ASIDE = 0.25  # at most this share of sealed tasks may be set aside for broken environments
MIN_SCORED = 5  # fewer sealed tasks than this left to score says nothing


UNRAN = ("did not run", "noop did not run")
"""Control failures that are about the run, not the task: never saved, so they are checked again."""


def control_failure(proof: Any) -> str:
    """Why a sealed task's environment failed its controls, in words that name no part of the task."""
    if proof is None or proof.reference is None:
        return "did not run"
    if proof.reference is False:
        return "reference fails"
    if proof.noop is True:
        return "doing nothing passes"
    if proof.noop is None:
        return "noop did not run"
    return ""


def infra_error(error: str | None) -> bool:
    return bool(error) and not error.startswith(OUT_OF_ROOM)


def _endpoint_said(error: str) -> str:
    """The head of an endpoint's error (status, kind), never a body that could quote the sealed prompt back."""
    head = error.splitlines()[0] if error else ""
    head = re.sub(r"(\"[^\"]{40,}\"|'[^']{40,}')", '"…"', head)  # a long quoted string may be the prompt
    return head[:200].rstrip(" :,") or "an error with no message"


def _why(task_id: str, error: str) -> str:
    """One line for the job log. Out-of-room errors keep only their head (a runner may append the
    model's last words, which could echo the held-out task); infrastructure errors keep their
    detail (an HTTP status, a crash), which comes from the endpoint or the runner, not the task."""
    msg = error.split(":", 1)[0] if not infra_error(error) else _endpoint_said(error)
    return f"{task_id}: {msg}"


def eval_workers() -> int:
    """Sealed tasks scored at once (setting ``eval_workers``, default 6): each runs in its own box."""
    from opentrain.kernel import settings

    try:
        return max(1, int(settings.get("eval_workers")))
    except (TypeError, ValueError):
        return 6


def eval_attempts(where: str = "docker") -> int:
    """Attempts per sealed task (``OPENTRAIN_EVAL_ATTEMPTS``, or ``eval_request attempts``; default 1). Each attempt
    is one more container, so the cost of a score grows with it; with more than one the pass rate is the mean over
    attempts (pass@1)."""
    raw = os.environ.get("OPENTRAIN_EVAL_ATTEMPTS")
    try:
        return max(1, min(int(raw), 8)) if raw else 1
    except ValueError:
        return 1


def behavior_check_on() -> bool:
    """Whether the five-task behavior check runs (``OPENTRAIN_EVAL_BEHAVIOR_CHECK=0`` turns it off)."""
    return os.environ.get("OPENTRAIN_EVAL_BEHAVIOR_CHECK", "1").strip().lower() not in ("0", "false", "no", "off")


def summarise(scores: list[Score]) -> dict[str, Any]:
    """Pass rate over graded tasks, and median seconds over passing tasks (a fast failure is not speed).
    Ungraded tasks (the endpoint or the box failed) are counted apart, never as fails, and never in ``tasks``.

    With k attempts per task: ``pass_rate`` is pass@1 averaged over attempts (each task's share of passing
    attempts, then the mean over tasks), ``passed`` the tasks passed in at least one attempt and ``pass_at_k``
    their share. ``attempts_run`` is what it cost: one container each."""
    graded = [s for s in scores if s.graded]
    passed = [s for s in graded if s.passed]
    secs = [s.seconds for s in passed if s.seconds is not None]
    from opentrain.recipes.data.behavior import summary

    credit = [s.partial_credit for s in graded if s.partial_credit is not None]
    k = max((s.attempts for s in scores), default=1)
    out = {"behavior": summary(scores), "endings": dict(Counter(
                s.end_reason or "unknown" for s in scores)),
           "partial_credit": round(statistics.mean(credit), 4) if credit else None,
           "partial_credit_tasks": len(credit), "tasks": len(graded), "passed": len(passed),
           "pass_rate": round(statistics.mean(rate(s) for s in graded), 4) if graded else None,
           "ungraded": len(scores) - len(graded),
           "median_seconds": round(statistics.median(secs), 3) if secs else None,
           "attempts_per_task": k, "attempts_run": sum(s.attempts for s in scores)}
    if k > 1:
        out["pass_at_k"] = round(len(passed) / len(graded), 4) if graded else None
    return out


def headline(name: str, r: dict[str, Any]) -> str:
    """One line on a score for the chat: counts over graded tasks only, never which tasks passed or failed."""
    tasks, k = r.get("tasks") or 0, r.get("attempts_per_task") or 1
    rate_ = r.get("pass_rate")
    pct = "n/a" if rate_ is None else f"{rate_:.0%}"
    if k > 1:
        line = (f"{name}: pass@1 {pct} (mean of {k} attempts per task) on {tasks} graded held-out tasks; "
                f"{r.get('passed')}/{tasks} passed in at least one attempt (pass@{k})")
    else:
        line = f"{name}: {r.get('passed')}/{tasks} graded held-out tasks passed ({pct})"
    if r.get("ungraded"):
        line += f"; {r['ungraded']} ungraded (endpoint or box failed; not counted)"
    if r.get("partial_credit") is not None:
        line += (f"; partial credit {r['partial_credit']:.2f} on the tests that failed before the agent started "
                 f"({r.get('partial_credit_tasks')} tasks)")
    if r.get("attempts_run"):
        line += f"; {r['attempts_run']} attempts run (one container each)"
    return line + "."


def combine(task_id: str, tries: list[Score]) -> Score:
    """One score per task from its k attempts: passed when any graded attempt passed (pass@k), ``pass_frac`` the
    share that passed (pass@1), behavior as medians (edited and ended_done by majority), partial credit as the
    mean. Ungraded attempts count for nothing; a task with no graded attempt is ungraded."""
    if len(tries) == 1:
        return tries[0]
    graded = [s for s in tries if s.graded]
    pick = graded or tries
    passes = [s for s in graded if s.passed]

    def med(attr: str, among: list[Score]) -> Any:
        vals = [getattr(s, attr) for s in among if getattr(s, attr) is not None]
        return statistics.median(vals) if vals else None

    def most(attr: str) -> bool | None:
        vals = [getattr(s, attr) for s in pick if getattr(s, attr) is not None]
        return sum(bool(v) for v in vals) * 2 >= len(vals) if vals else None

    secs = med("seconds", passes or pick)
    calls, turns = med("tool_calls", pick), med("assistant_turns", pick)
    toks = [s.tokens for s in pick if s.tokens]
    credit = [s.partial_credit for s in graded if s.partial_credit is not None]
    return Score(task_id, bool(passes), round(secs, 3) if secs is not None else None,
                 round(statistics.mean(toks)) if toks else None, graded=bool(graded),
                 task_digest=tries[0].task_digest, protocol_digest=tries[0].protocol_digest,
                 partial_credit=round(statistics.mean(credit), 4) if credit else None,
                 end_reason=Counter(s.end_reason for s in pick).most_common(1)[0][0],
                 tool_calls=round(calls) if calls is not None else None,
                 assistant_turns=round(turns) if turns is not None else None,
                 edited=most("edited"), ended_done=most("ended_done"), attempts=len(tries),
                 pass_frac=round(len(passes) / len(graded), 4) if graded else None)


class LiveScores:
    """A model's scores while it is still being scored: each task's first finished attempt as it lands, then
    the final scores (or why scoring failed). The behavior check of a version scored at the same time as the
    base reads the base's side from here."""

    def __init__(self, final: list[Score] | None = None):
        self.lock = threading.Lock()
        self.first: dict[str, Score] = {}
        self.final = list(final) if final is not None else None
        self.error: str | None = None

    def seen(self, s: Score) -> None:
        with self.lock:
            self.first.setdefault(s.task_id, s)

    def done(self, scores: list[Score]) -> None:
        with self.lock:
            self.final = list(scores)

    def failed(self, why: str) -> None:
        with self.lock:
            self.error = why or "failed"

    def on(self, ids: list[str]) -> list[Score] | None:
        """Scores on ``ids``, once every one has landed (or scoring ended); None until then."""
        with self.lock:
            if self.final is not None:
                return [s for s in self.final if s.task_id in ids]
            if all(i in self.first for i in ids):
                return [self.first[i] for i in ids]
            return None


PROBE_SIZE = 5


class Probe:
    """The five-task behavior check, decided while every task runs: as soon as the candidate's first attempts on
    the five probe tasks and the base's scores on them are in, the candidate's behavior is compared with the
    base's (and the training data's). Flagged, the attempts still running or waiting are stopped."""

    def __init__(self, baseline: LiveScores, data: dict[str, Any] | None = None):
        self.baseline, self.data = baseline, data
        self.ids: list[str] | None = None
        self.got: dict[str, Score] = {}
        self.result: dict[str, Any] | None = None
        self.lock = threading.Lock()

    def begin(self, task_ids: list[str]) -> list[str]:
        """Pick the probe tasks among those about to be scored: with the base already scored, the first five
        it was graded on with a transcript; while it is still being scored, the first five (scored first)."""
        ids = sorted(task_ids)
        final = self.baseline.final
        if final is not None:
            usable = {s.task_id for s in final if s.graded and s.tool_calls is not None}
            pick = [i for i in ids if i in usable][:PROBE_SIZE]
            if len(pick) < min(PROBE_SIZE, len(ids)):
                raise EvalBroken("re-score base first: the behavior check needs five comparable tasks with transcripts")
        else:
            pick = ids[:PROBE_SIZE]
        self.ids = pick
        return pick

    def seen(self, s: Score) -> None:
        with self.lock:
            if self.ids is not None and s.task_id in self.ids:
                self.got.setdefault(s.task_id, s)

    def settle(self, scores: list[Score]) -> None:
        """Scoring ended: fill the probe from the final scores, and drop probe tasks that were never scored."""
        by = {s.task_id: s for s in scores}
        with self.lock:
            if self.ids is None:
                self.ids = []
            for i in self.ids:
                if i not in self.got and i in by:
                    self.got[i] = by[i]
            self.ids = [i for i in self.ids if i in self.got]

    def decide(self) -> dict[str, Any] | None:
        from opentrain.recipes.data.behavior import compare, summary, trained_vs_did

        with self.lock:
            if self.result is not None:
                return self.result
            if self.ids is None or any(i not in self.got for i in self.ids):
                return None
            cand = [self.got[i] for i in self.ids]
            base = self.baseline.on(self.ids)
            if base is None and self.baseline.error is None:
                return None  # the base's attempts on these tasks are still running
            extra: dict[str, Any] = {}
            if self.data:
                extra = {"data": self.data, "trained_vs_did": trained_vs_did(self.data, summary(cand))}
            if base is None:
                self.result = {"shared_tasks": 0, "candidate": summary(cand), "collapsed": [], "continue": True,
                               "inconclusive": f"no base score to compare with ({self.baseline.error})", **extra}
                return self.result
            out = {**extra, **compare(base, cand, self.data)}
            if cand and sum(s.graded for s in cand) * 2 < len(cand):
                # mostly ungraded is the box or the endpoint, never the model: carry on (EvalBroken catches outages)
                out.update({"continue": True, "inconclusive": "most probe attempts were not graded (setup, not the model)"})
            elif not out["shared_tasks"]:
                out.update({"continue": True, "inconclusive": "no probe task was graded for both base and candidate"})
            self.result = out
            return out

    @property
    def stop(self) -> bool:
        return self.result is not None and not self.result["continue"]


def _flagged(probe: dict[str, Any]) -> str:
    what = ", ".join(probe.get("collapsed") or []) or probe.get("why") or "behavior"
    line = f"the five-task behavior check flagged {what}"
    if probe.get("trained_vs_did"):
        line += f" ({probe['trained_vs_did']})"
    return line


class Evaluator:
    def __init__(self, state: Path, cap: int, *, timeout: float = 900, test_timeout: float = 900,
                 workers: int | None = None, where: str | None = None, attempts: int | None = None,
                 share: int = 1):
        self.state = state
        self.where = where or os.environ.get("OPENTRAIN_EVAL_WHERE") or "local"
        self.workers = workers or eval_workers()
        self.cap = cap
        self.heldout = HeldoutStore(state)
        self.timeout, self.test_timeout = timeout, test_timeout
        self.attempts = attempts or eval_attempts(self.where)
        self.share = max(1, share)
        """Models scored at once in this process (a version and the base): they split the containers."""
        self.live = LiveScores()
        """This evaluator's scores as they land, for a behavior check running beside it."""
        self.last_probe: dict[str, Any] | None = None
        """The behavior check's verdict in the last request (aggregates only)."""
        self.excluded: dict[str, int] = {}
        """Why sealed tasks were set aside in the last scoring run, by reason (counts only, never task ids)."""

    def _fingerprint(self, tasks, scores):
        import hashlib
        from dataclasses import replace

        protocol = {"where": self.where, "timeout": self.timeout, "test_timeout": self.test_timeout,
                    "scaffold": "pi" if self.where != "local" else "direct", "thinking": "off"}
        if self.attempts != 1:  # scores at a different attempt count are not compared as if they matched
            protocol["attempts"] = self.attempts
        digest = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
        tasks_by_id = {t.task_id: t for t in tasks}
        return [replace(s, task_digest=tasks_by_id[s.task_id].digest(), protocol_digest=digest) for s in scores]

    def _concurrent(self) -> int:
        """Containers for this model's attempts. Scored beside another model, the two split what the machine
        (or ``max_containers``) allows, so together they never run more than one model alone would."""
        want = max(1, min(self.workers * self.share, 16))
        if self.share == 1 or self.where != "docker":
            return max(1, min(self.workers, 16))
        from opentrain.evals.machine import containers
        from opentrain.kernel.progress import say

        n, why = containers(want)
        each = max(1, n // self.share)
        say(f"{why}; {self.share} models are scored at once, so {each} containers each")
        return each

    @staticmethod
    def _credit_record(known: dict[str, dict[str, Any]], task) -> dict[str, Any] | None:
        return (known.get(task.digest()) or {}).get("fail_before")

    def _trial_score(self, task, tr, known: dict[str, dict[str, Any]]) -> Score:
        from opentrain.recipes.data.behavior import metrics, task_credit

        graded = bool(tr.graded)
        passed = bool(tr.passed and graded)
        tokens = (tr.tokens_in or 0) + (tr.tokens_out or 0)
        ex = tr.example()
        behavior = metrics(ex["messages"]) if ex else {}
        credit = None
        record = self._credit_record(known, task)
        if graded and (record or getattr(task, "fail_to_pass", ())):
            verifier = tr.trial_dir / "verifier" / "test-stdout.txt" if tr.trial_dir else None
            text = verifier.read_text(errors="replace") if verifier and verifier.exists() else ""
            credit = task_credit(task, text, record, passed)
        return Score(task.task_id, passed, round(tr.seconds or 0.0, 3), tokens or None, graded=graded,
                     partial_credit=credit, end_reason=tr.end_reason() if tr.error else "finished", **behavior)

    @staticmethod
    def _finished(work: Path) -> list:
        """Every attempt Harbor has finished so far under ``work`` (its result is written once, at the end)."""
        from opentrain.evals import harbor

        out = []
        for trials in sorted(work.glob("ot-*/trials")):
            out += harbor.read_job(trials)
        return out

    def _run_watched(self, start, work: Path, tasks_by_id: dict[str, Any], known: dict[str, dict[str, Any]],
                     probe: Probe | None) -> tuple[list, bool]:
        """Run the Harbor job and follow its attempts as they finish: each task's first one goes to ``live`` and the
        behavior check, and when the check flags the candidate the job is stopped (the attempts still running or
        waiting never run). Returns the finished attempts and whether the check stopped the job."""
        import contextvars

        from opentrain.kernel import progress

        stop = threading.Event()
        outer = progress._cancelled.get()
        box: dict[str, Any] = {}

        def go() -> None:
            with progress.reporting(progress._listener.get(),
                                    cancelled=lambda: bool(outer and outer()) or stop.is_set()):
                try:
                    box["run"] = start()
                except BaseException as exc:  # noqa: BLE001 - handed to the waiting thread
                    box["exc"] = exc

        th = threading.Thread(target=contextvars.copy_context().run, args=(go,), daemon=True, name="sealed scoring")
        th.start()
        firsts: set[str] = set()

        def look() -> None:
            for tr in self._finished(work):
                if tr.task_id in firsts or tr.task_id not in tasks_by_id:
                    continue
                firsts.add(tr.task_id)
                s = self._trial_score(tasks_by_id[tr.task_id], tr, known)
                self.live.seen(s)
                if probe is not None:
                    probe.seen(s)
            if probe is not None and not stop.is_set() and probe.decide() is not None and probe.stop:
                progress.say(f"stopping: {_flagged(probe.result or {})}; the attempts still running or waiting "
                             "are stopped")
                stop.set()

        while th.is_alive():
            th.join(2.0)
            try:
                look()
            except Exception:  # noqa: BLE001 - a folder being written: read again next time, never leave the job
                pass
        progress.check()
        exc = box.get("exc")
        if exc is not None:
            if isinstance(exc, progress.Cancelled) and stop.is_set():
                return self._finished(work), True
            raise exc
        return box["run"].trials, False

    def _score_harbor(self, runner: AgentRunner, task_ids: set[str] | None = None,
                      probe: Probe | None = None) -> list[Score]:
        """pi in each sealed task's own container (Harbor), scored by the task's tests, ``attempts`` times per task.
        The trial folders hold transcripts of sealed tasks, so they remain private under heldout/ for inspection."""
        import uuid

        from opentrain.evals import harbor
        from opentrain.evals.sample import container_url
        from opentrain.kernel.progress import say

        ep = runner.endpoint
        key_env = ep.api_key_env or "OPENTRAIN_ENDPOINT_KEY"
        os.environ.setdefault(key_env, "unused-" + uuid.uuid4().hex[:8])
        tasks = [t for t in self.heldout if task_ids is None or t.task_id in task_ids]
        k = self.attempts
        work = self.heldout.root / f".harbor-{uuid.uuid4().hex[:8]}"
        work.mkdir(mode=0o700)
        stopped = False
        try:
            known = self.check_tasks(task_ids, work=work)  # already done before the model was started: a no-op
            from opentrain.kernel import settings

            secs, source = settings.where("eval_agent_seconds")
            tasks = sorted(self._set_aside(tasks, known, say), key=lambda t: t.task_id)  # Harbor runs them in order
            if probe is not None:
                probe.begin([t.task_id for t in tasks])
            say(f"scoring {runner.name} on {len(tasks)} sealed tasks × {k} attempt{'s' if k != 1 else ''} = "
                f"{len(tasks) * k} task containers, with pi in {self.where}; each attempt gets "
                + (f"{int(secs)} s ({source})" if secs else "its task's own time limit")
                + ("; the behavior check runs on the first five as they finish" if probe is not None else ""))
            scoring = work / "score"  # apart from the controls' trials, which are not the model's attempts
            scoring.mkdir(mode=0o700)
            concurrent = self._concurrent()

            def start():
                return harbor.run(
                    [self.heldout.folder(t.task_id) for t in tasks], agent="pi", env=self.where, work=scoring,
                    model=ep.model, base_url=container_url(ep.base_url, self.where), api_key_env=key_env,
                    attempts=k, concurrent=concurrent, sealed=True,
                    agent_kwargs=harbor.model_context(
                        self.state, ep.model, runner.name[len("base:"):] if runner.name.startswith("base:") else None),
                    instructions=getattr(runner, "instructions", None))

            trials, stopped = self._run_watched(start, scoring, {t.task_id: t for t in tasks}, known, probe)
        except harbor.HarborError as exc:
            raise EvalBroken(f"could not run the sealed tasks in {self.where}: {exc}") from None
        by: dict[str, list] = {}
        for tr in trials:
            by.setdefault(tr.task_id, []).append(tr)
        scores, errors = [], 0
        for t in tasks:
            trs = by.get(t.task_id) or []
            if not trs:
                if stopped:
                    continue  # stopped by the behavior check before it started: not scored
                scores.append(Score(t.task_id, False, 0.0, None, graded=False, end_reason="never_started"))
                errors += 1
                continue
            for tr in trs:
                if tr.error:
                    print(_why(t.task_id, tr.error or ""), file=sys.stderr, flush=True)
            s = combine(t.task_id, [self._trial_score(t, tr, known) for tr in trs])
            errors += not s.graded
            scores.append(s)
        if scores and not stopped and errors > len(scores) // 2:
            raise EvalBroken(f"{errors} of {len(scores)} sealed tasks for {runner.name} did not run in {self.where} "
                             "(see the job log); check the endpoint and the environment, then try again")
        return self._fingerprint(tasks, scores)

    def check_tasks(self, task_ids: set[str] | None = None, *, work: Path | None = None) -> dict[str, dict[str, Any]]:
        """Run each sealed task's container controls (your fix passes, doing nothing fails) where it has not
        run yet, and return every task's result. Call it before starting the model: the controls never call
        it, and they take minutes (Dec 10: a served L40S sat idle through 15 minutes of them). Their trials
        are not attempts by the model, so they are kept out of the job's attempt record.

        The do-nothing run also records which tests fail before the agent starts (``fail_before``): partial
        credit counts only those on a task whose controls recorded no fail-to-pass tests (``behavior.task_credit``).
        Kept here, in the evaluator's own folder, like everything else about the sealed tasks."""
        import uuid

        from opentrain.evals import harbor
        from opentrain.kernel.progress import observing, say

        known = self._proofs()
        if self.where == "local":
            return known
        unchecked = [t for t in self.heldout if (task_ids is None or t.task_id in task_ids)
                     and t.digest() not in known]
        if not unchecked:
            return known
        say(f"checking {len(unchecked)} sealed tasks in {self.where} before the model starts: your fix must pass "
            "and doing nothing must fail. No model is called in this step")
        if work is None:
            work = self.heldout.root / f".harbor-{uuid.uuid4().hex[:8]}"
            work.mkdir(mode=0o700)
        try:
            with observing(None):  # the controls' trials are not the model's attempts
                proofs = harbor.prove([self.heldout.folder(t.task_id) for t in unchecked], env=self.where,
                                      work=work, concurrent=max(1, min(self.workers, 16)), sealed=True)
        except harbor.HarborError as exc:
            raise EvalBroken(f"could not check the sealed tasks in {self.where}: {exc}") from None
        for t in unchecked:
            p = proofs.get(t.task_id)
            known[t.digest()] = {"task": t.task_id, "ok": bool(p and p.ok), "why": control_failure(p),
                                 "fail_before": getattr(p, "fail_before", None) if p and p.ok else None}
        # a run that never happened (a timeout, a build that did not finish) says nothing about the task: it is
        # set aside for this score but not saved, so the next score checks it again (Dec 11: saved timeouts
        # blocked every later score of the same sealed set)
        self._save_proofs({d: v for d, v in known.items() if v.get("ok") or v.get("why") not in UNRAN})
        ok = sum(1 for t in unchecked if known[t.digest()]["ok"])
        named = sum(1 for t in unchecked if t.fail_to_pass or known[t.digest()]["fail_before"])
        say(f"checks done: {ok} of {len(unchecked)} tasks pass them; {named} name the tests the fix must turn to "
            "passing (their fail-to-pass tests, else the tests that fail before the agent starts): partial credit "
            "is counted on those tasks only")
        return known

    def _proofs_path(self) -> Path:
        return self.heldout.root / f"proofs-{self.where}.json"

    def _proofs(self) -> dict[str, dict[str, Any]]:
        """Container controls already run, by task digest: a sealed task is proved once per content, not
        before every score (a changed task has a new digest and is proved again)."""
        try:
            known = json.loads(self._proofs_path().read_text())
        except (OSError, ValueError):
            return {}
        return {d: v for d, v in known.items() if v.get("ok") or v.get("why") not in UNRAN}

    def _save_proofs(self, known: dict[str, dict[str, Any]]) -> None:
        path = self._proofs_path()
        path.write_text(json.dumps(known, indent=1))
        path.chmod(0o600)

    def _set_aside(self, tasks: list, known: dict[str, dict[str, Any]], say) -> list:
        """Score the sealed tasks whose environment passed its controls; set the rest aside, by reason.

        A few broken environments must not block the score of every other task, and must not count as the
        model's failures either. Too many broken ones and the score would describe the environments, not
        the model: then refuse, naming the reasons (never the tasks, which stay sealed)."""
        bad = [t for t in tasks if not known.get(t.digest(), {}).get("ok")]
        self.excluded = dict(Counter(known.get(t.digest(), {}).get("why") or "did not run" for t in bad))
        if not bad:
            return tasks
        why = ", ".join(f"{n} {reason}" for reason, n in sorted(self.excluded.items()))
        good = len(tasks) - len(bad)
        if len(bad) > len(tasks) * MAX_SET_ASIDE or good < MIN_SCORED:
            raise EvalBroken(f"{len(bad)} of {len(tasks)} sealed task environments failed reference/noop controls in "
                             f"{self.where} ({why}): too many to set aside and still trust the score. Rebuild the "
                             "sealed set (mine again with Docker running) before scoring")
        say(f"set aside {len(bad)} of {len(tasks)} sealed tasks whose environment fails its controls in {self.where} "
            f"({why}); scoring the other {good}. Every version is scored on these same {good}")
        return [t for t in tasks if t not in bad]

    def _attempt_score(self, task, att, known: dict[str, dict[str, Any]]) -> Score:
        from opentrain.recipes.data.behavior import metrics, task_credit

        graded = att.graded and not (infra_error(att.error) and not att.passed)
        passed = att.passed is True and graded
        record = self._credit_record(known, task)
        credit = (task_credit(task, att.settings.get("verifier_output") or "", record, passed,
                              tests=att.settings.get("verifier_tests"))
                  if graded and (record or getattr(task, "fail_to_pass", ())) else None)
        tokens = att.tokens_in + att.tokens_out
        return Score(task.task_id, passed, round(att.seconds, 3), tokens or None, graded=graded,
                     partial_credit=credit, end_reason=att.end_reason, **metrics(att.messages, att.patch))

    def _score_all(self, runner: AgentRunner, task_ids: set[str] | None = None,
                   probe: Probe | None = None) -> list[Score]:
        if self.where != "local" and getattr(runner, "endpoint", None) is not None:
            return self._score_harbor(runner, task_ids, probe)
        import uuid
        from concurrent.futures import ThreadPoolExecutor

        from opentrain.evals.sample import describe
        from opentrain.kernel.progress import carry, event, say

        tasks = sorted((t for t in self.heldout if task_ids is None or t.task_id in task_ids), key=lambda t: t.task_id)
        if probe is not None:  # the probe tasks first, so the check is decided early
            probe.begin([t.task_id for t in tasks])
            tasks.sort(key=lambda t: (t.task_id not in (probe.ids or []), t.task_id))
        k = self.attempts
        known = self._proofs()
        jobs = [(t, i) for i in range(k) for t in tasks]  # every task's first attempt before any second one
        from opentrain.evals.machine import containers

        at_once, why = containers(max(1, min(self.workers, len(jobs) or 1)), docker=False)
        say(why)
        say(f"scoring {runner.name} on {len(tasks)} sealed tasks × {k} attempt{'s' if k != 1 else ''}, "
            f"{at_once} at a time")
        event({"event": "begin", "tasks": [t.task_id for t in tasks], "n": k, "sealed": True})
        done, won, lock = [0], [0], threading.Lock()
        firsts: list[str | None] = []  # how the first attempts to finish ended: an infra error's text, else None
        broken: list[str] = []
        stopped = threading.Event()

        def one(job):
            t, i = job
            if broken or stopped.is_set():  # the first attempts all failed to reach the model, or the check flagged it
                return None
            ident = t.task_id if k == 1 else f"{t.task_id}#{i}"

            def stage(kind):
                with lock:
                    event({"event": kind, "id": ident, "task": t.task_id, "at": time.time()})
            stage("start")
            att = attempt_task(t, runner, timeout=self.timeout, test_timeout=self.test_timeout, stage=stage)
            s = self._attempt_score(t, att, known)
            with lock:  # how it went, never what the task or the answer said
                event({"event": "end", "id": ident, "task": t.task_id, "at": time.time(),
                       "reward": float(att.passed) if att.graded and att.passed is not None and not (infra_error(att.error) and not att.passed) else None,
                       "error_type": None if att.graded and not (infra_error(att.error) and not att.passed) else "InfrastructureError"})
                done[0] += 1
                won[0] += bool(s.passed and s.graded)
                say(f"[{done[0]}/{len(jobs)}] sealed attempt {done[0]}: {describe(att).split(': ')[0]} "
                    f"({won[0]} of {done[0]} passed so far)")
                if len(firsts) < STOP_AFTER:
                    firsts.append(att.error if infra_error(att.error) and not att.passed else None)
                    if len(firsts) == min(STOP_AFTER, len(jobs)) and all(firsts) and len(jobs) > STOP_AFTER:
                        broken.append(firsts[0] or "")
                        say(f"stopping: the first {len(firsts)} attempts could not reach or run the model")
                if i == 0:
                    self.live.seen(s)
                    if probe is not None:
                        probe.seen(s)
                        if not stopped.is_set() and probe.decide() is not None and probe.stop:
                            stopped.set()
                            say(f"stopping: {_flagged(probe.result or {})}; the attempts not yet started are skipped")
            return t, att, s

        with ThreadPoolExecutor(max_workers=at_once) as pool:
            results = list(pool.map(carry(one), jobs))
        event({"event": "settled"})
        if broken:
            raise EvalBroken(f"stopped after the first {len(firsts)} attempts by {runner.name}: none reached the model. "
                             f"The endpoint said: {_endpoint_said(broken[0])}")
        by: dict[str, list] = {}
        for r in results:
            if r is not None:
                by.setdefault(r[0].task_id, []).append(r)
        scores, errors = [], 0
        for task in tasks:
            rows = by.get(task.task_id)
            if not rows:
                continue  # never started: stopped by the behavior check
            for _, att, _ in rows:
                if att.error and not att.passed:
                    print(_why(task.task_id, att.error), file=sys.stderr, flush=True)
                private = self.heldout.root / "attempts" / uuid.uuid4().hex
                private.mkdir(parents=True, mode=0o700)
                write_json(private / "attempt.json", asdict(att))
                (private / "attempt.json").chmod(0o600)
            s = combine(task.task_id, [x[2] for x in rows])
            errors += not s.graded
            scores.append(s)
        if scores and not stopped.is_set() and errors > len(scores) // 2:
            raise EvalBroken(f"{errors} of {len(scores)} tasks for {runner.name} could not reach or run the model "
                             "(see the job log for each reason); check it is logged in and the endpoint is up, "
                             "then try again")
        return self._fingerprint(tasks, scores)

    def requests_used(self, run: Run) -> int:
        return sum(1 for e in run.events() if e["kind"] in ("eval", "eval_stopped"))

    def _wait_probe(self, probe: Probe) -> dict[str, Any]:
        """The check's verdict once the base's attempts on the probe tasks are in (it may still be scoring)."""
        from opentrain.kernel.progress import check, say

        told = False
        while (verdict := probe.decide()) is None:
            if not told:
                say("behavior check: waiting for the base model's attempts on the same five tasks")
                told = True
            check()
            time.sleep(2)
        return verdict

    def request(self, runner: AgentRunner, model_name: str, run: Run, *,
                behavior_baseline: list[Score] | LiveScores | None = None, behavior_check: bool | None = None,
                data_stats: dict[str, Any] | None = None) -> list[Score]:
        """Score ``runner`` on every held-out task. Counts against this run's eval cap.

        ``behavior_baseline``: the base model's scores (or its scores as they land, while it is scored at the same
        time) for the five-task behavior check, decided while every task runs; a flag stops the attempts still
        running or waiting. ``data_stats``: how the training data behaves (``behavior.data_stats``), so the check
        compares with what the version was trained on too. ``behavior_check=False`` (or
        ``OPENTRAIN_EVAL_BEHAVIOR_CHECK=0``) skips the check, recorded as ``behavior_probe_skipped``."""
        used = self.requests_used(run)
        if used >= self.cap:
            raise EvalCapReached(f"run {run.run_id} has used its {self.cap} eval requests (eval cap in the Trainfile)")
        if not self.heldout.ids():
            raise ValueError("there are no sealed tasks to score on yet: mine tasks first (`tasks mine` or `tasks from_history`; the newest are sealed)")
        if behavior_check is None:
            behavior_check = behavior_check_on()
        probe = None
        if behavior_baseline is not None and not behavior_check:
            run.add("behavior_probe_skipped", model=model_name, reason="behavior check turned off for this request")
        elif behavior_baseline is not None:
            base = behavior_baseline if isinstance(behavior_baseline, LiveScores) else LiveScores(behavior_baseline)
            probe = Probe(base, data_stats)
        if self.live.final is not None or self.live.error is not None:  # a second request on this evaluator
            self.live = LiveScores()
        try:
            scores = self._score_all(runner, None, probe)
        except BaseException as exc:
            self.live.failed(str(exc) or type(exc).__name__)
            raise
        k = {"attempts_per_task": self.attempts}
        if probe is not None:
            probe.settle(scores)
            verdict = self.last_probe = self._wait_probe(probe)
            run.add("behavior_probe", model=model_name, **verdict)
            if not verdict["continue"]:
                self.live.done(scores)
                # its own kind and no saved score file: partial scores must never read as the version's eval
                run.add("eval_stopped", model=model_name, runner=runner.name, request=used + 1, cap=self.cap,
                        scores=[asdict(s) for s in scores], stopped_after_probe=True, **{**summarise(scores), **k})
                raise EvalBroken(f"stopped before full evaluation: {_flagged(verdict)}; {len(scores)} tasks were "
                                 "scored before it stopped (the rest never ran)")
        self.live.done(scores)
        extra = {"set_aside": self.excluded} if self.excluded else {}
        run.add("eval", model=model_name, runner=runner.name, request=used + 1, cap=self.cap,
                scores=[asdict(s) for s in scores], **{**summarise(scores), **k}, **extra)
        return scores

    # ------------------------------------------------------------ baselines

    def _scores_path(self, name: str) -> Path:
        from opentrain.evals.scores import file_stem

        try:
            return self.heldout.root / "scores" / f"{file_stem(name)}.json"
        except ValueError:
            raise ValueError(f"bad baseline name {name!r}") from None

    def baseline(self, runner: AgentRunner, name: str) -> list[Score]:
        """Score a reference model (base, frontier, an endpoint) and keep it for the gate to compare against.

        Outside any run, so it does not use a run's eval cap.
        """
        scores = self._score_all(runner)
        self.save_scores(name, scores)
        return scores

    def save_scores(self, name: str, scores: list[Score]) -> Path:
        """Keep a version's held-out scores under its own name, for later gates and ``opentrain diff``."""
        from opentrain.evals.scores import file_stem
        from opentrain.kernel.progress import current_session

        sid = current_session()
        body = {"name": name, **summarise(scores), "scores": [asdict(s) for s in scores], "session_id": sid or ""}
        if sid:  # the chat that scored it keeps its own copy: another chat scoring the same version later
            # must not change what this chat's Metrics tab shows
            write_json(self.heldout.root / "scores" / "by-chat" / file_stem(sid) / f"{file_stem(name)}.json", body)
        return write_json(self._scores_path(name), body)

    def scores_for(self, name: str) -> list[Score] | None:
        path = self._scores_path(name)
        if not path.exists():
            return None
        return [Score(**s) for s in json.loads(path.read_text())["scores"]]

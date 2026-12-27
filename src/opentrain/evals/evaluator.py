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
import re
import statistics
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from opentrain.data.tasks import HeldoutStore
from opentrain.evals.gate import Score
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


def summarise(scores: list[Score]) -> dict[str, Any]:
    """Pass rate over graded tasks, and median seconds over passing tasks (a fast failure is not speed).
    Ungraded tasks (the endpoint or the box failed) are counted apart, never as fails."""
    graded = [s for s in scores if s.graded]
    passed = [s for s in graded if s.passed]
    secs = [s.seconds for s in passed if s.seconds is not None]
    from opentrain.recipes.data.behavior import summary

    credit = [s.partial_credit for s in graded if s.partial_credit is not None]
    return {"behavior": summary(scores), "endings": dict(Counter(
                s.end_reason or "unknown" for s in scores)),
            "partial_credit": statistics.mean(credit) if credit else None, "tasks": len(graded), "passed": len(passed),
            "pass_rate": round(len(passed) / len(graded), 4) if graded else None,
            "ungraded": len(scores) - len(graded),
            "median_seconds": round(statistics.median(secs), 3) if secs else None}


class Evaluator:
    def __init__(self, state: Path, cap: int, *, where: str | None = None):
        import os

        self.state = state
        self.where = where or os.environ.get("OPENTRAIN_EVAL_WHERE") or "local"
        self.workers = eval_workers()
        self.cap = cap
        self.heldout = HeldoutStore(state)
        self.timeout, self.test_timeout = 900, 900
        self.excluded: dict[str, int] = {}
        """Why sealed tasks were set aside in the last scoring run, by reason (counts only, never task ids)."""

    def _fingerprint(self, tasks, scores):
        import hashlib
        from dataclasses import replace

        from opentrain.kernel import settings

        protocol = {"where": self.where, "timeout": self.timeout, "test_timeout": self.test_timeout,
                    "scaffold": "pi" if self.where != "local" else "direct", "thinking": "off"}
        if self.where != "local" and (secs := settings.get("eval_agent_seconds")):
            # each container attempt's time (``harbor._set_agent_seconds``): 900 s and 3600 s are different
            # protocols. Only when set, so scores from before it keep their digest
            protocol["agent_seconds"] = float(secs)
        digest = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
        tasks_by_id = {t.task_id: t for t in tasks}
        return [replace(s, task_digest=tasks_by_id[s.task_id].digest(), protocol_digest=digest) for s in scores]

    def _score_harbor(self, runner: AgentRunner, task_ids: set[str] | None = None) -> list[Score]:
        """pi in each sealed task's own container (Harbor), scored by the task's tests. The trial folders hold
        transcripts of sealed tasks, so they remain private under heldout/ for inspection."""
        import os
        import uuid

        from opentrain.evals import harbor
        from opentrain.evals.sample import container_url, unreachable
        from opentrain.kernel.progress import say

        ep = runner.endpoint
        if why := unreachable(ep.base_url, self.where):
            raise EvalBroken(why)
        key_env = ep.api_key_env or "OPENTRAIN_ENDPOINT_KEY"
        os.environ.setdefault(key_env, "unused-" + uuid.uuid4().hex[:8])
        tasks = [t for t in self.heldout if task_ids is None or t.task_id in task_ids]
        say(f"scoring {runner.name} on {len(tasks)} sealed tasks with pi, in {self.where}")
        work = self.heldout.root / f".harbor-{uuid.uuid4().hex[:8]}"
        work.mkdir(mode=0o700)
        try:
            known = self.check_tasks(task_ids, work=work)  # already done before the model was started: a no-op
            from opentrain.kernel import settings

            secs, source = settings.where("eval_agent_seconds")
            say(f"starting pi with {runner.name}; each attempt gets "
                + (f"{int(secs)} s ({source})" if secs else "its task's own time limit"))
            tasks = self._set_aside(tasks, known, say)
            res = harbor.run([self.heldout.folder(t.task_id) for t in tasks], agent="pi", env=self.where, work=work,
                             model=ep.model, base_url=container_url(ep.base_url, self.where), api_key_env=key_env,
                             concurrent=max(1, min(self.workers, 16)), sealed=True,
                             agent_kwargs=harbor.model_context(
                                 self.state, ep.model,
                                 runner.name[len("base:"):] if runner.name.startswith("base:") else None),
                             instructions=getattr(runner, "instructions", None), load_url=ep.base_url)
            by = {t.task_id: t for t in res.trials}
        except harbor.HarborError as exc:
            raise EvalBroken(f"could not run the sealed tasks in {self.where}: {exc}") from None
        scores, errors = [], 0
        for t in tasks:
            tr = by.get(t.task_id)
            graded = bool(tr and tr.graded)
            if not graded:
                errors += 1
            if tr is not None and tr.error:
                print(_why(t.task_id, tr.error or ""), file=sys.stderr, flush=True)
            passed = bool(tr and tr.passed and graded)
            tokens = ((tr.tokens_in or 0) + (tr.tokens_out or 0)) if tr else 0
            from opentrain.recipes.data.behavior import metrics, pytest_credit

            ex = tr.example() if tr else None
            patch = tr.patch() if tr else None
            behavior = metrics(ex["messages"], patch or "", recorded=patch is not None) if ex else {}
            verifier = tr.trial_dir / "verifier" / "test-stdout.txt" if tr and tr.trial_dir else None
            credit = pytest_credit(verifier.read_text(errors="replace")) if verifier and verifier.exists() else None
            scores.append(Score(t.task_id, passed, round(tr.seconds or 0.0, 3) if tr else 0.0, tokens or None,
                                graded=graded, partial_credit=credit,
                                end_reason=(tr.end_reason() if tr.error else "finished") if tr else "never_started",
                                **behavior))
        if scores and errors > len(scores) // 2:
            raise EvalBroken(f"{errors} of {len(scores)} sealed attempts by {runner.name} did not run in {self.where} "
                             "(see the job log); check the endpoint and the environment, then try again")
        return self._fingerprint(tasks, scores)

    def check_tasks(self, task_ids: set[str] | None = None, *, work: Path | None = None) -> dict[str, dict[str, Any]]:
        """Run each sealed task's container controls (your fix passes, doing nothing fails) where it has not
        run yet, and return every task's result. Call it before starting the model: the controls never call
        it, and they take minutes (Dec 10: a served L40S sat idle through 15 minutes of them). Their trials
        are not attempts by the model, so they are kept out of the job's attempt record."""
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
            known[t.digest()] = {"task": t.task_id, "ok": bool(p and p.ok), "why": control_failure(p)}
        self._save_proofs(known)
        ok = sum(1 for t in unchecked if known[t.digest()]["ok"])
        say(f"checks done: {ok} of {len(unchecked)} tasks pass them")
        return known

    def _proofs_path(self) -> Path:
        return self.heldout.root / f"proofs-{self.where}.json"

    def _proofs(self) -> dict[str, dict[str, Any]]:
        """Container controls already run, by task digest: a sealed task is proved once per content, not
        before every score (a changed task has a new digest and is proved again)."""
        try:
            return json.loads(self._proofs_path().read_text())
        except (OSError, ValueError):
            return {}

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

    def _score_all(self, runner: AgentRunner, task_ids: set[str] | None = None) -> list[Score]:
        if self.where != "local" and getattr(runner, "endpoint", None) is not None:
            return self._score_harbor(runner, task_ids)
        import threading
        import time
        from concurrent.futures import ThreadPoolExecutor

        from opentrain.evals.sample import describe
        from opentrain.kernel.progress import carry, event, say

        tasks = [t for t in self.heldout if task_ids is None or t.task_id in task_ids]
        from opentrain.evals.machine import containers

        at_once, why = containers(max(1, min(self.workers, len(tasks) or 1)), docker=False)
        say(why)
        say(f"scoring {runner.name} on {len(tasks)} sealed tasks, {at_once} at a time")
        event({"event": "begin", "tasks": [t.task_id for t in tasks], "n": 1, "sealed": True})
        done, lock = [0], threading.Lock()
        firsts: list[str | None] = []  # how the first attempts to finish ended: an infra error's text, else None
        broken: list[str] = []

        def one(t):
            if broken:  # the first attempts all failed to reach the model: the rest would too
                return None
            def stage(kind):
                with lock:
                    event({"event": kind, "id": t.task_id, "task": t.task_id, "at": time.time()})
            stage("start")
            att = attempt_task(t, runner, timeout=self.timeout, test_timeout=self.test_timeout, stage=stage)
            with lock:  # how it went, never what the task or the answer said
                event({"event": "end", "id": t.task_id, "task": t.task_id, "at": time.time(),
                       "reward": float(att.passed) if att.graded and att.passed is not None and not (infra_error(att.error) and not att.passed) else None,
                       "error_type": None if att.graded and not (infra_error(att.error) and not att.passed) else "InfrastructureError"})
                done[0] += 1
                say(f"[{done[0]}/{len(tasks)}] sealed task {done[0]}: {describe(att).split(': ')[0]}")
                if len(firsts) < STOP_AFTER:
                    firsts.append(att.error if infra_error(att.error) and not att.passed else None)
                    if len(firsts) == min(STOP_AFTER, len(tasks)) and all(firsts) and len(tasks) > STOP_AFTER:
                        broken.append(firsts[0] or "")
                        say(f"stopping: the first {len(firsts)} attempts could not reach or run the model")
            return att

        with ThreadPoolExecutor(max_workers=at_once) as pool:
            atts = list(pool.map(carry(one), tasks))
        event({"event": "settled"})
        if broken:
            raise EvalBroken(f"stopped after the first {len(firsts)} attempts by {runner.name}: none reached the model. "
                             f"The endpoint said: {_endpoint_said(broken[0])}")
        scores, errors = [], 0
        for task, att in zip(tasks, atts):
            if att.error and not att.passed:
                print(_why(task.task_id, att.error), file=sys.stderr, flush=True)
            graded = att.graded and not (infra_error(att.error) and not att.passed)
            errors += not graded
            import uuid
            private = self.heldout.root / "attempts" / uuid.uuid4().hex
            private.mkdir(parents=True, mode=0o700)
            write_json(private / "attempt.json", asdict(att))
            (private / "attempt.json").chmod(0o600)
            tokens = att.tokens_in + att.tokens_out
            from opentrain.recipes.data.behavior import changed_files, metrics

            scores.append(Score(task.task_id, att.passed is True and graded, round(att.seconds, 3), tokens or None,
                                graded=graded, partial_credit=att.settings.get("partial_credit"),
                                end_reason=att.end_reason, **{**metrics(att.messages, att.patch), "edited": changed_files(att)}))
        if scores and errors > len(scores) // 2:
            raise EvalBroken(f"{errors} of {len(scores)} attempts by {runner.name} could not reach or run the model "
                             "(see the job log for each reason); check it is logged in and the endpoint is up, "
                             "then try again")
        return self._fingerprint(tasks, scores)

    def requests_used(self, run: Run) -> int:
        return sum(1 for e in run.events() if e["kind"] == "eval")

    def request(self, runner: AgentRunner, model_name: str, run: Run) -> list[Score]:
        """Score ``runner`` on every held-out task. Counts against this run's eval cap."""
        used = self.requests_used(run)
        if used >= self.cap:
            raise EvalCapReached(f"run {run.run_id} has used its {self.cap} eval requests (eval cap in the Trainfile)")
        if not self.heldout.ids():
            raise ValueError("there are no sealed tasks to score on yet: mine tasks first (`tasks mine` or `tasks from_history`; the newest are sealed)")
        scores = self._score_all(runner)
        extra = {"set_aside": self.excluded} if self.excluded else {}
        run.add("eval", model=model_name, runner=runner.name, request=used + 1, cap=self.cap,
                scores=[asdict(s) for s in scores], **summarise(scores), **extra)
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
            # must not change what this chat's scores show
            write_json(self.heldout.root / "scores" / "by-chat" / file_stem(sid) / f"{file_stem(name)}.json", body)
        return write_json(self._scores_path(name), body)

    def tries(self, candidate: list[Score], baseline: str) -> int:
        """The versions this chat scored on the candidate's sealed tasks (same tasks, same content), the
        candidate among them and ``baseline`` aside: each is one more look at the sealed set in the same climb,
        so the gate splits its chance bar over them. Another chat starts its own count."""
        from opentrain.evals.scores import file_stem
        from opentrain.kernel.complete import is_version
        from opentrain.kernel.progress import current_session

        sid = current_session()
        folder = self.heldout.root / "scores" / "by-chat" / file_stem(sid) if sid else None
        tasks = {(s.task_id, s.task_digest) for s in candidate}
        seen = set()
        for f in sorted(folder.glob("*.json")) if folder and folder.is_dir() else []:
            try:
                body = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            name = str(body.get("name") or "")
            if is_version(name) and name != baseline and {
                    (s.get("task_id"), s.get("task_digest", "")) for s in body.get("scores") or []} == tasks:
                seen.add(name)
        return max(1, len(seen))

    def scores_for(self, name: str) -> list[Score] | None:
        path = self._scores_path(name)
        if not path.exists():
            return None
        return [Score(**s) for s in json.loads(path.read_text())["scores"]]

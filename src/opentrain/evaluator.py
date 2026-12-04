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
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .gate import Score
from .plugs import AgentRunner
from .record import Run
from .sample import attempt_task
from .state import write_json
from .tasks import HeldoutStore


class EvalBroken(RuntimeError):
    """Attempts errored (CLI not logged in, endpoint down, rate limit). Their failures say nothing
    about the model, so they are never kept as scores."""


class EvalCapReached(RuntimeError):
    pass


OUT_OF_ROOM = ("timed out after", "stopped after", "stopped:", "error_max_turns")  # ran out of room, not the endpoint
"""Errors that are the model's own failure (it ran out of time or steps without finishing): the
attempt is a fail, and says nothing about whether the model was reachable."""


STOP_AFTER = 3  # attempts that all fail to reach the model before a scoring run stops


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
    """Sealed tasks scored at once (``OPENTRAIN_EVAL_WORKERS``, default 6): each runs in its own box."""
    import os

    try:
        return max(1, int(os.environ.get("OPENTRAIN_EVAL_WORKERS", "6")))
    except ValueError:
        return 6


def summarise(scores: list[Score]) -> dict[str, Any]:
    """Pass rate over graded tasks, and median seconds over passing tasks (a fast failure is not speed).
    Ungraded tasks (the endpoint or the box failed) are counted apart, never as fails."""
    graded = [s for s in scores if s.graded]
    passed = [s for s in graded if s.passed]
    secs = [s.seconds for s in passed if s.seconds is not None]
    return {"tasks": len(graded), "passed": len(passed),
            "pass_rate": round(len(passed) / len(graded), 4) if graded else None,
            "ungraded": len(scores) - len(graded),
            "median_seconds": round(statistics.median(secs), 3) if secs else None}


class Evaluator:
    def __init__(self, state: Path, cap: int, *, timeout: float = 900, test_timeout: float = 900,
                 workers: int | None = None, where: str | None = None):
        import os

        self.state = state
        self.where = where or os.environ.get("OPENTRAIN_EVAL_WHERE") or "local"
        self.workers = workers or eval_workers()
        self.cap = cap
        self.heldout = HeldoutStore(state)
        self.timeout, self.test_timeout = timeout, test_timeout

    def _score_harbor(self, runner: AgentRunner) -> list[Score]:
        """pi in each sealed task's own container (Harbor), scored by the task's tests. The trial folders hold
        transcripts of sealed tasks, so they live under heldout/ and are deleted as soon as the scores are read."""
        import os
        import shutil
        import uuid

        from . import harbor
        from .progress import say
        from .sample import container_url

        ep = runner.endpoint
        key_env = ep.api_key_env or "OPENTRAIN_ENDPOINT_KEY"
        os.environ.setdefault(key_env, "unused-" + uuid.uuid4().hex[:8])
        tasks = list(self.heldout)
        say(f"scoring {runner.name} on {len(tasks)} sealed tasks with pi, in {self.where}")
        work = self.heldout.root / f".harbor-{uuid.uuid4().hex[:8]}"
        try:
            res = harbor.run([self.heldout.folder(t.task_id) for t in tasks], agent="pi", env=self.where, work=work,
                             model=ep.model, base_url=container_url(ep.base_url, self.where), api_key_env=key_env,
                             concurrent=max(1, min(self.workers, 16)), sealed=True)
            by = {t.task_id: t for t in res.trials}
        except harbor.HarborError as exc:
            raise EvalBroken(f"could not run the sealed tasks in {self.where}: {exc}") from None
        finally:
            shutil.rmtree(work, ignore_errors=True)  # transcripts of sealed tasks never outlive the scoring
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
            scores.append(Score(t.task_id, passed, round(tr.seconds or 0.0, 3) if tr else 0.0, tokens or None,
                                graded=graded))
        if scores and errors > len(scores) // 2:
            raise EvalBroken(f"{errors} of {len(scores)} sealed attempts by {runner.name} did not run in {self.where} "
                             "(see the job log); check the endpoint and the environment, then try again")
        return scores

    def _score_all(self, runner: AgentRunner) -> list[Score]:
        if self.where != "local" and getattr(runner, "endpoint", None) is not None:
            return self._score_harbor(runner)
        import threading
        import time
        from concurrent.futures import ThreadPoolExecutor

        from .progress import carry, event, say
        from .sample import describe

        tasks = list(self.heldout)
        say(f"scoring {runner.name} on {len(tasks)} sealed tasks, {max(1, min(self.workers, len(tasks) or 1))} at a time")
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

        with ThreadPoolExecutor(max_workers=max(1, min(self.workers, len(tasks) or 1))) as pool:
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
            # The attempt (transcript, patch) is dropped here: only the numbers leave the evaluator.
            tokens = att.tokens_in + att.tokens_out
            scores.append(Score(task.task_id, att.passed is True and graded, round(att.seconds, 3), tokens or None,
                                graded=graded))
        if scores and errors > len(scores) // 2:
            raise EvalBroken(f"{errors} of {len(scores)} attempts by {runner.name} could not reach or run the model "
                             "(see the job log for each reason); check it is logged in and the endpoint is up, "
                             "then try again")
        return scores

    def requests_used(self, run: Run) -> int:
        return sum(1 for e in run.events() if e["kind"] == "eval")

    def request(self, runner: AgentRunner, model_name: str, run: Run) -> list[Score]:
        """Score ``runner`` on every held-out task. Counts against this run's eval cap."""
        used = self.requests_used(run)
        if used >= self.cap:
            raise EvalCapReached(f"run {run.run_id} has used its {self.cap} eval requests (eval cap in the Trainfile)")
        if not self.heldout.ids():
            raise ValueError("there are no held-out tasks; run the split first")
        scores = self._score_all(runner)
        run.add("eval", model=model_name, runner=runner.name, request=used + 1, cap=self.cap,
                scores=[asdict(s) for s in scores], **summarise(scores))
        return scores

    # ------------------------------------------------------------ baselines

    def _scores_path(self, name: str) -> Path:
        from .scores import file_stem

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
        from .progress import current_session
        from .scores import file_stem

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

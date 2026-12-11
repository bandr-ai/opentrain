"""Teacher attempts: a strong model solves training tasks in the eval's own scaffold, graded by each task's tests.

The teacher is pi, the agent the eval and the trained model use, in each task's own container (Harbor), with the
same tools and settings (thinking off). Only the model behind it changes:

- ``claude`` (default): Claude through pi on the person's own Anthropic API key (``anthropic/<model id>`` names
  another Claude model). Billed to their Anthropic account.
- ``modal:<Hugging Face id>``: an open model served on the person's Modal account, the same way the student
  is served for scoring.

Two uses, kept apart:

- **Training tasks**: every attempt is saved as an attempt on its task (``.opentrain/attempts``); a passing one is
  a training trace in pi's format that ``run build`` takes (the build counts it as ``from_teacher``). A task the
  teacher attempted stays a training task for good.
- **Eval candidates** (the tasks ``tasks pick`` would seal, checked before it runs): only whether the teacher can
  solve them. Their attempts are graded and then deleted; no trace of them is ever written.

Either way each task gets, in its meta.json, ``teacher_solved`` (k'/k), ``unsolvable`` (true when every attempt
was graded and none passed) and ``teacher`` (the details). The eval pick reads ``unsolvable`` to keep such tasks
out of the eval: a task no strong model solves says more about the task than about the model. Any Harbor task
folder works, generated ones (with a start patch) included. Sealed tasks are refused outright.
"""

from __future__ import annotations

import math
import shutil
import tempfile
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from opentrain.data.tasks import HeldoutStore, Store

DEFAULT_CLAUDE = "anthropic/claude-sonnet-5-5"
ATTEMPTS = 2
KEY_ENV = "ANTHROPIC_API_KEY"
NO_KEY = ("No Anthropic API key, so Claude cannot be the teacher: it runs through pi on the person's own key, "
          "billed to their Anthropic account. To set it: `ask key` with service anthropic (a secure field; the key "
          "goes to OpenTrain's key store, never into the chat), or start OpenTrain with ANTHROPIC_API_KEY set. Or "
          "use an open model on their Modal account: teacher=modal:<Hugging Face id>.")

TOKENS_PER_ATTEMPT = {"input": 40_000, "cache_write": 60_000, "cache_read": 600_000, "output": 12_000}
"""What one pi attempt on a short task sends and gets back, roughly: about 30 turns over a context that grows to
some 40k tokens, most of it read from the prompt cache. An estimate to price the job; the bill is what pi
reports."""
ATTEMPT_SECONDS = 600
"""Wall time of one attempt (agent and tests), for pricing GPU time on Modal."""
COLD_START_SECONDS = 300


class TeacherError(ValueError):
    """The teacher cannot run as asked; the message says why and what to do."""


@dataclass(frozen=True)
class Teacher:
    kind: str
    """``anthropic`` or ``modal``."""
    model: str
    """pi's model (``anthropic/claude-sonnet-5-5``) or the Hugging Face id served on Modal."""

    @property
    def name(self) -> str:
        return f"teacher:{self.model}"


def parse(spec: str | None) -> Teacher:
    """``claude`` (default), ``anthropic/<model id>`` or ``modal:<Hugging Face id>``."""
    s = (spec or "claude").strip()
    if s in ("claude", "anthropic"):
        return Teacher("anthropic", DEFAULT_CLAUDE)
    if s.startswith("claude-"):
        s = "anthropic/" + s
    if s.startswith("anthropic/") and len(s) > len("anthropic/"):
        return Teacher("anthropic", s)
    if s.startswith("modal:") and "/" in s[len("modal:"):]:
        return Teacher("modal", s[len("modal:"):].strip())
    raise TeacherError(f"teacher {spec!r} is not one OpenTrain can run: use claude (default: {DEFAULT_CLAUDE} on the "
                       "person's Anthropic key), anthropic/<model id>, or modal:<Hugging Face id> (an open model "
                       "served on their Modal account)")


def anthropic_key() -> str | None:
    from opentrain.kernel.credentials import env_for

    return env_for("anthropic", KEY_ENV)


def estimate(teacher: Teacher, attempts: int, concurrent: int = 8) -> dict[str, Any]:
    """What ``attempts`` teacher attempts cost, before they run, and how the figure was made."""
    if attempts <= 0:
        return {"usd": 0.0, "attempts": 0, "basis": "nothing to attempt"}
    if teacher.kind == "anthropic":
        from opentrain.kernel.engines import model_info

        m = model_info(teacher.model)
        note = ""
        if not m.input_price:
            m, note = model_info(DEFAULT_CLAUDE), f" ({teacher.model} has no known price: priced as {DEFAULT_CLAUDE})"
        t = TOKENS_PER_ATTEMPT
        read = m.cache_read_price if m.cache_read_price is not None else m.input_price / 10
        write = m.cache_write_price if m.cache_write_price is not None else m.input_price * 1.25
        per = (t["input"] * m.input_price + t["cache_write"] * write + t["cache_read"] * read
               + t["output"] * m.output_price) / 1e6
        return {"usd": round(per * attempts, 2), "per_attempt_usd": round(per, 3), "attempts": attempts,
                "basis": f"{attempts} attempts at about ${per:.2f} each on {m.ref}'s list price (about "
                         f"{t['cache_read'] // 1000}k cached and {(t['input'] + t['cache_write']) // 1000}k new input "
                         f"tokens and {t['output'] // 1000}k output tokens per attempt){note}; billed to the person's "
                         "Anthropic account"}
    from opentrain.recipes.backends.modal_backend import rate, serve_gpu

    gpus = serve_gpu(teacher.model)
    seconds = COLD_START_SECONDS + math.ceil(attempts / max(1, concurrent)) * ATTEMPT_SECONDS
    usd = rate(gpus) * seconds
    return {"usd": round(usd, 2), "attempts": attempts, "gpu": gpus[0],
            "basis": f"{attempts} attempts, {max(1, concurrent)} at a time, about {seconds // 60} min of a "
                     f"{gpus[0]} on Modal (a cold start, then {ATTEMPT_SECONDS // 60} min per round) at list price"}


def check_training(state: Path, ids: list[str]) -> None:
    """Refuse (loudly) any task that is sealed or is not a training task: the teacher never sees the eval."""
    sealed = [i for i in ids if i in HeldoutStore(state)]
    if sealed:
        raise TeacherError(f"refusing to run the teacher on sealed tasks ({', '.join(sealed[:5])}"
                           f"{' ...' if len(sealed) > 5 else ''}): the sealed eval is never attempted by a teacher "
                           "nor trained on. Teach training tasks only; to check eval candidates, teach before "
                           "`tasks pick` seals them (eval_n).")
    store = Store(state)
    missing = [i for i in ids if i not in store]
    if missing:
        raise TeacherError(f"not training tasks: {', '.join(missing[:5])}. `tasks list` shows the training tasks.")


def candidates(state: Path, n: int, margin: float = 1.5, levels: tuple[int, ...] = ()) -> list[str]:
    """The tasks ``tasks pick`` would seal for an eval of ``n`` (and ``margin`` times as many, so a task found
    unsolvable can be replaced by one already checked), from ``levels`` when given. Empty once the eval is sealed."""
    from opentrain.data.eval_pick import pick, pick_levels

    if n <= 0 or len(HeldoutStore(state).ids()) >= n:
        return []
    size = max(n, math.ceil(n * margin))
    out = pick_levels(state, size, levels, dry_run=True) if levels else pick(state, size, dry_run=True)
    return [t for ids in out["sealed"].values() for t in ids]


def verdict(solved: int, graded: int, attempts: int) -> str:
    """``solved`` when any graded attempt passed; ``unsolvable`` when every attempt was graded and none passed;
    else ``unknown`` (attempts lost to the endpoint or the box say nothing about the task)."""
    if solved:
        return "solved"
    return "unsolvable" if graded and graded >= attempts else "unknown"


def _record(state: Path, task_id: str, teacher: Teacher, solved: int, graded: int, attempts: int,
            traces: bool) -> dict[str, Any]:
    """Add this run's tally to the task's meta.json (``teacher``), counting earlier runs of the same teacher."""
    import json

    path = Store(state).folder(task_id) / "meta.json"
    meta = json.loads(path.read_text()) if path.exists() else {}
    prior = meta.get("teacher") or {}
    if prior.get("model") == teacher.model:
        solved, graded, attempts = (solved + prior.get("solved", 0), graded + prior.get("graded", 0),
                                    attempts + prior.get("attempts", 0))
    entry = {"model": teacher.model, "solved": solved, "graded": graded, "attempts": attempts,
             "verdict": verdict(solved, graded, attempts), "traces_kept": traces or bool(prior.get("traces_kept")),
             "at": datetime.now(UTC).isoformat(timespec="seconds")}
    meta["teacher"] = entry
    # the fields the eval pick reads: k'/k, and whether no graded attempt ever passed
    meta["teacher_solved"] = f"{solved}/{attempts}"
    meta["unsolvable"] = entry["verdict"] == "unsolvable"
    path.write_text(json.dumps(meta, indent=2))
    return entry


def checked(state: Path, task_id: str, teacher: Teacher) -> bool:
    """Whether this teacher already decided the task (solved or unsolvable)."""
    store = Store(state)
    if task_id not in store:
        return False
    entry = (store.get(task_id).meta or {}).get("teacher") or {}
    return entry.get("model") == teacher.model and entry.get("verdict") in ("solved", "unsolvable")


def connection(state: Path, teacher: Teacher, where: str, endpoint: Any = None) -> dict[str, Any]:
    """The arguments ``harbor.run`` needs to put pi on the teacher: Claude by its own provider and key, or the
    served open model as a custom endpoint (with its context window, as the eval gives the student)."""
    from opentrain.evals import harbor
    from opentrain.evals.sample import container_url

    if teacher.kind == "anthropic":
        key = anthropic_key()
        if not key:
            raise TeacherError(NO_KEY)
        return {"model": teacher.model, "secrets_env": {KEY_ENV: key}}
    if endpoint is None:
        raise TeacherError(f"{teacher.model} is not being served; start it on Modal first")
    key_env = endpoint.api_key_env
    secrets = {}
    if not key_env:  # pi needs a key variable even for an endpoint that takes none
        key_env, secrets = "OPENTRAIN_ENDPOINT_KEY", {"OPENTRAIN_ENDPOINT_KEY": "unused-" + uuid.uuid4().hex[:8]}
    return {"model": endpoint.model, "base_url": container_url(endpoint.base_url, where), "api_key_env": key_env,
            "secrets_env": secrets or None,
            "agent_kwargs": harbor.model_context(state, endpoint.model, teacher.model)}


def teach(state: Path, task_ids: list[str], teacher: Teacher, k: int = ATTEMPTS, *,
          eval_candidates: list[str] | tuple[str, ...] = (), where: str = "docker", concurrent: int = 8,
          endpoint: Any = None, say: Any = None) -> dict[str, Any]:
    """``k`` teacher attempts on each training task (traces kept) and on each eval candidate (only graded).

    Returns per-task solved k'/k, the counts by verdict for each group, how attempts ended and what pi reported
    spending. ``endpoint``: the served model, for a Modal teacher."""
    from opentrain.evals import harbor
    from opentrain.evals.sample import _next_index, attempts_dir, save_attempt, trial_attempt

    say = say or (lambda line: None)
    if not 1 <= int(k) <= 8:
        raise TeacherError("k (attempts per task) must be between 1 and 8")
    cand = list(dict.fromkeys(eval_candidates))
    train = [i for i in dict.fromkeys(task_ids) if i not in set(cand)]
    check_training(state, train + cand)
    conn = connection(state, teacher, where, endpoint)
    store = Store(state)
    root = state / "tmp" / "teacher"
    root.mkdir(parents=True, exist_ok=True)
    ended: Counter = Counter()
    cost = 0.0
    tokens = [0, 0]
    out: dict[str, Any] = {"teacher": teacher.model, "k": k, "where": where, "per_task": {}}

    def tally(trials: list[Any]) -> dict[str, list[int]]:
        nonlocal cost
        by: dict[str, list[int]] = {}
        for tr in trials:
            row = by.setdefault(tr.task_id, [0, 0])
            row[0] += tr.passed
            row[1] += tr.graded
            ended["passed" if tr.passed else "failed" if tr.graded else tr.end_reason()] += 1
            cost += float(tr.cost_usd or 0.0)
            tokens[0] += tr.tokens_in or 0
            tokens[1] += tr.tokens_out or 0
        return by

    def group(ids: list[str], by: dict[str, list[int]], traces: bool) -> dict[str, Any]:
        verdicts: dict[str, list[str]] = {"solved": [], "unsolvable": [], "unknown": []}
        for tid in ids:
            solved, graded = by.get(tid, [0, 0])
            entry = _record(state, tid, teacher, solved, graded, k, traces)
            verdicts[entry["verdict"]].append(tid)
            out["per_task"][tid] = f"{solved}/{k}" + ("" if graded == k else f" ({k - graded} ungraded)")
        return {"tasks": len(ids), "solved": len(verdicts["solved"]), "unsolvable": verdicts["unsolvable"],
                "unknown": verdicts["unknown"]}

    if train:
        say(f"teacher {teacher.model}: {len(train)} training tasks × {k} in {where}; passes are kept as training traces")
        res = harbor.run([store.folder(i) for i in train], agent="pi", env=where, work=root, attempts=k,
                         concurrent=concurrent, say=say, **conn)
        saved = 0
        for tr in res.trials:
            att = trial_attempt(tr, teacher.name, where)
            att.settings.update({"teacher": teacher.model, "verifier": {"reward": tr.reward, "graded": tr.graded,
                                                                        "passed": att.passed}})
            save_attempt(state, att, _next_index(attempts_dir(state) / tr.task_id))
            saved += att.passed is True and bool(att.messages)
        out["training"] = {**group(train, tally(res.trials), True), "traces_saved": saved}
    if cand:
        say(f"teacher {teacher.model}: {len(cand)} eval candidates × {k}, graded only (no trace is kept)")
        private = Path(tempfile.mkdtemp(prefix="candidates-", dir=root))
        try:
            res = harbor.run([store.folder(i) for i in cand], agent="pi", env=where, work=private, attempts=k,
                             concurrent=concurrent, sealed=True, **conn)
            by = tally(res.trials)
        finally:
            shutil.rmtree(private, ignore_errors=True)  # the candidates' trajectories never outlive their grades
        out["candidates"] = group(cand, by, False)
    out["ended"] = dict(ended)
    out["tokens"] = {"in": tokens[0], "out": tokens[1]}
    out["cost_usd"], out["cost_source"] = round(cost, 4), "reported by pi"
    if not cost and any(tokens) and teacher.kind == "anthropic":  # pi reported tokens but no price
        from opentrain.kernel.engines import model_info

        m = model_info(teacher.model)
        out["cost_usd"] = round((tokens[0] * m.input_price + tokens[1] * m.output_price) / 1e6, 4)
        out["cost_source"] = "tokens at list price, cache discounts left out (an upper bound)"
    return out

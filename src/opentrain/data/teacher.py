"""Teacher attempts: a strong model solves training tasks in the eval's own scaffold, graded by each task's tests.

The teacher runs in each task's own container (Harbor), graded by the task's own tests:

- ``claude``: Claude through pi, the agent the eval and the trained model use (same tools and settings, thinking
  off), on the person's own Anthropic API key (``anthropic/<model id>`` names another Claude model). Billed to
  their Anthropic account.
- ``claude-code`` (``claude-code:<model id>``): Harbor's Claude Code agent on the person's Claude subscription
  (a token from ``claude setup-token``, kept in the key store as ``claude_subscription``). No API charge: it uses
  their plan's limits, so it runs 3 attempts at a time and stops when the plan's limit is reached. Its passes
  are translated from Claude Code's session log into pi's tools (``recipes.data.traces_sft``), so they train
  like pi's own.
- ``modal:<Hugging Face id>``: an open model served on the person's Modal account, the same way the student
  is served for scoring.
- ``auto`` (default): ``claude`` when an Anthropic key is set, else ``claude-code`` when a subscription token is.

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

import json
import math
import re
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
TOKEN_SERVICE = "claude_subscription"
TOKEN_ENV = "CLAUDE_CODE_OAUTH_TOKEN"
NO_KEY = ("No Anthropic API key, so Claude cannot be the teacher: it runs through pi on the person's own key, "
          "billed to their Anthropic account. To set it: `ask key` with service anthropic (a secure field; the key "
          "goes to OpenTrain's key store, never into the chat), or start OpenTrain with ANTHROPIC_API_KEY set. Or "
          "use their Claude subscription: teacher=claude-code. Or an open model on their Modal account: "
          "teacher=modal:<Hugging Face id>.")
HOW_TOKEN = ("the person runs `claude setup-token` in a terminal, then `ask key` with service claude_subscription "
             "and they paste the token it prints (a secure field; it goes to OpenTrain's key store, never into the "
             "chat)")
NO_TOKEN = (f"No Claude subscription token, so Claude Code cannot be the teacher. To set it: {HOW_TOKEN}. Or use "
            "an Anthropic API key: teacher=claude.")
NO_TEACHER = ("No teacher can run yet: there is no Anthropic API key and no Claude subscription token. Ask the "
              "person, in one line, which they have: an Anthropic API key (`ask key` with service anthropic; billed "
              f"per token), or a Claude subscription ({HOW_TOKEN}; it uses their plan's limits, no API charge). Or "
              "teacher=modal:<Hugging Face id>, an open model on their Modal account.")

CLAUDE_CODE_CONCURRENT = 3
"""Claude Code attempts at once: a subscription has a rate limit, and one plan runs them all."""
CLAUDE_CODE_BATCH = 3
"""Tasks per Harbor run for Claude Code, so a plan limit stops new attempts within a few tasks."""
CLAUDE_CODE_OFF = "Task,Agent,WebFetch,WebSearch,NotebookEdit"
"""Claude Code tools the trained model has no counterpart for: a subagent's or a web call's work cannot be
translated into pi's tools, so the attempt would be lost as training data."""
PLAN_LIMIT = re.compile(r"usage limit|rate.?limit|limit reached|\b429\b|too many requests|out of (?:extra )?usage",
                        re.I)
"""What Claude Code (and Harbor's reading of it) says when the plan's limit stops it."""

TOKENS_PER_ATTEMPT = {"input": 40_000, "cache_write": 60_000, "cache_read": 600_000, "output": 12_000}
"""What one pi attempt sends and gets back, roughly, on a task with a 15 min agent cap (a mined task): about 30
turns over a context that grows to some 40k tokens, most of it read from the prompt cache. Scaled by the tasks'
own cap (a level 1 or 2 task has 5 min) when nothing was measured; the bill is what pi reports."""
REFERENCE_SECONDS = 900.0
"""The agent cap ``TOKENS_PER_ATTEMPT`` was sized for."""
ATTEMPT_SECONDS = 600
"""Wall time of one attempt (agent and tests), for pricing GPU time on Modal."""
COLD_START_SECONDS = 300


class TeacherError(ValueError):
    """The teacher cannot run as asked; the message says why and what to do."""


@dataclass(frozen=True)
class Teacher:
    kind: str
    """``anthropic``, ``claude-code`` or ``modal``."""
    model: str
    """pi's model (``anthropic/claude-sonnet-5-5``), ``claude-code`` (``claude-code:<model id>``), or the Hugging
    Face id served on Modal."""

    @property
    def name(self) -> str:
        return f"teacher:{self.model}"


class NoTeacher(TeacherError):
    """``auto`` found neither an Anthropic key nor a Claude subscription token."""


def parse(spec: str | None) -> Teacher:
    """``auto`` (default), ``claude``, ``anthropic/<model id>``, ``claude-code`` (``claude-code:<model id>``) or
    ``modal:<Hugging Face id>``."""
    s = (spec or "auto").strip()
    if s == "auto":
        if anthropic_key():
            return Teacher("anthropic", DEFAULT_CLAUDE)
        if subscription_token():
            return Teacher("claude-code", "claude-code")
        raise NoTeacher(NO_TEACHER)
    if s in ("claude", "anthropic"):
        return Teacher("anthropic", DEFAULT_CLAUDE)
    if s in ("claude-code", "claude_code", "claudecode", "subscription"):
        return Teacher("claude-code", "claude-code")
    for sep in (":", "/"):  # claude-code:<model> or claude-code/<model>: Claude Code on the subscription, never the API
        if s.startswith("claude-code" + sep) and s[len("claude-code") + 1:].strip():
            return Teacher("claude-code", "claude-code:" + s[len("claude-code") + 1:].strip().removeprefix("anthropic/"))
    if s.startswith("claude-"):
        s = "anthropic/" + s
    if s.startswith("anthropic/") and len(s) > len("anthropic/"):
        return Teacher("anthropic", s)
    if s.startswith("modal:") and "/" in s[len("modal:"):]:
        return Teacher("modal", s[len("modal:"):].strip())
    raise TeacherError(f"teacher {spec!r} is not one OpenTrain can run: use auto (default), claude ({DEFAULT_CLAUDE} "
                       "on the person's Anthropic key), anthropic/<model id>, claude-code (Claude Code on their "
                       "Claude subscription; claude-code:<model id>), or modal:<Hugging Face id> (an open model "
                       "served on their Modal account)")


def anthropic_key() -> str | None:
    from opentrain.kernel.credentials import env_for

    return env_for("anthropic", KEY_ENV)


def subscription_token() -> str | None:
    """The Claude subscription token (``claude setup-token``): stored, or in this process's environment."""
    from opentrain.kernel.credentials import env_for

    return env_for(TOKEN_SERVICE, TOKEN_ENV)


def agent_seconds(state: Path, ids: list[str]) -> float:
    """The mean agent cap of these tasks, as their attempts will get it (``eval_agent_seconds`` wins when set)."""
    from opentrain.evals.harbor import phase_seconds
    from opentrain.kernel import settings

    if secs := settings.get("eval_agent_seconds"):
        return float(secs)
    store = Store(state)
    caps = [phase_seconds(store.folder(i), "agent") for i in ids if i in store]
    return sum(caps) / len(caps) if caps else REFERENCE_SECONDS


def _usage_path(state: Path) -> Path:
    return state / "teacher_usage.json"


def measured(state: Path | None, teacher: Teacher) -> dict[str, Any] | None:
    """What this teacher's earlier attempts cost on average, as recorded after each run, or None."""
    if state is None:
        return None
    try:
        row = json.loads(_usage_path(state).read_text()).get(teacher.model)
    except (OSError, ValueError):
        return None
    return row if row and row.get("attempts") and row.get("usd") else None


def record_usage(state: Path, teacher: Teacher, attempts: int, usd: float, tokens: tuple[int, int],
                 seconds: float) -> None:
    """Add a run's spend (attempts that reached the model) to this teacher's running totals."""
    if attempts <= 0:
        return
    path = _usage_path(state)
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        data = {}
    row = data.get(teacher.model) or {"attempts": 0, "usd": 0.0, "tokens_in": 0, "tokens_out": 0,
                                       "agent_seconds": 0.0}
    n = row["attempts"] + attempts
    row["agent_seconds"] = round((row["agent_seconds"] * row["attempts"] + seconds * attempts) / n, 1)
    row.update(attempts=n, usd=round(row["usd"] + usd, 4), tokens_in=row["tokens_in"] + tokens[0],
               tokens_out=row["tokens_out"] + tokens[1])
    data[teacher.model] = row
    path.write_text(json.dumps(data, indent=1))


def estimate(teacher: Teacher, attempts: int, concurrent: int = 8, *, seconds: float = REFERENCE_SECONDS,
             state: Path | None = None) -> dict[str, Any]:
    """What ``attempts`` teacher attempts cost, before they run, and how the figure was made. ``seconds``: the
    tasks' mean agent cap (``agent_seconds``); ``state``: where earlier runs' measured cost is kept."""
    if attempts <= 0:
        return {"usd": 0.0, "attempts": 0, "basis": "nothing to attempt"}
    if teacher.kind == "claude-code":
        return {"usd": 0.0, "per_attempt_usd": 0.0, "attempts": attempts,
                "basis": f"{attempts} attempts through Claude Code, {CLAUDE_CODE_CONCURRENT} at a time: uses your "
                         "Claude plan's usage limits, no API charge. If the plan's limit is reached the job stops and "
                         "says how many were done"}
    if teacher.kind == "anthropic":
        from opentrain.kernel.engines import model_info

        if row := measured(state, teacher):
            scale = seconds / max(1.0, float(row.get("agent_seconds") or seconds))
            per = row["usd"] / row["attempts"] * scale
            return {"usd": round(per * attempts, 2), "per_attempt_usd": round(per, 3), "attempts": attempts,
                    "basis": f"{attempts} attempts at about ${per:.2f} each: measured, the average of "
                             f"{row['attempts']} earlier attempts by {teacher.model}"
                             + (f" (on {row['agent_seconds']:.0f} s tasks, scaled to {seconds:.0f} s)"
                                if abs(scale - 1) > 0.05 else "")
                             + "; billed to the person's Anthropic account"}
        m = model_info(teacher.model)
        note = ""
        if not m.input_price:
            m, note = model_info(DEFAULT_CLAUDE), f" ({teacher.model} has no known price: priced as {DEFAULT_CLAUDE})"
        scale = seconds / REFERENCE_SECONDS
        t = {k: v * scale for k, v in TOKENS_PER_ATTEMPT.items()}
        read = m.cache_read_price if m.cache_read_price is not None else m.input_price / 10
        write = m.cache_write_price if m.cache_write_price is not None else m.input_price * 1.25
        per = (t["input"] * m.input_price + t["cache_write"] * write + t["cache_read"] * read
               + t["output"] * m.output_price) / 1e6
        return {"usd": round(per * attempts, 2), "per_attempt_usd": round(per, 3), "attempts": attempts,
                "basis": f"{attempts} attempts at about ${per:.2f} each on {m.ref}'s list price (about "
                         f"{t['cache_read'] / 1000:.0f}k cached and {(t['input'] + t['cache_write']) / 1000:.0f}k new "
                         f"input tokens and {t['output'] / 1000:.0f}k output tokens per attempt: sized for "
                         f"{seconds / 60:.0f} min tasks, from about 700k tokens per 15 min attempt; nothing measured "
                         f"for this teacher yet){note}; billed to the person's Anthropic account"}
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
    """The arguments ``harbor.run`` needs to run the teacher: pi on Claude by its own provider and key, Claude
    Code on the subscription token (forced over any API key in the environment, so nothing is billed per token),
    or pi on the served open model as a custom endpoint (with its context window, as the eval gives the student).
    Keys and tokens go only into Harbor's environment for this run (``secrets_env``), redacted from its log."""
    from opentrain.evals import harbor
    from opentrain.evals.sample import container_url

    if teacher.kind == "anthropic":
        key = anthropic_key()
        if not key:
            raise TeacherError(NO_KEY)
        return {"agent": "pi", "model": teacher.model, "secrets_env": {KEY_ENV: key}}
    if teacher.kind == "claude-code":
        token = subscription_token()
        if not token:
            raise TeacherError(NO_TOKEN)
        model = teacher.model.partition(":")[2]
        return {"agent": "claude-code", "model": f"anthropic/{model}" if model else None,
                "secrets_env": {TOKEN_ENV: token, "CLAUDE_FORCE_OAUTH": "1"},
                "agent_kwargs": {"disallowed_tools": CLAUDE_CODE_OFF}}
    if endpoint is None:
        raise TeacherError(f"{teacher.model} is not being served; start it on Modal first")
    key_env = endpoint.api_key_env
    secrets = {}
    if not key_env:  # pi needs a key variable even for an endpoint that takes none
        key_env, secrets = "OPENTRAIN_ENDPOINT_KEY", {"OPENTRAIN_ENDPOINT_KEY": "unused-" + uuid.uuid4().hex[:8]}
    return {"agent": "pi", "model": endpoint.model, "base_url": container_url(endpoint.base_url, where),
            "api_key_env": key_env,
            "secrets_env": secrets or None,
            "agent_kwargs": harbor.model_context(state, endpoint.model, teacher.model)}


def plan_limited(tr: Any) -> bool:
    """Whether a Claude Code attempt that did not pass was stopped by the plan's usage or rate limit: Harbor's
    error for it, or Claude Code's own final result or error event (never its replies or tool output, which can
    mention limits)."""
    if tr.passed:
        return False
    if tr.error_type in ("ApiUsageLimitError", "ApiRateLimitError") or PLAN_LIMIT.search(tr.error or ""):
        return True
    log = tr.trial_dir / "agent" / "claude-code.txt" if tr.trial_dir else None
    try:
        lines = log.read_text(errors="replace").splitlines()[-50:] if log and log.exists() else []
    except OSError:
        return False
    for line in lines:
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if not isinstance(e, dict):
            continue
        final = e.get("type") == "error" or (e.get("type") == "result" and (
            e.get("is_error") is True or str(e.get("subtype", "")).startswith("error")))
        api_error = e.get("type") == "assistant" and bool(e.get("error"))
        if (final or api_error) and PLAN_LIMIT.search(json.dumps(e)[:4000]):
            return True
    return False


def claude_code_messages(trial_dir: Path | None) -> tuple[list[dict[str, Any]], str | None]:
    """A Claude Code attempt as a chat in pi's format: the session log Harbor saved for the trial
    (``agent/sessions/projects/<cwd>/<session>.jsonl``), read by the Claude Code trace reader and translated
    into pi's tools as imported traces are. ``([], reason)`` when a step cannot be written in pi's tools."""
    from opentrain.data.traces.readers import claude_code as reader
    from opentrain.recipes.data import traces_sft

    root = trial_dir / "agent" / "sessions" / "projects" if trial_dir else None
    logs = sorted((p for p in root.rglob("*.jsonl") if "subagents" not in p.parts), key=lambda p: p.stat().st_size)\
        if root and root.is_dir() else []
    if not logs:
        return [], "Claude Code left no session log"
    trace = reader.read(str(logs[-1]))
    reqs = traces_sft.requests(trace) if trace else []
    if not reqs:
        return [], "the session log holds no request"
    steps = [s for _, part in reqs for s in part]
    try:
        ex = traces_sft.example(reqs[0][0], steps, trace.cwd or "/app", "pi")
    except traces_sft.Skip as exc:
        return [], f"a step cannot be written in pi's tools: {exc}"
    return ex["messages"], None


def teach(state: Path, task_ids: list[str], teacher: Teacher, k: int = ATTEMPTS, *,
          eval_candidates: list[str] | tuple[str, ...] = (), where: str = "docker", concurrent: int = 8,
          endpoint: Any = None, say: Any = None) -> dict[str, Any]:
    """``k`` teacher attempts on each training task (traces kept) and on each eval candidate (only graded).

    Returns per-task solved k'/k, the counts by verdict for each group, how attempts ended and what the agent
    reported spending. ``endpoint``: the served model, for a Modal teacher. Claude Code runs a few tasks at a
    time; when its plan's limit stops an attempt no new one starts, the tasks it never reached are left
    undecided (taught by the next run) and ``plan_limit`` says so."""
    from opentrain.evals import harbor
    from opentrain.evals.sample import _next_index, attempts_dir, save_attempt, trial_attempt

    say = say or (lambda line: None)
    if not 1 <= int(k) <= 8:
        raise TeacherError("k (attempts per task) must be between 1 and 8")
    cand = list(dict.fromkeys(eval_candidates))
    train = [i for i in dict.fromkeys(task_ids) if i not in set(cand)]
    check_training(state, train + cand)
    conn = connection(state, teacher, where, endpoint)
    cc = teacher.kind == "claude-code"
    if cc:
        concurrent = min(concurrent, CLAUDE_CODE_CONCURRENT)
    store = Store(state)
    root = state / "tmp" / "teacher"
    root.mkdir(parents=True, exist_ok=True)
    ended: Counter = Counter()
    cost = 0.0
    tokens = [0, 0]
    reached_model = 0
    limited = [False]
    out: dict[str, Any] = {"teacher": teacher.model, "k": k, "where": where, "per_task": {}}

    def attempt(ids: list[str], work: Path, sealed: bool) -> tuple[list[Any], list[str]]:
        """The trials on ``ids`` and the tasks they reached. Claude Code goes a few tasks per Harbor run and
        starts no new one once its plan's limit stopped an attempt; those attempts tell nothing about a task."""
        if not cc:
            res = harbor.run([store.folder(i) for i in ids], env=where, work=work, attempts=k, concurrent=concurrent,
                             sealed=sealed, **({} if sealed else {"say": say}), **conn)
            return res.trials, ids
        trials, reached = [], []
        for n in range(0, len(ids), CLAUDE_CODE_BATCH):
            if limited[0]:
                break
            batch = ids[n:n + CLAUDE_CODE_BATCH]
            res = harbor.run([store.folder(i) for i in batch], env=where, work=work, attempts=k,
                             concurrent=concurrent, sealed=sealed, **({} if sealed else {"say": say}), **conn)
            for tr in res.trials:
                for cred in (tr.trial_dir.rglob(".credentials.json") if tr.trial_dir else ()):
                    cred.unlink(missing_ok=True)  # Claude Code's login never stays in the job folder
                if plan_limited(tr):
                    limited[0] = True
                    ended["plan_limit"] += 1
                    continue
                trials.append(tr)
            reached += [i for i in batch if any(tr.task_id == i for tr in trials)]
        return trials, reached

    def tally(trials: list[Any]) -> dict[str, list[int]]:
        nonlocal cost, reached_model
        by: dict[str, list[int]] = {}
        for tr in trials:
            row = by.setdefault(tr.task_id, [0, 0])
            row[0] += tr.passed
            row[1] += tr.graded
            ended["passed" if tr.passed else "failed" if tr.graded else tr.end_reason()] += 1
            cost += float(tr.cost_usd or 0.0)
            tokens[0] += tr.tokens_in or 0
            tokens[1] += tr.tokens_out or 0
            reached_model += bool(tr.tokens_in or tr.cost_usd)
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

    done = 0
    if train:
        say(f"teacher {teacher.model}: {len(train)} training tasks × {k} in {where}; passes are kept as training traces")
        trials, reached = attempt(train, root, False)
        saved = 0
        untranslated: Counter = Counter()
        for tr in trials:
            att = trial_attempt(tr, teacher.name, where)
            att.settings.update({"teacher": teacher.model, "verifier": {"reward": tr.reward, "graded": tr.graded,
                                                                        "passed": att.passed}})
            if cc:  # Claude Code's own tools, translated into pi's: the student's format
                att.messages, why = claude_code_messages(tr.trial_dir)
                att.settings["agent"] = "claude-code"
                if why:
                    att.settings["not_trainable"] = why
                    if att.passed:
                        untranslated[why] += 1
            save_attempt(state, att, _next_index(attempts_dir(state) / tr.task_id))
            saved += att.passed is True and bool(att.messages)
        out["training"] = {**group(reached, tally(trials), True), "traces_saved": saved}
        if untranslated:
            out["training"]["passes_not_translated"] = dict(untranslated)
        done += len(reached)
    if cand and not limited[0]:
        say(f"teacher {teacher.model}: {len(cand)} eval candidates × {k}, graded only (no trace is kept)")
        private = Path(tempfile.mkdtemp(prefix="candidates-", dir=root))
        try:
            trials, reached = attempt(cand, private, True)
            by = tally(trials)
        finally:
            shutil.rmtree(private, ignore_errors=True)  # the candidates' trajectories never outlive their grades
        out["candidates"] = group(reached, by, False)
        done += len(reached)
    if limited[0]:
        out["plan_limit"] = (f"plan limit reached: {done} of {len(train) + len(cand)} tasks done; run `tasks teach` "
                             "again after the limit resets (tasks already decided are not run again)")
    out["ended"] = dict(ended)
    out["tokens"] = {"in": tokens[0], "out": tokens[1]}
    out["cost_usd"], out["cost_source"] = round(cost, 4), "reported by pi"
    if cc:  # Claude Code reports what the tokens would cost on the API; the plan pays for them
        out["cost_usd"] = 0.0
        out["cost_source"] = ("your Claude plan's usage, no API charge"
                              + (f" (Claude Code puts it at ${cost:.2f} at API prices)" if cost else ""))
    elif not cost and any(tokens) and teacher.kind == "anthropic":  # pi reported tokens but no price
        from opentrain.kernel.engines import model_info

        m = model_info(teacher.model)
        out["cost_usd"] = round((tokens[0] * m.input_price + tokens[1] * m.output_price) / 1e6, 4)
        out["cost_source"] = "tokens at list price, cache discounts left out (an upper bound)"
    if teacher.kind == "anthropic" and out["cost_usd"]:  # later estimates use what attempts really cost
        record_usage(state, teacher, reached_model, out["cost_usd"], (tokens[0], tokens[1]),
                     agent_seconds(state, train + cand))
    return out

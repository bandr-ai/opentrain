"""Teacher attempts: a strong model solves training tasks in the eval's own scaffold, graded by each task's tests.

The teacher runs in each task's own container (Harbor), or for ``claude-local`` in a fresh copy of it on this
machine, and is graded by the task's own tests:

- ``claude``: Claude through pi, the agent the eval and the trained model use (same tools and settings, thinking
  off), on the person's own Anthropic API key (``anthropic/<model id>`` names another Claude model). Billed to
  their Anthropic account.
- ``claude-code`` (``claude-code:<model id>``): Harbor's Claude Code agent on the person's Claude subscription
  (a token from ``claude setup-token``, kept in the key store as ``claude_subscription``). No API charge: it uses
  their plan's limits, so it runs 3 attempts at a time and stops when the plan's limit is reached. Its passes
  are translated from Claude Code's session log into pi's tools (``recipes.data.traces_sft``), so they train
  like pi's own.
- ``claude-local`` (``claude-local:<model id>``): the person's own Claude Code, already installed and signed in
  on this machine (``claude`` on PATH), run with ``claude -p`` in a fresh copy of each task's starting state (a
  temp folder under ``ot-teacher``, built as the local box builds it) and graded there by the task's own tests.
  No token and no question: it uses their login and their plan's limits, 3 attempts at a time, and stops at the
  limit like ``claude-code``. Its transcript is translated into pi's tools the same way; the session Claude Code
  would keep for that folder is not kept, so teacher runs never show up as the person's own sessions.
- ``modal:<Hugging Face id>``: an open model served on the person's Modal account, the same way the student
  is served for scoring.
- ``auto`` (default): ``claude-local`` when Claude Code is installed here (about 25 s a task against minutes in a
  container, and nothing billed), else ``claude`` when an Anthropic key is set, else ``claude-code`` when a
  subscription token is.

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
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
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
NO_TEACHER = ("No teacher can run yet: there is no Anthropic API key, no Claude subscription token, and Claude Code "
              "is not installed on this machine (`claude` is not on PATH). Ask the person, in one line, which they "
              "have: Claude Code (they install it from https://claude.com/claude-code and sign in; then nothing else "
              "is needed and it uses their plan's limits, no API charge), an Anthropic API key (`ask key` with "
              f"service anthropic; billed per token), or a Claude subscription token ({HOW_TOKEN}). Or "
              "teacher=modal:<Hugging Face id>, an open model on their Modal account.")
NO_CLI = ("Claude Code is not installed on this machine (`claude` is not on PATH), so teacher=claude-local cannot "
          "run. The person installs it from https://claude.com/claude-code and signs in once; or use "
          "teacher=claude-code (a subscription token) or teacher=claude (an Anthropic API key).")

CLAUDE_CODE_CONCURRENT = 3
"""Claude Code attempts at once: a subscription has a rate limit, and one plan runs them all."""
CLAUDE_CODE_BATCH = 3
"""Tasks per Harbor run for Claude Code, so a plan limit stops new attempts within a few tasks."""
CLAUDE_CODE_OFF = "Task,Agent,WebFetch,WebSearch,NotebookEdit"
"""Claude Code tools the trained model has no counterpart for: a subagent's or a web call's work cannot be
translated into pi's tools, so the attempt would be lost as training data."""
LOCAL_TOOLS = "Read,Edit,Write,Bash,Glob,Grep"
"""The only tools the local Claude Code gets: each has a pi counterpart, so a pass translates whole."""
LOCAL_OFF = CLAUDE_CODE_OFF + ",TodoWrite"
"""Denied besides, in case the person's settings allow them."""
LOCAL_MODEL = "sonnet"
LOCAL_HABITS = ("Read files with the Read tool. Change files only with the Edit or Write tool: never through a shell "
                "command (sed -i, a python or other script that writes a file, cat > or a redirect, patch). Run the "
                "tests with Bash after your change.")
"""Appended to the local teacher's system prompt: a pass is training data, and a change made through the shell
is never trained (``traces_sft.teacher_pass``), so a pass that edits that way teaches nothing."""
TEACHER_DIR = "ot-teacher"
"""The folder (in the system's temp folder) every local teacher attempt runs in."""
_NOT_PASSED = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT")
"""Left out of the local Claude Code's environment: an API key would bill per token instead of the plan, and the
markers of a Claude Code session OpenTrain itself may be running in would make it refuse to start."""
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
    """``anthropic``, ``claude-code``, ``claude-local`` or ``modal``."""
    model: str
    """pi's model (``anthropic/claude-sonnet-5-5``), ``claude-code`` (``claude-code:<model id>``), ``claude-local``
    (``claude-local:<model id>``), or the Hugging Face id served on Modal."""

    @property
    def on_plan(self) -> bool:
        """Claude Code on the person's Claude plan: no API charge, a few at a time, stopped by the plan's limit."""
        return self.kind in ("claude-code", "claude-local")

    @property
    def name(self) -> str:
        return f"teacher:{self.model}"


class NoTeacher(TeacherError):
    """``auto`` found no Anthropic key, no Claude subscription token and no Claude Code on this machine."""


def parse(spec: str | None) -> Teacher:
    """``auto`` (default), ``claude``, ``anthropic/<model id>``, ``claude-code`` (``claude-code:<model id>``),
    ``claude-local`` (``claude-local:<model id>``) or ``modal:<Hugging Face id>``."""
    s = (spec or "auto").strip()
    if s == "auto":
        if claude_cli():  # the fast one: no container to build, no API charge
            return Teacher("claude-local", f"claude-local:{LOCAL_MODEL}")
        if anthropic_key():
            return Teacher("anthropic", DEFAULT_CLAUDE)
        if subscription_token():
            return Teacher("claude-code", "claude-code")
        raise NoTeacher(NO_TEACHER)
    if s in ("claude", "anthropic"):
        return Teacher("anthropic", DEFAULT_CLAUDE)
    if s in ("claude-local", "claude_local", "local"):
        return Teacher("claude-local", f"claude-local:{LOCAL_MODEL}")
    picked = None
    if s in ("claude-code", "claude_code", "claudecode", "subscription"):
        picked = Teacher("claude-code", "claude-code")
    for kind in ("claude-code", "claude-local"):  # <kind>:<model> or <kind>/<model>: Claude Code, never the API
        for sep in (":", "/"):
            if picked is None and s.startswith(kind + sep) and s[len(kind) + 1:].strip():
                picked = Teacher(kind, f"{kind}:" + s[len(kind) + 1:].strip().removeprefix("anthropic/"))
    if picked is not None:
        if picked.kind == "claude-code" and not subscription_token() and claude_cli():
            # no token, but Claude Code is signed in here: the same model on the person's own login, nothing to ask
            model = picked.model.partition(":")[2] or LOCAL_MODEL
            return Teacher("claude-local", f"claude-local:{model}")
        return picked
    if s.startswith("claude-"):
        s = "anthropic/" + s
    if s.startswith("anthropic/") and len(s) > len("anthropic/"):
        return Teacher("anthropic", s)
    if s.startswith("modal:") and "/" in s[len("modal:"):]:
        return Teacher("modal", s[len("modal:"):].strip())
    raise TeacherError(f"teacher {spec!r} is not one OpenTrain can run: use auto (default), claude ({DEFAULT_CLAUDE} "
                       "on the person's Anthropic key), anthropic/<model id>, claude-code (Claude Code on their "
                       "Claude subscription; claude-code:<model id>), claude-local (their own signed-in Claude Code "
                       "on this machine; claude-local:<model id>), or modal:<Hugging Face id> (an open model "
                       "served on their Modal account)")


def anthropic_key() -> str | None:
    from opentrain.kernel.credentials import env_for

    return env_for("anthropic", KEY_ENV)


def subscription_token() -> str | None:
    """The Claude subscription token (``claude setup-token``): stored, or in this process's environment."""
    from opentrain.kernel.credentials import env_for

    return env_for(TOKEN_SERVICE, TOKEN_ENV)


def _task_env(env: dict[str, str], ws: Path, shims: Path) -> dict[str, str]:
    """The task's own environment for a teacher that runs on this machine, as its container has it: the copy's
    virtualenv first on PATH, and ``python`` naming its Python. Without it Claude spends its first steps on this
    machine's setup (``python`` not found, no pytest, looking for the venv), and those steps become training data
    for a model that will never see them (the eval runs in the task's container)."""
    venvs = [v for v in [ws / ".venv", *sorted(ws.glob("*/.venv"))] if (v / "bin" / "python").exists()]
    if not venvs:
        return env
    shims.mkdir(parents=True, exist_ok=True)
    for name in ("python", "python3", "pytest"):  # a script, not a link: a venv's python finds its venv by its path
        target = venvs[0] / "bin" / name
        shim = shims / name
        if target.exists() and not shim.exists():
            shim.write_text(f'#!/bin/sh\nexec "{target}" "$@"\n')
            shim.chmod(0o755)
    path = [str(shims), *(str(v / "bin") for v in venvs), env.get("PATH", "")]
    return {**env, "PATH": os.pathsep.join(p for p in path if p), "VIRTUAL_ENV": str(venvs[0])}


def claude_cli() -> str | None:
    """The person's own Claude Code on this machine (``claude`` on PATH), or None."""
    return shutil.which("claude")


def teacher_root() -> Path:
    """Where local teacher attempts run: ``ot-teacher`` in the system's temp folder (its real path, so the paths
    Claude Code reports match the folder it runs in)."""
    return Path(tempfile.gettempdir()).resolve() / TEACHER_DIR


def under_teacher_root(path: str | Path | None) -> bool:
    """Whether ``path`` is inside a local teacher attempt's folder: a session there is OpenTrain's, not the
    person's."""
    if not path:
        return False
    p = str(path)
    roots = {str(teacher_root()), str(Path(tempfile.gettempdir()) / TEACHER_DIR)}
    return any(p == r or p.startswith(r + "/") for r in roots)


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
    if teacher.on_plan:
        how = "your own Claude Code on this machine" if teacher.kind == "claude-local" else "Claude Code"
        return {"usd": 0.0, "per_attempt_usd": 0.0, "attempts": attempts,
                "basis": f"{attempts} attempts through {how}, {CLAUDE_CODE_CONCURRENT} at a time: uses your "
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
    same = {teacher.model} | ({"claude-local"} if teacher.model == f"claude-local:{LOCAL_MODEL}" else set())
    return entry.get("model") in same and entry.get("verdict") in ("solved", "unsolvable")  # "claude-local": sonnet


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
    if teacher.kind == "claude-local":
        if not claude_cli():
            raise TeacherError(NO_CLI)
        return {}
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
    return limit_in(lines)


def limit_in(lines: list[str]) -> bool:
    """Whether Claude Code's stream-json output ends at the plan's limit: its final result or error event, or an
    API error on a reply, says so."""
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


def forget_session(cwd: Path, session_id: str) -> list[Path]:
    """Delete what Claude Code keeps of a local teacher session: its project folder for ``cwd`` (a fresh temp
    folder, so nothing of the person's is in it), the session's log wherever it went, and its file history. The
    person's own sessions are never touched. Returns what was removed."""
    from opentrain.data.traces.readers._util import env_dir, home

    base = env_dir("CLAUDE_CONFIG_DIR", home() / ".claude")
    projects = base / "projects"
    found = [projects / re.sub(r"[^A-Za-z0-9]", "-", str(cwd))]
    if projects.is_dir():
        for log in projects.glob(f"*/{session_id}.jsonl"):
            found += [log, log.with_suffix("")]
    found += [base / "file-history" / session_id, base / "session-env" / session_id]
    gone = []
    for p in found:
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.is_file():
            p.unlink(missing_ok=True)
        else:
            continue
        gone.append(p)
    return gone


def _usage(result: dict[str, Any]) -> tuple[int, int, float]:
    """Tokens in and out, and the API-price figure, from Claude Code's final result event."""
    u = result.get("usage") if isinstance(result.get("usage"), dict) else {}
    tin = sum(int(u.get(k) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    return tin, int(u.get("output_tokens") or 0), float(result.get("total_cost_usd") or 0.0)


def local_attempt(task: Any, folder: Path, teacher: Teacher, trial_dir: Path, cancelled: Any = None) -> Any:
    """One attempt by the person's own signed-in Claude Code (``claude -p``) on a fresh copy of the task's starting
    state under ``teacher_root()``, built as the local box builds it (``workspace.checkout``: the repo at the base
    commit, a generated task's start patch, its environment), then graded there by the task's own tests
    (``workspace.run_tests``: test files restored from the task, fail-to-pass and pass-to-pass when recorded).

    No token is set or read: Claude Code runs with this process's environment, so it uses the person's login.
    The trial folder is laid out as Harbor's claude-code agent leaves one (``agent/claude-code.txt``, the stream;
    ``agent/sessions/projects/<cwd>/<session>.jsonl``, the session log), so ``plan_limited`` and
    ``claude_code_messages`` read it the same way. The temp folder and Claude Code's own record of the session
    are deleted before this returns."""
    from opentrain.data import workspace
    from opentrain.evals.harbor import Trial, phase_seconds
    from opentrain.kernel.sandbox import wrap

    root = teacher_root()
    root.mkdir(parents=True, exist_ok=True)
    agent = trial_dir / "agent"
    agent.mkdir(parents=True, exist_ok=True)
    cap = phase_seconds(folder, "agent")
    sid = str(uuid.uuid4())
    model = teacher.model.partition(":")[2] or LOCAL_MODEL
    started = time.monotonic()

    def trial(reward: float | None, error: str | None = None, error_type: str | None = None,
              usage: tuple[int, int, float] = (0, 0, 0.0)) -> Any:
        return Trial(task.task_id, reward, round(time.monotonic() - started, 1), error=error, trial_dir=trial_dir,
                     tokens_in=usage[0], tokens_out=usage[1], cost_usd=usage[2], error_type=error_type)

    try:
        with workspace.checkout(task, root=root) as ws:
            ws = ws.resolve()
            cmd = [claude_cli() or "claude", "-p", task.instruction, "--output-format", "stream-json", "--verbose",
                   "--model", model, "--permission-mode", "bypassPermissions", "--session-id", sid,
                   "--no-session-persistence", "--strict-mcp-config", "--tools", LOCAL_TOOLS,
                   "--allowedTools", LOCAL_TOOLS, "--disallowedTools", LOCAL_OFF,
                   "--append-system-prompt", LOCAL_HABITS]
            env = _task_env({k: v for k, v in os.environ.items() if k not in _NOT_PASSED}, ws, agent / "bin")
            timed_out = stopped = False
            try:
                proc = subprocess.Popen(wrap(cmd), cwd=ws, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True, start_new_session=True)
                deadline = time.monotonic() + cap
                while True:  # wait in short steps, so a stopped job ends its running attempts at once
                    try:
                        out, err = proc.communicate(timeout=2)
                        break
                    except subprocess.TimeoutExpired:
                        stopped = bool(cancelled and cancelled())
                        if not stopped and time.monotonic() < deadline:
                            continue
                        timed_out = not stopped
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        out, err = proc.communicate()
                        break
            finally:
                forget_session(ws, sid)  # never one of the person's own sessions, in `traces import` or `claude -r`
            (agent / "claude-code.txt").write_text(out or "")
            if stopped:
                return None  # the job was stopped: this attempt says nothing about the task
            events = []
            for line in (out or "").splitlines():
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if isinstance(e, dict):
                    events.append(e)
            # the session log Claude Code would have kept: the instruction, then its turns as they streamed
            log = agent / "sessions" / "projects" / re.sub(r"[^A-Za-z0-9]", "-", str(ws)) / f"{sid}.jsonl"
            log.parent.mkdir(parents=True, exist_ok=True)
            first = {"type": "user", "message": {"role": "user", "content": task.instruction}}
            log.write_text("".join(json.dumps({**e, "sessionId": sid, "cwd": str(ws)}) + "\n" for e in
                                   [first, *(e for e in events if e.get("type") in ("user", "assistant"))]))
            result = next((e for e in reversed(events) if e.get("type") == "result"), None)
            usage = _usage(result) if result else (0, 0, 0.0)
            if timed_out:
                return trial(0.0, f"Claude Code ran past the task's agent cap ({cap:.0f} s)", "AgentTimeoutError",
                             usage)
            if limit_in((out or "").splitlines()[-50:]) or (result is None and PLAN_LIMIT.search((err or "")[-2000:])):
                return trial(None, f"plan limit: {str((result or {}).get('result') or err)[:300]}",
                             "ApiUsageLimitError", usage)
            if result is None:
                return trial(None, f"Claude Code exited ({proc.returncode}) without a result: "
                                   f"{(err or out or '').strip()[-300:]}", None, usage)
            if result.get("is_error"):
                return trial(None, f"Claude Code: {str(result.get('result') or result.get('subtype'))[:300]}",
                             "ApiError", usage)
            verdict = workspace.run_tests(task, ws, task.timeout)
            (trial_dir / "verifier").mkdir(exist_ok=True)
            (trial_dir / "verifier" / "output.txt").write_text(verdict.output)
            return trial(1.0 if verdict.passed else 0.0, usage=usage)
    except workspace.WorkspaceError as exc:
        return trial(None, f"could not build the task's starting state: {exc}", "SandboxBuildFailedError")
    except OSError as exc:  # claude could not be started
        return trial(None, f"could not run Claude Code: {exc}", None)


def run_local(state: Path, ids: list[str], teacher: Teacher, work: Path, attempts: int, concurrent: int,
              say: Any = None, cancelled: Any = None, sealed: bool = False, done: Any = None) -> list[Any]:
    """``attempts`` local Claude Code attempts on each task, ``concurrent`` at a time, task by task. Once one
    is stopped by the plan's limit no new attempt starts (those already running finish). Each attempt reports to
    the job's live list as Harbor's do (every task listed from the start), and ``done(trial)`` as it finishes."""
    from concurrent.futures import ThreadPoolExecutor

    from opentrain.kernel.progress import cancelled as job_cancelled
    from opentrain.kernel.progress import carry, event

    say = say or (lambda line: None)
    store = Store(state)
    stop = threading.Event()
    jobs = [(tid, i) for tid in ids for i in range(attempts)]

    def one(job: tuple[str, int]) -> Any:
        tid, i = job
        if stop.is_set() or (cancelled and cancelled()):
            return None  # stopped: no new attempt starts
        ident = f"{tid}__{i}-{uuid.uuid4().hex[:6]}"
        event({"event": "start", "id": ident, "task": tid, "at": time.time()})
        event({"event": "agent-start", "id": ident, "task": tid, "at": time.time()})
        tr = local_attempt(store.get(tid), store.folder(tid), teacher, work / ident, cancelled=cancelled)
        if tr is None:
            event({"event": "cancel", "id": ident, "task": tid, "at": time.time()})
            return None
        event({"event": "end", "id": ident, "task": tid, "at": time.time(), "reward": tr.reward,
               "error_type": tr.error_type})
        if done:
            done(tr)
        if plan_limited(tr):
            stop.set()
        say(f"{tid} #{i + 1}: " + ("passed" if tr.passed else "failed" if tr.graded else tr.error or "ungraded")
            + f" ({tr.seconds:.0f} s)")
        return tr

    if not jobs:
        return []
    event({"event": "begin", "tasks": list(ids), "n": attempts, "sealed": sealed})
    try:
        with ThreadPoolExecutor(max_workers=max(1, min(concurrent, len(jobs)))) as pool:
            out = [tr for tr in pool.map(carry(one), jobs) if tr is not None]
    except BaseException:
        event({"event": "settled", "cancelled": job_cancelled()})
        raise
    event({"event": "settled", "cancelled": bool(cancelled and cancelled())})
    return out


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
          endpoint: Any = None, say: Any = None, cancelled: Any = None, progress: Any = None) -> dict[str, Any]:
    """``k`` teacher attempts on each training task (traces kept) and on each eval candidate (only graded).

    Returns per-task solved k'/k, the counts by verdict for each group, how attempts ended and what the agent
    reported spending. ``endpoint``: the served model, for a Modal teacher. Claude Code runs a few tasks at a
    time (``claude-local`` on this machine, whatever ``where`` says); when its plan's limit stops an attempt no
    new one starts, the tasks it never reached are left undecided (taught by the next run) and ``plan_limit``
    says so. ``progress(done, passed)``: called as attempts finish, for the job's counter."""
    from opentrain.evals import harbor
    from opentrain.evals.sample import _next_index, attempts_dir, save_attempt, trial_attempt
    from opentrain.kernel.progress import cancelled as job_cancelled
    from opentrain.kernel.progress import event

    say = say or (lambda line: None)
    progress = progress or (lambda done, passed: None)
    if not 1 <= int(k) <= 8:
        raise TeacherError("k (attempts per task) must be between 1 and 8")
    cand = list(dict.fromkeys(eval_candidates))
    train = [i for i in dict.fromkeys(task_ids) if i not in set(cand)]
    check_training(state, train + cand)
    conn = connection(state, teacher, where, endpoint)
    cc = teacher.on_plan
    local = teacher.kind == "claude-local"
    if local:
        where = "local"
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
    finished = [0, 0]  # attempts finished, passed: across batches and groups, for the job's counter
    out: dict[str, Any] = {"teacher": teacher.model, "k": k, "where": where, "per_task": {}}

    def attempt(ids: list[str], work: Path, sealed: bool) -> tuple[list[Any], list[str]]:
        """The trials on ``ids`` and the tasks they reached. Claude Code goes a few tasks per Harbor run and
        starts no new one once its plan's limit stopped an attempt; those attempts tell nothing about a task."""
        if not cc:
            res = harbor.run([store.folder(i) for i in ids], env=where, work=work, attempts=k, concurrent=concurrent,
                             sealed=sealed, **({} if sealed else {"say": say}), **conn)
            count(res.trials)
            return res.trials, ids
        trials: list[Any] = []

        def keep(batch: list[Any], counted: bool = False) -> None:
            for tr in batch:
                for cred in (tr.trial_dir.rglob(".credentials.json") if tr.trial_dir else ()):
                    cred.unlink(missing_ok=True)  # Claude Code's login never stays in the job folder
                if plan_limited(tr):
                    limited[0] = True
                    ended["plan_limit"] += 1
                    continue
                trials.append(tr)
            if not counted:
                count(batch)

        if local:
            keep(run_local(state, ids, teacher, work, k, concurrent, None if sealed else say, cancelled=cancelled,
                           sealed=sealed, done=lambda tr: count([tr])), counted=True)
            return trials, [i for i in ids if any(tr.task_id == i for tr in trials)]
        # One live list for the whole run: every task shows from the start, and each batch's own Harbor run
        # fills its rows instead of replacing the list (kernel.experiments.Observer, "outer")
        event({"event": "begin", "tasks": list(ids), "n": k, "sealed": sealed, "outer": True})
        try:
            for n in range(0, len(ids), CLAUDE_CODE_BATCH):
                if limited[0] or (cancelled and cancelled()):
                    break
                res = harbor.run([store.folder(i) for i in ids[n:n + CLAUDE_CODE_BATCH]], env=where, work=work,
                                 attempts=k, concurrent=concurrent, sealed=sealed,
                                 **({} if sealed else {"say": say}), **conn)
                keep(res.trials)
        except BaseException:
            event({"event": "settled", "outer": True, "cancelled": job_cancelled()})
            raise
        event({"event": "settled", "outer": True})
        return trials, [i for i in ids if any(tr.task_id == i for tr in trials)]

    counting = threading.Lock()  # the local teacher reports each attempt from its own thread

    def count(batch: list[Any]) -> None:
        with counting:
            finished[0] += len(batch)
            finished[1] += sum(bool(tr.passed) for tr in batch)
            progress(*finished)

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
        say(f"teacher {teacher.model}: {len(train)} training tasks × {k} "
            f"{'on this machine' if local else 'in ' + where}; passes are kept as training traces")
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
                if not tr.error:
                    att.end_reason = "finished"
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

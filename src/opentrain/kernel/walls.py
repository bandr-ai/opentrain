"""What this machine can use, and the other routes to a goal when one is missing.

Three things, each a hint and never a block:

- ``capabilities``: what is here, read fresh: the API keys set (names only, never values), the coding-agent
  logins, the GPU accounts and whether open models can be served on them, the project's own datasets and labels,
  and the chat's money and time left. Research, the recipe agent and the train agent get it as a few lines
  (``lines``), so a step is not written around a key or tool this machine does not have.
- ``hint``: a tool call or a job that failed on a missing key, tool or dependency gets the routes this machine
  has for the same goal, so "I don't have X, so drop it" is not the only way on.
- ``signature``: what makes two failures "the same kind", for the streak note (``loop_guard``, ``jobs``): after
  ``STREAK`` in a row the agent is told to change approach, and the streak is recorded.

Nothing here names a task or a domain: it describes the machine.
"""

from __future__ import annotations

import os
import re
import shutil
import time
from typing import Any

STREAK = 3
"""Failures of the same kind in a row before the agent is told to change approach."""

STREAK_NOTE = ("That is {n} failures of the same kind in a row ({kind}). Another try of the same approach will most "
               "likely fail the same way: change approach (another route to the same goal, another tool, another "
               "environment), or record why it cannot run, with these failures as the evidence.")

LOGINS = ("claude-code", "codex")
"""The coding-agent logins listed: each is checked from its files, without starting its CLI."""
_ENV_KEY = re.compile(r"^[A-Z][A-Z0-9_]*_API_KEY$")
_CACHE_S = 60.0
_cache: dict[str, tuple[float, dict[str, Any]]] = {}


def _safe(fn, default):
    try:
        return fn()
    except Exception:  # noqa: BLE001 - a check that cannot run leaves its line out, never breaks the caller
        return default


def _machine() -> dict[str, Any]:
    """The machine's part (keys, logins, GPU accounts), cached a minute: it is read on every wall."""
    hit = _cache.get("machine")
    if hit and time.monotonic() - hit[0] < _CACHE_S:
        return hit[1]
    from opentrain.kernel import integrations

    keys: list[str] = []
    gpus: list[str] = []
    trainers: list[str] = []
    for iid, (_name, kind, var, _) in integrations.INTEGRATIONS.items():
        if not _safe(lambda iid=iid: integrations.status(iid).get("connected"), False):
            continue
        if iid in ("modal", "runpod"):
            gpus.append(iid)
        elif kind == "trainer" and iid != "huggingface":
            trainers.append(iid)
        if kind == "provider" or iid in ("huggingface", "kaggle"):
            keys.append(var)
    keys += sorted(v for v in os.environ if _ENV_KEY.match(v) and v not in keys and os.environ.get(v))
    logins: list[str] = []
    from opentrain.kernel.engines.agents import AGENTS

    for aid in LOGINS:  # read from files and PATH only: no CLI is started for this
        spec = AGENTS[aid]
        ok, how = _safe(spec.connected, (False, ""))
        if ok:
            logins.append(aid + (f" ({how.split('signed in with ', 1)[1]})" if "signed in with" in how else ""))
    if "CLAUDE_CODE_OAUTH_TOKEN" in keys and not any(x.startswith("claude-code") for x in logins):
        logins.append("claude-code (subscription token)")
    found = {"keys": keys[:16], "logins": logins, "gpus": gpus, "trainers": trainers,
             "docker": bool(shutil.which("docker"))}
    _cache["machine"] = (time.monotonic(), found)
    return found


def _data(project: Any) -> list[str]:
    from opentrain.data.datasets import Datasets

    out = []
    for m in Datasets(project.state).list()[:8]:
        c = m.get("counts") or {}
        out.append(f"{m['name']} ({c.get('train', 0)} rows, {c.get('labelled', 0)} labelled, "
                   f"{c.get('heldout', 0)} held out)")
    return out


def _budget(project: Any, sid: str | None) -> str:
    from opentrain.kernel import autonomy, spend

    run_id = spend.chat_run_id(project, sid)
    spent = spend.summary(project.state, run_id)["total_usd"] if run_id else 0.0
    room = spend.room(project.state, run_id) if run_id else None
    cap = spend.limit(project.state, run_id) if run_id else None
    money = f"${spent:.2f} spent" + (f", ${room:.2f} of ${cap:.2f} left" if cap is not None else ", no spend cap")
    left = autonomy.time_left(project, sid)
    return money + "; " + (f"{autonomy.say_left(left)} left" if left is not None else "no time limit")


def capabilities(project: Any = None, sid: str | None = None) -> dict[str, Any]:
    """What this machine and chat can use, now. Never raises."""
    caps = dict(_safe(_machine, {}))
    if project is not None:
        caps["data"] = _safe(lambda: _data(project), [])
        caps["budget"] = _safe(lambda: _budget(project, sid), "")
    return caps


def _routes(caps: dict[str, Any]) -> list[str]:
    """Where a model call (a teacher, a judge, a generator) can run here."""
    out = []
    if caps.get("keys"):
        out.append("API keys: " + ", ".join(caps["keys"]))
    if caps.get("logins"):
        out.append("coding-agent logins (the person's own plan, `<agent>/<model>` as a model): "
                   + ", ".join(caps["logins"]))
    if caps.get("gpus"):
        out.append("open models from the Hub served with vLLM on the GPU account (`"
                   + "`, `".join(f"{g}/<hf id>" for g in caps["gpus"]) + "` as a model or teacher)")
    return out


def lines(caps: dict[str, Any], *, budget: bool = True) -> list[str]:
    """The capability list as a few lines, for a brief or the system prompt."""
    out = ["What this machine can use now (write steps as goals; pick tools from this):"]
    out += [f"- {r}" for r in _routes(caps)] or ["- no model API key, agent login or GPU account found"]
    compute = [*(f"{g} (GPUs)" for g in caps.get("gpus") or []), *(caps.get("trainers") or [])]
    if compute:
        out.append("- compute: " + ", ".join(compute) + (", Docker" if caps.get("docker") else ""))
    elif caps.get("docker"):
        out.append("- compute: Docker on this machine, no GPU account")
    if caps.get("data"):
        out.append("- the project's datasets: " + "; ".join(caps["data"]))
    if budget and caps.get("budget"):
        out.append(f"- budget and time: {caps['budget']}")
    return out


# ------------------------------------------------------------------ walls

_KEY = re.compile(r"\b(?:api[_ ]?key|token|credential)s?\b.{0,40}\b(?:not set|missing|not found|required|unset|"
                  r"no such|empty)\b|\bno (?:api )?key\b|\b[A-Z][A-Z0-9_]+_(?:API_KEY|TOKEN)\b|"
                  r"not (?:signed|logged) in", re.I)
_TOOL = re.compile(r"command not found|: not found$|is not installed|not installed\b|executable .{0,40} not found|"
                   r"No such file or directory: '[\w.-]+'|is not recognized as", re.I | re.M)
_DEP = re.compile(r"ModuleNotFoundError|No module named|ImportError|cannot import name|No matching distribution|"
                  r"ResolutionImpossible|conflicting dependencies|version (?:conflict|mismatch)|incompatible with|"
                  r"requires [\w.-]+\s*[<>=!~]=|depends on [\w.-]+\s*[<>=!~]", re.I)


def wall(text: str) -> str | None:
    """``key``, ``tool`` or ``dependency`` when an error is a missing capability, else None."""
    t = (text or "")[-4000:]
    if _DEP.search(t):
        return "dependency"
    if _TOOL.search(t):
        return "tool"
    if _KEY.search(t):
        return "key"
    from opentrain.kernel.failures import classify

    if classify([], t)["kind"] == "auth":  # a refused key or permission: the same wall
        return "key"
    return None


DEP_ROUTE = ("Packages that conflict with the training environment can run as a separate job with their own "
             "image: a `run command` script that builds its own image with its own pins (a GPU job's image is the "
             "script's, not the trainer's), or a researched framework (`recipe framework`); `recipe deps` checks, "
             "for free, whether a set of pins installs together.")


def hint(text: str, caps: dict[str, Any] | None = None) -> str | None:
    """The routes this machine has for the same goal when ``text`` is a wall; None otherwise. Advice only."""
    kind = wall(text)
    if kind is None:
        return None
    if kind == "dependency":
        return f"This is a missing or conflicting dependency, not the end of the goal. {DEP_ROUTE}"
    caps = caps if caps is not None else capabilities()
    routes = _routes(caps)
    what = "a missing key or login" if kind == "key" else "a missing tool"
    if not routes:
        return (f"This is {what}, not the end of the goal, but no other model key, agent login or GPU account was "
                "found here: say exactly what is missing (`ask key` opens a secure field for a key).")
    return (f"This is {what}, not the end of the goal. Other routes this machine has for it: " + "; ".join(routes)
            + ". Pick one that fits the goal and say which you used; record it as one that could not run only "
              "after these were tried.")


_VOLATILE = re.compile(r"0x[0-9a-f]+|\b(?=[\w-]*\d)[\w-]{8,}\b|\d+(?:\.\d+)?|'[^']*'|\"[^\"]*\"|(?:/[\w.\-]+)+", re.I)


def signature(text: str) -> str:
    """What kind of failure this is, the same for two failures that differ only in numbers, paths or quoted
    names: the failure class (``failures.classify``) when it has one, else the first error line with those
    taken out."""
    from opentrain.kernel.failures import classify

    kind = classify([], text or "")["kind"]
    if kind != "other":
        return kind
    first = next((ln.strip() for ln in (text or "").splitlines() if ln.strip()), "")
    return "other: " + " ".join(_VOLATILE.sub("_", first).split())[:80]


def say(sig: str) -> str:
    return sig.replace("_", " ") if not sig.startswith("other: ") else sig[7:]


def job_signature(job: dict[str, Any]) -> str:
    """A failed job's kind of failure: its classified kind (``failures.classify``), else its error's signature."""
    kind = (job.get("failure") or {}).get("kind")
    if kind and kind != "other":
        return kind
    return signature((job.get("failure") or {}).get("evidence") or job.get("error") or "")


def job_streak(jobs: list[dict[str, Any]], job: dict[str, Any]) -> int:
    """How many of the chat's jobs failed the same way in a row, ending with ``job`` (counted by when they ended;
    a cancelled job neither breaks nor adds to it, a job that succeeded ends it)."""
    if job.get("state") != "failed":
        return 0
    sig = job_signature(job)
    ended = sorted((j for j in jobs if j.get("session_id") == job.get("session_id") and j["id"] != job["id"]
                    and j.get("state") in ("succeeded", "failed") and (j.get("time") or {}).get("ended")
                    and j["time"]["ended"] <= ((job.get("time") or {}).get("ended") or float("inf"))),
                   key=lambda j: j["time"]["ended"], reverse=True)
    n = 1
    for j in ended:
        if j["state"] != "failed" or job_signature(j) != sig:
            break
        n += 1
    return n

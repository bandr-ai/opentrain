"""What this machine can use, and the other routes to a goal when one is missing.

Three things, each a hint and never a block:

- ``capabilities``: what is here, read fresh: the API keys set (names only, never values) and whether each
  works (``key_states``: one free model-list or account call per key, cached on disk by a hash of the key; a
  key its provider refused is left off the routes and named as invalid, one with no known check is listed as
  unchecked), the coding-agent logins, the GPU accounts and whether open models can be served on them, the
  project's own datasets and labels, and the chat's money and time left. Research, the recipe agent and the
  train agent get it as a few lines (``lines``), so a step is not written around a key or tool this machine
  does not have.
- ``hint``: a tool call, a job or shell output (``shell_wall``) that failed on a missing or refused key, tool
  or dependency gets the other routes this machine has for the same step, the failed one left out, so "I
  don't have X, so drop it" is not the only way on. Dropping the step stays the agent's call.
- ``signature``: what makes two failures "the same kind", for the streak note (``loop_guard``, ``jobs``): the
  same root cause (the same key, the same missing tool) or the same failure class; after ``STREAK`` in a row
  the agent is told to change approach, and the streak is recorded.

Nothing here names a task or a domain: it describes the machine.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

STREAK = 3
"""Failures of the same kind in a row before the agent is told to change approach."""

STREAK_NOTE = ("That is {n} failures of the same kind in a row ({kind}).")

LOGINS = ("claude-code", "codex")
"""The coding-agent logins listed: each is checked from its files, without starting its CLI."""
_ENV_KEY = re.compile(r"^[A-Z][A-Z0-9_]*_API_KEY$")
_CACHE_S = 60.0
_cache: dict[str, tuple[float, dict[str, Any]]] = {}
LOGIN_VARS = ("CLAUDE_CODE_OAUTH_TOKEN",)
"""Variables that hold a login, not an API key: listed with the logins."""

# ------------------------------------------------------------------ do the keys work

KEY_CHECK_S = 3.0
"""Each key check's timeout; all run at once, and the list waits at most ``KEY_WAIT_S`` for them."""
KEY_WAIT_S = 4.0
KEY_TTL_S = 4 * 3600.0
"""How long a key's answer (works, or refused) is kept on disk."""


def _bearer(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


KEY_CHECKS: dict[str, tuple[str, Any]] = {
    "ANTHROPIC_API_KEY": ("https://api.anthropic.com/v1/models?limit=1",
                          lambda k: {"x-api-key": k, "anthropic-version": "2023-06-01"}),
    "OPENAI_API_KEY": ("https://api.openai.com/v1/models", _bearer),
    "OPENROUTER_API_KEY": ("https://openrouter.ai/api/v1/key", _bearer),
    "TOGETHER_API_KEY": ("https://api.together.xyz/v1/models", _bearer),
    "GROQ_API_KEY": ("https://api.groq.com/openai/v1/models", _bearer),
    # not inference/v1/models: it answers 200 with an empty list for a key it does not accept
    "FIREWORKS_API_KEY": ("https://api.fireworks.ai/v1/accounts/fireworks/models?pageSize=1", _bearer),
    "HF_TOKEN": ("https://huggingface.co/api/whoami-v2", _bearer),
}
"""A free call per provider that needs a valid key and spends no tokens: its model list or account."""

_checked: dict[str, str] = {}  # this process's answers, by key hash: each key is asked about once per process


def ask_provider(var: str, key: str) -> str:
    """``ok``, ``invalid`` (the provider answered 401 or 403) or ``unchecked`` (no known check, no answer in
    time, or any other answer). The only part that reaches the network."""
    if var not in KEY_CHECKS:
        return "unchecked"
    url, headers = KEY_CHECKS[var]
    req = urllib.request.Request(url, headers={**headers(key), "User-Agent": "opentrain"})
    try:
        with urllib.request.urlopen(req, timeout=KEY_CHECK_S):
            return "ok"
    except urllib.error.HTTPError as exc:
        return "invalid" if exc.code in (401, 403) else "unchecked"
    except Exception:  # noqa: BLE001 - offline or slow: the key stays listed, unchecked
        return "unchecked"


check_key = ask_provider
"""What ``key_states`` calls; tests replace it, so no test reaches a provider."""


def _key_hash(var: str, key: str) -> str:
    return hashlib.sha256(f"{var}\0{key}".encode()).hexdigest()[:32]


def _disk_path():
    from opentrain.kernel.home import home

    return home() / "key-checks.json"


def key_states(keys: list[str]) -> dict[str, str]:
    """Whether each key works: ``ok``, ``invalid`` or ``unchecked``. Each key is checked at most once per
    process (``check_key``, all at once, waiting at most ``KEY_WAIT_S``); a definite answer is kept on disk
    for ``KEY_TTL_S`` under a hash of the key, never the key."""
    disk: dict[str, Any] = _safe(lambda: json.loads(_disk_path().read_text()), {}) or {}
    now = time.time()
    out: dict[str, str] = {}
    todo: dict[str, tuple[str, str]] = {}
    for var in keys:
        val = os.environ.get(var) or ""
        if var not in KEY_CHECKS or not val:
            out[var] = "unchecked"
            continue
        h = _key_hash(var, val)
        if h in _checked:
            out[var] = _checked[h]
        elif (e := disk.get(h)) and isinstance(e, dict) and now - float(e.get("at") or 0) < KEY_TTL_S:
            out[var] = _checked[h] = str(e.get("state"))
        else:
            todo[var] = (h, val)
    if todo:
        from concurrent.futures import ThreadPoolExecutor, wait

        pool = ThreadPoolExecutor(max_workers=len(todo))
        futs = {pool.submit(check_key, var, val): (var, h) for var, (h, val) in todo.items()}
        done, _late = wait(futs, timeout=KEY_WAIT_S)
        pool.shutdown(wait=False, cancel_futures=True)
        for f, (var, h) in futs.items():
            state = _safe(f.result, "unchecked") if f in done else "unchecked"
            out[var] = _checked[h] = state if state in ("ok", "invalid") else "unchecked"
            if out[var] != "unchecked":
                disk[h] = {"state": out[var], "at": now}
        fresh = {h: e for h, e in disk.items() if isinstance(e, dict) and now - float(e.get("at") or 0) < KEY_TTL_S}
        _safe(lambda: (_disk_path().parent.mkdir(parents=True, exist_ok=True),
                       _disk_path().write_text(json.dumps(fresh))), None)
    return out



def _safe(fn, default):
    try:
        return fn()
    except Exception:  # noqa: BLE001 - a check that cannot run leaves its line out, never breaks the caller
        return default


def _machine() -> dict[str, Any]:
    """The machine's part (keys and whether they work, logins, GPU accounts), cached a minute: it is read on
    every wall. The key checks themselves run once per process (``key_states``)."""
    hit = _cache.get("machine")
    if hit and time.monotonic() - hit[0] < _CACHE_S:
        return hit[1]
    from opentrain.kernel import integrations

    keys: list[str] = []
    gpus: list[str] = []
    trainers: list[str] = []
    token_login = False
    for iid, (_name, kind, var, _) in integrations.INTEGRATIONS.items():
        if not _safe(lambda iid=iid: integrations.status(iid).get("connected"), False):
            continue
        if var in LOGIN_VARS:  # a login kept as a variable: listed with the logins below
            token_login = True
            continue
        if iid in ("modal", "runpod"):
            gpus.append(iid)
        elif kind == "trainer" and iid != "huggingface":
            trainers.append(iid)
        if kind == "provider" or iid in ("huggingface", "kaggle"):
            keys.append(var)
    from opentrain.recipes.backends.colab_backend import ColabBackend

    if _safe(lambda: ColabBackend(Path(".")).available()[0], False):  # a sign-in its own CLI keeps
        gpus.append("colab")
    keys += sorted(v for v in os.environ if _ENV_KEY.match(v) and v not in keys and os.environ.get(v))
    logins: list[str] = []
    from opentrain.kernel.engines.agents import AGENTS

    for aid in LOGINS:  # read from files and PATH only: no CLI is started for this
        spec = AGENTS[aid]
        ok, how = _safe(spec.connected, (False, ""))
        if ok:
            logins.append(aid + (f" ({how.split('signed in with ', 1)[1]})" if "signed in with" in how else ""))
    if token_login and not any(x.startswith("claude-code") for x in logins):
        logins.append("claude-code (subscription token)")
    states = _safe(lambda: key_states(keys[:16]), {})
    found = {"keys": [k for k in keys[:16] if states.get(k) != "invalid"],
             "unchecked": [k for k in keys[:16] if states.get(k, "unchecked") == "unchecked"],
             "invalid": [k for k in keys[:16] if states.get(k) == "invalid"],
             "logins": logins, "gpus": gpus, "trainers": trainers, "docker": bool(shutil.which("docker")),
             **({"keys_not_checked": keys[16:]} if len(keys) > 16 else {})}
    _cache["machine"] = (time.monotonic(), found)
    return found


def _data(project: Any, sid: str | None = None) -> list[str]:
    from opentrain import scope
    from opentrain.data.datasets import Datasets

    out = []
    ds = Datasets(project.state)
    with scope.chat(project, sid):
        every = [ds.meta(n) for n in ds.mine()]
    for m in every[:8]:
        c = m.get("counts") or {}
        out.append(f"{m['name']} ({c.get('train', 0)} rows, {c.get('labelled', 0)} labelled, "
                   f"{c.get('heldout', 0)} held out)")
    if len(every) > 8:
        out.append(f"and {len(every) - 8} more datasets")
    return out


def _budget(project: Any, sid: str | None) -> str:
    from opentrain.kernel import autonomy, spend

    run_id = spend.chat_run_id(project, sid)
    spent = spend.summary(project.state, run_id)["total_usd"] if run_id else 0.0
    room = spend.room(project.state, run_id) if run_id else None
    cap = spend.limit(project.state, run_id) if run_id else None
    money = f"${spent:.2f} spent" + (f", ${room:.2f} of ${cap:.2f} left" if cap is not None else ", no spend cap")
    if autonomy.timed(project, sid):  # never how much is left: OpenTrain ends the run when the time is up
        return money + "; a time limit the person set (OpenTrain stops the run when it is up)"
    return money + "; no time limit"


def capabilities(project: Any = None, sid: str | None = None) -> dict[str, Any]:
    """What this machine and chat can use, now. Never raises."""
    caps = dict(_safe(_machine, {}))
    if project is not None:
        caps["data"] = _safe(lambda: _data(project, sid), [])
        caps["budget"] = _safe(lambda: _budget(project, sid), "")
    return caps


def _routes(caps: dict[str, Any], without: set[str] = frozenset()) -> list[str]:
    """Where a model call (a teacher, a judge, a generator) can run here; ``without`` leaves out a key or login
    that just failed. A key no check could confirm is marked unchecked."""
    out = []
    unchecked = set(caps.get("unchecked") or [])
    if keys := [k for k in caps.get("keys") or [] if k not in without]:
        out.append("API keys: " + ", ".join(k + (" (present, unchecked)" if k in unchecked else "") for k in keys))
    if logins := [x for x in caps.get("logins") or [] if x.split(" ", 1)[0] not in without]:
        out.append("coding-agent logins (the person's own plan, `<agent>/<model>` as a model): " + ", ".join(logins))
    if caps.get("gpus"):
        out.append("open models from the Hub served with vLLM on the GPU account (`"
                   + "`, `".join(f"{g}/<hf id>" for g in caps["gpus"]) + "` as a model or teacher)")
    return out


def lines(caps: dict[str, Any], *, budget: bool = True) -> list[str]:
    """The capability list as a few lines, for a brief or the system prompt."""
    out = ["What this machine can use now (write steps as goals; pick tools from this):"]
    out += [f"- {r}" for r in _routes(caps)] or ["- no model API key, agent login or GPU account found"]
    out += [f"- {k}: invalid (the provider said so)" for k in caps.get("invalid") or []]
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
                  r"no such|empty|must be set)\b|\bno (?:api )?key\b|\b[A-Z][A-Z0-9_]+_(?:API_KEY|TOKEN)\b|"
                  r"not (?:signed|logged) in", re.I)
_REFUSED = re.compile(r"\b(?:api[_ ]?key|token|credential)s?\b[^\n]{0,60}\b(?:invalid|incorrect|expired|revoked|"
                      r"not valid)\b|\b(?:invalid|incorrect)[_ -](?:api[_ -])?(?:key|token)\b|invalid_api_key|"
                      r"authentication_error|\b40[13]\b[^\n]{0,80}\b(?:key|token|unauthori[sz]ed|forbidden)\b|"
                      r"\b(?:key|token|unauthori[sz]ed)\b[^\n]{0,80}\b40[13]\b", re.I)
"""A key or token the provider refused (shell output included): strong phrases only, so code or logs that just
mention a key are not walls."""
_MISSING = re.compile(r"\b[A-Z][A-Z0-9_]+_(?:API_KEY|TOKEN|KEY)\b[^\n]{0,30}\b(?:is not set|not set|missing|unset|"
                      r"required|is empty|not found)\b|\b(?:api[_ ]?key|token)\b[^\n]{0,40}\b(?:must be set|"
                      r"is not set|is required|not provided)\b|\bno (?:api )?key (?:found|provided|set)\b", re.I)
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
    if _KEY.search(t) or _REFUSED.search(t):
        return "key"
    from opentrain.kernel.failures import classify

    if classify([], t)["kind"] == "auth":  # a refused key or permission: the same wall
        return "key"
    return None


DEP_ROUTE = ("Packages that conflict with the training environment can run separately, with their own "
             "image: `run command` with `image`/`pip` (and `gpu`) runs your entry point in that image on Modal, or a researched framework (`recipe framework`); `recipe deps` checks, "
             "for free, whether a set of pins installs together.")


_VAR = re.compile(r"\b[A-Z][A-Z0-9_]+_(?:API_KEY|TOKEN|KEY)\b")
_PROVIDER = re.compile(r"\b(?:anthropic|openai|openrouter|groq|fireworks|huggingface|hugging face|kaggle|runpod|tinker)\b|"
                       r"\btogether\.(?:ai|xyz)\b|\bapi\.(?:together|river)\b", re.I)
_TOOL_NAME = re.compile(r"(?:^|[\s:])([\w.+-]+): (?:command )?not found\b|\b([\w.+-]+) is not installed\b|"
                        r"executable [`'\"]?([\w.+-]+)|No such file or directory: '([\w.+-]+)'|"
                        r"[`'\"]([\w.+-]+)[`'\"] is not recognized", re.I | re.M)


def _failed_key(text: str, caps: dict[str, Any]) -> str | None:
    """The key or login a key wall is about: a variable it names, else the provider or agent it names."""
    t = (text or "")[-4000:]
    if m := _VAR.search(t):
        return m.group(0)
    known = [*(caps.get("keys") or []), *(caps.get("invalid") or [])]
    if m := _PROVIDER.search(t):
        word = re.sub(r"^api\.|\.(?:ai|xyz)$|\s", "", m.group(0).lower())
        word = "hf" if word == "huggingface" else word
        var = next((k for k in known if k.lower().replace("_", "").startswith(word)), None)
        return var or ("HF_TOKEN" if word == "hf" else f"{word.upper()}_API_KEY")
    for x in caps.get("logins") or []:
        if re.search(rf"\b{re.escape(x.split(' ', 1)[0])}\b", t, re.I):
            return x.split(" ", 1)[0]
    return None


def _failed_tool(text: str) -> str | None:
    for m in _TOOL_NAME.finditer((text or "")[-4000:]):
        if name := next((g for g in m.groups() if g), None):
            return name
    return None


def root(text: str, caps: dict[str, Any] | None = None) -> str | None:
    """A wall's root cause, the same however it is worded: ``key: <the key or login>``, ``tool: <the tool>``,
    or None when the text is not a key or tool wall (or names neither)."""
    kind = wall(text)
    if kind == "key":
        name = _failed_key(text, caps or {})
        return f"key: {name}" if name else None
    if kind == "tool":
        name = _failed_tool(text)
        return f"tool: {name}" if name else None
    return None


def hint(text: str, caps: dict[str, Any] | None = None) -> str | None:
    """The other routes this machine has for the step when ``text`` is a wall, the one that failed left out;
    None otherwise. Advice only: dropping the step stays the agent's call, in one plain sentence."""
    kind = wall(text)
    if kind is None:
        return None
    if kind == "dependency":
        return f"This is a missing or conflicting dependency, not the end of the goal. {DEP_ROUTE}"
    caps = caps if caps is not None else capabilities()
    drop = "If none fits, dropping the step is your call: say why in one plain sentence."
    if kind == "tool":
        tool = _failed_tool(text)
        where = [*(f"`run command` with `image`/`pip` on {g}" for g in caps.get("gpus") or []),
                 *(["a Docker container on this machine"] if caps.get("docker") else [])]
        what = f"a missing tool ({tool})" if tool else "a missing tool"
        return (f"This is {what}, not the end of the step. Install it, or run the step where it is: "
                + ("; ".join(where) if where else "an image that has it (`run command` with `image`/`pip`)")
                + f". {drop}")
    failed = _failed_key(text, caps)
    refused = failed in (caps.get("invalid") or []) or bool(_REFUSED.search((text or "")[-4000:]))
    routes = _routes(caps, without={failed} if failed else set())
    what = (f"{failed}, which the provider refused" if failed and refused else
            f"a missing or refused key or login ({failed})" if failed else "a missing or refused key or login")
    if not routes:
        return (f"This is {what}, not the end of the step, but no other model key, agent login or GPU account was "
                "found here: say exactly what is missing (`ask key` opens a secure field for a key).")
    return (f"This is {what}, not the end of the step. Its other routes here: " + "; ".join(routes)
            + f". Pick one that fits the step and say which you used. {drop}")


_SHELL_TOOL = re.compile(r"command not found|^[\w./-]+: not found$", re.I | re.M)
_READERS = {"grep", "rg", "cat", "head", "tail", "sed", "awk", "less", "more", "git", "find", "ls", "jq", "diff",
            "wc", "cd", "echo", "printf", "export", "true", "sort", "uniq", "cut", "tr", "env", "printenv"}


def shell_wall(command: str, output: str, failed: bool = True) -> str | None:
    """``key`` or ``tool`` when shell output shows a refused or missing key (a 401 or 403 about a key or token,
    "The API key you provided is invalid", "X_API_KEY is not set") or a command that is not installed, else
    None. Strong phrases only, and a command that only reads or searches files is never a wall (its output
    quotes text, it did not fail). A command that exited 0 (``failed`` False; ``cmd | tail`` exits 0 when the
    command died) is a wall only on a key the provider refused: a missing key or tool there is a warning."""
    heads = {(seg.strip().split() or [""])[0].rsplit("/", 1)[-1]
             for seg in re.split(r"&&|\|\||[;|\n]", command or "")}
    heads = {h for h in heads if h and "=" not in h}
    if heads and heads <= _READERS:
        return None
    t = (output or "")[-4000:]
    if _REFUSED.search(t):
        return "key"
    if not failed:
        return None
    if _MISSING.search(t):
        return "key"
    if _SHELL_TOOL.search(t):
        return "tool"
    return None


_VOLATILE = re.compile(r"0x[0-9a-f]+|\b(?=[\w-]*\d)[\w-]{8,}\b|\d+(?:\.\d+)?|'[^']*'|\"[^\"]*\"|(?:/[\w.\-]+)+", re.I)


def signature(text: str) -> str:
    """What kind of failure this is, the same for two failures that differ only in numbers, paths or quoted
    names: the root cause of a key or tool wall (``root``: the same key or the same missing tool, however
    worded), else the failure class (``failures.classify``) when it has one, else the first error line with
    those taken out."""
    from opentrain.kernel.failures import classify, is_unknown

    if r := root(text):
        return r
    kind = classify([], text or "")["kind"]
    if not is_unknown(kind):
        return kind
    first = next((ln.strip() for ln in (text or "").splitlines() if ln.strip()), "")
    return "other: " + " ".join(_VOLATILE.sub("_", first).split())[:80]


def say(sig: str) -> str:
    if sig.startswith(("key: ", "tool: ")):
        return sig
    return sig.replace("_", " ") if not sig.startswith("other: ") else sig[7:]


def job_signature(job: dict[str, Any]) -> str:
    """A failed job's kind of failure: a key or tool wall's root cause (``root``), else its classified kind
    (``failures.classify``), else its error's signature."""
    if r := root((job.get("failure") or {}).get("evidence") or job.get("error") or ""):
        return r
    from opentrain.kernel.failures import is_unknown

    kind = (job.get("failure") or {}).get("kind")
    if kind and not is_unknown(kind):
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

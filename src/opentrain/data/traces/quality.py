"""How good each trace request is as a training example: a score from 0 to 1 with the evidence behind it.

Keeping every request that "ended well" by a keyword check keeps nearly everything. This module looks for
evidence that the work was actually good, all of it local and cheap:

- **survived**: the lines the request added are still in the repo now (``git show HEAD:<path>``, or the
  working copy when the request is newer than the last commit). The strongest signal: work the person kept.
  A request whose repo is not on this machine, or whose edits were made through the shell, is *unknown*,
  never penalised.
- **verified**: checks passed after the last edit beats no checks run, which beats checks failing.
- **next turn**: the person's next message. A keyword match (``signals.CORRECTION``) is the free prior; an
  opt-in judge (``judge_next_turns``) reads the request, what changed and the next message and says
  accepted, corrected or unclear.
- **efficiency**: churn, repeated failing checks and tool errors (``signals.moments``), tool loops, length.

``score`` combines them into one number with a reason per signal; ``trace_examples`` (core/tools/coding.py)
keeps the requests at or above a threshold, best first, and the person can flip any one in or out.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

DEFAULT_MIN_SCORE = 0.5
BASE = 0.5
_MIN_LINE = 8  # shorter added lines ("}", "else:", "return x") prove nothing when found again

Verdict = str  # "accepted" | "corrected" | "unclear"


def key(meta: dict[str, Any]) -> str:
    """A trace example's stable id: ``<trace>:<request>`` (``:repaired`` for a repaired one)."""
    k = f"{meta.get('trace')}:{meta.get('request')}"
    return k + ":repaired" if meta.get("repaired") else k


# ---------------------------------------------------------------- what a request changed, from its example


def _args(call: dict[str, Any]) -> dict[str, Any]:
    try:
        a = json.loads((call.get("function") or {}).get("arguments") or "{}")
    except json.JSONDecodeError:
        return {}
    return a if isinstance(a, dict) else {}


def _meaningful(lines: list[str]) -> list[str]:
    out = []
    for ln in lines:
        s = ln.strip()
        if len(s) >= _MIN_LINE and re.search(r"[A-Za-z0-9]", s):
            out.append(s)
    return out


_HEREDOC_HEAD = re.compile(
    r"\bcat\s+>>?\s*(?P<p1>[^\s<|;&]+)\s*<<-?\s*['\"]?(?P<t1>\w+)['\"]?[^\n]*\n"
    r"|\bcat\s+<<-?\s*['\"]?(?P<t2>\w+)['\"]?\s*>>?\s*(?P<p2>[^\s|;&]+)[^\n]*\n"
    r"|\btee\s+(?:-a\s+)?(?P<p3>[^\s<|;&]+)\s*<<-?\s*['\"]?(?P<t3>\w+)['\"]?[^\n]*\n")


def _shell_writes(cmd: str) -> list[tuple[str, str]]:
    """Files a shell command writes from a heredoc (``cat > f <<'EOF'``, ``cat <<EOF > f``, ``tee f <<EOF``):
    (path, content). Other shell edits (sed -i, python scripts) are not read."""
    out = []
    for m in _HEREDOC_HEAD.finditer(cmd):
        path = m.group("p1") or m.group("p2") or m.group("p3")
        tag = m.group("t1") or m.group("t2") or m.group("t3")
        end = re.compile(rf"^[ \t]*{re.escape(tag)}[ \t]*$", re.M).search(cmd, m.end())
        if not path or path.startswith("$") or end is None:
            continue
        out.append((path.strip("'\""), cmd[m.end():end.start()]))
    return out


def added_lines(ex: dict[str, Any]) -> dict[str, list[str]]:
    """Per edited path, the meaningful lines the request added (an edit's new text minus its old; a write's
    whole content; a heredoc a shell command wrote), read from the example's own tool calls (pi or the direct
    runtime's format)."""
    out: dict[str, list[str]] = {}
    for m in ex.get("messages") or []:
        for c in m.get("tool_calls") or []:
            name = (c.get("function") or {}).get("name")
            a = _args(c)
            if name == "bash" and isinstance(a.get("command"), str):
                for path, body in _shell_writes(a["command"]):
                    out.setdefault(path, []).extend(_meaningful(body.splitlines()))
                continue
            path = a.get("path")
            if not isinstance(path, str) or not path:
                continue
            if name in ("edit", "edit_file"):
                pairs = [(e.get("oldText", ""), e.get("newText", "")) for e in a.get("edits") or []] if name == "edit" \
                    else [(a.get("old_string", ""), a.get("new_string", ""))]
                for old, new in pairs:
                    before = {s.strip() for s in str(old).splitlines()}
                    out.setdefault(path, []).extend(s for s in _meaningful(str(new).splitlines()) if s not in before)
            elif name in ("write", "write_file"):
                out.setdefault(path, []).extend(_meaningful(str(a.get("content", "")).splitlines()))
    return {p: ls for p, ls in out.items() if ls}


def _git(repo: str, *args: str) -> tuple[int, str]:
    try:
        p = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return 1, ""
    return p.returncode, p.stdout


class Repos:
    """Cached reads of each repo's current files, so scoring hundreds of requests costs a few git calls."""

    def __init__(self) -> None:
        self._head: dict[str, tuple[str, float] | None] = {}
        self._default: dict[str, str | None] = {}
        self._files: dict[tuple[str, str], tuple[str, set[str]]] = {}

    def head(self, repo: str) -> tuple[str, float] | None:
        """(commit, commit time) of the repo's HEAD, or None when it is not a git repo here."""
        if repo not in self._head:
            ok = repo and (Path(repo) / ".git").exists()
            code, out = _git(repo, "log", "-1", "--format=%H %ct") if ok else (1, "")
            parts = out.split()
            self._head[repo] = (parts[0], float(parts[1])) if code == 0 and len(parts) == 2 else None
        return self._head[repo]

    def _default_branch(self, repo: str) -> str | None:
        """The branch work lands on (origin's HEAD, else main or master), when it is not what HEAD is."""
        if repo not in self._default:
            ref = None
            code, out = _git(repo, "symbolic-ref", "-q", "--short", "refs/remotes/origin/HEAD")
            cands = ([out.strip()] if code == 0 and out.strip() else []) + ["origin/main", "main", "origin/master", "master"]
            for c in cands:
                if _git(repo, "rev-parse", "-q", "--verify", f"{c}^{{commit}}")[0] == 0:
                    ref = c
                    break
            self._default[repo] = ref
        return self._default[repo]

    def lines(self, repo: str, path: str) -> tuple[str, set[str]]:
        """``("found", lines)`` with the stripped lines of ``path`` now: at HEAD, on the default branch and in the
        working copy, together (work kept anywhere counts); ``("deleted", ∅)`` when it was once in the repo's
        history and is in none of them; ``("never", ∅)`` when git never had it (a scratch file, or a path
        relative to another folder): that proves nothing either way."""
        k = (repo, path)
        if k not in self._files:
            seen: set[str] = set()
            found = False
            refs = ["HEAD"]
            d = self._default_branch(repo)
            if d:
                refs.append(d)
            for ref in refs:
                code, out = _git(repo, "show", f"{ref}:{path}")
                if code == 0:
                    found = True
                    seen.update(s.strip() for s in out.splitlines())
            f = Path(repo) / path
            try:
                if f.is_file():
                    found = True
                    seen.update(s.strip() for s in f.read_text(errors="replace").splitlines())
            except OSError:
                pass
            if found:
                self._files[k] = ("found", seen)
            else:
                code, out = _git(repo, "log", "--all", "-1", "--format=%H", "--", path)
                self._files[k] = ("deleted" if code == 0 and out.strip() else "never", set())
        return self._files[k]


def survival(ex: dict[str, Any], repos: Repos) -> dict[str, Any]:
    """How much of what the request added is still in its repo now (HEAD, the default branch and the working
    copy together): ``{"share": 0..1 | None, "lines": n, "why": ...}``. ``share`` is None when it cannot be
    told: no repo, edits made through the shell, or only files git never had."""
    meta = ex.get("meta") or {}
    repo = meta.get("repo") or ""
    added = added_lines(ex)
    if not repo:
        return {"share": None, "why": "no repo recorded for this session"}
    if repos.head(repo) is None:
        return {"share": None, "why": "its repo is not a git repo on this machine"}
    if not added:
        return {"share": None, "why": "it edited through the shell, so the added lines are not known"}
    found = total = 0
    for path, lines in added.items():
        rel = path[len(repo) + 1:] if path.startswith(repo + "/") else path
        if rel.startswith(("/", "..", "~", "$")):
            continue  # outside the repo
        state, now = repos.lines(repo, rel)
        if state == "never":
            continue  # never in git: a scratch file or a path relative to another folder
        sample = lines[:200]
        total += len(sample)
        found += sum(1 for s in sample if s in now)
    if not total:
        return {"share": None, "why": "it only wrote files git never had (scratch files, or outside the repo)"}
    return {"share": round(found / total, 3), "lines": total}


# ---------------------------------------------------------------- the score


def _loops(ex: dict[str, Any], limit: int = 3) -> bool:
    msgs = ex.get("messages") or []
    results = {m.get("tool_call_id"): m.get("content") for m in msgs if m.get("role") == "tool"}
    counts: dict[str, int] = {}
    for m in msgs:
        for c in m.get("tool_calls") or []:
            fn = c.get("function") or {}
            k = f"{fn.get('name')}|{fn.get('arguments')}|{results.get(c.get('id'))}"
            counts[k] = counts.get(k, 0) + 1
            if counts[k] >= limit:
                return True
    return False


def score(ex: dict[str, Any], *, moments: list[dict[str, Any]] | None = None,
          repos: Repos | None = None, verdict: Verdict | None = None) -> dict[str, Any]:
    """``{"score": 0..1, "reasons": [...], "signals": {...}}`` for one trace example. Every signal moves the
    score from 0.5 and says why, so a request with no evidence either way sits exactly at the default
    threshold (kept), and any sign of trouble takes it below."""
    meta = ex.get("meta") or {}
    o = meta.get("outcome") or {}
    s, reasons = BASE, []
    sig: dict[str, Any] = {}

    def add(delta: float, why: str) -> None:
        nonlocal s
        s += delta
        reasons.append(f"{'+' if delta > 0 else '−' if delta < 0 else '±'}{abs(delta):.2f} {why}" if delta else why)

    sv = survival(ex, repos or Repos())
    sig["survived"] = sv
    share = sv.get("share")
    if share is None:
        add(0, f"survival unknown: {sv['why']}")
    elif share >= 0.6:
        add(0.25, f"{share:.0%} of the {sv['lines']} lines it added are still in the repo")
    elif share >= 0.3:
        add(0.05, f"only {share:.0%} of the {sv['lines']} lines it added are still in the repo")
    else:
        add(-0.25, f"its changes are gone from the repo ({share:.0%} of {sv['lines']} lines left)")
    if o.get("committed") and (share is None or share >= 0.3):
        add(0.05, "committed")

    checks = o.get("checks")
    sig["checks"] = checks
    if checks == "passed":
        add(0.15, "checks passed after the last edit")
    elif checks == "failed":
        add(-0.3, "checks failed after the last edit")
    else:
        add(0, "no checks run after the last edit")

    sig["verdict"] = verdict
    if o.get("interrupted"):
        add(-0.3, "you stopped the agent")
    if verdict == "accepted":
        add(0.1, "your next message accepted the work (judge)")
    elif verdict == "corrected":
        add(-0.35, "your next message corrected it (judge)")
    elif verdict == "unclear":
        add(0, "your next message neither accepted nor corrected it (judge)")
    elif o.get("pushback"):  # a keyword match, often a follow-up request: a weak signal, never a veto alone
        add(-0.1, "your next message reads like a correction (a keyword match)")

    ms = moments or []
    kinds = {m.get("kind") for m in ms}
    if "churn" in kinds:
        add(-0.1, next(m["detail"] for m in ms if m.get("kind") == "churn"))
    if "failing_check" in kinds:
        add(-0.1, next(m["detail"] for m in ms if m.get("kind") == "failing_check"))
    if "tool_errors" in kinds:
        add(-0.05, next(m["detail"] for m in ms if m.get("kind") == "tool_errors"))
    if _loops(ex):
        add(-0.1, "repeats the same call with the same result")
    turns = sum(1 for m in ex.get("messages") or [] if m.get("role") == "assistant")
    sig["turns"] = turns
    if turns > 40:
        add(-0.05, f"long: {turns} model turns")
    if meta.get("repaired"):
        add(0, "repaired: your request with the path that worked after your correction, the wrong turn cut out")
    return {"score": round(min(1.0, max(0.0, s)), 3), "reasons": reasons, "signals": sig}


def moments_by_request(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for m in rows:
        if m.get("kind") in ("churn", "failing_check", "tool_errors"):
            out.setdefault(f"{m.get('trace')}:{m.get('request')}", []).append(m)
    return out


# ---------------------------------------------------------------- the judge (opt-in)

JUDGE_PROMPT = """You read how a developer reacted to a coding agent's work. For each numbered item you get \
what the developer asked, the files the agent changed, and the developer's next message. Decide whether the \
next message accepted the work (moved on, said thanks, asked for the next thing), corrected it (said it was \
wrong, incomplete, or asked to redo or undo it), or is unclear.

Answer one line per item, in order, exactly: <number>: ACCEPTED|CORRECTED|UNCLEAR"""


def _item(ex: dict[str, Any]) -> str:
    meta = ex.get("meta") or {}
    ask = next((m.get("content") for m in ex.get("messages") or [] if m.get("role") == "user"), "") or ""
    if isinstance(ask, list):  # pi: [{"type": "text", "text": ...}]
        ask = " ".join(str(p.get("text", "")) for p in ask if isinstance(p, dict))
    files = ", ".join(list(added_lines(ex))[:8]) or "(edited through the shell)"
    return (f"Asked: {str(ask)[:1200]}\nChanged: {files}\n"
            f"Next message: {str(meta.get('next_prompt') or '')[:800]}")


def judge_next_turns(examples: list[dict[str, Any]], *, complete: Callable[[str, list[dict[str, Any]]], str] | None = None,
                     batch: int = 10) -> dict[str, Verdict]:
    """Verdicts on the person's next message, by example key, for the examples that have one. Batched,
    ``batch`` requests per call; ``complete(model, messages) -> text`` defaults to the judge model
    (``claude-code/sonnet`` on the person's own login, see ``opentrain.evals.judge``)."""
    from opentrain.evals.judge import MODEL

    if complete is None:
        from opentrain.kernel.complete import complete as _complete

        def complete(model: str, msgs: list[dict[str, Any]]) -> str:
            return _complete(model, msgs, max_tokens=40 * batch, timeout=300).text

    todo = [ex for ex in examples if (ex.get("meta") or {}).get("next_prompt")]
    out: dict[str, Verdict] = {}
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        body = "\n\n".join(f"{n + 1}.\n{_item(ex)}" for n, ex in enumerate(chunk))
        text = complete(MODEL, [{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": body}])
        for n, word in re.findall(r"(?m)^\s*(\d+)\s*[:.)-]\s*(ACCEPTED|CORRECTED|UNCLEAR)\b", text.upper()):
            j = int(n) - 1
            if 0 <= j < len(chunk):
                out[key(chunk[j]["meta"])] = word.lower()
    return out


# ---------------------------------------------------------------- the person's choices


def overrides_path(state: Path) -> Path:
    return state / "traces" / "overrides.json"


def read_overrides(state: Path) -> dict[str, str]:
    p = overrides_path(state)
    try:
        d = json.loads(p.read_text()) if p.exists() else {}
    except json.JSONDecodeError:
        return {}
    return {k: v for k, v in d.items() if v in ("in", "out")}


def set_override(state: Path, k: str, choice: str | None) -> dict[str, str]:
    """``choice`` "in" keeps an example whatever its score, "out" leaves it out, None goes back to the score."""
    d = read_overrides(state)
    if choice in ("in", "out"):
        d[k] = choice
    else:
        d.pop(k, None)
    p = overrides_path(state)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(".overrides.json.tmp")
    tmp.write_text(json.dumps(d, indent=1, sort_keys=True))
    tmp.replace(p)
    return d


def read_verdicts(state: Path) -> dict[str, Verdict]:
    p = state / "traces" / "verdicts.json"
    try:
        return json.loads(p.read_text()) if p.exists() else {}
    except json.JSONDecodeError:
        return {}


def write_verdicts(state: Path, verdicts: dict[str, Verdict]) -> None:
    p = state / "traces" / "verdicts.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({**read_verdicts(state), **verdicts}, indent=1, sort_keys=True))

"""Two personal eval tracks from a person's coding sessions, checkable without running their code.

Two jobs that depend on knowing *your* repos, which a frontier model has to guess at:

- **files**: given a request, the files the change will edit (repo-relative). Reward: F1 between the
  paths answered and the paths the work actually edited.
- **command**: given a request and the steps so far, the next shell command. Reward: 1 for the same
  command after normalising, 0.5 for the same program and subcommand, else 0.

Both are one prompt with one checkable answer, so the same rows serve the eval (base model vs frontier
vs yours), SFT and GRPO with the reward in the loop. Rows are split by time with the personal eval's one
seal (``opentrain.evals.personal``): a session from a repo's sealed period is test, everywhere.

OpenTrain's own runs (its judge calls, its commit rewrites, its agent chats, its tests) are left out:
they are in the person's Claude Code history only because OpenTrain called ``claude -p``.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from opentrain.data.traces import EDIT_KINDS, Trace
from opentrain.data.traces.own_logs import own_prompt, own_tool


def is_opentrain(t: Trace) -> bool:
    """A log OpenTrain itself caused: a ``claude -p`` call, an agent chat run through OpenTrain, or a local teacher
    attempt (its folder is under the teacher's temp folder)."""
    from opentrain.data.teacher import under_teacher_root

    if under_teacher_root(t.cwd):
        return True
    if any(own_tool(u.name) for u in t.tool_uses(main_only=False)):
        return True
    return own_prompt(t.prompts[0] if t.prompts else "")


# --------------------------------------------------------------------------- rewards (shipped as source)

FILES_REWARD = '''
def _paths(s):
    out = set()
    for line in (s or "").replace(",", "\\n").splitlines():
        p = line.strip().strip("`'\\"").strip()
        for lead in ("- ", "* ", "./"):
            if p.startswith(lead):
                p = p[len(lead):].strip()
        if p and " " not in p and len(p) < 300:
            out.add(p.rstrip("/"))
    return out


def reward(prompt, answer, reference):
    got, want = _paths(answer), _paths(reference)
    if not want:
        return 0.0, "no reference"
    hit = len(got & want)
    if not hit:
        return 0.0, f"none of the {len(want)} files"
    p, r = hit / len(got), hit / len(want)
    return 2 * p * r / (p + r), f"{hit} of {len(want)} files, {len(got) - hit} extra"
'''

COMMAND_REWARD = '''
import re, shlex

_TAIL = re.compile(r"\\s*(2>&1|\\|\\s*(tail|head)(\\s+-n)?\\s*-?\\d*)\\s*$")


def _norm(s):
    s = (s or "").strip()
    if s.startswith("```"):
        s = s.strip("`").split("\\n", 1)[-1]
    s = s.strip().strip("`").strip()
    if s.startswith("$ "):
        s = s[2:]
    s = " ".join(s.split())
    for _ in range(3):
        s = _TAIL.sub("", s)
    return s


def _head(s):
    try:
        w = shlex.split(s)
    except ValueError:
        w = s.split()
    w = [x for x in w if "=" not in x or x.startswith("-")]
    return tuple(w[:2])


def reward(prompt, answer, reference):
    a, r = _norm(answer), _norm(reference)
    if not a:
        return 0.0, "no command"
    if a == r:
        return 1.0, "same command"
    if _head(a) and _head(a) == _head(r):
        return 0.5, f"same tool, different arguments: wanted {r[:120]}"
    return 0.0, f"wanted {r[:120]}"
'''

GRADERS = {
    "files": {"type": "python", "source": FILES_REWARD, "function": "reward", "threshold": 0.5},
    "command": {"type": "python", "source": COMMAND_REWARD, "function": "reward", "threshold": 1.0},
}

DESCRIPTIONS = {
    "files": "Given your request, the files the change will edit. Scored by overlap with what was really edited.",
    "command": "Given your request and the steps so far, the next shell command you ran. Scored by exact match.",
}

# --------------------------------------------------------------------------- building rows

HOME = os.path.expanduser("~")
MAX_COMMAND_ROWS_PER_REQUEST = 6
MAX_ROWS_PER_SESSION = 30
# The commands that are about *your* workflow: how this repo is tested, built, run and shipped. Looking
# around (grep, sed, cat, ls) is left out: it is noise to predict and says nothing about you.
WORKFLOW = re.compile(r"^(?:(?:cd\s+\S+|source\s+\S+|export\s+\S+)\s*(?:&&|;)\s*)*"
                      r"(?:\S+=\S+\s+)*(?:\.venv/bin/|\./node_modules/\.bin/|npx\s+|uvx\s+|uv\s+run\s+)?"
                      r"(pytest|python3?\s+-m\s+pytest|ruff|mypy|pyright|tsc|vitest|jest|eslint|prettier|"
                      r"npm|pnpm|yarn|bun|uv|pip|poetry|make|cargo|go|git|gh|docker|modal|vercel|wrangler|"
                      r"terraform|kubectl|alembic|prisma|supabase|fly|railway|opentrain|harbor|mint)\b")


def _home(s: str) -> str:
    return s.replace(HOME, "~") if HOME and HOME != "/" else s


def _rel(path: str, root: str) -> str | None:
    if not path:
        return None
    p = os.path.normpath(path if os.path.isabs(path) else os.path.join(root, path))
    if p != root and not p.startswith(root + os.sep):
        return None
    return os.path.relpath(p, root)


def _path_arg(args: dict[str, Any]) -> str | None:
    for k in ("path", "file_path", "absolute_path", "notebook_path"):
        if isinstance(args.get(k), str):
            return args[k]
    return None


def _command(args: dict[str, Any]) -> str | None:
    c = args.get("command")
    if isinstance(c, list):
        c = " ".join(map(str, c))
    if not isinstance(c, str):
        return None
    c = c.strip()
    if not c or "\n" in c or len(c) > 300:  # heredocs and scripts are not a "next command"
        return None
    return c


def _action(u: Any, root: str) -> str:
    if u.kind == "shell":
        c = _command(u.args)
        if c is None:
            raw = u.args.get("command")
            raw = " ".join(map(str, raw)) if isinstance(raw, list) else str(raw or "")
            c = raw.strip().splitlines()[0][:120] + " ..." if raw.strip() else "(a script)"
        return f"ran: {_home(c)}"
    p = _path_arg(u.args)
    rel = _rel(p, root) if p else None
    verb = {"read": "read", "edit": "edited", "write": "wrote", "patch": "patched", "search": "searched"}.get(u.kind, u.kind)
    return f"{verb}: {rel or _home(p or u.name)}"


def _id(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:16]


def rows_for(t: Trace, root: str | None = None) -> dict[str, list[dict[str, Any]]]:
    """Both tracks' rows from one trace (already scrubbed). Each row keeps its session for the split.
    ``root``: the trace's repo when the caller already knows it."""
    from opentrain.recipes.data.traces_sft import requests, work_root

    root = root or work_root(t)
    out: dict[str, list[dict[str, Any]]] = {"files": [], "command": []}
    if not root:
        return out
    repo = Path(root).name
    for prompt, steps in requests(t):
        if len(prompt) < 20:
            continue  # "now?", "go on": a follow-up, not a request someone could act on alone
        request = _home(prompt)[:2000]
        key = _id("request", t.trace_id, prompt)  # one request's rows across both tracks
        uses = [u for s in steps for u in s.tools]
        edited = sorted({r for u in uses if u.kind in EDIT_KINDS
                         for r in [_rel(_path_arg(u.args) or "", root)] if r})
        if 1 <= len(edited) <= 15:
            out["files"].append({
                "id": _id("files", t.trace_id, prompt),
                "prompt": (f"Repository: {repo}\n\nRequest:\n{request}\n\nWhich files in this repository will this "
                           "change edit? Answer with their paths relative to the repository root, one per line, "
                           "and nothing else."),
                "answer": "\n".join(edited), "session": t.trace_id, "repo": repo, "request": key})
        history: list[str] = []
        taken = 0
        for u in uses:
            cmd = _command(u.args) if u.kind == "shell" else None
            if cmd and history and taken < MAX_COMMAND_ROWS_PER_REQUEST and WORKFLOW.match(cmd):
                taken += 1
                so_far = "\n".join(history[-5:])
                out["command"].append({
                    "id": _id("command", t.trace_id, prompt, str(len(history)), cmd),
                    "prompt": (f"Repository: {repo}\n\nRequest:\n{request[:1500]}\n\nSo far:\n{so_far}\n\n"
                               "What shell command runs next? Answer with the command only."),
                    "answer": _home(cmd), "session": t.trace_id, "repo": repo, "request": key})
            history.append(_action(u, root))
    return out


def build(traces: list[Trace], sealed: Callable[[Trace], bool], *, keep: Callable[[Trace], bool] | None = None,
          roots: dict[str, str | None] | None = None) -> dict[str, Any]:
    """Rows for both tracks: a session ``sealed`` calls sealed (the personal eval's one seal) is test, every
    other is training. ``keep`` leaves out sessions outside the person's focus; ``roots`` (trace id -> repo)
    saves finding each trace's repo again."""
    from opentrain.data.traces.scrub import scrub_trace

    own, work = 0, []
    for t in traces:
        if is_opentrain(t):
            own += 1
        elif not t.one_shot and (keep is None or keep(t)):
            work.append(t)
    work.sort(key=lambda t: t.started_at.timestamp() if t.started_at else 0)
    per: list[tuple[bool, dict[str, list[dict[str, Any]]]]] = []
    for t in work:
        r = rows_for(scrub_trace(t), (roots or {}).get(t.trace_id))
        if r["files"] or r["command"]:
            per.append((sealed(t), r))
    tracks: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for k in ("files", "command"):
        # each session's rows, capped, so one long session cannot be most of a track
        tracks[k] = {"train": [], "test": []}
        for is_test, r in per:
            tracks[k]["test" if is_test else "train"] += r[k][:MAX_ROWS_PER_SESSION]
    held = {row["session"] for split in tracks.values() for row in split["test"]}
    return {"tracks": tracks, "sessions": len(per), "sealed_sessions": sorted(held), "opentrain_own_skipped": own}


def save(state: Path, built: dict[str, Any], names: dict[str, str]) -> dict[str, Any]:
    """Write both tracks as datasets named by ``names`` (track -> dataset; train rows open, test rows sealed)
    with their graders."""
    from opentrain.data.datasets import Datasets

    ds = Datasets(state)
    out = {}
    for k, split in built["tracks"].items():
        name = names[k]
        meta = {"description": DESCRIPTIONS[k]}
        a = ds.add(name, split["train"], input_key="prompt", output_key="answer", heldout=0.0,
                   source={"traces": "your coding history", "track": k}, **meta)
        b = ds.add(name, split["test"], input_key="prompt", output_key="answer", heldout=1.0, **meta)
        ds.update_meta(name, grader=GRADERS[k])
        out[k] = {"dataset": name, "train": a["added_train"], "test": b["added_heldout"],
                  "counts": ds.meta(name).get("counts")}
    return out

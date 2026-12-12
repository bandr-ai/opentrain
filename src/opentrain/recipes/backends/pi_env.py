"""Repair pieces as short pi episodes, run on the training GPU: no Docker, no pi process, no tests run.

Each ``data.pieces`` row carries an ``env``: which repo snapshot it starts from and the files the task
changes on top of it (the planted bug). An episode copies that repo into a scratch folder and lets the model
work it the way pi would: pi's own system prompt and four tools (read, bash, edit, write, from
``recipes/scaffolds/pi.json``), its result strings, its output limits, turn after turn, until the model
replies without a tool call or runs out of turns or context. The reward is the piece's own goal:

* ``file``: the files the model opened (read, edited, or named in a shell command or its reply; tests not
  counted) against the file with the bug, F1: opening the right one pays, opening everything does not.
* ``function``: told the file; an edit inside the function with the bug, or naming it in the reply.
* ``fix``: told the file and function; when the episode ends, the buggy code is gone and the clean code is in.
* ``whole``: told nothing (the task as the eval gives it), one episode, each milestone paid as it is reached:
  0.2 for opening the file with the bug (F-beta 3 over the source files opened, so opening every file pays
  little), 0.3 for an edit inside the function with it, 0.5 for the fix (made
  from a ``fix`` row; a fix pays all three).

Every piece is the whole task as pi would get it, with more of the answer given at each stage (SWE-Ladder's
order), and the reward reads what the model did. Nothing asks it to stop early or not to edit: a reward for
stopping would train the opposite of what pi needs. The repo is shown as ``/app`` (pi's working directory in
the eval's containers); its dependencies are not installed, and the prompt says so.

Only the model's own tokens are trained: tool results are context (mask 0), as in harbor_rl.

Standard library only: this file is shipped to the GPU next to ``gpu_train.py``.
"""

from __future__ import annotations

import base64
import gzip
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from typing import Any

MAX_LINES, MAX_BYTES = 2000, 50 * 1024  # pi's read and bash output limits
BASH_TIMEOUT_S = 10
TURNS = {"file": 16, "function": 16, "fix": 12, "whole": 20}
WHOLE = {"file": 0.2, "function": 0.3, "fix": 0.5}  # a whole-task episode's milestones, summed (fixed = 1.0)
CWD = "/app"  # what the model sees as the repo's path, as in the eval's containers
TEST_PATH = re.compile(r"(^|/)(tests?/|test_[^/]+\.py$|[^/]+_test\.py$|conftest\.py$)")
NOTE = ("\n\nYou have {calls} tool calls at most. The repository's dependencies are not installed here, so its tests "
        "cannot be run: read the code instead.")
ASK = {
    "file": "",
    "function": "\n\nThe bug is in `{path}`.",
    "fix": "\n\nThe bug is in `{function}` in `{path}`.",
    "whole": "",
}


# ---------------------------------------------------------------- snapshots of repos


def pack(files: dict[str, str]) -> str:
    """A repo snapshot ``{path: text}`` as one string to ship (gzip, base64)."""
    return base64.b64encode(gzip.compress(json.dumps(files).encode(), 6)).decode()


def unpack(blob: str) -> dict[str, str]:
    return json.loads(gzip.decompress(base64.b64decode(blob)))


class Repos:
    """Snapshots written to disk once each; every episode starts from a fresh copy of one."""

    def __init__(self, packed: dict[str, str]):
        self.root = tempfile.mkdtemp(prefix="pi-env-")
        self.packed = packed
        self.ready: dict[str, str] = {}

    def base(self, snap: str) -> str:
        if snap not in self.ready:
            if snap not in self.packed:
                raise KeyError(f"repo snapshot {snap} was not shipped with the job")
            d = os.path.join(self.root, "base", snap)
            write_files(d, unpack(self.packed[snap]))
            self.ready[snap] = d
        return self.ready[snap]

    def episode(self, env: dict[str, Any]) -> str:
        d = tempfile.mkdtemp(prefix="ep-", dir=self.root)
        os.rmdir(d)
        shutil.copytree(self.base(env["snap"]), d, symlinks=False)
        write_files(d, env.get("files") or {})
        return d

    def close(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)


def write_files(root: str, files: dict[str, str]) -> None:
    for rel, text in files.items():
        p = os.path.join(root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(text)


# ---------------------------------------------------------------- pi's tools


_APP = re.compile(r"(?<![\w.-])" + re.escape(CWD) + r"(?=/|\s|$|['\"`;|&)<>])")


def _inside(root: str, path: str) -> str | None:
    """``path`` (relative to the repo, absolute under ``/app``, or absolute inside the scratch copy) as a real
    path, or None when it leaves the repo."""
    path = _APP.sub(lambda _m: root, path, count=1) if path.startswith(CWD) else path
    p = os.path.realpath(path if os.path.isabs(path) else os.path.join(root, path))
    r = os.path.realpath(root)
    return p if p == r or p.startswith(r + os.sep) else None


def _cut(text: str, tail: bool) -> str:
    lines = text.splitlines(keepends=True)
    cut = False
    if len(lines) > MAX_LINES:
        lines, cut = (lines[-MAX_LINES:] if tail else lines[:MAX_LINES]), True
    out = "".join(lines)
    if len(out.encode()) > MAX_BYTES:
        b = out.encode()
        out, cut = (b[-MAX_BYTES:] if tail else b[:MAX_BYTES]).decode(errors="ignore"), True
    return out + ("\n\n[Output truncated]" if cut else "")


def run_tool(root: str, name: str, args: dict[str, Any], results: dict[str, str]) -> tuple[str, bool]:
    """(pi's result text, whether a file changed). ``results``: pi's result templates (``pi.json``)."""
    try:
        if name == "bash":
            cmd = _APP.sub(lambda _m: root, str(args.get("command") or ""))
            try:
                p = subprocess.run(["bash", "-c", cmd], cwd=root, capture_output=True, text=True,
                                   timeout=min(BASH_TIMEOUT_S, float(args.get("timeout") or BASH_TIMEOUT_S)),
                                   env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": root})
            except subprocess.TimeoutExpired:
                return f"Command timed out after {BASH_TIMEOUT_S} seconds", False
            out = _shown(root, _cut((p.stdout or "") + (p.stderr or ""), tail=True).rstrip("\n"))
            if p.returncode:
                return results["bash_error"].format(output=out, code=p.returncode), False
            return (out + "\n") if out else "(no output)", False
        path = _inside(root, str(args.get("path") or ""))
        if path is None:
            return f"Error: {args.get('path')!r} is outside the repository", False
        if name == "read":
            if not os.path.isfile(path):
                return f"Error: file not found: {args.get('path')}", False
            with open(path, errors="replace") as f:
                lines = f.read().splitlines(keepends=True)
            start = max(1, int(args.get("offset") or 1))
            n = int(args.get("limit") or len(lines))
            return _cut("".join(lines[start - 1:start - 1 + n]), tail=False) or "(empty file)", False
        if name == "write":
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(str(args.get("content") or ""))
            return results["write"].format(path=args.get("path")), True
        if name == "edit":
            if not os.path.isfile(path):
                return f"Error: file not found: {args.get('path')}", False
            with open(path) as f:
                text = f.read()
            edits = args.get("edits") or []
            if isinstance(edits, str):
                edits = json.loads(edits)
            if isinstance(edits, dict):
                edits = [edits]
            for e in edits:
                old = str(e.get("oldText") or "")
                if not old or text.count(old) != 1:
                    return (f"Error: oldText must match exactly one place in {args.get('path')} "
                            f"(found {text.count(old) if old else 0})"), False
            for e in edits:
                text = text.replace(str(e["oldText"]), str(e.get("newText") or ""), 1)
            with open(path, "w") as f:
                f.write(text)
            return results["edit"].format(n=len(edits), path=args.get("path")), True
        return f"Error: unknown tool {name!r}", False
    except Exception as exc:  # noqa: BLE001 - a bad call is the model's mistake, shown to it as pi would
        return f"Error: {type(exc).__name__}: {exc}", False


def _shown(root: str, text: str) -> str:
    """Tool output as the model should see it: the scratch copy's real path shown as ``/app``, and no line that
    shows where the other episodes live (``find / -name x`` would list a sibling's copy, with its edits: one
    try copying another's fix). Tool calls run one at a time, so what a sibling did never shows otherwise."""
    for r in sorted({os.path.realpath(root), root}, key=len, reverse=True):
        text = text.replace(r, CWD)
    if "pi-env-" not in text:
        return text
    lines = text.split("\n")
    kept = [line for line in lines if "pi-env-" not in line]
    return "\n".join(kept + [f"[{len(lines) - len(kept)} line(s) outside the repository left out]"])


def opened(root: str, name: str, args: dict[str, Any]) -> tuple[set[str], list[tuple[str, str]]]:
    """(the repo's files a call looked into or changed, as repo paths; the edits it made, as (path, oldText)).
    A shell command counts every existing file it names (``cat``, ``sed -n``, ``grep pattern file``...)."""
    real = os.path.realpath(root)

    def rel(path: str) -> str | None:
        p = _inside(root, path.strip("`'\",;:()"))
        return os.path.relpath(p, real) if p and os.path.isfile(p) else None

    if name in ("read", "write", "edit"):
        r = rel(str(args.get("path") or ""))
        if not r:
            return set(), []
        edits = args.get("edits") or []
        if isinstance(edits, dict):
            edits = [edits]
        return {r}, [(r, str(e.get("oldText") or "")) for e in edits if isinstance(e, dict)] if name == "edit" else []
    if name == "bash":
        return {r for tok in re.split(r"[\s|;&<>]+", str(args.get("command") or "")) if tok and (r := rel(tok))}, []
    return set(), []


_CALL = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)
_FN = re.compile(r"<function=([\w.-]+)>(.*?)(?:</function>|$)", re.S)
_PARAM = re.compile(r"<parameter=([\w.-]+)>\n?(.*?)\n?</parameter>", re.S)


def parse_calls(text: str) -> list[tuple[str, dict[str, Any]]]:
    """Tool calls in a reply: Qwen3.5's XML form (``<function=bash><parameter=command>``) or JSON
    (``{"name", "arguments"}``) inside ``<tool_call>``."""
    out = []
    for body in _CALL.findall(text):
        fn = _FN.search(body)
        if fn:
            args: dict[str, Any] = {}
            for k, v in _PARAM.findall(fn.group(2)):
                try:
                    args[k] = json.loads(v) if k in ("edits", "offset", "limit", "timeout") else v
                except ValueError:
                    args[k] = v
            out.append((fn.group(1), args))
            continue
        try:
            d = json.loads(body.strip())
            a = d.get("arguments") or {}
            out.append((str(d["name"]), json.loads(a) if isinstance(a, str) else a))
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    return out


# ---------------------------------------------------------------- rewards


def _final(text: str) -> str:
    for t in ("<|im_end|>", "<|endoftext|>"):
        text = text.replace(t, "")
    return text.rsplit("</think>", 1)[-1].strip()


def _f1(named: set[str], gold: set[str]) -> float:
    return _f_beta(named, gold, 1.0)


def _f_beta(named: set[str], gold: set[str], beta: float) -> float:
    hit = len(named & gold)
    if not hit:
        return 0.0
    p, r = hit / len(named), hit / len(gold)
    return (1 + beta**2) * p * r / (beta**2 * p + r)


def _span(code: str, name: str) -> tuple[int, int] | None:
    """The character span of function (or class) ``name`` in ``code``, decorators included."""
    import ast

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    starts = [0]
    for line in code.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == name:
            first = n.lineno - len(n.decorator_list)
            return starts[first - 1], starts[min(n.end_lineno, len(starts) - 1)]
    return None


def _norm(code: str) -> str:
    return "\n".join(line.rstrip() for line in code.strip().splitlines() if line.strip())


def score(ref: dict[str, Any], root: str, reply: str, seen: set[str] | None = None,
          edits: list[tuple[str, str]] | None = None, start: dict[str, str] | None = None) -> tuple[float, str]:
    """The piece's reward from what the episode did: ``seen`` the files it opened, ``edits`` its edits,
    ``start`` the task's files as the episode began (to place an edit in a function)."""
    stage = ref.get("stage")
    tail = "\n".join(_final(reply).splitlines()[-3:])
    if stage == "file":
        real = os.path.realpath(root)
        named = set(seen or ())
        for m in re.finditer(r"[\w./-]+\.\w+", tail):
            p = _inside(root, m.group(0).strip("`'\".,:"))
            if p and os.path.isfile(p):
                named.add(os.path.relpath(p, real))
        named = {n for n in named if not TEST_PATH.search(n)}  # reading the failing test is the start, not the find
        if not named:
            return 0.0, "opened no source file"
        s = _f1(named, set(ref["gold"]))
        return s, (f"found it among {len(named)} opened" if s else f"opened {len(named)}, not the one")
    if stage == "function":
        gold = set(ref["gold"])
        words = set(re.findall(r"[A-Za-z_]\w*", tail.replace(".", " ")))
        if words & gold:
            return 1.0, "named it"
        if _edited_inside(ref.get("path") or "", gold, edits, start):
            return 1.0, "edited inside it"
        return 0.0, "edited elsewhere" if edits else "did not name or edit it"
    if stage == "fix":
        return _fixed(ref, root)
    if stage == "whole":
        # one episode, the task as written; each milestone pays as the model reaches it, the fix the most
        path = ref["path"]
        fixed, why = _fixed(ref, root)
        opened = {n for n in (seen or ()) | {p for p, _ in edits or []} if not TEST_PATH.search(n)}
        # recall weighted (beta 3): reading around to find it costs little, `cat` on every file earns little
        found = 1.0 if fixed else _f_beta(opened, {path}, 3.0)
        # the edit has to replace a line the fix changes: a wrong change elsewhere in the function earns nothing
        inside = fixed > 0 or _edited_bug(path, ref, edits, start)
        r = WHOLE["file"] * found + WHOLE["function"] * inside + WHOLE["fix"] * fixed
        if fixed:
            return r, "fixed"
        return r, ("edited the right function, " + why if inside else
                   "opened the right file, did not edit the function" if found else "never opened the file")
    return 0.0, f"unknown stage {stage!r}"


def _edited_inside(path: str, names: set[str], edits: list[tuple[str, str]] | None,
                   start: dict[str, str] | None) -> bool:
    """Whether an edit of ``path`` replaced text inside one of the functions ``names`` (as the file began)."""
    code = (start or {}).get(path) or ""
    spans = [sp for g in names if code and (sp := _span(code, g))]
    for p, old in edits or []:
        at = code.find(old) if p == path and old else -1
        if at >= 0 and any(a <= at < b for a, b in spans):
            return True
    return False


def _edited_bug(path: str, ref: dict[str, Any], edits: list[tuple[str, str]] | None,
                start: dict[str, str] | None) -> bool:
    """Whether an edit of ``path`` replaced text on a line the fix changes (``ref`` buggy vs clean); inside the
    function when the buggy code cannot be placed in the file as it began."""
    code = (start or {}).get(path) or ""
    buggy, clean = ref.get("buggy") or "", ref.get("clean") or ""
    at = code.find(buggy) if buggy else -1
    if at < 0:
        return _edited_inside(path, {ref["function"].rsplit(".", 1)[-1]}, edits, start)
    import difflib

    lines = buggy.splitlines(keepends=True)
    offs = [at + sum(map(len, lines[:i])) for i in range(len(lines) + 1)]
    spans = []
    for op, i1, i2, _, _ in difflib.SequenceMatcher(None, lines, clean.splitlines(keepends=True)).get_opcodes():
        if op != "equal":  # an insertion marks the line it goes after or before
            spans.append((offs[max(i1 - (i1 == i2), 0)], offs[min(max(i2, i1 + 1), len(lines))]))
    for p, old in edits or []:
        e = code.find(old) if p == path and old else -1
        if e >= 0 and any(e < b and a < e + len(old) for a, b in spans):
            return True
    return False


def _fixed(ref: dict[str, Any], root: str) -> tuple[float, str]:
    p = _inside(root, ref["path"])
    try:
        with open(p or "") as f:
            now = _norm(f.read())
    except OSError:
        return 0.0, "the file is gone"
    buggy, clean = _norm(ref["buggy"]), _norm(ref["clean"])
    if clean in now and buggy not in now:
        return 1.0, "fixed"
    return 0.0, "unchanged" if buggy in now else "changed, but not to the fix"


# ---------------------------------------------------------------- episodes


def ask(stage: str, instruction: str, ref: dict[str, Any], turns: int | None = None) -> str:
    """The user message of a piece's episode: the task as written, what this stage gives away, its budget
    (the last turn is a reply, so ``turns - 1`` tool calls), and that the tests cannot run here."""
    fn = (ref.get("function") or "").rsplit(".", 1)[-1]
    calls = (turns or TURNS.get(stage, 10)) - 1
    return (instruction.strip() + ASK[stage].format(path=ref.get("path") or "", function=fn)
            + NOTE.format(calls=calls))


def start(agent: dict[str, Any], env: dict[str, Any], ref: dict[str, Any], cwd: str = CWD,
          turns: int | None = None) -> list[dict[str, Any]]:
    """An episode's first messages, as pi sends them: its system prompt (with the repo as its cwd) and the task."""
    return [{"role": "system", "content": agent["system"].replace("{cwd}", cwd)},
            {"role": "user", "content": ask(ref["stage"], env["instruction"], ref, turns)}]


def rollouts(items: list[dict[str, Any]], k: int, *, sample: Callable, render: Callable, observe: Callable,
             decode: Callable, repos: Repos, agent: dict[str, Any], s: dict[str, Any], limit: int,
             log: Callable[[str], None] | None = None,
             save: Callable[[list[dict[str, Any]]], None] | None = None) -> list[list[tuple[list[int], list[int], list[int], float]]]:
    """``k`` episodes per item, all advanced together one turn at a time (one sampler call per turn).

    Returns, per item, ``(prompt ids, completion ids, mask, reward)`` per episode: the completion is every
    token after the prompt (the model's turns and pi's results), ``mask`` 1 on the model's own tokens.
    ``render(messages) -> prompt ids``; ``observe(results) -> ids`` of the tool results and the next
    assistant header; ``sample(prompts, n, temperature, max_new)`` as the policy's."""
    max_new, temp = int(s["max_new_tokens"]), float(s["temperature"])
    eps = []
    for i, x in enumerate(items):
        ref = json.loads(x["reference"])
        turns = int(s.get("max_turns") or TURNS.get(ref["stage"], 10))
        for _ in range(k):
            root = repos.episode(x["env"])
            eps.append({"i": i, "ref": ref, "root": root, "p": render(start(agent, x["env"], ref, CWD, turns)),
                        "c": [], "m": [], "reply": "", "changed": False, "done": False, "turns": 0, "calls": 0,
                        "max_turns": turns, "seen": set(), "edits": [], "start": x["env"].get("files") or {},
                        "cut": 0})
    try:
        while True:
            live = [e for e in eps if not e["done"]]
            if not live:
                break
            outs = sample([e["p"] + e["c"] for e in live], 1, temp, max_new)
            for e, o in zip(live, outs):
                toks = o[0]
                e["c"] += toks
                e["m"] += [1] * len(toks)
                e["turns"] += 1
                text = decode(toks)
                calls = parse_calls(text)
                if not calls:
                    e["done"], e["reply"] = True, text
                    continue
                if e["turns"] >= e["max_turns"]:
                    e["done"] = True
                    continue
                res = []
                for name, args in calls:
                    files, edits = opened(e["root"], name, args)
                    out, changed = run_tool(e["root"], name, args, agent["results"])
                    e["changed"] |= changed
                    e["seen"] |= files
                    e["edits"] += edits if changed else []
                    e["calls"] += 1
                    res.append(out)
                ob = observe(res)
                room = limit - len(e["p"]) - len(e["c"]) - max_new
                if len(ob) > room:  # too long for what is left: cut the results to fit, as pi truncates output
                    e["cut"] += 1
                    for _ in range(3):
                        if room < 256:
                            break
                        keep = max(200, int(len("".join(res)) * room / max(1, len(ob)) * 0.9) // max(1, len(res)))
                        res = [r if len(r) <= keep else r[:keep] + "\n\n[Output truncated]" for r in res]
                        ob = observe(res)
                        if len(ob) <= room:
                            break
                    if len(ob) > room:
                        e["done"] = True  # the context is full: the episode ends where it is
                        continue
                e["c"] += ob
                e["m"] += [0] * len(ob)
        out: list[list] = [[] for _ in items]
        for e in eps:
            r, why = score(e["ref"], e["root"], e["reply"], e["seen"], e["edits"], e["start"])
            e["why"], e["r"] = why, r
            out[e["i"]].append((e["p"], e["c"], e["m"], r))
        if save:  # every episode in full: what the model said, what pi answered, how it scored
            save([{"item": e["i"], "stage": e["ref"].get("stage"), "reward": e["r"], "why": e["why"],
                   "turns": e["turns"], "calls": e["calls"], "changed": e["changed"], "opened": sorted(e["seen"]),
                   "cut_results": e["cut"],
                   "prompt": decode(e["p"]), "episode": decode(e["c"])} for e in eps])
        if log:
            turns = sum(e["turns"] for e in eps) / max(1, len(eps))
            calls = sum(e["calls"] for e in eps) / max(1, len(eps))
            log(f"{len(eps)} episodes: {turns:.1f} turns, {calls:.1f} tool calls on average; "
                + ", ".join(f"{w}: {n}" for w, n in _counts(e["why"] for e in eps)))
            # what the model actually did: one passing and two failing episodes, the model's own turns in full
            # (cut long), each tool result as its first lines, so a stuck pattern shows in the job log
            good = [e for e in eps if e["r"] > 0]
            bad = [e for e in eps if e not in good]
            for e in good[:1] + bad[:2]:
                log(transcript(e, decode))
        return out
    finally:
        for e in eps:
            shutil.rmtree(e["root"], ignore_errors=True)


def transcript(e: dict[str, Any], decode: Callable, per_turn: int = 400, result_lines: int = 3) -> str:
    """One episode as text for the job log: its stage and verdict, then each model turn and tool result, cut."""
    parts, cur, own = [], [], None
    for t, m in zip(e["c"], e["m"]):
        if own is not None and m != own:
            parts.append((own, cur))
            cur = []
        own = m
        cur.append(t)
    if cur:
        parts.append((own, cur))
    lines = [f"episode [{e['ref'].get('stage')}] {e['why']} after {e['turns']} turns:"]
    for own, toks in parts:
        text = decode(toks).replace("<|im_end|>", "").strip()
        if own:
            lines.append("  model: " + (text if len(text) <= per_turn else text[:per_turn] + " ...").replace("\n", " | "))
        else:
            body = [x for x in text.splitlines() if x.strip() and not x.startswith("<")][:result_lines]
            lines.append("  pi:    " + " | ".join(body)[:per_turn])
    return "\n".join(lines)


def _counts(xs) -> list[tuple[str, int]]:
    c: dict[str, int] = {}
    for x in xs:
        x = re.sub(r"\[.*\]", "[...]", x)
        c[x] = c.get(x, 0) + 1
    return sorted(c.items(), key=lambda kv: -kv[1])[:4]

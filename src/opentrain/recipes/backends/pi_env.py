"""Repair pieces as short pi episodes, run on the training GPU: no Docker, no pi process, no tests run.

Each ``data.pieces`` row carries an ``env``: which repo snapshot it starts from and the files the task
changes on top of it (the planted bug). An episode copies that repo into a scratch folder and lets the model
work it the way pi would: pi's own system prompt and four tools (read, bash, edit, write, from
``recipes/scaffolds/pi.json``), its result strings, its output limits, turn after turn, until the model
replies without a tool call or runs out of turns or context. The reward is the piece's own goal:

* ``file``: the reply names the file with the bug (F-beta, beta 3, SoRFT's reward), and nothing was changed.
* ``function``: the reply names the function with the bug in that file, and nothing was changed.
* ``fix``: when the episode ends, the buggy code is gone from the file and the clean code is in it.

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
TURNS = {"file": 16, "function": 16, "fix": 10}  # the find steps wander first: 10 turns left most unanswered
BETA = 3.0

ASK = {
    "file": ("\n\nFor now, only find the file that has the bug: do not change any file. You have {calls} tool calls "
             "at most. When you know, reply with its path alone on the last line, without a tool call."),
    "function": ("\n\nThe bug is in `{path}`. For now, only find the function that has it: do not change any "
                 "file. You have {calls} tool calls at most. When you know, reply with the function's name alone on "
                 "the last line, without a tool call."),
    "fix": "\n\nThe bug is in `{function}` in `{path}`. Fix it. You have {calls} tool calls at most.",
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


def _inside(root: str, path: str) -> str | None:
    """``path`` (relative to the repo, or absolute inside it) as a real path, or None when it leaves the repo."""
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
            cmd = str(args.get("command") or "")
            try:
                p = subprocess.run(["bash", "-c", cmd], cwd=root, capture_output=True, text=True,
                                   timeout=min(BASH_TIMEOUT_S, float(args.get("timeout") or BASH_TIMEOUT_S)),
                                   env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": root})
            except subprocess.TimeoutExpired:
                return f"Command timed out after {BASH_TIMEOUT_S} seconds", False
            out = _cut((p.stdout or "") + (p.stderr or ""), tail=True).rstrip("\n")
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


def _f_beta(named: set[str], gold: set[str]) -> float:
    hit = len(named & gold)
    if not hit:
        return 0.0
    p, r = hit / len(named), hit / len(gold)
    return (1 + BETA**2) * p * r / (BETA**2 * p + r)


def _norm(code: str) -> str:
    return "\n".join(line.rstrip() for line in code.strip().splitlines() if line.strip())


def score(ref: dict[str, Any], root: str, reply: str, changed: bool) -> tuple[float, str]:
    stage = ref.get("stage")
    tail = "\n".join(_final(reply).splitlines()[-3:])
    if stage == "file":
        if changed:
            return 0.0, "changed a file while only finding it"
        named, real = set(), os.path.realpath(root)
        for m in re.finditer(r"[\w./-]+\.\w+", tail):
            p = _inside(root, m.group(0).strip("`'\".,:"))
            if p and os.path.isfile(p):
                named.add(os.path.relpath(p, real))
        if not named:
            return 0.0, "named no file of the repo"
        s = _f_beta(named, set(ref["gold"]))
        return s, f"named {sorted(named)}"
    if stage == "function":
        if changed:
            return 0.0, "changed a file while only finding the function"
        words = set(re.findall(r"[A-Za-z_]\w*", tail.replace(".", " ")))
        gold = set(ref["gold"])
        return (1.0, "named it") if words & gold else (0.0, "did not name it")
    if stage == "fix":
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
    return 0.0, f"unknown stage {stage!r}"


# ---------------------------------------------------------------- episodes


def ask(stage: str, instruction: str, ref: dict[str, Any], turns: int | None = None) -> str:
    """The user message of a piece's episode: the task as written, how far to go this time, and its budget
    (the last turn must be the answer, so ``turns - 1`` tool calls)."""
    fn = (ref.get("function") or "").rsplit(".", 1)[-1]
    calls = (turns or TURNS.get(stage, 10)) - 1
    return instruction.strip() + ASK[stage].format(path=ref.get("path") or "", function=fn, calls=calls)


def start(agent: dict[str, Any], env: dict[str, Any], ref: dict[str, Any], cwd: str,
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
            eps.append({"i": i, "ref": ref, "root": root, "p": render(start(agent, x["env"], ref, root, turns)),
                        "c": [], "m": [], "reply": "", "changed": False, "done": False, "turns": 0, "calls": 0,
                        "max_turns": turns})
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
                    out, changed = run_tool(e["root"], name, args, agent["results"])
                    e["changed"] |= changed
                    e["calls"] += 1
                    res.append(out)
                ob = observe(res)
                if len(e["p"]) + len(e["c"]) + len(ob) + max_new > limit:
                    e["done"] = True  # out of context: the episode ends where it is
                    continue
                e["c"] += ob
                e["m"] += [0] * len(ob)
        out: list[list] = [[] for _ in items]
        for e in eps:
            r, why = score(e["ref"], e["root"], e["reply"], e["changed"])
            e["why"], e["r"] = why, r
            out[e["i"]].append((e["p"], e["c"], e["m"], r))
        if save:  # every episode in full: what the model said, what pi answered, how it scored
            save([{"item": e["i"], "stage": e["ref"].get("stage"), "reward": e["r"], "why": e["why"],
                   "turns": e["turns"], "calls": e["calls"], "changed": e["changed"],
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

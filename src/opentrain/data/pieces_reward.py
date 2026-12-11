"""The reward for repair pieces (``opentrain.data.pieces``): find the file, find the function, make the fix.

Shipped to the GPU as a python grader's source, so it uses the standard library only and defines
``reward(prompt, answer, reference) -> (score, reason)``. ``reference`` is the row's JSON answer key:

* ``{"stage": "file", "gold": [paths]}``: the answer names files, one per line. Score: F-beta (beta 3,
  recall weighted, as SoRFT) of the named files against the gold ones. Naming anything the prompt never
  showed scores 0: a guessed path is the habit we are training away.
* ``{"stage": "function", "gold": [names]}``: the same over function names (``Class.method`` matches
  ``method``), each of which must appear in the prompt.
* ``{"stage": "fix", "path", "buggy", "clean"}``: the answer is pi's ``edit`` arguments as JSON,
  ``{"path": ..., "edits": [{"oldText": ..., "newText": ...}]}``. Each ``oldText`` must occur exactly
  once in the buggy code (pi's own rule); the edited code must equal the code before the bug was put
  in, up to trailing spaces. 1 or 0: no partial credit, so a well-formed edit that fixes nothing earns
  nothing.
"""

from __future__ import annotations

import json
import re

BETA = 3.0
THINK_END = "</think>"


def _answer(text: str) -> str:
    text = text.rsplit(THINK_END, 1)[-1] if THINK_END in text else text
    return text.strip()


def _names(text: str) -> list[str]:
    """The names an answer gives: its non-empty lines, with list marks, quotes and backticks taken off.
    A line of prose (spaces inside) is not a name."""
    out = []
    for line in _answer(text).splitlines():
        line = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip().strip("`'\"").strip()
        line = re.sub(r"^(?:answer|file|function)\s*:\s*", "", line, flags=re.I).strip().strip("`'\"").strip()
        if line and " " not in line and line not in out:
            out.append(line)
    return out


def _f_beta(named: set[str], gold: set[str]) -> float:
    hit = len(named & gold)
    if not hit:
        return 0.0
    p, r = hit / len(named), hit / len(gold)
    return (1 + BETA ** 2) * p * r / (BETA ** 2 * p + r)


def _norm(code: str) -> str:
    return "\n".join(line.rstrip() for line in code.strip("\n").splitlines())


def _edit_args(text: str) -> dict | None:
    """The JSON object in the answer: bare, or inside a fenced block."""
    text = _answer(text)
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    raw = m.group(1) if m else text[text.find("{"):text.rfind("}") + 1] if "{" in text else ""
    try:
        args = json.loads(raw)
    except (ValueError, TypeError):
        return None
    return args if isinstance(args, dict) else None


def _fix(answer: str, ref: dict) -> tuple[float, str]:
    args = _edit_args(answer)
    if args is None:
        return 0.0, "no JSON edit in the answer"
    edits = args.get("edits")
    if edits is None and "oldText" in args:  # one edit given flat
        edits = [{"oldText": args.get("oldText"), "newText": args.get("newText")}]
    if not isinstance(edits, list) or not edits:
        return 0.0, "no edits"
    if args.get("path") and str(args["path"]).lstrip("./") != ref["path"].lstrip("./"):
        return 0.0, f"edits {args['path']}, not {ref['path']}"
    code = ref["buggy"]
    for e in edits:
        if not isinstance(e, dict) or not isinstance(e.get("oldText"), str) or not isinstance(e.get("newText"), str):
            return 0.0, "an edit needs oldText and newText strings"
        n = code.count(e["oldText"]) if e["oldText"] else 0
        if n != 1:
            return 0.0, f"oldText found {n} times; it must be found exactly once"
        code = code.replace(e["oldText"], e["newText"], 1)
    return (1.0, "fixed") if _norm(code) == _norm(ref["clean"]) else (0.0, "the edit applies but does not fix the bug")


def _same_json(a: str, b: dict) -> bool:
    try:
        return json.loads(_answer(a)) == b
    except ValueError:
        return False


def reward(prompt: str, answer: str, reference: str | None) -> tuple[float, str]:
    try:
        ref = json.loads(reference or "")
    except ValueError:
        return 0.0, "the row has no answer key"
    if not isinstance(ref, dict):
        return 0.0, "the row has no answer key"
    if _same_json(answer or "", ref):
        # the answer key itself (the grader's controls check that a reference passes): it holds the right files,
        # or the clean code, so writing it out is knowing the answer
        return 1.0, "the answer key"
    stage = ref.get("stage")
    if stage == "fix":
        return _fix(answer or "", ref)
    if stage not in ("file", "function"):
        return 0.0, f"unknown stage {stage!r}"
    named = _names(answer or "")
    if not named:
        return 0.0, "no answer"
    if stage == "function":
        named = [n.rsplit(".", 1)[-1].rstrip("()") for n in named]
        unseen = [n for n in named if not re.search(r"\b(?:def|class)\s+" + re.escape(n) + r"\b", prompt)]
    else:
        unseen = [n for n in named if n not in prompt]
    if unseen:
        return 0.0, f"named something the prompt never showed: {unseen[0]}"
    gold = {g.rsplit(".", 1)[-1] for g in ref.get("gold", [])} if stage == "function" else set(ref.get("gold", []))
    score = _f_beta(set(named), gold)
    return score, f"{len(set(named) & gold)} of {len(gold)} found, {len(named)} named"

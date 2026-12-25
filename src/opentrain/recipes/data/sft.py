"""SFT data: the chosen verified passes as OpenAI chat fine-tuning examples, with tools.

Each example is what the specialist will see when it is served by the direct runtime: the fixed
``SYSTEM_PROMPT``, the task's instruction (from the task store, not from the transcript) as the user
turn, then the recorded assistant tool calls and tool results, ending on the last assistant turn.
``tools`` is the direct runtime's ``TOOLS``. A transcript that called a tool outside ``TOOLS`` (a
frontier run using Glob, say) is left out, not translated, so the model is never trained on tools
it will not have.

The manifest (task ids, task digests, example hashes, file hash) is the run record's data snapshot.
Held-out task ids are refused outright, as defense in depth behind ``sample``'s own check.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from opentrain.data.tasks import HeldoutStore, Store
from opentrain.evals.runtime.direct import SYSTEM_PROMPT, TOOL_NAMES, TOOLS, strip_timing
from opentrain.kernel.plugs import Attempt
from opentrain.kernel.record import Run
from opentrain.kernel.state import write_json


class HeldoutLeak(ValueError):
    """An attempt on a held-out task reached the data builder. Nothing is written."""


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def example(attempt: Attempt, instruction: str) -> tuple[dict[str, Any] | None, str | None]:
    """The training example for one attempt, or None and the reason it cannot be one."""
    msgs = attempt.messages
    if (attempt.settings or {}).get("scaffold") == "pi":  # made by pi itself: already in its own format
        return _pi_example(msgs, instruction)
    first_user = next((i for i, m in enumerate(msgs) if m.get("role") == "user"), None)
    if first_user is None:
        return None, "transcript has no user turn"
    rest = [strip_timing(m) for m in msgs[first_user + 1:]]
    while rest and rest[-1].get("role") != "assistant":
        rest.pop()
    if not rest:
        return None, "transcript has no assistant turn"
    open_calls: set[str] = set()
    for m in rest:
        if m.get("role") == "assistant":
            for call in m.get("tool_calls") or []:
                name = call.get("function", {}).get("name")
                if name not in TOOL_NAMES:
                    return None, f"uses tool {name!r}, which the direct runtime does not have"
                open_calls.add(call.get("id"))
        elif m.get("role") == "tool":
            if m.get("tool_call_id") not in open_calls:
                return None, "a tool result answers no tool call"
        else:
            return None, f"unexpected {m.get('role')!r} turn after the instruction"
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": instruction}, *rest]
    return {"messages": messages, "tools": TOOLS}, None


def examples(attempt: Attempt, instruction: str) -> tuple[list[dict[str, Any]], str | None]:
    """The training examples for one attempt: one, or one per context window when the agent summarised its context on
    the way, so each is a conversation the model was really sent; or none, and the reason."""
    from opentrain.evals.harbor import attempt_context

    state, windows = attempt_context(attempt)
    if state == "unplaced":
        return [], "the agent summarised its context and the record does not say where"
    if not windows:
        ex, why = example(attempt, instruction)
        return ([ex] if ex else []), why
    out = []
    for n, window in enumerate(windows):
        ex, why = _pi_example(window, instruction if n == 0 else None)
        if ex is None and not any(m.get("tool_calls") for m in window):
            continue  # a window with only words in it
        if ex is None:
            return [], why
        out.append(ex)
    return out, None if out else "the attempt made no tool calls"


def _pi_example(msgs: list[dict[str, Any]], instruction: str | None) -> tuple[dict[str, Any] | None, str | None]:
    """``instruction`` None: the first user turn is not the task (a summary of what came before) and stays as sent."""
    from opentrain.recipes.scaffolds import get

    sc = get("pi")
    if not msgs or not any(m.get("tool_calls") for m in msgs):
        return None, "the attempt made no tool calls"
    for m in msgs:
        for c in m.get("tool_calls") or []:
            if c.get("function", {}).get("name") not in sc.tool_names:
                return None, f"uses tool {c.get('function', {}).get('name')!r}, which pi does not have"
    first_user = next((i for i, m in enumerate(msgs) if m.get("role") == "user"), None)
    rest = msgs[first_user + 1:] if first_user is not None else msgs
    first = sc.user(instruction) if instruction is not None or first_user is None else msgs[first_user]
    return {"messages": [{"role": "system", "content": sc.system()}, first, *rest],
            "tools": sc.tools, "scaffold": "pi"}, None


def build_sft(chosen: dict[str, Attempt] | list[Attempt], state: Path, out: Path | None = None, *,
              run: Run | None = None, extra: list[dict[str, Any]] | None = None, scaffold: str | None = None,
              recipe: Any = None) -> dict[str, Any]:
    """Write ``train.jsonl`` (default ``<state>/data/train.jsonl``) and ``manifest.json`` beside it.
    ``chosen``: one attempt per task (``{task_id: attempt}``), or a list of attempts (several per task,
    e.g. the teacher's and the trained model's). ``extra``: more examples (imported traces, public data).
    Every example is written in one ``scaffold``'s format (pi by default), whatever it was made with, so
    the model trains on exactly what the agent it will run in sends it."""
    from opentrain.recipes.scaffolds import DEFAULT, convert, get

    target = scaffold or DEFAULT
    pairs = sorted(chosen.items()) if isinstance(chosen, dict) else [(a.task_id, a) for a in chosen]
    held = HeldoutStore(state)
    leaked = sorted(t for t in {a.task_id for _, a in pairs} | {k for k, _ in pairs} if t in held)
    if leaked:
        raise HeldoutLeak(f"held-out tasks must never become training data: {', '.join(leaked)}")

    store = Store(state)
    out = out or state / "data" / "train.jsonl"
    labelled: list[tuple[str, dict[str, Any]]] = []
    included: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for task_id, att in pairs:
        if att.task_id != task_id:
            skipped.append({"task_id": task_id, "reason": f"attempt is for {att.task_id}"})
            continue
        if att.passed is not True:
            skipped.append({"task_id": task_id, "reason": "not a verified pass"})
            continue
        if task_id not in store:
            skipped.append({"task_id": task_id, "reason": "not in the training task store"})
            continue
        task = store.get(task_id)
        made, why = examples(att, task.instruction)
        if not made:
            skipped.append({"task_id": task_id, "reason": why or "unusable"})
            continue
        try:
            made = [convert(ex, target) for ex in made]
        except ValueError as exc:
            skipped.append({"task_id": task_id, "reason": str(exc)})
            continue
        for ex in made:
            labelled.append(("attempts", ex))
            included.append({"task_id": task_id, "task_digest": task.digest(),
                             "example_sha256": _sha(json.dumps(ex, sort_keys=True))[:16],
                             "model": att.model, "steps": att.steps,
                             "tool_calls": sum(len(m.get("tool_calls") or []) for m in att.messages),
                             "seconds": att.seconds})

    converted = 0
    for ex in extra or []:
        try:
            src = (ex.get("meta") or {}).get("source") or "traces"
            labelled.append((src if src in ("traces", "public") else "traces", convert(ex, target)))
            converted += 1
        except ValueError as exc:
            skipped.append({"task_id": (ex.get("meta") or {}).get("trace", "?"), "reason": str(exc)})
    report = None
    if recipe is not None:
        from opentrain.recipes.data.recipe import apply, sealed_texts, split_id

        held_ids = list(held.ids())
        labelled, report = apply(recipe, labelled, {"sealed_texts": sealed_texts(state),
                                                    "split": {"id": split_id(held_ids), "heldout": len(held_ids)}})
    from opentrain.recipes.data.diagnostics import SESSION_MAX_SHARE, cap_sessions
    from opentrain.recipes.data.diagnostics import report as data_report

    share = (getattr(recipe, "traces", None) or {}).get("max_share", SESSION_MAX_SHARE)
    labelled, capped = cap_sessions(labelled, share)
    diagnostics = data_report([ex for _, ex in labelled])
    diagnostics["session_cap"] = {"max_share": share, "left_out": capped}
    if labelled and diagnostics["invented_endings"] / len(labelled) > .05:
        raise ValueError("more than 5% of training examples have no final reply of their own (OpenTrain wrote one in); import the traces again (`traces import`) and rebuild")
    rows = [json.dumps(ex, sort_keys=True) for _, ex in labelled]
    out.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(r + "\n" for r in rows)
    # All session material shown as context matters for evaluation exclusion, including masked work.
    trace_sources = []
    for _, ex in labelled:
        meta = ex.get("meta") or {}
        if not meta.get("trace"):
            continue
        times = [r.get("at") for r in meta.get("requests", [])]
        times = times or [meta.get("request_at") or meta.get("at")]
        parsed = [datetime.fromisoformat(at) for at in times if at]
        latest = (max(at.replace(tzinfo=UTC) if not at.tzinfo else at.astimezone(UTC) for at in parsed)
                  if parsed and all(times) else None)
        trace_sources.append({"trace": meta["trace"], "repo": meta.get("repo") or "",
                              "latest_at": latest.isoformat() if latest else None})
    out.write_text(body)
    kinds = {(ex.get("meta") or {}).get("kind") for _, ex in labelled}
    from opentrain.recipes.data.recipe import manifest_fields
    manifest = {"format": "openai-chat-tools", "scaffold": target, "file": str(out), "sha256": _sha(body),
                **({"unit": "request"} if "request" in kinds and "session" not in kinds else {}),
                "examples": len(rows), "trace_sources": trace_sources, "diagnostics": diagnostics, "system_prompt_sha256": _sha(get(target).system())[:16], "tasks": included,
                "skipped": skipped, "from_traces": converted,
                **({"recipe": report["recipe"], "recipe_hash": report["recipe_hash"], "recipe_steps": report["steps"],
                    "sources": {s: n for s, n in Counter(src for src, _ in labelled).items()},
                    **manifest_fields(report)} if report else {})}
    write_json(out.with_name("manifest.json"), manifest)
    if run:
        run.add("data", **manifest)
    return manifest

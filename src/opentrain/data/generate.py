"""Synthetic data for any task: a teacher model writes rows, or answers prompts, from instructions the agent writes.

OpenTrain holds no recipe for *what* to generate. Methods change every few months (personas, evolving
instructions, data aimed at the student's failures, answers matched to what the student can learn), and the
agent reads the current ones (``research``) and writes them as instructions. This module is only the engine
every such method needs:

- **rows**: one teacher call per seed (a topic, a persona, a failure, a document chunk, or a few example rows
  drawn from a dataset), each asked to return new rows as JSON; parsed, normalized and added.
- **answers**: the teacher answers the training prompts of a dataset under an instruction (a style, a length, a
  reasoning format), into a new dataset, so several teachers or styles sit side by side and can be compared by
  training on each.

Calls run in parallel and each result lands as it arrives, so a stopped job keeps what it made. Everything
generated goes to training unless asked otherwise: a teacher's rows are not an honest measure of the student.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from typing import Any

DEFAULT_TEMPLATE = (
    "Write {n} new training examples.\n{seed_block}{examples_block}\n"
    "Return only JSON lines, one object per line, each {{\"prompt\": \"...\", \"answer\": \"...\"}} "
    "(or {{\"messages\": [...]}} for a conversation). No commentary."
)
"""Used when the agent gives no template. Its ``{seed_block}`` and ``{examples_block}`` are empty when unused."""

_FIELD = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def fill(template: str, values: dict[str, Any]) -> str:
    """``template`` with each ``{name}`` that ``values`` has replaced; other braces (JSON in the text) stay as they
    are, and ``{{``/``}}`` become single braces."""
    out = _FIELD.sub(lambda m: str(values[m.group(1)]) if m.group(1) in values else m.group(0), template)
    return out.replace("{{", "{").replace("}}", "}")


def render_examples(rows: list[dict[str, Any]], limit_chars: int = 1500) -> str:
    """Rows as the teacher sees them: prompt and answer, each clipped so a long row cannot crowd out the rest."""
    from opentrain.data.datasets import prompt_text, reference_of

    parts = []
    for i, r in enumerate(rows, 1):
        p, a = prompt_text(r)[:limit_chars], (reference_of(r) or "")[:limit_chars]
        parts.append(f"Example {i}\nPrompt: {p}" + (f"\nAnswer: {a}" if a else ""))
    return "\n\n".join(parts)


def seed_values(seed: Any) -> dict[str, Any]:
    """The placeholders one seed fills: ``{seed}`` always, and each key of a dict seed by name."""
    if isinstance(seed, dict):
        return {**{k: (v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)) for k, v in seed.items()},
                "seed": json.dumps(seed, ensure_ascii=False)}
    return {"seed": "" if seed is None else str(seed)}


BUILT_IN = ("n", "i", "examples", "seed", "seed_block", "examples_block")
"""The placeholders ``row_requests`` fills itself in every call; any other ``{name}`` comes from a dict seed."""


def template_fields(template: str | None) -> list[str]:
    """The ``{name}`` placeholders a template names (``{{`` and ``}}`` are literal braces), in order."""
    t = (template or "").replace("{{", "").replace("}}", "")
    return list(dict.fromkeys(_FIELD.findall(t)))


def missing_fields(template: str | None, seeds: list[Any] | None) -> dict[str, Any] | None:
    """What a template names that the seeds do not carry: ``{fields, seeds_lacking, example: {seed, keys,
    missing}}``, or None when every call fills every placeholder. A placeholder with no value would reach the
    teacher as the literal text ``{name}``."""
    own = [f for f in template_fields(template) if f not in BUILT_IN]
    if not own:
        return None
    lacking = []
    for i, seed in enumerate(seeds or [None]):
        keys = list(seed) if isinstance(seed, dict) else []
        if gone := [f for f in own if f not in keys]:
            lacking.append((i, keys, gone))
    if not lacking:
        return None
    i, keys, gone = lacking[0]
    return {"fields": own, "seeds": len(seeds or []), "seeds_lacking": len(lacking),
            "example": {"seed": i + 1, "keys": keys, "missing": gone}}


def row_requests(*, instruction: str, template: str | None, seeds: list[Any] | None, calls: int, per_call: int,
                 examples: list[dict[str, Any]] | None = None, shots: int = 3,
                 rng: random.Random | None = None) -> list[list[dict[str, str]]]:
    """One chat request per call for ``rows`` mode. With seeds, one call per seed (cycled when ``calls`` is more);
    with example rows, each call shows a different few (``shots``), so calls do not all imitate the same ones."""
    rng = rng or random.Random(0)
    n = max(1, int(calls))
    out = []
    for i in range(n):
        seed = seeds[i % len(seeds)] if seeds else None
        vals = seed_values(seed)
        ex = rng.sample(examples, min(shots, len(examples))) if examples else []
        vals.update({
            "n": per_call,
            "i": i + 1,
            "examples": render_examples(ex) if ex else "",
            "seed_block": f"\nFocus: {vals['seed']}\n" if seed is not None else "",
            "examples_block": f"\nExamples of the kind of row wanted (do not copy them):\n\n{render_examples(ex)}\n"
            if ex else "",
        })
        out.append([{"role": "system", "content": instruction},
                    {"role": "user", "content": fill(template or DEFAULT_TEMPLATE, vals)}])
    return out


def answer_requests(rows: list[dict[str, Any]], *, instruction: str | None, system: str | None
                    ) -> list[list[dict[str, str]]]:
    """One request per training row for ``answers`` mode: the row's own conversation, with the instruction on top of
    the system prompt the student will run with, so the teacher answers as the student should."""
    from opentrain.data.datasets import prompt_of

    out = []
    for r in rows:
        convo = [m for m in prompt_of(r) if m["role"] != "system"]
        own = next((m["content"] for m in prompt_of(r) if m["role"] == "system"), None) or system
        head = "\n\n".join(x for x in (
            instruction,
            f"The assistant you are writing for runs with this system prompt:\n{own}" if own and instruction else own,
        ) if x)
        out.append(([{"role": "system", "content": head}] if head else []) + [
            {"role": m["role"], "content": m["content"] if isinstance(m["content"], str) else json.dumps(m["content"])}
            for m in convo])
    return out


def _objects(text: str) -> Iterable[Any]:
    """Every JSON value the teacher returned: a whole array or object, else one per line, else fenced blocks."""
    t = text.strip()
    fenced = re.findall(r"```(?:json|jsonl)?\s*\n(.*?)```", t, re.S)
    for chunk in ([t] + fenced):
        try:
            v = json.loads(chunk)
        except ValueError:
            continue
        yield from (v if isinstance(v, list) else [v])
        return
    found = False
    for chunk in (fenced or [t]):
        for line in chunk.splitlines():
            line = line.strip().rstrip(",")
            if line.startswith("{") and line.endswith("}"):
                try:
                    yield json.loads(line)
                    found = True
                except ValueError:
                    continue
    if not found:
        return


def parse_rows(text: str) -> list[dict[str, Any]]:
    """The rows in a teacher's reply. A row is ``messages``, or a prompt (``prompt``/``input``/``question``/
    ``instruction``) with an optional answer (``answer``/``completion``/``output``/``response``); other keys are
    kept as the row's metadata."""
    rows = []
    for v in _objects(text):
        if not isinstance(v, dict):
            continue
        if isinstance(v.get("messages"), list):
            rows.append({"messages": v["messages"], **{k: x for k, x in v.items() if k != "messages"}})
            continue
        p = next((v[k] for k in ("prompt", "input", "question", "instruction") if isinstance(v.get(k), str)), None)
        if not p or not p.strip():
            continue
        a = next((v[k] for k in ("answer", "completion", "output", "response") if isinstance(v.get(k), str)), None)
        row: dict[str, Any] = {"prompt": p}
        if a is not None and a.strip():
            row["completion"] = a
        extra = {k: x for k, x in v.items() if k not in {"prompt", "input", "question", "instruction", "answer",
                                                         "completion", "output", "response"}}
        if extra:
            row["meta"] = extra
        rows.append(row)
    return rows


def run_parallel(requests: list[Any], call: Callable[[Any], Any], *, parallel: int,
                 on_result: Callable[[int, Any], None], on_error: Callable[[int, Exception], None],
                 check: Callable[[], None] = lambda: None) -> None:
    """``call`` on every request, ``parallel`` at a time, results handed back on this thread as each one finishes.
    ``check`` raises to stop (a cancelled job): what has not started is dropped, what runs finishes and is kept."""
    with ThreadPoolExecutor(max_workers=max(1, int(parallel))) as pool:
        pending: dict[Future, int] = {}
        it = iter(enumerate(requests))
        stopping = False

        def submit_next() -> None:
            try:
                i, req = next(it)
            except StopIteration:
                return
            pending[pool.submit(call, req)] = i

        for _ in range(max(1, int(parallel))):
            submit_next()
        while pending:
            done, _ = wait(list(pending), timeout=1.0, return_when=FIRST_COMPLETED)
            for f in done:
                i = pending.pop(f)
                exc = f.exception()
                if exc is not None:
                    on_error(i, exc if isinstance(exc, Exception) else Exception(str(exc)))
                else:
                    on_result(i, f.result())
                if not stopping:
                    submit_next()
            if not stopping:
                try:
                    check()
                except Exception:
                    stopping = True
                    for f in list(pending):
                        if f.cancel():
                            pending.pop(f)
                    if not pending:
                        raise
        if stopping:
            check()

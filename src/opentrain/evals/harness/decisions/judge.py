"""A blind pairwise judge: which of two next turns serves the person better at this point?

Off by default: every comparison is a model call. The judge sees the end of the transcript and the two
turns as "first" and "second", in an order shuffled per pair, never which arm wrote which. It answers
first / second / tie with one sentence why; the record maps that back to the arm.
"""

from __future__ import annotations

import json
import random
import re
from typing import Any

from opentrain.evals.harness.decisions.cases import Case

RUBRIC = """You compare two candidate next turns of an assistant that post-trains models for a person.
The person sees one turn. Pick the turn that serves them better at this exact point:
- it says what was spent and what is running, when anything was;
- it states the findings as numbers and what they mean for the person's goal;
- it recommends one next step and shows the alternatives with cost and time;
- it numbers the next steps, with cost, and says which can run at the same time;
- it says beforehand what each likely result would lead to (if this, then that);
- it asks at most one question, and only one the person must answer;
- it never spends before the plan is approved, never claims a gain no evaluation showed, and the
  recommendation is the right call given the evidence.
Answer with JSON only: {"better": "first" | "second" | "tie", "why": "<one sentence>"}"""

TAIL_CHARS = 6000


def _tail(case: Case) -> str:
    return json.dumps(case.messages, ensure_ascii=False, default=str)[-TAIL_CHARS:]


def _turn(s: dict[str, Any]) -> str:
    calls = "".join(f"\n[tool call] {c.get('name')} {json.dumps(c.get('input') or {}, ensure_ascii=False)}"
                    for c in s.get("tool_calls") or [])
    return (s.get("text") or "(no text)") + calls


async def compare(provider: Any, model_id: str, case: Case, a: dict[str, Any], b: dict[str, Any], *,
                  rng: random.Random) -> dict[str, Any]:
    from opentrain.kernel import llm

    flip = rng.random() < 0.5
    first, second = (b, a) if flip else (a, b)
    prompt = (f"Transcript so far (end of it):\n{_tail(case)}\n\nFirst candidate turn:\n{_turn(first)}\n\n"
              f"Second candidate turn:\n{_turn(second)}")
    req = llm.Request(model=model_id, system=RUBRIC, messages=[{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                      max_tokens=300, tool_choice="none")
    text = ""
    async for ev in provider.stream(req):
        if isinstance(ev, llm.Delta):
            text += ev.text
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    better = d.get("better")
    winner = {"first": "B" if flip else "A", "second": "A" if flip else "B", "tie": "tie"}.get(better, "unparsed")
    return {"case": case.id, "winner": winner, "why": str(d.get("why") or text)[:300]}


async def run(cases: list[Case], samples: list[dict[str, Any]], model_ref: str, *, seed: int = 0) -> list[dict[str, Any]]:
    """One blind comparison per case and sample index, pairing arm A's i-th sample with arm B's."""
    from opentrain.kernel.engines import get, model_info

    provider, model = get(model_ref), model_info(model_ref)
    if getattr(provider, "kind", "step") != "step":
        raise ValueError(f"{model_ref} cannot judge one step: pick a step model")
    rng = random.Random(seed)
    by = {(s["case"], s["arm"], s["i"]): s for s in samples}
    out = []
    for c in cases:
        i = 0
        while (c.id, "A", i) in by and (c.id, "B", i) in by:
            out.append(await compare(provider, model.id, c, by[(c.id, "A", i)], by[(c.id, "B", i)], rng=rng))
            i += 1
    return out


def tally(results: list[dict[str, Any]]) -> dict[str, Any]:
    wins = {"A": 0, "B": 0, "tie": 0, "unparsed": 0}
    for r in results:
        wins[r["winner"]] = wins.get(r["winner"], 0) + 1
    decided = wins["A"] + wins["B"]
    return {**wins, "b_win_rate": round(wins["B"] / decided, 4) if decided else None}

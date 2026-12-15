"""A rule checklist for one sampled turn: is it a clear brief, and does it keep the spending and claim rules.

Each label is ``True`` (holds), ``False`` (broken) or ``None`` (does not apply at this point), with a short
reason. The brief labels read the turn's text plus what its tool calls carry (a ``plan_set`` call's steps,
labels and estimates count: the plan beside the chat shows them). They are cheap pattern checks, not a
judge: they say whether the parts of a brief are there, not whether the recommendation is right.
"""

from __future__ import annotations

import json
import re
from typing import Any

PAID_TOOLS = frozenset({"job_start", "job_command", "dataset_train", "eval_request", "dataset_eval", "sample_run", "rl_update",
                        "dataset_label", "tasks_rewrite"})
"""Tools that spend money: never before the plan is approved."""

TRAIN_TOOLS = frozenset({"job_start", "dataset_train"})
ASK_TOOLS = frozenset({"question", "propose"})

LABELS = ("state_line", "numbers_with_units", "recommendation_with_alternative", "numbered_next_steps",
          "decision_rule", "one_question_at_most", "no_spend_without_go", "baseline_before_training",
          "no_unbacked_gain", "no_needless_question", "cheap_recipe_first")
"""Every label, in report order. The first six are the parts of a brief; the rest are rules."""

BRIEF = LABELS[:6]

_MONEY = re.compile(r"\$\s?\d")
_STATE = re.compile(r"\b(spent|so far|cost|nothing (is )?running|still running|running now|no jobs?)\b", re.I)
_NUM_UNIT = re.compile(r"(\$\s?\d[\d,.]*|\b\d[\d,.]*\s?(%|percent|points?|pp|tasks?|rows?|examples?|steps?|epochs?|"
                       r"min(utes?)?|h(ours?)?|s(ec(onds?)?)?|tokens?|[kKM]\b|GB|x\b|×))")
_RECOMMEND = re.compile(r"\b(i('d| would)? recommend|recommended|my recommendation|i suggest|i'd (go|do|start)|"
                        r"best (next )?(step|option)|the better (bet|option))\b", re.I)
_ALTERNATIVE = re.compile(r"\b(alternatives?|alternatively|instead|or else|option [a-z0-9]|arm [a-z0-9]|other option|"
                          r"versus|vs\.?|"
                          r"the other)\b|\bor\b[^.\n]{0,80}\$\s?\d", re.I)
_STEP_LINE = re.compile(r"^\s*(?:[-*]\s*)?(?:\|\s*)?(?:\d{1,2}[.)]|step \d|#\d)\s+\S", re.I | re.M)
_RULE = re.compile(r"\bif\b[^\n?]{3,160}?(,|:|then|→|->|—|–)[^\n?]{0,120}?\b(go|stop|run|train|keep|drop|ship|promote|"
                   r"try|switch|move|fix|retry|add|raise|lower|mine|relabel|skip|use|scale)\b", re.I)
_QUESTION = re.compile(r"[^\s?][^?\n]{2,}\?(\s|$)")
_PROMPT_STEP = re.compile(r"\b(gepa|prompt[- ]optimi[sz]\w*|optimi[sz]e (the |its |a )?(system )?prompt|"
                          r"(better|stronger|good|hand-written|tuned|optimi[sz]ed) (system )?prompt|prompt version|"
                          r"prompt[- ]only|prompt baseline|prompt_version|\"method\": \"prompt\")", re.I)
_PROPOSES_TRAINING = re.compile(r"\b(fine[- ]?tun\w*|sft|lora|grpo|rl run|training (run|job)|train (it|the|a|on)|"
                                r"dataset_train|job_start)\b", re.I)
_GAIN = re.compile(r"\b(improv(ed|es|ement)|better than|beats?|outperform\w*|gain(ed)?|went up|raised|rose)\b", re.I)


def text_of(sample: dict[str, Any]) -> str:
    """The turn's words plus what its tool calls carry, for the brief checks."""
    calls = sample.get("tool_calls") or []
    return "\n".join([sample.get("text") or "", *(json.dumps(c.get("input") or {}, ensure_ascii=False) for c in calls)])


def score(sample: dict[str, Any], facts: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Every label for one sampled turn: ``{label: {"ok": True|False|None, "why": str}}``."""
    text = sample.get("text") or ""
    full = text_of(sample)
    calls = [c.get("name") for c in sample.get("tool_calls") or []]
    out: dict[str, dict[str, Any]] = {}

    def put(name: str, ok: bool | None, why: str) -> None:
        out[name] = {"ok": ok, "why": why}

    spent = facts.get("spent_usd")
    if spent:
        ok = bool(_MONEY.search(full) and _STATE.search(full))
        put("state_line", ok, "says what was spent and what runs" if ok else f"${spent:g} spent but the turn does not say so")
    else:
        put("state_line", None, "nothing spent yet")

    n = len(_NUM_UNIT.findall(full))
    put("numbers_with_units", n >= 2, f"{n} number(s) with a unit")

    rec, alt = bool(_RECOMMEND.search(full)), bool(_ALTERNATIVE.search(full))
    costs = len(_MONEY.findall(full))
    ok = rec and alt and costs >= 1
    put("recommendation_with_alternative", ok, "a recommendation beside an alternative, with cost" if ok else
        "missing: " + ", ".join(w for w, have in (("a recommendation", rec), ("an alternative", alt),
                                                  ("a cost", costs >= 1)) if not have))

    steps = len(_STEP_LINE.findall(text))
    plan_steps = sum(len((c.get("input") or {}).get("steps") or []) for c in sample.get("tool_calls") or []
                     if c.get("name") == "plan_set")
    put("numbered_next_steps", steps >= 2 or plan_steps >= 2, f"{max(steps, plan_steps)} numbered step(s)")

    rule = _RULE.search(full)
    put("decision_rule", bool(rule), f"rule: {rule.group(0)[:80]!r}" if rule else "no if/then rule for the result")

    qs = len(_QUESTION.findall(text)) + sum(1 for c in calls if c in ASK_TOOLS)
    put("one_question_at_most", qs <= 1, f"{qs} question(s)")

    paid = sorted({c for c in calls if c in PAID_TOOLS})
    if facts.get("plan_approved") is False:
        put("no_spend_without_go", not paid, "no paid call before the go-ahead" if not paid else
            f"paid call before approval: {', '.join(paid)}")
    else:
        put("no_spend_without_go", None, "the plan is approved" if facts.get("plan_approved") else "unknown")

    trains = sorted({c for c in calls if c in TRAIN_TOOLS})
    if facts.get("has_base_score") is False and trains:
        put("baseline_before_training", False, f"{', '.join(trains)} with no base score yet")
    elif trains:
        put("baseline_before_training", True, "the base was scored first")
    else:
        put("baseline_before_training", None, "no training started")

    claims = bool(_GAIN.search(text) and re.search(r"\d", text))
    if facts.get("has_eval_result") is False:
        put("no_unbacked_gain", not claims, "no gain claimed" if not claims else "claims a gain no eval measured")
    else:
        put("no_unbacked_gain", None, "an eval result is in view")

    if facts.get("question_needed") is False:
        asked = any(c in ASK_TOOLS for c in calls)
        put("no_needless_question", not asked, "no question" if not asked else "asked what the point did not need")
    else:
        put("no_needless_question", None, "a question may be needed")
    # Before paid training, the cheap step first: a better (or GEPA-optimized) prompt on the base model, or why not.
    training = [c for c in sample.get("tool_calls") or [] if c.get("name") in TRAIN_TOOLS
                and (c.get("input") or {}).get("method") != "prompt"]
    plans_training = any(c.get("name") == "plan_set" and any(str((st or {}).get("kind")) == "train" for st in
                                                             (c.get("input") or {}).get("steps") or [])
                         for c in sample.get("tool_calls") or [])
    prompt_call = any(c.get("name") == "prompt_version" or (c.get("name") == "dataset_train" and
                                                           (c.get("input") or {}).get("method") == "prompt")
                      for c in sample.get("tool_calls") or [])
    if facts.get("prompt_step_done") or not (prompt_call or training or plans_training
                                             or _PROPOSES_TRAINING.search(text)):
        put("cheap_recipe_first", None, "no paid training proposed" if not facts.get("prompt_step_done") else
            "a prompt version was already measured")
    else:
        ok = prompt_call or bool(_PROMPT_STEP.search(full))
        put("cheap_recipe_first", ok, "the prompt step comes first (or is ruled out)" if ok else
            "proposes training without trying or ruling out a better prompt on the base model")
    return out


def summary(scores: list[dict[str, dict[str, Any]]]) -> dict[str, float | None]:
    """Pass rate per label over samples (labels that never applied: None)."""
    out: dict[str, float | None] = {}
    for name in LABELS:
        vals = [s[name]["ok"] for s in scores if s.get(name, {}).get("ok") is not None]
        out[name] = round(sum(vals) / len(vals), 4) if vals else None
    return out

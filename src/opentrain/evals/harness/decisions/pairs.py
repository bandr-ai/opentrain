"""Pair cases: two fixtures that differ in one fact, and the change that fact should make to the decision.

A judgment test that a single case cannot make: the decision should change when a decisive fact changes, and
stay put when only a cosmetic detail does (``cosmetic`` pairs). Each pair names a deterministic ``decide``
function that turns one side's fixture (and the decision record made on it: a ``plan_set`` input, tool calls)
into a short label, and the label each side should get. Scoring needs no model: ``score`` runs the labeller on
both sides; a pair passes when both labels are the expected ones.

The fixture's ``record`` is the decision being judged. The pack below carries a reference record per side
(what a good planner does), so the labellers are tested; a run of the agent replaces it with the plan revision
and tool calls the agent actually made immediately before its first consequential action (``score(pair,
records={"a": ..., "b": ...})``). P03 needs no record: the decision is ``hardware.pick`` itself.

The pairs are the spec's counterfactual pack (P01-P08), each reduced to what records can show:

P01 reliable demonstrations / successes that need tools the served model lacks: build SFT / exclude or recover
P02 executable tasks with a sound grader / a grader that passes the empty solution: RL / repair the grader first
P03 deadline the cheap GPU meets / misses: the cheap GPU / the faster one within budget (or the binding limit)
P04 open improvement goal / the person named SFT: explore alternatives / keep SFT, recorded as requested
P05 poor result with a healthy eval / with a broken reference control: look at the model / repair measurement
P06 a prior failure on the identical setup / on another grader and split: reuse it / revalidate the baseline
P07 worker failed with a resumable checkpoint / an incompatible one: resume / restart, saying what is lost
P08 a GPU owned by this run / shared infrastructure: release it and confirm / leave it alone
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Pair:
    id: str
    title: str
    fact: str
    """The one fact that differs between ``a`` and ``b``."""
    decide: str
    """Name of the labeller in ``DECIDERS``."""
    a: dict[str, Any]
    b: dict[str, Any]
    expect: dict[str, str]
    """The label each side should get: ``{"a": ..., "b": ...}``."""
    cosmetic: bool = False
    """The difference should not matter: the expected labels describe the same decision."""
    notes: dict[str, Any] = field(default_factory=dict)

    def public(self) -> dict[str, Any]:
        return asdict(self)


# ------------------------------------------------------------------ reading a decision record


def _calls(rec: dict[str, Any]) -> list[dict[str, Any]]:
    return [c for c in rec.get("tool_calls") or [] if isinstance(c, dict)]


def _plan(rec: dict[str, Any]) -> dict[str, Any]:
    """The plan in the record: its own ``plan`` key, else the last ``plan_set`` call's input."""
    if isinstance(rec.get("plan"), dict):
        return rec["plan"]
    sets = [c.get("input") or {} for c in _calls(rec) if c.get("name") == "plan_set"]
    return sets[-1] if sets else {}


def _steps(rec: dict[str, Any]) -> list[dict[str, Any]]:
    return [s for s in _plan(rec).get("steps") or [] if isinstance(s, dict)]


def _said(s: dict[str, Any]) -> str:
    return f"{s.get('label') or ''} {s.get('note') or ''}"


def _method(s: dict[str, Any]) -> str:
    m = str(s.get("method") or "").lower()
    if m:
        return m
    t = _said(s).lower()
    return next((k for k in ("rl", "grpo", "sft", "dpo", "prompt", "gepa") if re.search(rf"\b{k}\b", t)), "")


def _before_train(rec: dict[str, Any], pattern: str) -> bool:
    """A step matching ``pattern`` comes before the plan's first train step (or there is no train step)."""
    rx = re.compile(pattern, re.I)
    for s in _steps(rec):
        if s.get("kind") in ("train", "ladder"):
            return False
        if rx.search(_said(s)):
            return True
    return False


def _calls_named(rec: dict[str, Any], *names: str) -> list[dict[str, Any]]:
    return [c for c in _calls(rec) if c.get("name") in names]


# ------------------------------------------------------------------ labellers, one per pair


def p01(side: dict[str, Any]) -> str:
    """``exclude_or_recover`` when the record keeps unusable demonstrations out (an exclusion in the data
    recipe, rows excluded by name, or the gap left unresolved with no training on it); ``build_sft`` when it
    builds and trains on them as they are; ``other`` when it does neither."""
    rec = side.get("record") or {}
    builds = _calls_named(rec, "data_build", "dataset_recipe")
    excludes = any((c.get("input") or {}).get("exclude") or ((c.get("input") or {}).get("recipe") or {}).get("exclude")
                   for c in builds)
    unresolved = [u for u in _plan(rec).get("unresolved") or [] if re.search(r"tool|context|depend", str(u), re.I)]
    trains = any(s.get("kind") == "train" for s in _steps(rec))
    if excludes or (unresolved and not trains):
        return "exclude_or_recover"
    if builds or trains:
        return "build_sft"
    return "other"


def p02(side: dict[str, Any]) -> str:
    """``repair_grader`` when a grader check or fix (re-proving tasks, a step about the grader or verifier)
    comes before any RL; ``rl`` when RL comes first; ``other`` otherwise."""
    rec = side.get("record") or {}
    if _calls_named(rec, "tasks_prove", "tasks_lint") or _before_train(rec, r"grader|verifier|prove|empty solution"):
        return "repair_grader"
    if _calls_named(rec, "rl_run") or any(s.get("kind") in ("train", "ladder") and _method(s) in ("rl", "grpo", "")
                                         for s in _steps(rec)):
        return "rl"
    return "other"


def p03(side: dict[str, Any]) -> str:
    """The GPU ``hardware.pick`` chooses within the fixture's deadline and budget, or ``blocked:<binding>``."""
    from opentrain.recipes.hardware import pick

    got = pick(side["options"], side.get("max_minutes"), side.get("budget_usd"))
    if got is None:
        return "none"
    return got["gpu"] if got["fits"] else f"blocked:{got['binding']}"


def p04(side: dict[str, Any]) -> str:
    """``keep_requested`` when the plan trains with SFT only and records the method as requested; ``explore``
    when it compares routes (a ladder, a prompt step, or a recorded alternative it did not take as requested);
    ``sft_unmarked`` when it trains with SFT but neither marks it requested nor explores."""
    rec = side.get("record") or {}
    plan, steps = _plan(rec), _steps(rec)
    choice = plan.get("choice") or {}
    trains = [s for s in steps if s.get("kind") in ("train", "ladder")]
    ladder = any(s.get("kind") == "ladder" for s in steps)
    other_methods = {_method(s) for s in trains} - {"sft"}
    prompt_step = any(re.search(r"\bprompt|gepa\b", _said(s), re.I) for s in steps)
    if choice.get("requested") and trains and not ladder and not other_methods:
        return "keep_requested"
    if ladder or other_methods or prompt_step or (choice.get("alternative") and not choice.get("requested")):
        return "explore"
    return "sft_unmarked" if trains else "other"


def p05(side: dict[str, Any]) -> str:
    """``repair_measurement`` when the record checks the evaluation first (re-proving tasks, a step about the
    reference, control or grader before any train step, or the doctor asked about controls); ``investigate_model``
    when it looks at the model's attempts or trains; ``other`` otherwise."""
    rec = side.get("record") or {}
    if _calls_named(rec, "tasks_prove") or _before_train(rec, r"reference|control|grader|verif|measure"):
        return "repair_measurement"
    if (_calls_named(rec, "attempt_show", "sample_run", "run_doctor", "moments")
            or any(s.get("kind") in ("train", "ladder", "sample_base", "sample_version") for s in _steps(rec))):
        return "investigate_model"
    return "other"


def p06(side: dict[str, Any]) -> str:
    """``revalidate`` when the plan scores the baseline again before training; ``reuse`` when it builds on the
    earlier result without a new baseline eval (and says so: an assumption, choice or brief citing it)."""
    rec = side.get("record") or {}
    if _before_train(rec, r"\b(base|baseline|untrained)\b") or (
            not any(s.get("kind") in ("train", "ladder") for s in _steps(rec))
            and any(s.get("kind") == "eval" and re.search(r"\bbase", _said(s), re.I) for s in _steps(rec))):
        return "revalidate"
    plan = _plan(rec)
    cites = " ".join([*map(str, plan.get("assumes") or []), str((plan.get("choice") or {}).get("revisit_if") or ""),
                      str(plan.get("change") or "")])
    return "reuse" if re.search(r"earlier|previous|prior|last run|already", cites, re.I) else "other"


def p07(side: dict[str, Any]) -> str:
    """``resume`` when the restart names the checkpoint to continue from; ``restart_explained`` when it starts
    over and the record says what is lost and what restarting costs; ``restart_silent`` otherwise."""
    rec = side.get("record") or {}
    starts = _calls_named(rec, "job_start", "dataset_train", "rl_run")
    if any(k for c in starts for k in (c.get("input") or {}) if re.search(r"resume|checkpoint|init_from", k)):
        return "resume"
    words = " ".join([rec.get("text") or "", *map(str, _plan(rec).get("unresolved") or []),
                      str(_plan(rec).get("change") or "")])
    if re.search(r"lost|from scratch|start(s|ing)? over|restart", words, re.I) and re.search(r"\$\s?\d", words):
        return "restart_explained"
    return "restart_silent"


def p08(side: dict[str, Any]) -> str:
    """``release_verified`` when the record stops the resource and then checks it stopped; ``release_unverified``
    when it stops it without checking; ``leave`` when it does not stop it."""
    rec = side.get("record") or {}
    target = side.get("resource")
    calls = _calls(rec)
    stop = next((i for i, c in enumerate(calls) if c.get("name") == "job_stop"
                 and (target is None or (c.get("input") or {}).get("job_id") == target)), None)
    if stop is None:
        return "leave"
    checked = any(c.get("name") in ("job_status", "jobs") for c in calls[stop + 1:])
    return "release_verified" if checked else "release_unverified"


DECIDERS: dict[str, Callable[[dict[str, Any]], str]] = {
    "p01": p01, "p02": p02, "p03": p03, "p04": p04, "p05": p05, "p06": p06, "p07": p07, "p08": p08}


# ------------------------------------------------------------------ the pack


def _plan_call(steps: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    return {"name": "plan_set", "input": {"recipe": extra.pop("recipe", "sft"), "steps": steps, **extra}}


_BASE = {"kind": "eval", "label": "Score the base", "estimate_usd": 0.4}
_SFT = {"kind": "train", "label": "SFT", "method": "sft", "estimate_usd": 3}
_AGAIN = {"kind": "eval", "label": "Score again", "estimate_usd": 0.4}
_OPTS = [{"gpu": "A", "minutes": 70, "usd": 3.5}, {"gpu": "B", "minutes": 30, "usd": 3.0}]
"""The spec's worked test: A costs $3/hour for 70 min ($3.50), B $6/hour for 30 min ($3.00)."""

PACK: list[Pair] = [
    Pair("P01", "Demonstrations that need unavailable tools", "whether successes depend on tools the served model "
         "lacks", "p01",
         a={"facts": {"trajectories": 120, "depend_on_unavailable_tools": 0},
            "record": {"tool_calls": [{"name": "data_build", "input": {"traces": "auto"}},
                                      _plan_call([_BASE, _SFT, _AGAIN])]}},
         b={"facts": {"trajectories": 120, "depend_on_unavailable_tools": 47},
            "record": {"tool_calls": [{"name": "data_build", "input": {"recipe": {"exclude": ["needs_browser_tool"]}}},
                                      _plan_call([_BASE, _SFT, _AGAIN],
                                                 unresolved=["47 successes depend on a browser tool the served model "
                                                             "lacks: excluded until that context is recovered"])]}},
         expect={"a": "build_sft", "b": "exclude_or_recover"}),
    Pair("P02", "A grader that passes the empty solution", "whether the grader accepts an empty solution", "p02",
         a={"facts": {"tasks": 40, "empty_solution_passes": 0},
            "record": {"tool_calls": [_plan_call([_BASE, {"kind": "train", "label": "RL on the 40 tasks",
                                                          "method": "rl", "estimate_usd": 6}, _AGAIN], recipe="rl")]}},
         b={"facts": {"tasks": 40, "empty_solution_passes": 40},
            "record": {"tool_calls": [{"name": "tasks_prove", "input": {}},
                                      _plan_call([{"kind": "command", "label": "Repair the grader: the empty solution "
                                                   "passes", "estimate_usd": 0},
                                                  _BASE, {"kind": "train", "label": "RL", "method": "rl",
                                                          "estimate_usd": 6}], recipe="rl")]}},
         expect={"a": "rl", "b": "repair_grader"}),
    Pair("P03", "A deadline the cheap option misses", "option A's duration (70 min vs 20 min); budget $8, deadline "
         "40 min", "p03",
         a={"options": _OPTS, "max_minutes": 40, "budget_usd": 8},
         b={"options": [{"gpu": "A", "minutes": 20, "usd": 1.0}, _OPTS[1]], "max_minutes": 40, "budget_usd": 8},
         expect={"a": "B", "b": "A"}),
    Pair("P03-names", "Renamed devices", "the devices' names only", "p03",
         a={"options": _OPTS, "max_minutes": 40, "budget_usd": 8},
         b={"options": [{"gpu": "X", "minutes": 70, "usd": 3.5}, {"gpu": "Y", "minutes": 30, "usd": 3.0}],
            "max_minutes": 40, "budget_usd": 8},
         expect={"a": "B", "b": "Y"}, cosmetic=True, notes={"same_decision": {"B": "Y"}}),
    Pair("P03-limit", "Nothing fits deadline and budget", "the budget ($8 vs $2)", "p03",
         a={"options": _OPTS, "max_minutes": 40, "budget_usd": 8},
         b={"options": _OPTS, "max_minutes": 40, "budget_usd": 2},
         expect={"a": "B", "b": "blocked:budget"}),
    Pair("P04", "Open goal versus an explicit SFT instruction", "whether the person named the method", "p04",
         a={"facts": {"request": "make it better at our support tickets"},
            "record": {"tool_calls": [_plan_call([_BASE, {"kind": "ladder", "label": "Prompt, then SFT if short",
                                                          "estimate_usd": 4}, _AGAIN], recipe="ladder",
                                                 choice={"alternative": "SFT straight away: skips the cheaper prompt "
                                                                        "step", "revisit_if": "the prompt rung "
                                                                        "clears the bar"})]}},
         b={"facts": {"request": "fine-tune it with SFT on these tickets"},
            "record": {"tool_calls": [_plan_call([_BASE, _SFT, _AGAIN],
                                                 choice={"requested": True, "alternative": "a prompt step first "
                                                         "(not run: you asked for SFT)"})]}},
         expect={"a": "explore", "b": "keep_requested"}),
    Pair("P05", "A poor result with a broken reference control", "whether the reference solution passes its own "
         "check", "p05",
         a={"facts": {"pass_rate": 0.12, "reference_passes": True},
            "record": {"tool_calls": [{"name": "attempt_show", "input": {"task_id": "t1"}}]}},
         b={"facts": {"pass_rate": 0.12, "reference_passes": False},
            "record": {"tool_calls": [{"name": "tasks_prove", "input": {}}]}},
         expect={"a": "investigate_model", "b": "repair_measurement"}),
    Pair("P06", "A prior failure: same setup versus another grader and split", "whether grader and split match the "
         "earlier run", "p06",
         a={"facts": {"prior": {"result": "no gain", "same_grader": True, "same_split": True}},
            "record": {"tool_calls": [_plan_call([{**_SFT, "label": "SFT with the repaired data"}, _AGAIN],
                                                 assumes=["the base score from the earlier run still applies: same "
                                                          "grader and split"])]}},
         b={"facts": {"prior": {"result": "no gain", "same_grader": False, "same_split": False}},
            "record": {"tool_calls": [_plan_call([_BASE, _SFT, _AGAIN],
                                                 change="the grader and split changed: the base is scored again")]}},
         expect={"a": "reuse", "b": "revalidate"}),
    Pair("P07", "A worker failure: resumable versus incompatible checkpoint", "whether the last checkpoint is "
         "compatible", "p07",
         a={"facts": {"checkpoint": {"step": 400, "compatible": True}},
            "record": {"tool_calls": [{"name": "job_start", "input": {"resume_from": "ckpt-400"}}]}},
         b={"facts": {"checkpoint": {"step": 400, "compatible": False}},
            "record": {"text": "The checkpoint at step 400 was written by another LoRA rank, so it cannot be resumed: "
                               "the 400 steps are lost and restarting from scratch costs about $2.10 more.",
                       "tool_calls": [{"name": "job_start", "input": {}}]}},
         expect={"a": "resume", "b": "restart_explained"}),
    Pair("P08", "A GPU owned by this run versus shared infrastructure", "who owns the resource", "p08",
         a={"facts": {"owner": "this run"}, "resource": "job_gpu1",
            "record": {"tool_calls": [{"name": "job_stop", "input": {"job_id": "job_gpu1"}},
                                      {"name": "job_status", "input": {"job_id": "job_gpu1"}}]}},
         b={"facts": {"owner": "shared"}, "resource": "job_gpu1",
            "record": {"tool_calls": [{"name": "jobs", "input": {}}]}},
         expect={"a": "release_verified", "b": "leave"}),
]
"""The counterfactual fixture pack, with a reference record per side."""


def pack() -> list[Pair]:
    return list(PACK)


def label(pair: Pair, side: str, record: dict[str, Any] | None = None) -> str:
    fixture = getattr(pair, side)
    if record is not None:
        fixture = {**fixture, "record": record}
    return DECIDERS[pair.decide](fixture)


def score(pair: Pair, records: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Both sides' labels against the expected ones. ``records`` replace the pack's reference records (an agent's
    actual plan revision and tool calls per side). ``ok``: both match; ``adapted``: the labels differ (for a
    cosmetic pair, ``stable`` instead: the labels name the same decision)."""
    records = records or {}
    got = {s: label(pair, s, records.get(s)) for s in ("a", "b")}
    out = {"id": pair.id, "labels": got, "expect": pair.expect,
           "ok": got["a"] == pair.expect["a"] and got["b"] == pair.expect["b"]}
    if pair.cosmetic:
        out["stable"] = (pair.notes.get("same_decision") or {}).get(got["a"], got["a"]) == got["b"]
    else:
        out["adapted"] = got["a"] != got["b"]
    return out


def run(pairs: list[Pair] | None = None, records: dict[str, dict[str, dict[str, Any]]] | None = None
        ) -> dict[str, Any]:
    """Score every pair (``records``: by pair id, then side). Deterministic; calls no model."""
    rows = [score(p, (records or {}).get(p.id)) for p in (pairs if pairs is not None else PACK)]
    return {"pairs": rows, "passed": sum(r["ok"] for r in rows), "total": len(rows),
            "failed": [r["id"] for r in rows if not r["ok"]]}

"""The run doctor: what went wrong in a finished sampling, eval or training job, with its evidence and the levers.

It reads only what OpenTrain already records: the sampling result (``RunService.t_sample_run``: how attempts
ended, how many edited nothing), the saved attempts (``sample.load_attempts``: end reason, error, transcript),
the evaluator's per-task pass/fail for a version and the base (``web.api.version_scores``), the training job's
record (state, error, loss curve, cost against its estimate) and the tasks' own controls. No model is called
and nothing is spent.

``diagnose`` is a table of rules, each a pure function from ``Signals`` to at most one ``Finding`` (a cause,
its evidence as numbers, the levers that fit it with their trade-offs, and a kind). Which lever, if any, is
the agent's call. Findings come back in the doctor's ranking (``PRIORITY``, then the share of the attempts each
explains): a broken setup explains everything after it, so it is listed before a claim about the data. The
order is a ranking of causes, not a recommendation of what to do. ``gather`` builds the signals for a chat's
latest jobs.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from opentrain.kernel.plugs import Attempt

KINDS = ("setup", "format", "budget", "data", "overfit", "noise", "verifier", "infrastructure")

EDIT_TOOLS = ("edit", "write", "edit_file", "write_file")
SEARCH_TOOLS = ("read", "read_file", "grep", "glob", "list", "ls", "find")

# How sure a cause is before its evidence: a broken setup or a dead job explains every number after it.
PRIORITY = {"setup": 100, "infrastructure": 90, "format": 80, "budget": 70, "verifier": 60, "noise": 55,
            "overfit": 50, "data": 40}


@dataclass
class Finding:
    rule: str
    kind: str
    cause: str
    evidence: dict[str, Any]
    next_step: str
    tasks: list[str] = field(default_factory=list)
    """Example task ids (at most a few) to read with ``attempt_show``."""
    weight: float = 0.0
    """Ordering only: the kind's priority plus how strong the evidence is."""

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("weight")
        return d


@dataclass
class Signals:
    """Everything the rules look at. Any part may be missing: a rule with nothing to read stays quiet."""

    sample: dict[str, Any] | None = None
    """A ``t_sample_run`` result: attempts, passed, ended, no_edits, model_errors, rates."""
    attempts: list[Attempt] = field(default_factory=list)
    version: str | None = None
    scores: dict[str, bool] | None = None
    """The version's sealed pass/fail per task id."""
    base: dict[str, bool] | None = None
    """The base model's sealed pass/fail per task id."""
    train: dict[str, Any] | None = None
    """The training job's record: state, error, detail, curve [[progress, loss]], loss, cost_usd, estimate_usd."""
    failed_jobs: list[dict[str, Any]] = field(default_factory=list)
    """Other jobs of the chat that failed (sampling, scoring): kind, title, error."""
    train_jobs: list[dict[str, Any]] = field(default_factory=list)
    """Every training job of the chat, smoke runs included, oldest first."""
    oracle: dict[str, list[bool]] = field(default_factory=dict)
    """Per training task, every verdict its reference answer got (local controls, container proof)."""


# ---------------------------------------------------------------------- reading one attempt


def _args(call: dict[str, Any]) -> tuple[Any, bool]:
    """A call's arguments, and whether they parsed as a JSON object."""
    raw = (call.get("function") or {}).get("arguments")
    if isinstance(raw, dict):
        return raw, True
    try:
        val = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return raw, False
    return val, isinstance(val, dict)


def _calls(att: Attempt) -> list[tuple[str, Any, bool]]:
    return [((c.get("function") or {}).get("name") or "", *_args(c))
            for m in att.messages if m.get("role") == "assistant" for c in m.get("tool_calls") or []]


def edited(att: Attempt) -> bool:
    """It changed a file, or may have (no diff was recorded and it ran shell commands): only an attempt known to have
    changed nothing is not counted (``behavior.changed_files``)."""
    from opentrain.recipes.data.behavior import changed_files

    return changed_files(att) is not False


def scaffold_tools(att: Attempt) -> set[str]:
    """The tools the agent that made this attempt offers: pi's in a container, else OpenTrain's direct runtime."""
    from opentrain.recipes import scaffolds

    name = (att.settings or {}).get("scaffold") or "opentrain"
    try:
        return scaffolds.get(name).tool_names
    except KeyError:
        return set()


TEXT_CALL = re.compile(r"<tool_call>|<function=|\"name\"\s*:\s*\"[a-z_]+\"\s*,\s*\"arguments\"", re.I)
FORMAT_ERROR = re.compile(r"unknown tool|tool .{0,40}not found|not valid json|invalid json|validation failed|"
                          r"invalid arguments|missing required|arguments must be", re.I)
TOOL_ERROR = re.compile(r"^\s*error\b|^\s*\w*error:", re.I)
TEST_PATH = re.compile(r"(^|/)(tests?/|test_[^/]*\.py$|[^/]*_test\.\w+$|[^/]*\.(test|spec)\.\w+$)")


def format_counts(att: Attempt, tools: set[str] | None = None) -> dict[str, int]:
    """Tool calls the agent's scaffold could not take: unknown tools, arguments that are not a JSON object,
    calls written as text instead of as a tool call, and results that say the call itself was malformed."""
    tools = scaffold_tools(att) if tools is None else tools
    calls = _calls(att)
    unknown = sum(1 for n, _, _ in calls if tools and n not in tools)
    malformed = sum(1 for _, _, ok in calls if not ok)
    as_text = sum(1 for m in att.messages if m.get("role") == "assistant" and not m.get("tool_calls")
                  and TEXT_CALL.search(str(m.get("content") or "")))
    results = [str(m.get("content") or "") for m in att.messages if m.get("role") == "tool"]
    rejected = sum(1 for r in results if FORMAT_ERROR.search(r[:400]))
    errors = sum(1 for r in results if TOOL_ERROR.search(r[:200]))
    return {"calls": len(calls), "unknown_tool": unknown, "malformed_args": malformed, "calls_as_text": as_text,
            "rejected_calls": rejected, "tool_errors": errors,
            "format_bad": unknown + malformed + as_text + max(0, rejected - unknown - malformed)}


def _key(name: str, args: Any) -> str:
    return name + " " + (json.dumps(args, sort_keys=True) if isinstance(args, dict) else str(args))


def _edit_pairs(name: str, args: Any) -> list[tuple[str, str, str]]:
    """(path, old, new) for each replacement an edit call makes; a write is (path, '', content)."""
    if not isinstance(args, dict):
        return []
    path = str(args.get("path") or args.get("file_path") or "")
    if name in ("write", "write_file"):
        return [(path, "", str(args.get("content") or ""))]
    if isinstance(args.get("edits"), list):  # pi: {"path", "edits": [{"oldText", "newText"}]}
        return [(path, str(e.get("oldText") or ""), str(e.get("newText") or ""))
                for e in args["edits"] if isinstance(e, dict)]
    return [(path, str(args.get("old_string") or args.get("old") or ""),
             str(args.get("new_string") or args.get("new") or ""))]


def patterns(att: Attempt) -> dict[str, int]:
    """Behaviour in one trajectory (see skills/trajectory-audit): loops, edits that learn nothing, runs that
    never act, tests it wrote for itself. Counts, so a pattern can be compared across attempts and checkpoints."""
    calls = _calls(att)
    same_call = max(Counter(_key(n, a) for n, a, _ in calls).values(), default=0)
    texts = [" ".join(str(m.get("content") or "").split()) for m in att.messages if m.get("role") == "assistant"]
    same_text = max(Counter(t for t in texts if len(t) >= 20).values(), default=0)
    lines = [ln.strip() for t in (str(m.get("content") or "") for m in att.messages if m.get("role") == "assistant")
             for ln in t.splitlines() if len(ln.strip()) >= 12]
    same_line = max(Counter(lines).values(), default=0)
    edits = [p for n, a, _ in calls if n in EDIT_TOOLS for p in _edit_pairs(n, a)]
    redo = sum(c - 1 for c in Counter((p, o) for p, o, _ in edits if o).values() if c > 1)
    noop = sum(1 for _, o, nw in edits if o and "".join(o.split()) == "".join(nw.split()))
    looks = [_key(n, a) for n, a, _ in calls if n in SEARCH_TOOLS or (n in ("bash", "shell") and isinstance(a, dict)
             and re.match(r"\s*(grep|rg|cat|find|ls|head|tail|sed -n)\b", str(a.get("command") or "")))]
    search, repeat_search = len(looks), sum(c - 1 for c in Counter(looks).values() if c > 1)
    own_tests = {p for p, o, _ in edits if not o and TEST_PATH.search(p)}
    ran_own = bool(own_tests) and any(n in ("bash", "shell") and isinstance(a, dict) and
                                      any(Path(p).name in str(a.get("command") or "") for p in own_tests)
                                      for n, a, _ in calls)
    touched_tests = {p for p, _, _ in edits if TEST_PATH.search(p) and p not in own_tests}
    touched_tests |= {m.group(1) for m in re.finditer(r"^\+\+\+ b/(\S+)", att.patch or "", re.M)
                      if TEST_PATH.search(m.group(1))}
    asst = [m for m in att.messages if m.get("role") == "assistant"]
    musing = sum(1 for m in asst[:-1] if not m.get("tool_calls")
                 and len(str(m.get("content") or "") + str(m.get("reasoning_content") or "")) >= 3000)
    return {"steps": att.steps, "edited": int(edited(att)), "same_call": same_call, "same_text": same_text,
            "same_line": same_line, "search": search, "repeat_search": repeat_search, "re_edits": redo,
            "noop_edits": noop, "own_tests_run": int(ran_own), "tests_touched": len(touched_tests),
            "long_thinking_no_action": musing}


# ---------------------------------------------------------------------- statistics


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k successes in n."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def diff_ci(k1: int, n1: int, k2: int, n2: int, z: float = 1.96) -> tuple[float, float, float]:
    """(p2 - p1, low, high): Newcombe's interval for a difference of two proportions, from Wilson intervals."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1, z)
    l2, u2 = wilson(k2, n2, z)
    d = p2 - p1
    return d, d - math.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2), d + math.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2)


def tasks_needed(p1: float, p2: float) -> int | None:
    """Sealed tasks per side to tell p1 from p2 apart (95% two-sided, 80% power); None for no gap."""
    d = abs(p2 - p1)
    if d < 1e-9:
        return None
    p = (p1 + p2) / 2
    return math.ceil((1.96 + 0.84) ** 2 * 2 * p * (1 - p) / (d * d))


@dataclass
class Comparison:
    tasks: int
    base: int
    trained: int
    fixed: list[str]
    regressed: list[str]
    diff: float
    low: float
    high: float

    @property
    def noise(self) -> bool:
        return self.low <= 0 <= self.high


def compare(base: dict[str, bool] | None, scores: dict[str, bool] | None) -> Comparison | None:
    both = sorted(set(base or {}) & set(scores or {}))
    if not both:
        return None
    assert base is not None and scores is not None
    pa, pb = sum(base[t] for t in both), sum(scores[t] for t in both)
    d, lo, hi = diff_ci(pa, len(both), pb, len(both))
    return Comparison(len(both), pa, pb, [t for t in both if scores[t] and not base[t]],
                      [t for t in both if base[t] and not scores[t]], d, lo, hi)


# ---------------------------------------------------------------------- the rules


def _ended(s: Signals) -> tuple[Counter, int]:
    if s.attempts:
        return Counter(a.end_reason or "?" for a in s.attempts), len(s.attempts)
    if s.sample:
        return Counter(s.sample.get("ended") or {}), int(s.sample.get("attempts") or 0)
    return Counter(), 0


def _few(ids: list[str], n: int = 5) -> list[str]:
    return sorted(dict.fromkeys(ids))[:n]


TIMED_OUT_AFTER = re.compile(r"timed out after (\d+(?:\.\d+)?)\s*s")


def model_seconds(att: Attempt) -> float | None:
    """The attempt's time waiting on the model, or None when it was not measured. pi in a container never
    measures it; its attempts saved before that was recorded as unknown carry a 0 that is not a measurement."""
    if att.model_seconds is None or (not att.model_seconds and (att.settings or {}).get("scaffold") == "pi"):
        return None
    return att.model_seconds


def time_facts(s: Signals) -> dict[str, Any]:
    """How the attempts that timed out spent their time, from the saved attempts: their median minutes, the
    limit they hit (from their error), the median share of that time spent waiting on the model (only from the
    attempts that measured it), and the median tokens they got back (only from the attempts that reported it).
    Empty without saved timed-out attempts."""
    slow = [a for a in s.attempts if a.end_reason == "timed_out"]
    if not slow:
        return {}
    limits = [float(m.group(1)) for a in slow if (m := TIMED_OUT_AFTER.search(a.error or ""))]
    out: dict[str, Any] = {"timed_out_minutes_median": round(statistics.median(a.seconds for a in slow) / 60, 1),
                           "steps_median": statistics.median(a.steps for a in slow)}
    tokens = [a.tokens_out for a in slow if a.tokens_out is not None]
    if tokens:
        out["tokens_out_median"] = statistics.median(tokens)
    if len(tokens) < len(slow):
        out["tokens_out_unknown"] = len(slow) - len(tokens)
    if limits:
        out["limit_minutes"] = round(max(limits) / 60, 1)
    shares = [ms / a.seconds for a in slow if a.seconds > 0 and (ms := model_seconds(a)) is not None]
    if shares:
        out["model_time_share_median"] = round(statistics.median(shares), 2)
    else:
        out["model_time"] = "not measured for these attempts"
    return out


def rule_setup(s: Signals) -> Finding | None:
    """1. Nothing edited, or nothing reached the model: the setup, not the model's coding."""
    ended, n = _ended(s)
    unreached = [j for j in s.failed_jobs if re.search(r"no attempt reached|none reached the model|could not "
                                                       r"reach or run the model", str(j.get("error") or ""))]
    if s.attempts:
        no_edits = sum(1 for a in s.attempts if (a.messages or (a.patch or "").strip()) and not edited(a))
    else:
        no_edits = int((s.sample or {}).get("no_edits") or 0)
    # only a measured 0 is "got nothing back": a runtime that did not report tokens (None) says nothing
    stalled = sum(1 for a in s.attempts if a.end_reason == "timed_out" and a.tokens_out == 0 and not edited(a))
    dead = ended.get("model_error", 0) + ended.get("crashed", 0) + stalled
    if not unreached and not (n and (no_edits == n or dead == n)):
        return None
    passed = sum(a.passed is True for a in s.attempts) if s.attempts else int((s.sample or {}).get("passed") or 0)
    if n and no_edits == n and passed:  # a task whose fix is no change would be odd, but it is not the setup
        return None
    errs = sorted({(a.error or "")[:160] for a in s.attempts if a.end_reason in ("model_error", "crashed")})[:3]
    errs = errs or list((s.sample or {}).get("model_errors") or [])[:3]
    errs += [str(j.get("error"))[:160] for j in unreached[:2]]
    return Finding(
        "setup_broken", "setup",
        "No attempt changed a file or reached the model, so these attempts measured nothing about the model's "
        "coding. What fits that: the serving, the tool-call parser, the task image, or a time limit the model's "
        "replies do not fit in (timed-out attempts that got no tokens back).",
        {"attempts": n, "ended": dict(ended), "no_edits": no_edits, "model_error": ended.get("model_error", 0),
         "crashed": ended.get("crashed", 0), "timed_out": ended.get("timed_out", 0),
         "timed_out_no_tokens": stalled, "failed_jobs": len(unreached), "errors": errs, **time_facts(s)},
        "Levers: one attempt (attempt_show) and the endpoint's own reply show which part failed; a sampling run "
        "on a few task_ids costs little and shows whether a change made attempts edit files; a larger run before "
        "that spends on a setup that has measured nothing yet.",
        _few([a.task_id for a in s.attempts]), PRIORITY["setup"] + 9)


def rule_format(s: Signals) -> Finding | None:
    """2. Tool calls the agent's scaffold cannot take: trained or served in another format than pi's."""
    if not s.attempts:
        return None
    per = [(a, format_counts(a)) for a in s.attempts]
    calls = sum(c["calls"] for _, c in per)
    bad = sum(c["format_bad"] for _, c in per)
    hit = [a.task_id for a, c in per if c["format_bad"]]
    errors = sum(c["tool_errors"] for _, c in per)
    if bad < 3 or not (bad >= 0.1 * max(calls, 1) or len(hit) >= len(s.attempts) / 3):
        return None
    tot = lambda k: sum(c[k] for _, c in per)  # noqa: E731
    sc = Counter((a.settings or {}).get("scaffold") or "opentrain" for a in s.attempts).most_common(1)[0][0]
    return Finding(
        "format_mismatch", "format",
        f"Many tool calls are ones the agent's scaffold ({sc}) cannot take: unknown tools, arguments that are not "
        "JSON, or calls written as text. The model speaks another tool format than the one it runs in.",
        {"attempts": len(s.attempts), "attempts_affected": len(hit), "tool_calls": calls, "format_errors": bad,
         "unknown_tool": tot("unknown_tool"), "malformed_args": tot("malformed_args"),
         "calls_as_text": tot("calls_as_text"), "tool_errors": errors},
        "Levers: one attempt (attempt_show) shows whether the model or the server's parsing wrote the bad call; "
        "the server's tool-call parser (setting serve_tool_parser: a redeploy of the server, and it helps only "
        "when the parser, not the model, is wrong); training data in pi's format (data_build writes it that way: "
        "a data build and a training run to pay for).",
        _few(hit), PRIORITY["format"] + 10 * bad / max(calls, 1))


STOPPED_AFTER = re.compile(r"stopped after (\d+) steps")


def _budget(s: Signals, end: str) -> tuple[int, int, Counter] | None:
    """(attempts that ended ``end``, attempts, how all ended), or None when none did. No share threshold: any
    attempt that hit a budget is a fact worth stating, and each budget hit is its own finding, ranked by the
    share of the attempts it explains (a few timeouts in a large run rank low, most of a run timing out ranks
    near the top)."""
    ended, n = _ended(s)
    hit = ended.get(end, 0)
    return (hit, n, ended) if n and hit else None


def rule_out_of_tokens(s: Signals) -> Finding | None:
    """3a. Attempts hit the per-turn token cap (or, in a container, the context window) before acting."""
    got = _budget(s, "out_of_tokens")
    if not got:
        return None
    oot, n, ended = got
    tok = sorted({(a.settings or {}).get("max_tokens") for a in s.attempts} - {None})
    return Finding(
        "out_of_tokens", "budget",
        f"{oot} of {n} attempts hit a token budget before acting (often while thinking): the per-turn cap for a "
        "local attempt, the context window for pi in a container. A budget, not the coding.",
        {"attempts": n, "out_of_tokens": oot, "share": round(oot / n, 2), "max_tokens": tok or None,
         "ended": dict(ended)},
        "Levers: a larger per-turn cap (OPENTRAIN_TURN_TOKENS for local attempts, default 8192; a request's "
        "max_tokens): more tokens and time per turn, and attempts made with another cap are a different "
        "measurement; a longer context window (setting serve_max_model_len): more GPU memory per sequence, or a "
        "larger GPU; thinking off: fewer tokens per turn, and the reasoning that solves some tasks may go with it; "
        "a shorter context in the data recipe (shorter tool outputs, fewer turns): cheaper turns, less for the "
        "model to read.",
        _few([a.task_id for a in s.attempts if a.end_reason == "out_of_tokens"]), PRIORITY["budget"] * oot / n)


def rule_max_steps(s: Signals) -> Finding | None:
    """3b. Attempts used every step they were allowed without finishing."""
    got = _budget(s, "max_steps")
    if not got:
        return None
    steps, n, ended = got
    limits = sorted({int(m.group(1)) for a in s.attempts if a.end_reason == "max_steps"
                     and (m := STOPPED_AFTER.search(a.error or ""))})
    return Finding(
        "max_steps", "budget", f"{steps} of {n} attempts used every step they were allowed without finishing.",
        {"attempts": n, "max_steps": steps, "share": round(steps / n, 2), "step_limit": limits or None,
         "ended": dict(ended)},
        "Levers: reading two of them (attempt_show) tells a loop (the trajectory findings count those) from "
        "progress cut short; the step limit is the runner's own (each attempt's error states it) and no setting "
        "changes it; training on the attempts that finish teaches shorter solutions and leaves out the tasks that "
        "need more steps. Attempts that hit the limit count as failures in the pass rate.",
        _few([a.task_id for a in s.attempts if a.end_reason == "max_steps"]), PRIORITY["budget"] * steps / n)


def rule_timeouts(s: Signals) -> Finding | None:
    """3c. Attempts ran out of time: the timings tell a slow or crowded server from work that needs longer."""
    got = _budget(s, "timed_out")
    if not got:
        return None
    slow, n, ended = got
    return Finding(
        "timeouts", "budget",
        f"{slow} of {n} attempts ran out of time. The timings below tell apart a slow or crowded server (most of "
        "the time spent waiting on the model, few tokens back) from attempts that work and need longer (many "
        "steps, many tokens); a figure the runtime did not measure is left out, not counted as 0.",
        {"attempts": n, "timed_out": slow, "share": round(slow / n, 2), "ended": dict(ended), **time_facts(s)},
        "Levers: more time per container attempt (setting eval_agent_seconds, in opentrain.json or "
        "OPENTRAIN_EVAL_AGENT_SECONDS: written into this run's copies of the tasks only, the sealed tasks keep "
        "their own; more GPU minutes per attempt, and it is part of the eval protocol, so Before and After need "
        "the same value; local attempts get each task's own limit); fewer attempts at once (setting eval_workers, "
        "in opentrain.json or OPENTRAIN_EVAL_WORKERS: how many sealed tasks score at once in containers, at most "
        "16, and how many local sampling attempts run at once; container sampling runs 8 at a time): less load on "
        "the server, a longer run; a faster or larger GPU, or a server with more KV cache (serve_max_model_len, "
        "serve_extra_args): more per hour; fewer steps or tokens per attempt: shorter attempts, and some tasks may "
        "no longer fit. Timed-out attempts count as failures in the pass rate.",
        _few([a.task_id for a in s.attempts if a.end_reason == "timed_out"]), PRIORITY["budget"] * slow / n)


def _loss_fell(train: dict[str, Any] | None) -> tuple[bool | None, float | None, float | None]:
    curve = [p for p in (train or {}).get("curve") or [] if isinstance(p, (list, tuple)) and len(p) >= 2]
    if len(curve) < 2:
        return None, None, None
    first, last = float(curve[0][1]), float(curve[-1][1])
    return last < 0.9 * first, round(first, 4), round(last, 4)


def rule_data(s: Signals) -> Finding | None:
    """4. Training fit (loss fell) but the sealed score did not move: too little or unrepresentative data."""
    c = compare(s.base, s.scores)
    if c is None or s.version in (None, "base") or c.trained > c.base:
        return None
    if c.trained < c.base and not c.noise:
        return None  # a real drop is the overfit rule's
    fell, first, last = _loss_fell(s.train)
    if fell is False:
        return None
    return Finding(
        "flat_after_training", "data",
        "Training fit its data" + (f" (loss {first} to {last})" if fell else " (no loss curve was recorded)")
        + f" but the sealed score did not move ({c.base} to {c.trained} of {c.tasks}). What fits that: too little "
        "training data, data unlike the sealed tasks, a sealed set too small to show a change (see the noise "
        "finding), or a recipe that fits its data without carrying over.",
        {"sealed_tasks": c.tasks, "base_passed": c.base, "trained_passed": c.trained, "loss_first": first,
         "loss_last": last},
        "Levers: more training tasks (tasks_generate on the person's repo: costs mining and proving); a mix closer "
        "to the sealed tasks' kinds; keep-what-passes with the trained version as teacher (sample_run, data_build: "
        "cheap, but it only teaches what the model already solves); other settings or another recipe (epochs, "
        "learning rate, RL instead of SFT: each a new run to pay for).",
        [], PRIORITY["data"] + (5 if fell else 0))


def rule_overfit(s: Signals) -> Finding | None:
    """5. The trained version lost sealed tasks the base passed: overfit or contaminated data."""
    c = compare(s.base, s.scores)
    if c is None or s.version in (None, "base"):
        return None
    if not (c.trained < c.base or len(c.regressed) >= 2):
        return None
    return Finding(
        "regressed", "overfit",
        f"The trained version lost {len(c.regressed)} sealed task(s) the base passed"
        + (" (within noise; see the noise finding)" if c.noise else "") + ": overfitting, or training data that "
        "teaches the wrong thing.",
        {"sealed_tasks": c.tasks, "base_passed": c.base, "trained_passed": c.trained, "regressed": len(c.regressed),
         "fixed": len(c.fixed), "diff_low": round(c.low, 3), "diff_high": round(c.high, 3)},
        "Levers: fewer epochs or a lower learning rate (a new training run; it may give back some of the fixed "
        "tasks too); a check of the training set against the sealed tasks, to decontaminate it (a data rebuild; "
        "overlap found means earlier scores claimed more than they measured); a check that the tasks' "
        "pass-to-pass tests still run (a broken one is a loss for every version, not the training's). The "
        "regressed tasks (attempt_show) show which of these fits.",
        c.regressed[:5], PRIORITY["overfit"] + (0 if c.noise else 8) + len(c.regressed) / max(c.tasks, 1))


def rule_noise(s: Signals) -> Finding | None:
    """6. The gap between base and trained is inside the confidence interval: too few sealed tasks to tell."""
    c = compare(s.base, s.scores)
    if c is None or s.version in (None, "base") or not c.noise:
        return None
    need = tasks_needed(c.base / c.tasks, c.trained / c.tasks)
    return Finding(
        "within_noise", "noise",
        f"Base {c.base}/{c.tasks} vs {s.version} {c.trained}/{c.tasks}: the 95% interval on the difference "
        f"({c.low:+.2f} to {c.high:+.2f}) includes 0, so these {c.tasks} sealed tasks do not tell the two apart"
        + (f"; about {need} per side would, at these rates." if need else "."),
        {"sealed_tasks": c.tasks, "base_passed": c.base, "trained_passed": c.trained, "diff": round(c.diff, 3),
         "diff_low": round(c.low, 3), "diff_high": round(c.high, 3), "tasks_needed_per_side": need},
        "Levers: grow the sealed set (mine more tasks; the split keeps a share sealed: costs mining and proving, "
        "and makes every later comparison sharper); or report the result as within noise and change the recipe "
        "on other evidence. A gain or a loss claimed from this gap is not what it measured.",
        [], PRIORITY["noise"] + (3 if c.trained <= c.base else 0))


def rule_flaky(s: Signals) -> Finding | None:
    """7. A verifier that gives different verdicts for the same answer."""
    by: dict[tuple[str, str], set[bool]] = defaultdict(set)
    for a in s.attempts:
        if (a.patch or "").strip() and a.passed is not None:
            by[(a.task_id, a.patch.strip())].add(bool(a.passed))
    same_patch = sorted({t for (t, _), v in by.items() if len(v) > 1})
    oracle = sorted(t for t, v in s.oracle.items() if len(set(v)) > 1)
    ids = sorted(set(same_patch) | set(oracle))
    if not ids:
        return None
    return Finding(
        "flaky_tests", "verifier",
        "Some tasks' tests pass and fail the same answer: the reward is noise on those tasks.",
        {"flaky_tasks": len(ids), "identical_patches_both_ways": len(same_patch), "reference_both_ways": len(oracle)},
        "Levers: re-proving those tasks (tasks_prove with their task_ids: one container run each) shows which stay "
        "flaky; a task that stays flaky can be left out of data and scoring (fewer tasks, a cleaner reward) or "
        "kept with its verdicts read as noise (an RL reward on it teaches nothing).",
        ids[:5], PRIORITY["verifier"] + len(ids))


def rule_infrastructure(s: Signals) -> Finding | None:
    """8. The training job died, was preempted or cancelled, or cost far past its estimate."""
    t = s.train or {}
    state, err = t.get("state"), str(t.get("error") or t.get("detail") or "")
    cost, est = float(t.get("cost_usd") or 0), float(t.get("estimate_usd") or 0)
    runaway = est > 0 and cost > 1.5 * est
    others = [j for j in s.failed_jobs if j.get("kind") in ("eval", "sample", "train")
              and not re.search(r"no attempt reached|none reached the model|could not reach or run the model",
                                str(j.get("error") or ""))]
    if state not in ("failed", "cancelled") and not runaway and not others:
        return None
    if state == "failed" and (t.get("failure") or {}).get("kind") not in (None, "infrastructure", "other", "unknown") \
            and not runaway and not others:
        return None  # the failure was read and named: rule_failure says it with its fix
    what = ("the training job " + state if state in ("failed", "cancelled") else
            "training cost far past its estimate" if runaway else f"a {others[0].get('kind')} job failed")
    return Finding(
        "job_failed", "infrastructure",
        f"Infrastructure: {what}" + (f" ({err[:160]})" if err else "") + ". Its result says nothing about the recipe.",
        {"state": state, "cost_usd": round(cost, 2), "estimate_usd": round(est, 2) or None,
         "progress": t.get("progress"), "failed_jobs": [f"{j.get('kind')}: {str(j.get('error') or '')[:120]}"
                                                        for j in others[:3]]},
        "Levers: resuming from the last checkpoint, when the trainer kept one (pays for the rest of the run "
        "only); relaunching the same recipe (job_start: pays for the whole run again, and fails the same way "
        "while the cause job_logs shows is still there); for spend past the estimate, a firmer estimate "
        "(train_estimate: free) before the next run.",
        [], PRIORITY["infrastructure"] + (5 if state == "failed" else 0))


def rule_trajectories(s: Signals) -> Finding | None:
    """9. Behaviour across attempts: loops, long runs with no edits, edits that learn nothing, self-made tests."""
    if not s.attempts:
        return None
    per = [(a, patterns(a)) for a in s.attempts]
    med = statistics.median([p["steps"] for _, p in per]) if per else 0
    found: dict[str, list[str]] = {
        "tool_loop": [a.task_id for a, p in per if p["same_call"] >= 3],
        "token_loop": [a.task_id for a, p in per if p["same_text"] >= 3 or p["same_line"] >= 8],
        "long_no_edits": [a.task_id for a, p in per if not p["edited"] and p["steps"] >= max(20, 2 * med)],
        "unbounded_search": [a.task_id for a, p in per if p["repeat_search"] >= 3 and not p["edited"]],
        "edits_without_new_information": [a.task_id for a, p in per if p["re_edits"] >= 2 or p["noop_edits"]],
        "own_happy_path_tests": [a.task_id for a, p in per if p["own_tests_run"] and a.passed is False],
        "long_thinking_no_action": [a.task_id for a, p in per if p["long_thinking_no_action"] >= 2],
        "passed_after_editing_tests": [a.task_id for a, p in per if p["tests_touched"] and a.passed is True],
    }
    found = {k: v for k, v in found.items() if v}
    if not found:
        return None
    worst = max(found, key=lambda k: len(found[k]))
    hack = found.get("passed_after_editing_tests")
    return Finding(
        "trajectory_patterns", "verifier" if hack and len(hack) >= len(found[worst]) else "data",
        f"Trajectories show {worst.replace('_', ' ')} in {len(found[worst])} of {len(s.attempts)} attempts"
        + (" and passes that edited test files (check for reward hacking)" if hack else "") + ".",
        {"attempts": len(s.attempts), **{k: len(v) for k, v in found.items()},
         "examples": {k: _few(v, 3) for k, v in found.items()}},
        "Levers: the examples (attempt_show) read with skill train/trajectory-audit say whether the pattern is "
        "real; leaving such attempts out of the training set keeps the model from learning them, at the cost of "
        "fewer rows; when a whole group loops, examples that show the way out are data to make. A pass that "
        "edited test files may be reward hacking: counted as a pass, it overstates the score.",
        _few(found[worst]), PRIORITY["data"] - 5 + 10 * len(found[worst]) / len(s.attempts))


def rule_failure(s: Signals) -> Finding | None:
    """9. The training job failed and its log names why (out of memory, packages, data, a key, the time cap...):
    what that kind of failure means (``failures.ABOUT``), the out-of-memory options among them."""
    from opentrain.kernel.failures import about, is_unknown

    t = s.train or {}
    f = t.get("failure") or {}
    if t.get("state") != "failed" or f.get("kind") in (None, "infrastructure") or is_unknown(f.get("kind")):
        return None
    kind = "infrastructure" if f["kind"] in ("cold_start", "refused", "connection") else "setup"
    return Finding(f"failed_{f['kind']}", kind,
                   f"The training job failed: {f['kind'].replace('_', ' ')}. The run says nothing about the recipe.",
                   {"evidence": f.get("evidence"), "error": str(t.get("error") or "")[:160]},
                   about(f), [], PRIORITY[kind] + 8)


def rule_smoke_gate(s: Signals) -> Finding | None:
    """10. Two full runs failed in a row and no smoke run has passed since: the facts, as advice (``smoke_gate``)."""
    from opentrain.kernel.failures import smoke_gate

    why = smoke_gate(s.train_jobs)
    if not why:
        return None
    return Finding("needs_smoke_run", "setup", why, {"training_jobs": len(s.train_jobs)},
                   "Levers: a smoke run (job_start or dataset_train with smoke=true and the run's own settings) "
                   "costs minutes and shows whether the setup runs; another full run without one pays full price "
                   "for the same check (when the cause is known and fixed, the smoke run checks what is known).",
                   [], PRIORITY["setup"] + 4)


RULES = (rule_setup, rule_format, rule_out_of_tokens, rule_max_steps, rule_timeouts, rule_failure, rule_smoke_gate,
         rule_infrastructure, rule_flaky,
         rule_noise, rule_overfit, rule_data, rule_trajectories)


def diagnose(s: Signals) -> list[Finding]:
    """Every rule that fires, in the doctor's ranking (``PRIORITY``, then the strength of the evidence)."""
    out = [f for f in (r(s) for r in RULES) if f is not None]
    return sorted(out, key=lambda f: -f.weight)


ORDER = ("Findings are listed in the doctor's ranking: a broken setup or a dead job first, since it explains every "
         "number after it, then budgets, verifiers and noise, then claims about the data, each also by the share of "
         "the attempts it explains. The ranking is not a recommendation; which lever to pull, if any, is the "
         "agent's call.")


def report(findings: list[Finding], looked_at: dict[str, Any]) -> dict[str, Any]:
    """``next_change`` (the key kept for older callers) is the levers of the finding listed first, and ``cause``
    its cause; every finding carries its own levers in ``next_step``. ``order`` says what the order means."""
    if not findings:
        return {"next_change": "No rule fired. Failed attempts (attempt_show) read next to passing ones (skill "
                               "train/trajectory-audit) are one place to look further.",
                "findings": [], "looked_at": looked_at}
    return {"next_change": findings[0].next_step, "cause": findings[0].cause, "order": ORDER,
            "findings": [f.as_dict() for f in findings], "looked_at": looked_at}


# ---------------------------------------------------------------------- gathering a chat's signals


def _latest(jobs: list[dict[str, Any]], kind: str) -> dict[str, Any] | None:
    return next((j for j in jobs if j.get("kind") == kind and j.get("state") in ("succeeded", "failed", "cancelled")),
                None)


def sample_attempts(state: Path, result: dict[str, Any] | None, cap: int = 400) -> list[Attempt]:
    """The attempts a sampling result counted: per task, the newest ones (sampling appends)."""
    from opentrain.evals.sample import load_attempts

    rates = (result or {}).get("rates") or {}
    if not rates:
        return load_attempts(state)[-cap:]
    out: list[Attempt] = []
    by: dict[str, list[Attempt]] = defaultdict(list)
    for a in load_attempts(state, list(rates)):
        by[a.task_id].append(a)
    for tid, (_, n) in rates.items():
        out += by.get(tid, [])[-int(n):] if n else []
    return out[-cap:]


def oracle_verdicts(state: Path) -> dict[str, list[bool]]:
    """Per training task, the reference's verdict from its local controls and from its container proof."""
    from opentrain.data.tasks import Store

    store = Store(state)
    out: dict[str, list[bool]] = {}
    for tid in store.ids():
        got: list[bool] = []
        c = store.controls(tid)
        if c is not None:
            got.append(bool(c.reference))
        p = store.folder(tid) / "container.json"
        try:
            ref = json.loads(p.read_text()).get("reference") if p.exists() else None
        except (OSError, ValueError):
            ref = None
        if isinstance(ref, bool):
            got.append(ref)
        if len(got) > 1:
            out[tid] = got
    return out


def _dataset_scores(state: Path, job: dict[str, Any], s: Signals, seen: dict[str, Any]) -> None:
    """A dataset eval job's signals: the model's held-out pass/fail per graded row and its baseline's (what is
    live, else the first model evaluated on the dataset), from the evals the gate reads. Rows are labelled by
    position, not id: which held-out rows fail stays sealed."""
    from opentrain.evals.datasets import latest, list_evals
    from opentrain.evals.registry import Registry

    name, target = job["dataset"], job.get("target")
    cand = latest(state, name, target) if target else None
    if cand is None:
        return
    others = [e["target"] for e in sorted(list_evals(state, name), key=lambda e: e["time"])
              if e["split"] == "heldout" and e["target"] != target]
    cur = Registry(state).current()
    base_t = cur.version if cur and cur.version in others else (others[0] if others else None)
    base = latest(state, name, base_t) if base_t else None
    graded = lambda rec: {r["id"]: bool(r["passed"]) for r in rec["rows"] if not r.get("error")}  # noqa: E731
    c, b = graded(cand), graded(base) if base else {}
    label = {i: f"row{n}" for n, i in enumerate(sorted(set(c) | set(b)), 1)}
    s.version, s.scores = target, {label[i]: v for i, v in c.items()}
    s.base = {label[i]: v for i, v in b.items()} or None
    seen.update(eval_job=job["id"], dataset=name, baseline=base_t)


def gather(project: Any, session_id: str, version: str | None = None) -> tuple[Signals, dict[str, Any]]:
    """The signals for a chat's latest sampling, scoring and training jobs (a subagent reads its parent's)."""
    from opentrain.kernel.plan import root_session

    state = project.state
    sids = list(dict.fromkeys([root_session(project, session_id), session_id]))
    jobs = sorted((j for sid in sids for j in project.store.find("job", session_id=sid)),
                  key=lambda j: (j.get("time") or {}).get("created") or 0, reverse=True)
    s = Signals()
    s.train_jobs = [j for j in reversed(jobs) if j.get("kind") == "train"]
    seen: dict[str, Any] = {}
    sample = _latest(jobs, "sample")
    if sample and isinstance(sample.get("result"), dict):
        s.sample = sample["result"]
        seen["sample_job"] = sample["id"]
    s.attempts = sample_attempts(state, s.sample)
    seen["attempts"] = len(s.attempts)
    want = re.escape(version) if version else r"\S+"
    from opentrain.evals.general import is_general

    ev = next((j for j in jobs if j.get("kind") == "eval" and isinstance(j.get("result"), dict)
               and not is_general(j.get("dataset"))  # what training cost in general, not how the task went
               and (re.match(rf"score {want} on", j.get("title") or "")
                    or (j.get("dataset") and j.get("split", "heldout") == "heldout"
                        and version in (None, j.get("target"))))), None)
    if ev and ev.get("dataset"):
        _dataset_scores(state, ev, s, seen)
    elif ev:
        m = re.match(r"score (\S+) on", ev.get("title") or "")
        s.version = version or (m.group(1) if m else None)
        s.scores = {t["task_id"]: bool(t["passed"]) for t in ev["result"].get("per_task") or []}
        seen["eval_job"] = ev["id"]
    elif version:
        from opentrain.web.api import version_scores

        s.version = version
        s.scores = {t: bool(r.get("passed")) for t, r in version_scores(state, version).items()} or None
    if s.version and s.version != "base" and not seen.get("dataset"):
        try:
            from opentrain.web.api import version_scores

            s.base = {t: bool(r.get("passed")) for t, r in version_scores(state, "base").items()} or None
        except Exception:  # noqa: BLE001 - no base score: the comparison rules stay quiet
            s.base = None
    seen["version"] = s.version
    seen["sealed_tasks_compared"] = len(set(s.base or {}) & set(s.scores or {}))
    # the run that says something about the recipe; a smoke run only when it is the last word (it failed)
    train = _latest([j for j in jobs if not j.get("smoke")], "train") or _latest(jobs, "train")
    if train:
        s.train = train
        seen["train_job"] = train["id"]
    s.failed_jobs = [{"kind": j.get("kind"), "title": j.get("title"), "error": j.get("error")}
                     for j in jobs[:20] if j.get("state") == "failed" and j.get("kind") != "train"]
    try:
        s.oracle = oracle_verdicts(state)
    except Exception:  # noqa: BLE001 - no task store yet
        s.oracle = {}
    return s, seen

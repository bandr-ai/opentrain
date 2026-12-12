"""The run doctor: what went wrong in a finished sampling, eval or training job, and the one change to try next.

It reads only what OpenTrain already records: the sampling result (``RunService.t_sample_run``: how attempts
ended, how many edited nothing), the saved attempts (``sample.load_attempts``: end reason, error, transcript),
the evaluator's per-task pass/fail for a version and the base (``web.api.version_scores``), the training job's
record (state, error, loss curve, cost against its estimate) and the tasks' own controls. No model is called
and nothing is spent.

``diagnose`` is a table of rules, each a pure function from ``Signals`` to at most one ``Finding`` (a cause,
its evidence as numbers, the next step, and a kind). Findings come back most likely cause first: a broken
setup explains everything after it, so it outranks a claim about the data. ``gather`` builds the signals for
a chat's latest jobs.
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
CONFIDENCE = ("high", "medium", "low", "unknown")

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
    alternative: str | None = None
    """The strongest competing explanation for the same evidence: a rule firing is diagnostic evidence, not proof."""
    confidence: str = "unknown"
    """How well the evidence pins the cause: high | medium | low | unknown (``CONFIDENCE``)."""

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
    rl_steps: list[dict[str, Any]] = field(default_factory=list)
    """The latest RL run's rounds (``modal_rl.run``): tasks, flat_tasks (groups with no reward variation),
    flat_all_passed, flat_all_failed, masked, graded, attempts."""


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
    """It changed a file: a diff in the box, or (attempts made in a container keep no diff) an edit or write call."""
    return bool((att.patch or "").strip()) or any(n in EDIT_TOOLS for n, _, _ in _calls(att))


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


def rule_setup(s: Signals) -> Finding | None:
    """1. Nothing edited, or nothing reached the model: the setup, not the model's coding."""
    ended, n = _ended(s)
    unreached = [j for j in s.failed_jobs if re.search(r"no attempt reached|none reached the model|could not "
                                                       r"reach or run the model", str(j.get("error") or ""))]
    if s.attempts:
        no_edits = sum(1 for a in s.attempts if (a.messages or (a.patch or "").strip()) and not edited(a))
    else:
        no_edits = int((s.sample or {}).get("no_edits") or 0)
    dead = ended.get("model_error", 0) + ended.get("crashed", 0)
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
        "No attempt changed a file or reached the model, so nothing about the model's coding was measured: the "
        "serving, the tool-call parser or the task image is broken.",
        {"attempts": n, "no_edits": no_edits, "model_error": ended.get("model_error", 0),
         "crashed": ended.get("crashed", 0), "failed_jobs": len(unreached), "errors": errs},
        "Fix the serving / tool parser / image (read one attempt with attempt_show, curl the endpoint), then re-run "
        "a 3-task smoke test (sample_run with 3 task_ids, n 1). Spend nothing more until it edits files.",
        _few([a.task_id for a in s.attempts]), PRIORITY["setup"] + 9,
        alternative="the task images or the verifier are broken for this batch (one bad image), not the serving",
        confidence="high" if (unreached or (n and dead == n)) else "medium")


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
        "Rebuild the training data in pi's format (data_build writes it that way) and "
        "check the server's tool-call parser matches the model; then re-run the same tasks.",
        _few(hit), PRIORITY["format"] + 10 * bad / max(calls, 1),
        alternative="the scaffold rejects well-formed calls (a tool list or parser bug on OpenTrain's side), not the "
                    "model's format",
        confidence="high" if bad >= 0.3 * max(calls, 1) else "medium")


def rule_budget(s: Signals) -> Finding | None:
    """3. Attempts ran out of tokens (or turns, or time): the per-turn or per-attempt budget."""
    ended, n = _ended(s)
    if not n:
        return None
    oot, steps, slow = ended.get("out_of_tokens", 0), ended.get("max_steps", 0), ended.get("timed_out", 0)
    top = ended.most_common(1)[0][0]
    if oot and (oot >= n / 3 or top == "out_of_tokens"):
        tok = sorted({(a.settings or {}).get("max_tokens") for a in s.attempts} - {None})
        return Finding(
            "out_of_tokens", "budget",
            "Attempts hit the per-turn token cap before acting (often while thinking): the context or turn budget, "
            "not the coding.",
            {"attempts": n, "out_of_tokens": oot, "share": round(oot / n, 2), "max_tokens": tok or None,
             "max_steps": steps},
            "Raise max tokens per turn (OPENTRAIN_TURN_TOKENS / the request's max_tokens) or turn thinking off, and "
            "trim the context in the data recipe (shorter tool outputs, fewer turns); re-run the same tasks.",
            _few([a.task_id for a in s.attempts if a.end_reason == "out_of_tokens"]),
            PRIORITY["budget"] + 10 * oot / n,
            alternative="the model loops or thinks without bound, so a larger cap only costs more (see the trajectory "
                        "findings)",
            confidence="high" if oot >= n / 2 else "medium")
    if steps >= n / 3:
        return Finding(
            "max_steps", "budget", "Attempts used every step they were allowed without finishing.",
            {"attempts": n, "max_steps": steps, "share": round(steps / n, 2)},
            "Read two of them (attempt_show): if they loop, see the trajectory findings; if they make progress, "
            "raise the step limit before training.",
            _few([a.task_id for a in s.attempts if a.end_reason == "max_steps"]), PRIORITY["budget"] + 5 * steps / n,
            alternative="the attempts loop (repeated calls) rather than progress slowly: more steps would not help",
            confidence="medium")
    if slow >= n / 2:  # many at once is the box or the server, rarely the model
        return Finding(
            "timeouts", "infrastructure",
            "Most attempts timed out at once: the serving or the boxes are too slow or too crowded.",
            {"attempts": n, "timed_out": slow, "share": round(slow / n, 2)},
            "Lower concurrency (OPENTRAIN_EVAL_WORKERS) or use a faster GPU, check the server's KV cache, then re-run "
            "the same tasks.", _few([a.task_id for a in s.attempts if a.end_reason == "timed_out"]),
            PRIORITY["infrastructure"] - 10 + 10 * slow / n,
            alternative="the model writes very long answers or loops, so the attempts ran out of time on their own",
            confidence="medium")
    return None


def _loss_fell(train: dict[str, Any] | None) -> tuple[bool | None, float | None, float | None]:
    curve = [p for p in (train or {}).get("curve") or [] if isinstance(p, (list, tuple)) and len(p) == 2]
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
        "Training fit its data" + ("" if fell else " (no loss curve was recorded)") + " but the sealed score did "
        "not move: the training set is too small or not like the sealed tasks.",
        {"sealed_tasks": c.tasks, "base_passed": c.base, "trained_passed": c.trained, "loss_first": first,
         "loss_last": last},
        "More training tasks (tasks_generate on the person's repo), a mix closer to the sealed tasks' kinds, then "
        "keep-what-passes (sample_run with the trained version as teacher, data_build) before training again.",
        [], PRIORITY["data"] + (5 if fell else 0),
        alternative="the update was too weak to change behaviour (learning rate, epochs), or the sealed set is too small "
                    "to show a change; one before/after run cannot tell these apart",
        confidence="low")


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
        "Fewer epochs (or a lower learning rate), decontaminate the training set against the sealed tasks, and check "
        "the tasks' pass-to-pass tests still run; then train and score again.",
        c.regressed[:5], PRIORITY["overfit"] + (0 if c.noise else 8) + len(c.regressed) / max(c.tasks, 1),
        alternative="chance: a few verdicts flip between runs on a small sealed set, or the base's passes were flaky",
        confidence="low" if c.noise else "medium")


def rule_noise(s: Signals) -> Finding | None:
    """6. The gap between base and trained is inside the confidence interval: too few sealed tasks to tell."""
    c = compare(s.base, s.scores)
    if c is None or s.version in (None, "base") or not c.noise:
        return None
    need = tasks_needed(c.base / c.tasks, c.trained / c.tasks)
    return Finding(
        "within_noise", "noise",
        f"Base {c.base}/{c.tasks} vs {s.version} {c.trained}/{c.tasks}: the 95% interval on the difference includes "
        "0, so the sealed set is too small to say either way.",
        {"sealed_tasks": c.tasks, "base_passed": c.base, "trained_passed": c.trained, "diff": round(c.diff, 3),
         "diff_low": round(c.low, 3), "diff_high": round(c.high, 3), "tasks_needed_per_side": need},
        "Too few sealed tasks: grow the sealed set (mine more tasks; the split keeps a share sealed) before claiming "
        "anything; do not research or promote on this gap.",
        [], PRIORITY["noise"] + (3 if c.trained <= c.base else 0),
        alternative="a real but small effect that this many sealed tasks cannot show either way",
        confidence="high")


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
        "Re-prove those tasks (tasks_prove with their task_ids) and drop the ones that stay flaky before building "
        "data or scoring again.", ids[:5], PRIORITY["verifier"] + len(ids),
        alternative="the environment differs between runs (network, clock, a shared box), not the tests themselves",
        confidence="high" if same_patch else "medium")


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
    if state == "failed" and (t.get("failure") or {}).get("kind") not in (None, "infrastructure", "other") \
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
        "Resume from the last checkpoint if the trainer kept one, else relaunch the same recipe (job_start) after "
        "fixing the cause in job_logs; for spend, set a firmer estimate first (train_estimate).",
        [], PRIORITY["infrastructure"] + (5 if state == "failed" else 0),
        alternative="the recipe itself made it fail (memory, data): read the job's log before relaunching it unchanged"
                    if state == "failed" or others else None,
        confidence="high" if (state == "cancelled" or runaway) and not others else "medium")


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
        "Read the examples with attempt_show and audit them (skill train/trajectory-audit); keep such attempts out "
        "of the training set, and when a whole group loops add examples that show the way out.",
        _few(found[worst]), PRIORITY["data"] - 5 + 10 * len(found[worst]) / len(s.attempts),
        alternative="the same pattern in passing attempts is harmless style: compare with the passing ones first",
        confidence="medium" if len(found[worst]) >= len(s.attempts) / 3 else "low")


def rule_failure(s: Signals) -> Finding | None:
    """9. The training job failed and its log names why (out of memory, packages, data, a key, the time cap...):
    the kind's fixed fix, the out-of-memory ladder among them."""
    t = s.train or {}
    f = t.get("failure") or {}
    if t.get("state") != "failed" or f.get("kind") in (None, "infrastructure", "other"):
        return None
    kind = "infrastructure" if f["kind"] in ("cold_start", "refused") else "setup"
    alt, conf = FAILURE_DOUBT.get(f["kind"], ("the matched line may be a symptom of an earlier error: read the first "
                                              "error in the log", "medium"))
    return Finding(f"failed_{f['kind']}", kind,
                   f"The training job failed: {FAILURE_NAMES.get(f['kind'], f['kind'].replace('_', ' '))}. The run "
                   "says nothing about the recipe.",
                   {"evidence": f.get("evidence"), "error": str(t.get("error") or "")[:160]},
                   f["fix"], [], PRIORITY[kind] + 8, alternative=alt, confidence=conf)


FAILURE_NAMES = {"oom_device": "out of GPU memory", "oom_host": "out of the machine's RAM",
                 "oom": "out of memory (which memory is not known)"}
FAILURE_DOUBT: dict[str, tuple[str | None, str]] = {
    "oom_device": ("memory that grows over the steps (a leak, fragmentation, one very long example) rather than the "
                   "configured batch", "high"),
    "oom_host": ("a data loader or a whole dataset held in RAM rather than the model; or the provider's container "
                 "limit, not this machine", "high"),
    "oom": ("GPU memory or the machine's RAM: the log does not say which", "unknown"),
    "refused": (None, "high"),
    "ceiling": (None, "high"),
    "auth": ("a wrong endpoint or model name the service reports as a refusal", "medium"),
}
"""Per failure kind: the competing explanation and how sure the classification is (a matched line, not proof)."""


def rule_smoke_gate(s: Signals) -> Finding | None:
    """10. Two full runs failed in a row and no smoke run has passed since: the next full run is refused."""
    from opentrain.kernel.failures import smoke_gate

    why = smoke_gate(s.train_jobs)
    if not why:
        return None
    return Finding("needs_smoke_run", "setup", why, {"training_jobs": len(s.train_jobs)},
                   "job_start (or dataset_train) with smoke=true and the run's own settings; once it passes, the "
                   "full run.", [], PRIORITY["setup"] + 4, confidence="high")


def rule_rl_flat(s: Signals) -> Finding | None:
    """11. RL groups whose attempts all passed or all failed: a group-relative update gets no signal from them."""
    rounds = [r for r in s.rl_steps if isinstance(r.get("tasks"), int) and isinstance(r.get("flat_tasks"), int)]
    tasks, flat = sum(r["tasks"] for r in rounds), sum(r["flat_tasks"] for r in rounds)
    if not tasks:
        return None
    dead = [r.get("step") for r in rounds if r["tasks"] and r["flat_tasks"] == r["tasks"]]
    if flat < tasks / 2 and not dead:
        return None
    passed = sum(int(r.get("flat_all_passed") or 0) for r in rounds)
    failed = sum(int(r.get("flat_all_failed") or 0) for r in rounds)
    lean = ("which end they were at was not recorded" if not (passed or failed) else
            "mostly every attempt passed: the tasks are too easy for this model" if passed > failed else
            "mostly every attempt failed: the tasks are too hard for this model" if failed > passed else
            "as many groups all passed as all failed")
    nxt = ("Draw rounds from tasks solved some of the time (calibrate, or tasks the base passes 25-75% of attempts): "
           + ("drop the always-solved ones or add harder tasks" if passed > failed else
              "add easier tasks or more attempts per task (k), or teach the format with SFT first" if failed > passed
              else "drop both ends")
           + ". Before that, check the always-failing tasks' tests pass the reference (tasks_prove): a broken "
           "verifier looks the same.")
    return Finding(
        "rl_no_signal", "data",
        f"In {len(rounds)} RL round(s), {flat} of {tasks} task groups had no reward variation ({lean}), so the "
        "update learned nothing from them" + (f"; round(s) {', '.join(map(str, dead))} had no signal at all" if dead
                                              else "") + ".",
        {"rounds": len(rounds), "task_groups": tasks, "flat_groups": flat, "all_passed": passed,
         "all_failed": failed, "rounds_without_signal": dead,
         "masked_attempts": sum(int(r.get("masked") or 0) for r in rounds)},
        nxt, [], PRIORITY["data"] + 6 + 10 * flat / tasks,
        alternative="the verifier always passes or can never pass (a broken test), not the task's difficulty",
        confidence="high" if (passed + failed) and passed != failed else "medium")


RULES = (rule_setup, rule_format, rule_budget, rule_failure, rule_smoke_gate, rule_infrastructure, rule_flaky,
         rule_noise, rule_overfit, rule_data, rule_trajectories, rule_rl_flat)


def diagnose(s: Signals) -> list[Finding]:
    """Every rule that fires, most likely cause first."""
    out = [f for f in (r(s) for r in RULES) if f is not None]
    return sorted(out, key=lambda f: -f.weight)


def report(findings: list[Finding], looked_at: dict[str, Any]) -> dict[str, Any]:
    if not findings:
        return {"next_change": "No rule fired. Read two failed attempts (attempt_show) and run an open-ended "
                               "comparison of passing and failing trajectories (skill train/trajectory-audit).",
                "findings": [], "looked_at": looked_at}
    return {"next_change": findings[0].next_step, "cause": findings[0].cause,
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


def per_task_scores(rows: list[dict[str, Any]] | dict[str, dict[str, Any]]) -> tuple[dict[str, bool], dict[str, Any]]:
    """Pass/fail per task from an evaluator's rows (a ``per_task`` list, or ``version_scores``' dict by task).

    Ungraded rows (``graded`` false, or no verdict) are left out of pass/fail and counted on their own: an attempt
    that never reached a verdict about the model is not a fail. A task with several attempts is one task: its pass
    rate over its graded attempts, and it counts as passed when at least half of them passed (never the last row
    alone). Returns (scores, counts): attempts and tasks are counted separately."""
    items = ([{"task_id": t, **(r if isinstance(r, dict) else {"passed": r})} for t, r in rows.items()]
             if isinstance(rows, dict) else list(rows or []))
    by: dict[str, list[bool]] = defaultdict(list)
    ungraded: Counter = Counter()
    for r in items:
        tid = r.get("task_id")
        if tid is None:
            continue
        if r.get("graded", True) is False or r.get("passed") is None:
            ungraded[tid] += 1
        else:
            by[tid].append(bool(r["passed"]))
    rates = {t: sum(v) / len(v) for t, v in by.items()}
    attempts = sum(len(v) for v in by.values())
    counts = {"attempts": attempts + sum(ungraded.values()), "graded_attempts": attempts,
              "ungraded_attempts": sum(ungraded.values()), "tasks": len(set(by) | set(ungraded)),
              "graded_tasks": len(by), "ungraded_tasks": len(set(ungraded) - set(by))}
    if attempts > len(by):  # repeated attempts: say so, with each task's rate
        counts["pass_rates"] = {t: round(v, 4) for t, v in sorted(rates.items())}
    return {t: v >= 0.5 for t, v in rates.items()}, counts


def _created(j: dict[str, Any]) -> float:
    return float((j.get("time") or {}).get("created") or 0)


def _lineage(j: dict[str, Any]) -> tuple[Any, ...]:
    """What a retry shares with the job it retries: its plan step when it has one, else its kind and title."""
    if j.get("plan_id") and j.get("plan_step_id"):
        return ("step", j["plan_id"], j["plan_step_id"])
    return ("job", j.get("kind"), j.get("title"))


def live_failures(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Failed jobs not superseded: a later job of the same lineage (plan step, else kind and title) succeeded."""
    ok: dict[tuple[Any, ...], float] = {}
    for j in jobs:
        if j.get("state") == "succeeded":
            k = _lineage(j)
            ok[k] = max(ok.get(k, 0.0), _created(j))
    return [j for j in jobs if j.get("state") == "failed" and ok.get(_lineage(j), -1.0) <= _created(j)]


SCORE_TITLE = re.compile(r"score (\S+) on")


def _eval_target(j: dict[str, Any]) -> str | None:
    """The model an eval job scored, from its record's own fields (never its title)."""
    res = j.get("result") if isinstance(j.get("result"), dict) else {}
    return j.get("target") or j.get("version") or res.get("version") or res.get("model") or None


def pick_eval(jobs: list[dict[str, Any]], version: str | None = None, eval_job: str | None = None,
              ) -> tuple[dict[str, Any] | None, str]:
    """The eval job to read, and how it was chosen: by id, then by the model its record names (``target`` /
    ``version``), and only then by its title ("score v3 on held-out"), the last resort. ``jobs``: newest first."""
    usable = [j for j in jobs if j.get("kind") == "eval" and isinstance(j.get("result"), dict)
              and (j["result"].get("per_task") is not None
                   or (j.get("dataset") and j.get("split", "heldout") == "heldout"))]
    if eval_job:
        return next((j for j in usable if j.get("id") == eval_job), None), "id"
    if version:
        hit = next((j for j in usable if _eval_target(j) == version), None)
        if hit:
            return hit, "metadata"
        want = re.compile(rf"score {re.escape(version)} on")
        return next((j for j in usable if not _eval_target(j) and want.match(j.get("title") or "")), None), "title"
    hit = next((j for j in usable if _eval_target(j) or SCORE_TITLE.match(j.get("title") or "")), None)
    return hit, ("metadata" if hit and _eval_target(hit) else "title")


def _rl_steps(jobs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str | None]:
    """The newest RL run's rounds: its result's ``steps`` (``modal_rl.run``), or ``rl_steps`` noted while it ran."""
    for j in jobs:
        res = j.get("result") if isinstance(j.get("result"), dict) else {}
        steps = res.get("steps") if isinstance(res.get("steps"), list) else j.get("rl_steps")
        if isinstance(steps, list) and any(isinstance(r, dict) and "flat_tasks" in r for r in steps):
            return [r for r in steps if isinstance(r, dict)], j.get("id")
    return [], None


def gather(project: Any, session_id: str, version: str | None = None,
           eval_job: str | None = None) -> tuple[Signals, dict[str, Any]]:
    """The signals for a chat's latest sampling, scoring and training jobs (a subagent reads its parent's).
    ``eval_job``: read that eval job's scores (else it is picked by the model its record names, see ``pick_eval``)."""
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
    ev, how = pick_eval(jobs, version, eval_job)
    if ev:
        seen["eval_picked_by"] = how
    if ev and ev.get("dataset"):
        _dataset_scores(state, ev, s, seen)
    elif ev:
        m = SCORE_TITLE.match(ev.get("title") or "")
        s.version = version or _eval_target(ev) or (m.group(1) if m else None)
        s.scores, counts = per_task_scores(ev["result"].get("per_task") or [])
        s.scores = s.scores or None
        seen["eval_job"] = ev["id"]
        seen["eval_counts"] = counts
    elif version:
        from opentrain.web.api import version_scores

        s.version = version
        s.scores, counts = per_task_scores(version_scores(state, version))
        s.scores = s.scores or None
        seen["eval_counts"] = counts
    if s.version and s.version != "base" and not seen.get("dataset"):
        try:
            from opentrain.web.api import version_scores

            s.base, counts = per_task_scores(version_scores(state, "base"))
            s.base = s.base or None
            seen["base_counts"] = counts
        except Exception:  # noqa: BLE001 - no base score: the comparison rules stay quiet
            s.base = None
    seen["version"] = s.version
    seen["sealed_tasks_compared"] = len(set(s.base or {}) & set(s.scores or {}))
    # the run that says something about the recipe; a smoke run only when it is the last word (it failed)
    train = _latest([j for j in jobs if not j.get("smoke")], "train") or _latest(jobs, "train")
    if train:
        s.train = train
        seen["train_job"] = train["id"]
    # a failure a later retry of the same step (or the same job) got past says nothing about now
    live = live_failures(jobs)
    s.failed_jobs = [{"kind": j.get("kind"), "title": j.get("title"), "error": j.get("error")}
                     for j in live if j in jobs[:20] and j.get("kind") != "train"]
    superseded = sum(1 for j in jobs[:20] if j.get("state") == "failed" and j not in live)
    if superseded:
        seen["superseded_failures"] = superseded
    s.rl_steps, rl_job = _rl_steps([j for j in jobs if j.get("kind") == "train"])
    if rl_job:
        seen["rl_job"] = rl_job
    try:
        s.oracle = oracle_verdicts(state)
    except Exception:  # noqa: BLE001 - no task store yet
        s.oracle = {}
    return s, seen

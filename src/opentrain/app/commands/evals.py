"""``opentrain evals decisions``: does a change to the agent's prompt make it act better at decision points?

Cuts cases (from a project's chats, read-only, or the seed set), samples the agent's next turn under arm A
and arm B, scores every sample with the rule checklist (and, opt-in, a blind judge), and says pass /
no-change / inconclusive / regression. ``--dry-run`` prints the plan and its cost and calls nothing.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

AGENT_PROVIDERS = ("claude-code", "codex")
"""Providers that run their own loop: they cannot be asked for one step."""
STEP_MODEL = "anthropic/claude-sonnet-5-5"
"""What the dry run prices instead when the default model is an agent provider."""


def add(sub: Any) -> None:
    ev = sub.add_parser("evals", help="evaluate OpenTrain itself (decision evals, tool errors)")
    evs = ev.add_subparsers(dest="evals_cmd", required=True)
    d = evs.add_parser("decisions", help="compare two versions of the agent's prompt at real decision points")
    d.add_argument("--cases", default="seed", help="'seed', a folder of case files, or a project directory "
                                                   "(its chats, read-only). Default: seed")
    d.add_argument("--a", default="git:origin/main", help="arm A: current, git:<ref>[:<path>] or a prompt file")
    d.add_argument("--b", default="current", help="arm B: as --a. The same as --a runs an A/A calibration")
    d.add_argument("--samples", type=int, default=10, help="samples per case and arm (default 10)")
    d.add_argument("--model", default=None, help="provider/model for sampling (and judging); default: OpenTrain's")
    d.add_argument("--limit", type=int, default=None, help="at most this many cases")
    d.add_argument("--judge", action="store_true", help="also run the blind pairwise judge (more model calls)")
    d.add_argument("--concurrency", type=int, default=4)
    d.add_argument("--out", default=None, help="where results go (default ./decision-evals/<time>)")
    d.add_argument("--export-cases", default=None, metavar="DIR", help="write the cases as JSON and stop")
    d.add_argument("--dry-run", action="store_true", help="print the plan and its cost; call nothing")
    d.add_argument("--yes", action="store_true", help="run without asking, even when it costs money")
    d.set_defaults(fn=cmd_decisions)
    t = evs.add_parser("tool-errors", help="which tool calls fail and how: where a tool's description needs work")
    t.add_argument("--project", default=".", help="the project directory (read-only). Default: here")
    t.add_argument("--top", type=int, default=20, help="show this many groups (default 20)")
    t.add_argument("--json", action="store_true", help="print the groups as JSON")
    t.set_defaults(fn=cmd_tool_errors)


def cmd_tool_errors(a: argparse.Namespace) -> int:
    from dataclasses import asdict

    from opentrain.evals.harness import tool_errors
    from opentrain.evals.harness.readonly import ReadOnlyStore

    db = ReadOnlyStore.db_of(Path(a.project).expanduser())
    if not db.is_file():
        print(f"no OpenTrain project at {Path(a.project).expanduser()}", file=sys.stderr)
        return 2
    groups = tool_errors.from_project(Path(a.project).expanduser())
    if a.json:
        print(json.dumps([{**asdict(g), "prefixes": dict(g.prefixes)} for g in groups[: a.top]], indent=1))
    else:
        print(tool_errors.report(groups, a.top))
    return 0


def cmd_decisions(a: argparse.Namespace) -> int:
    from opentrain.evals.harness.decisions import cases as cases_mod
    from opentrain.evals.harness.decisions import run as run_mod
    from opentrain.kernel.engines import default_model

    try:
        cases = cases_mod.resolve(a.cases)
    except (FileNotFoundError, OSError) as exc:
        print(f"cases: {exc}", file=sys.stderr)
        return 2
    if a.limit:
        cases = cases[: a.limit]
    kinds: dict[str, int] = {}
    for c in cases:
        kinds[c.kind] = kinds.get(c.kind, 0) + 1
    print(f"{len(cases)} case(s): " + ", ".join(f"{v} {k}" for k, v in sorted(kinds.items())))
    if a.export_cases:
        cases_mod.save(cases, Path(a.export_cases))
        print(f"wrote {len(cases)} case file(s) to {a.export_cases}")
        return 0
    if not cases:
        print("no cases to run", file=sys.stderr)
        return 2
    try:
        arms = [run_mod.resolve_arm(a.a, "A"), run_mod.resolve_arm(a.b, "B")]
    except ValueError as exc:
        print(f"arm: {exc}", file=sys.stderr)
        return 2
    model = a.model or default_model()
    est = run_mod.estimate(cases, arms, a.samples, model, judge=a.judge)
    aa = arms[0].prompt == arms[1].prompt
    print(f"arms: A = {arms[0].source}, B = {arms[1].source}" + ("  (identical: A/A calibration)" if aa else ""))
    print(f"model: {model}  ·  {est['requests']} requests  ·  ~{est['tokens_in']:,} tokens in, "
          f"~{est['tokens_out']:,} out  ·  " + (f"~${est['usd']:.2f}" if est["priced"] else "no price on record"))
    if model.split("/", 1)[0] in AGENT_PROVIDERS:
        alt = run_mod.estimate(cases, arms, a.samples, STEP_MODEL, judge=a.judge)
        print(f"{model} runs its own agent loop and cannot answer one step. With --model {STEP_MODEL}: "
              f"~${alt['usd']:.2f}")
        if not a.dry_run:
            return 2
    if a.dry_run:
        return 0
    if est["priced"] and est["usd"] > 0 and not a.yes:
        if not sys.stdin.isatty():
            print("this costs money: run again with --yes", file=sys.stderr)
            return 1
        if input(f"Run it for about ${est['usd']:.2f}? [y/N] ").strip().lower() not in ("y", "yes"):
            return 1
    try:
        report = asyncio.run(_run(cases, arms, a, model))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    _print(report)
    return 0 if report["verdict"]["overall"] != "regression" else 1


async def _run(cases: list[Any], arms: list[Any], a: argparse.Namespace, model: str) -> dict[str, Any]:
    from opentrain.evals.harness.decisions import cases as cases_mod
    from opentrain.evals.harness.decisions import judge as judge_mod
    from opentrain.evals.harness.decisions import labels, stats, verdict
    from opentrain.evals.harness.decisions import run as run_mod

    out = Path(a.out or Path("decision-evals") / time.strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    cases_mod.save(cases, out / "cases")
    facts = {c.id: c.facts for c in cases}
    done = [0]
    total = len(cases) * len(arms) * a.samples

    def tick(_: dict[str, Any]) -> None:
        done[0] += 1
        print(f"\r  sampled {done[0]}/{total}", end="", file=sys.stderr, flush=True)

    sampled = await run_mod.sample(cases, arms, a.samples, model, concurrency=a.concurrency, on_sample=tick)
    print(file=sys.stderr)
    # a sample the provider failed is no turn by the model: it gets no labels and stays out of the statistics
    rows = [r for r in sampled if not r.get("error")]
    errored = len(sampled) - len(rows)
    for r in rows:
        r["labels"] = labels.score(r, facts[r["case"]])
    with (out / "samples.jsonl").open("w") as f:
        for r in sampled:
            f.write(json.dumps(r, default=str) + "\n")
    if not rows:
        raise ValueError(f"every sample ended in an error, first: {sampled[0]['error'] if sampled else '?'}; "
                         f"see {out / 'samples.jsonl'}")
    comparison = stats.compare(rows, list(labels.LABELS))
    report: dict[str, Any] = {"model": model, "arms": {x.name: x.source for x in arms}, "samples": a.samples,
                              "cases": len(cases), "comparison": comparison, "verdict": verdict.judge(comparison),
                              "errors": errored, "out": str(out)}
    if a.judge:
        results = await judge_mod.run(cases, rows, model)
        (out / "judge.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
        report["judge"] = judge_mod.tally(results)
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    return report


def _print(report: dict[str, Any]) -> None:
    c, v = report["comparison"], report["verdict"]
    print(f"\n{'label':34} {'A':>6} {'B':>6} {'B-A':>7}  {'95% interval':>17}  {'p (Holm)':>8}  verdict")
    for label, r in c.items():
        if label == "overall":
            continue
        lo, hi = r["interval"]
        print(f"{label:34} {r['a']:6.2f} {r['b']:6.2f} {r['diff']:+7.2f}  [{lo:+.2f}, {hi:+.2f}]  "
              f"{r.get('p_holm', r['p']):8.3f}  {v['labels'][label]}")
    o = c["overall"]
    print(f"{'overall':34} {'':6} {'':6} {o['diff']:+7.2f}  [{o['interval'][0]:+.2f}, {o['interval'][1]:+.2f}]  "
          f"{o['p']:8.3f}  {v['overall']}")
    if "judge" in report:
        j = report["judge"]
        print(f"judge: B won {j['B']}, A won {j['A']}, tie {j['tie']} (B win rate {j['b_win_rate']})")
    if report["errors"]:
        print(f"{report['errors']} sample(s) ended in an error and were left out of the labels and statistics: "
              "see samples.jsonl")
    print(f"results: {report['out']}")

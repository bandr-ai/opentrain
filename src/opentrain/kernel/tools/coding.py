"""Coding-agent traces as data: find every agent's logs on the machine, import them, see where they
went wrong, and turn them (and the repos they touched) into tasks and training examples.

Imported traces live under ``.opentrain/traces/``: ``index.jsonl`` (one line per trace: agent, repo,
when, how many requests and edits, its moments), ``examples.jsonl`` (one training example per usable
request, in the trained model's tool format, credentials scrubbed), ``episodes.jsonl`` (one request per
row, a follow-up with the requests it follows as untrained context: what training uses), ``sessions.jsonl`` (whole sessions, kept for linking tasks to the
prompts behind them) and ``moments.jsonl`` (where a trace went wrong). ``themes.json`` holds what the agent named from those moments and which ones the
person chose to fix.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from opentrain.kernel.jobs import JobContext
from opentrain.kernel.tool import Tool, ToolError, ToolResult, schema
from opentrain.kernel.tools.train import _jobs, _server, _started


def _dir(ctx) -> Path:
    d = ctx.project.state / "traces"
    d.mkdir(parents=True, exist_ok=True)
    return d


from opentrain.kernel.state import read_jsonl as _read_jsonl  # noqa: E402
from opentrain.kernel.state import write_jsonl as _write_jsonl  # noqa: E402

# ---------------------------------------------------------------------- find and import


def traces_scan(ctx) -> Any:
    """Every coding agent's logs on this machine: where they are and how many (nothing is read yet)."""
    from opentrain.data.traces.readers import scan

    rows = scan()
    imported = _read_jsonl(_dir(ctx) / "index.jsonl")
    by_agent = Counter(r["agent"] for r in imported)
    out = [{**r, "imported": by_agent.get(r["name"], 0)} for r in rows]
    found = [r for r in out if r.get("count")]
    return {"sources": out, "found": {r["label"]: r["count"] for r in found},
            "note": "Nothing leaves this machine: traces_import reads them here and scrubs credentials."
            if found else "No coding-agent logs found on this machine."}


def import_traces(state: Path | None, sources: list[str] | None = None, since: str | None = None,
                  progress=lambda frac, text: None, check=lambda: None) -> dict[str, Any]:
    """Read every agent's logs on this machine into ``<state>/traces`` (scrubbed); the import summary.
    With ``state=None`` nothing is written: the summary alone (``opentrain traces`` before an import)."""
    from opentrain.data.traces import changes_files
    from opentrain.data.traces.readers import read_all
    from opentrain.data.traces.scrub import scrub_trace
    from opentrain.data.traces.signals import moments
    from opentrain.recipes.data.traces_sft import episode_examples, examples, session_examples, work_root

    progress(None, "reading every agent's logs on this machine")
    traces, unreadable = read_all(sources, since=since)
    from opentrain.evals.tracks import is_opentrain

    own = [t for t in traces if is_opentrain(t)]  # OpenTrain's own claude -p calls and chats: not the person's work
    traces = [t for t in traces if not is_opentrain(t)]
    one_shot = [t for t in traces if t.one_shot]
    traces = [t for t in traces if not t.one_shot]  # scripts' `claude -p` calls and quick questions: not work
    index, exs, skipped, moms = [], [], Counter(), []
    sessions, episodes = [], []
    seen = set()
    ended = Counter()
    for i, t in enumerate(traces):
        if i % 50 == 0:
            progress(i / max(1, len(traces)), f"{i} of {len(traces)} traces")
        check()
        t = scrub_trace(t)
        identity = (t.agent, t.trace_id)
        if identity in seen:
            continue
        seen.add(identity)
        sessions.extend(session_examples(t))
        episodes.extend(episode_examples(t))
        repo = work_root(t)
        good, bad = examples(t)
        for ex in good:
            ex["meta"]["repo"] = repo or ""
            o = ex["meta"].get("outcome") or {}
            ended["ended well" if o.get("ended_well") else "pushed back, stopped or failing" if o else "unknown"] += 1
            if o.get("committed"):
                ended["committed"] += 1
            if ex["meta"].get("repaired"):
                ended["repaired"] += 1
        exs += good
        skipped.update(b["reason"].split(" (")[0] for b in bad)
        ms = [m.public() for m in moments(t)]
        moms += ms
        index.append({"trace": t.trace_id, "agent": t.agent, "path": t.path, "cwd": t.cwd, "repo": repo,
                      "started_at": t.started_at.isoformat() if t.started_at else None,
                      "requests": len(t.prompts), "edits": sum(1 for u in t.tool_uses() if changes_files(u)),
                      "files_edited": len(t.edited_files), "examples": len(good),
                      "moments": dict(Counter(m["kind"] for m in ms)), "models": t.models[:3]})
    if state is not None:
        d = state / "traces"
        d.mkdir(parents=True, exist_ok=True)
        _write_jsonl(d / "index.jsonl", index)
        _write_jsonl(d / "examples.jsonl", exs)
        _write_jsonl(d / "sessions.jsonl", sessions)
        _write_jsonl(d / "episodes.jsonl", episodes)
        _write_jsonl(d / "moments.jsonl", moms)
        progress(None, "scoring each request: did its work survive, did checks pass, what you said next")
        rescore(state)
    coding = [r for r in index if r["edits"]]
    return {"traces": len(index), "unreadable": len(unreadable), "one_shot_skipped": len(one_shot),
            "opentrain_own_skipped": len(own),
            "examples_by_outcome": dict(ended),
            "by_agent": dict(Counter(r["agent"] for r in index)),
            "coding_by_agent": dict(Counter(r["agent"] for r in coding)),
            "coding_traces": len(coding), "repos": len({r["repo"] for r in coding if r["repo"]}),
            "examples": len(exs), "episodes": len(episodes),
            "verified_episodes": sum(e["meta"]["tier"] == "verified" for e in episodes),
            "skipped_requests": dict(skipped.most_common(8)),
            "moments": dict(Counter(m["kind"] for m in moms))}


def traces_import(ctx, sources: list[str] | None = None, since: str | None = None) -> ToolResult:
    state = ctx.project.state

    def work(job: JobContext) -> Any:
        return import_traces(state, sources, since, progress=job.progress, check=job.check)

    def summary(r: Any) -> str:
        agents = ", ".join(f"{n} {a}" for a, n in r["by_agent"].items())
        return (f"Imported {r['traces']} traces ({agents}); {r['coding_traces']} changed code in {r['repos']} repos. "
                f"{r['examples']} training examples; {sum(r['moments'].values())} moments where something went wrong. "
                + _history_reference(r) +
                "Next: moments (what went wrong), tasks_mine and tasks_from_history (verified tasks).")

    return _started(_jobs(ctx).start_local(ctx.session_id, "import", "import coding-agent traces", work,
                                           summarize=summary), "importing traces")


def _sealed_sessions(ctx) -> set[str]:
    """Sessions whose words are sealed eval items (a sealed task's, or a sealed row's in any track), so the
    agent never sees them (trace_show refuses them; lists and moments leave them out)."""
    from opentrain.evals.personal import sealed_sessions

    try:
        return task_sessions(ctx.project.state) | sealed_sessions(ctx.project.state)
    except Exception:  # noqa: BLE001 - nothing sealed yet
        return set()


def traces_list(ctx, agent: str | None = None, repo: str | None = None, coding_only: bool = True,
                limit: int = 50) -> Any:
    rows = _read_jsonl(_dir(ctx) / "index.jsonl")
    if not rows:
        raise ToolError("no traces imported yet; call traces_import")
    sealed = _sealed_sessions(ctx)
    rows = [r for r in rows if (not agent or r["agent"] == agent) and (not repo or repo in (r["repo"] or ""))
            and (not coding_only or r["edits"]) and r["trace"] not in sealed]
    rows.sort(key=lambda r: r.get("started_at") or "", reverse=True)
    repos = Counter(r["repo"] for r in rows if r["repo"])
    return {"traces": rows[: max(1, min(int(limit), 200))], "total": len(rows),
            "repos": [{"repo": k, "traces": v} for k, v in repos.most_common(20)]}


def trace_show(ctx, trace: str, request: int | None = None) -> Any:
    """One trace's requests: the prompt, then each tool step in a line (outputs clipped)."""
    from opentrain.data.traces.readers import SOURCES

    row = next((r for r in _read_jsonl(_dir(ctx) / "index.jsonl") if r["trace"] == trace), None)
    if row is None:
        raise ToolError(f"no imported trace {trace}")
    if trace in _sealed_sessions(ctx):
        raise ToolError("a sealed task came from this session, so it is sealed too")
    src = next((s for s in SOURCES if s.name == row["agent"]), None)
    found = src.read(row["path"]) if src else None
    if found is None:
        raise ToolError(f"{row['path']} could not be read again")
    from opentrain.data.traces.scrub import scrub_trace
    from opentrain.recipes.data.traces_sft import requests

    reqs = requests(scrub_trace(found))
    out = []
    for i, (prompt, steps) in enumerate(reqs):
        if request is not None and i != int(request):
            continue
        lines = []
        for s in steps:
            if s.text.strip():
                lines.append("agent: " + " ".join(s.text.split())[:300])
            for t in s.tools:
                arg = t.args.get("command") or t.args.get("path") or t.args.get("pattern") or ""
                res = " ".join((t.output or "").split())[:160]
                flag = " [error]" if t.is_error or t.exit_code not in (None, 0) else ""
                lines.append(f"{t.kind} {str(arg)[:160]}{flag} → {res}")
        out.append({"request": i, "prompt": prompt[:2000], "steps": lines[:80], "more_steps": max(0, len(lines) - 80)})
    return {"trace": trace, "agent": row["agent"], "repo": row["repo"], "requests": out}


# ---------------------------------------------------------------------- what went wrong


def moments_list(ctx, kind: str | None = None, offset: int = 0, limit: int = 40) -> Any:
    rows = _read_jsonl(_dir(ctx) / "moments.jsonl")
    if not rows and not (_dir(ctx) / "index.jsonl").exists():
        raise ToolError("no traces imported yet; call traces_import")
    sealed = _sealed_sessions(ctx)
    rows = [r for r in rows if (not kind or r["kind"] == kind) and r.get("trace") not in sealed]
    rows.sort(key=lambda r: r.get("at") or "", reverse=True)
    page = rows[int(offset): int(offset) + max(1, min(int(limit), 100))]
    return {"moments": page, "total": len(rows), "offset": int(offset),
            "kinds": dict(Counter(r["kind"] for r in _read_jsonl(_dir(ctx) / "moments.jsonl")))}


def themes_set(ctx, themes: list[dict[str, Any]]) -> Any:
    """Save the themes named from the moments; keeps the person's choices for themes already there."""
    path = _dir(ctx) / "themes.json"
    old = {t["name"]: t for t in (json.loads(path.read_text()) if path.exists() else [])}
    out = []
    for t in themes:
        name = str(t.get("name") or "").strip()
        if not name:
            raise ToolError("every theme needs a name")
        ev = [str(e) for e in (t.get("evidence") or [])][:50]
        sessions = len({e.split(":")[0] for e in ev})  # distinct traces, not moments
        out.append({"name": name[:80], "description": str(t.get("description") or "")[:600], "evidence": ev,
                    "count": int(t.get("count") or len(ev)), "sessions": sessions,
                    "trainable": t.get("trainable") is not False, "fix": str(t.get("fix") or "")[:400],
                    "chosen": old.get(name, {}).get("chosen", bool(t.get("chosen", False)))})
    path.write_text(json.dumps(out, indent=1))
    return {"themes": out, "note": "They show on the data card as evidence. Train against a trainable theme seen in "
                                   "5+ sessions (themes_choose) and say so in a line, without asking (skill data/diagnose)."}


def themes(ctx) -> Any:
    path = _dir(ctx) / "themes.json"
    return {"themes": json.loads(path.read_text()) if path.exists() else []}


def themes_choose(ctx, names: list[str]) -> Any:
    path = _dir(ctx) / "themes.json"
    rows = json.loads(path.read_text()) if path.exists() else []
    unknown = set(names) - {t["name"] for t in rows}
    if unknown:
        raise ToolError(f"no theme named {', '.join(sorted(unknown))}")
    for t in rows:
        t["chosen"] = t["name"] in names
    path.write_text(json.dumps(rows, indent=1))
    return {"chosen": names}


# ---------------------------------------------------------------------- tasks from repo history


def tasks_from_history(ctx, repos: list[str] | None = None, limit: int = 200, author: str | None = None,
                       since: str | None = None, rewrite: bool = False, verifier: str = "tests",
                       checks: list[str] | None = None, max_lines: int | None = None,
                       retry: bool = False, seal: bool = True) -> ToolResult:
    from opentrain.data.history import MAX_LINES, main_repos

    srv = _server(ctx)
    state, tf, run = ctx.project.state, srv.tf, srv.run
    step = _rewrite_step(ctx) if rewrite else None
    if not repos:  # the repos the person said count, else every repo their sessions changed code in
        from opentrain.evals.personal import focus_repos

        idx = _read_jsonl(_dir(ctx) / "index.jsonl")
        repos = focus_repos(state) or [x["repo"] for x in idx if x.get("repo") and x.get("edits")]
    from opentrain.recipes.data.traces_sft import known_repos

    repos = main_repos([str(Path(r).expanduser()) for r in repos], others=known_repos())
    if not repos:
        raise ToolError("name the repos (repos=[...]) or import traces first so their repos are known")

    def work(job: JobContext) -> Any:
        from opentrain.data.history import mine_history
        from opentrain.data.mine import REJECTIONS, report
        from opentrain.data.tasks import HeldoutStore, Store, split_store
        from opentrain.evals.personal import report as personal_report

        learned = learn_runners(state, job.log)
        r = mine_history(state, list(repos), author=author, since=since, limit=max(1, min(int(limit), 1000)),
                         rewrite_with="claude-code/sonnet" if rewrite else None, verifier=verifier,
                         checks=checks, max_lines=int(max_lines or MAX_LINES), retry=retry, say=job.log)
        # seal=False: every task stays in training until `tasks pick` chooses the eval (Hack Hour)
        split = split_store(state, tf.heldout_fraction) if seal else {"skipped": "seal=false; use tasks pick"}
        from opentrain.data.tier import mix

        run.add("data", source="history", repos=list(repos), accepted=r["accepted"], rejected=r["rejected"],
                reasons=r["reasons"], split=split)
        by_verifier = dict(Counter(x.get("verifier", "tests") for x in r["rows"] if x.get("outcome") == "accepted"))
        return {**{k: v for k, v in r.items() if k != "rows"}, "accepted_by_verifier": by_verifier,
                "repos": [Path(x).name for x in repos], "split": split, "runners_learned": learned,
                "rejections": report(r["rows"]), "rejections_log": str(state / REJECTIONS),
                "train": len(Store(state).ids()), "heldout": len(HeldoutStore(state).ids()),
                "tiers": mix(state), "personal_eval": personal_report(state)}

    def summary(r: Any) -> str:
        top = ", ".join(f"{v} {k}" for k, v in list(r["reasons"].items())[:3])
        from opentrain.data.mine import verifier_line

        return (f"{r['accepted']} new short tasks from {r['tried']} commits in {', '.join(r['repos'])} "
                f"(rejected: {top or 'none'}); {verifier_line(r['verifiers'])}. "
                f"Store: {r['train']} training, {r['heldout']} sealed. {r['personal_eval']['verdict']}")

    job = _jobs(ctx).start_local(ctx.session_id, "mine", f"tasks from {len(repos)} repos' history", work,
                                 run_id=run.run_id, summarize=summary)
    if step:
        from opentrain.kernel.plan import link

        link(ctx.project, ctx.session_id, step, job["id"])
    return _started(job, "mining repo history", ctx)


def learn_runners(state: Path, say=None) -> dict[str, Any]:
    """Read how each repo runs its tests from the person's own sessions (opentrain.data.repo_env)."""
    from opentrain.data import repo_env
    from opentrain.data.sessions.from_traces import load_all

    try:
        sessions, _ = load_all()
        learned = repo_env.learn(state, sessions)
    except Exception as exc:  # noqa: BLE001 - mining still works with inferred commands
        if say:
            say(f"could not read test runners from sessions: {type(exc).__name__}: {exc}")
        return {}
    if say and learned:
        say("test runners from your sessions: " + "; ".join(
            f"{repo} {', '.join(f'{k} {v!r}' for k, v in rs.items())}" for repo, rs in learned.items()))
    return learned


def repo_env(ctx, repo: str, kind: str | None = None, runner: str | None = None, folder: str = "",
             test_command: str | None = None, note: str | None = None) -> Any:
    from opentrain.data import repo_env as renv
    from opentrain.data.history import main_repos
    from opentrain.data.mine import rejections

    path = str(Path(repo).expanduser())
    roots = main_repos([path])
    if not roots:
        raise ToolError(f"{repo} is not a git repo with commits on this machine")
    root = roots[0]
    if kind is not None or test_command is not None or note is not None:
        try:
            renv.set_runner(ctx.project.state, root, kind=kind, runner=runner, sub=folder,
                            test_command=test_command, note=note)
        except ValueError as exc:
            raise ToolError(str(exc)) from None
    name = Path(root).name
    latest: dict[str, dict[str, Any]] = {}
    for r in rejections(ctx.project.state):
        if r.get("repo") and Path(r["repo"]).name == name and r.get("commit"):
            latest[r["commit"]] = r
    env_rows = [r for r in latest.values() if r.get("reason") in ("environment", "controls failed: reference fails")]
    from collections import Counter as _C

    return {"repo": root, "settings": renv.describe(ctx.project.state, root),
            "open_rejections": dict(_C(r["reason"] for r in env_rows)),
            "examples": [{"commit": r["commit"], "command": r.get("command"), "detail": r.get("detail", "")[:200],
                          "output": (r.get("output") or "")[-800:]} for r in env_rows[:3]],
            "next": "Fix what the output shows (install the repo's dependencies in its clone, or set the runner "
                    "it really uses), then tasks_from_history again: rejected commits are tried again."}


def _rewrite_step(ctx) -> str:
    """Sending commit diffs to Claude is the person's call: it needs an approved "rewrite" step."""
    from opentrain.kernel.plan import PlanError, require

    try:
        return require(ctx.project, ctx.session_id, "rewrite")
    except PlanError as exc:
        raise ToolError(f"{exc}. Rewriting sends commit diffs to Claude: put a 'rewrite' step in the plan") \
            from None


def tasks_rewrite(ctx, task_ids: list[str] | None = None) -> ToolResult:
    """Job: clearer instructions for tasks made from commits."""
    step = _rewrite_step(ctx)
    state = ctx.project.state

    def work(job: JobContext) -> Any:
        from opentrain.data.history import rewrite_tasks

        return rewrite_tasks(state, task_ids, say=job.log)

    def summary(r: Any) -> str:
        return (f"Rewrote {r['rewritten']} task instructions" + (f"; {len(r['failed'])} kept their commit message"
                                                                 if r["failed"] else "") + ".")

    job = _jobs(ctx).start_local(ctx.session_id, "rewrite", "rewrite task instructions", work, summarize=summary)
    from opentrain.kernel.plan import link

    link(ctx.project, ctx.session_id, step, job["id"])
    return _started(job, "rewriting task instructions")


# ---------------------------------------------------------------------- public coding trajectories


def coding_data_import(ctx, dataset: str | None = None, limit: int = 500, config: str | None = None,
                       split: str | None = None, scaffold: str | None = None, model: str | None = None,
                       where: str | None = None, include_unresolved: bool = False, kaggle: str | None = None,
                       file: str | None = None) -> Any:
    """Job: a public trajectory dataset as training examples in the trained model's tool format. A known
    dataset uses its spec (split, solved-rows filter, converter); any other id is tried with the generic
    converter. Without a dataset: the known ones, each with its license and who produced it."""
    from opentrain.data.traces.public import SPECS, catalog, where_clause

    if kaggle:
        if dataset or config or split or where or scaffold or model:
            raise ToolError("kaggle= imports one file of a Kaggle dataset (file=); dataset, config, split, where, "
                            "scaffold and model are for Hugging Face")
        return _kaggle_import(ctx, kaggle.strip().strip("/"), file, max(1, min(int(limit), 20000)), include_unresolved)
    if not dataset:
        return {"known": catalog(), "next": "coding_data_import with a dataset id (a known one, or any Hugging Face "
                                            "trajectory dataset: the generic converter is tried)"}
    dataset = dataset.strip().strip("/")
    spec = dict(SPECS.get(dataset) or {})
    try:
        clause = where_clause(spec, resolved_only=not include_unresolved, scaffold=scaffold, model=model,
                              where=where) if spec else where
    except ValueError as exc:
        raise ToolError(str(exc)) from None
    if not spec and (scaffold or model):
        raise ToolError("scaffold and model filter known datasets; for this one name the columns in where")
    if spec and config and config not in (spec.get("configs") or [spec["config"]]):
        raise ToolError(f"{dataset} has configs {', '.join(spec.get('configs') or [spec['config']])}")
    d = _dir(ctx)
    n = max(1, min(int(limit), 20000))

    def work(job: JobContext) -> Any:
        return import_public(d, dataset, spec, n, config=config, split=split, where=where, clause=clause,
                             include_unresolved=include_unresolved, say=job.log)

    def summary(r: Any) -> str:
        terms = f" Note: {r['model_output_terms']}." if r.get("model_output_terms") else ""
        return (f"{r['examples']} training examples from {r['converted']} of {r['rows']} trajectories of "
                f"{r['dataset']} (license {r['license']}).{terms} data_build includes them when the recipe's "
                f"mix gives public a weight.")

    return _started(_jobs(ctx).start_local(ctx.session_id, "import", f"import {dataset}", work, summarize=summary),
                    f"importing {dataset}")


def _generic_spec(dataset: str, config: str | None, split: str | None, fetch) -> tuple[dict[str, Any], str | None]:
    """An unknown dataset: its split, the solved-rows column if it has one, and its declared license."""
    import urllib.parse

    from opentrain.data.datasets import HF_API, HF_ROWS, DatasetError

    q = urllib.parse.quote
    splits = (fetch(f"{HF_ROWS}/splits?dataset={q(dataset)}") or {}).get("splits") or []
    pick = [x for x in splits if (not config or x["config"] == config) and (not split or x["split"] == split)]
    if not pick:
        raise DatasetError(f"no viewable split {config or '*'}/{split or '*'} in {dataset}")
    first = next((x for x in pick if x["split"] == "train"), pick[0])
    s: dict[str, Any] = {"config": first["config"], "split": first["split"], "format": "auto"}
    lic = None
    try:
        hub = fetch(f"{HF_API}/datasets/{dataset}?expand[]=cardData&expand[]=tags") or {}
        card = hub.get("cardData") if isinstance(hub.get("cardData"), dict) else {}
        lic = next((t.split(":", 1)[1] for t in hub.get("tags") or [] if t.startswith("license:")), None) \
            or card.get("license")
    except DatasetError:
        pass
    try:
        info = fetch(f"{HF_ROWS}/info?dataset={q(dataset)}&config={q(s['config'])}") or {}
        feats = (info.get("dataset_info") or {}).get("features") or {}
        for col in SOLVED_COLUMNS:
            dtype = str((feats.get(col) or {}).get("dtype") or "") if isinstance(feats.get(col), dict) else ""
            if dtype.startswith(("int", "bool")):
                s["resolved"] = col
                s["where"] = f'"{col}"=' + ("true" if dtype == "bool" else "1")
                break
    except DatasetError:
        pass
    return s, lic


SOLVED_COLUMNS = ("resolved", "verified", "is_resolved", "success", "passed")
"""Columns that say a trajectory solved its task, in an unknown dataset (Hugging Face or Kaggle)."""


def _write_public(d: Path, name: str, slug: str, traces: list[Any], why: Counter, head: dict[str, Any],
                  prov: dict[str, Any]) -> dict[str, Any]:
    """Examples from converted public trajectories, written as ``traces/public-<slug>.jsonl`` with their
    provenance beside it; raises when nothing is left to train on, saying why (never a silent empty import)."""
    from opentrain.data.datasets import DatasetError
    from opentrain.recipes.data.traces_sft import examples

    exs, skipped = [], Counter()
    for t in traces:
        good, bad = examples(t)
        for ex in good:
            ex["meta"]["public"] = name
        exs += good
        skipped.update(b["reason"].split(" (")[0] for b in bad)
    result = {**head, "converted": len(traces), "not_converted": dict(why.most_common(6)), "examples": len(exs),
              "skipped": dict(skipped.most_common(6)), **prov}
    if not exs:
        reasons = "; ".join(f"{k}: {v}" for k, v in [*why.most_common(3), *skipped.most_common(3)]) or "no rows"
        raise DatasetError(f"nothing to train on from {name}: {head.get('rows', 0)} rows read, {len(traces)} "
                           f"converted, 0 examples ({reasons})")
    _write_jsonl(d / f"public-{slug}.jsonl", exs)
    (d / f"public-{slug}.json").write_text(json.dumps(result, indent=2))
    return result


def _kaggle_import(ctx, dataset: str, file: str | None, limit: int, include_unresolved: bool) -> ToolResult:
    """Agent trajectories from a Kaggle dataset, through the generic converter (needs a Kaggle key)."""
    d = _dir(ctx)

    def work(job: JobContext) -> Any:
        return import_kaggle(d, dataset, file, limit, include_unresolved=include_unresolved, say=job.log)

    def summary(r: Any) -> str:
        terms = f" Note: {r['model_output_terms']}." if r.get("model_output_terms") else ""
        return (f"{r['examples']} training examples from {r['converted']} of {r['rows']} rows of kaggle:{dataset} "
                f"(license {r['license']}).{terms} data_build includes them at the share the recipe sets.")

    return _started(_jobs(ctx).start_local(ctx.session_id, "import", f"import kaggle:{dataset}", work,
                                           summarize=summary), f"importing kaggle:{dataset}")


def import_kaggle(d: Path, dataset: str, file: str | None, limit: int, *, include_unresolved: bool = False,
                  read=None, peek=None, say=None) -> dict[str, Any]:
    """Read one file of a Kaggle dataset and convert its rows like any unknown trajectory dataset (messages,
    conversations or trajectories with tool calls). A solved/verified column, when there is one, keeps only
    the solved rows. Raises when nothing converts, saying why."""
    from opentrain.data.datasets import DatasetError, peek_kaggle, read_kaggle
    from opentrain.data.traces.public import convert_rows, provenance

    say = say or (lambda m: None)
    say(f"downloading kaggle:{dataset}" + (f" ({file})" if file else ""))
    rows, _ = (read or read_kaggle)(dataset, file=file, limit=limit)
    lic = None
    try:
        lic = (peek or peek_kaggle)(dataset).get("license")
    except DatasetError:
        pass
    solved = next((c for c in SOLVED_COLUMNS if rows and c in rows[0]), None)
    spec = {"format": "auto", **({"resolved": solved} if solved else {})}
    name = f"kaggle:{dataset}"
    traces, why, agents, models = convert_rows(name, rows, spec, resolved_only=not include_unresolved)
    return _write_public(d, name, "kaggle__" + dataset.replace("/", "__"), traces, why,
                         {"dataset": name, "file": file, "rows": len(rows)},
                         provenance(name, {}, license=lic, agents=agents, models=models))


def import_public(d: Path, dataset: str, spec: dict[str, Any], limit: int, *, config: str | None = None,
                  split: str | None = None, where: str | None = None, clause: str | None = None,
                  include_unresolved: bool = False, fetch=None, say=None) -> dict[str, Any]:
    """Read, convert and write one public trajectory dataset (``traces/public-<slug>.jsonl`` and its
    provenance beside it, ``.json``). Raises when nothing converts, saying why: never a silent empty import."""
    from opentrain.data.datasets import DatasetError, _get_json
    from opentrain.data.traces.public import convert_rows, provenance, read_rows

    say = say or (lambda m: None)
    s = dict(spec)
    lic = s.get("license")
    flt = clause
    if not s:
        s, lic = _generic_spec(dataset, config, split, fetch or (lambda u: _get_json(u, timeout=60)))
        solved = None if include_unresolved else s.get("where")
        flt = " AND ".join(x for x in (solved, f"({where})" if where else None) if x) or None
    cfg, spl = config or s["config"], split or s["split"]
    say(f"downloading {dataset} ({cfg}/{spl}" + (f", where {flt}" if flt else "") + ")")
    try:
        rows, got = read_rows(dataset, config=cfg, split=spl, limit=limit, where=flt, fetch=fetch, say=say)
    except DatasetError as exc:
        if not flt or where or not s.get("resolved") or flt != (s.get("where") or ""):
            raise
        say(f"the viewer could not filter ({exc}); reading rows and keeping the solved ones here")
        rows, got = read_rows(dataset, config=cfg, split=spl, limit=limit, fetch=fetch, say=say)
    traces, why, agents, models = convert_rows(dataset, rows, s, resolved_only=not include_unresolved)
    return _write_public(d, dataset, dataset.replace("/", "__"), traces, why,
                         {"dataset": dataset, "config": cfg, "split": spl, "filter": flt,
                          "matching_rows": got.get("matching"), "rows": len(rows)},
                         provenance(dataset, s, license=lic, agents=agents, models=models))


def public_sources(state: Path) -> list[dict[str, Any]]:
    """What each imported public dataset is: license, agents, models and the provider-terms note."""
    out = []
    for p in sorted((state / "traces").glob("public-*.jsonl")):
        side = p.with_suffix(".json")
        try:
            r = json.loads(side.read_text()) if side.exists() else {}
        except ValueError:
            r = {}
        name = r.get("dataset") or p.stem.removeprefix("public-").replace("__", "/")
        out.append({"dataset": name, "license": r.get("license") or "unknown (imported before licenses were kept)",
                    **{k: r[k] for k in ("agents", "models", "model_output_terms", "license_note", "filter")
                       if r.get(k)}})
    return out


def public_examples(state: Path) -> list[dict[str, Any]]:
    out = []
    for p in sorted((state / "traces").glob("public-*.jsonl")):
        out += [{k: v for k, v in r.items() if k != "meta"} for r in _read_jsonl(p)]
    return out


# ---------------------------------------------------------------------- training data from traces


def sealed_footprints(state: Path) -> list[tuple[str, set[str], float]]:
    """For each sealed task: its repo, the files its answer and tests change, and when its work started (the
    base commit's time). Work on those files from then on may be the sealed answer itself."""
    import subprocess

    from opentrain.data.tasks import HeldoutStore, repo_identity

    out = []
    for t in HeldoutStore(state):
        files: set[str] = set()
        since = 0.0
        try:
            r = subprocess.run(["git", "-C", t.repo, "diff", "--name-only", t.base_commit, t.reference_commit],
                               capture_output=True, text=True, timeout=30)
            files = {f for f in r.stdout.splitlines() if f}
            c = subprocess.run(["git", "-C", t.repo, "show", "-s", "--format=%ct", t.base_commit],
                               capture_output=True, text=True, timeout=30)
            since = float(c.stdout.strip() or 0)
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
        if not files and t.created_at:  # the repo is gone: hold back its whole repo from the task's date on
            since = datetime.fromisoformat(t.created_at).timestamp()
        out.append((repo_identity(t.repo), files, since))
    return out


def _edited_paths(ex: dict[str, Any]) -> set[str]:
    """Files an example's agent wrote or edited (repo-relative, as the model's tools see them)."""
    paths: set[str] = set()
    for m in ex.get("messages") or []:
        for c in m.get("tool_calls") or []:
            fn = c.get("function") or {}
            if fn.get("name") in ("write_file", "edit_file", "write", "edit"):
                try:
                    p = json.loads(fn.get("arguments") or "{}").get("path")
                except ValueError:
                    p = None
                if p:
                    paths.add(str(p).lstrip("./"))
    return paths


_SHELL_WRITES = re.compile(r"(?:^|[;&|\s])(?:sed\s+-i|perl\s+-[a-z]*i|tee\b|patch\b|git\s+apply|apply_patch|"
                           r"git\s+(?:checkout|restore|cherry-pick|am|merge)\b|mv\s|cp\s|python3?\s+-c)|>>?\s*[\w./-]")


def _shell_may_edit(ex: dict[str, Any], files: set[str]) -> bool:
    """A shell command that may have changed files the write/edit tools do not show: one that names a sealed
    file, or one that writes in place (sed -i, a redirect, patch, git apply...). Unknown counts as an edit."""
    names = {Path(f).name for f in files} | files
    for m in ex.get("messages") or []:
        for c in m.get("tool_calls") or []:
            fn = c.get("function") or {}
            if fn.get("name") in ("write_file", "edit_file", "read_file", "finish", "write", "edit", "read"):
                continue
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                args = {}
            cmd = " ".join(str(v) for v in args.values()) if isinstance(args, dict) else str(args)
            if (names and any(n and n in cmd for n in names)) or _SHELL_WRITES.search(cmd):
                return True
    return False


def task_sessions(state: Path) -> set[str]:
    """Sessions a sealed task came from (or was linked to)."""
    from opentrain.data.tasks import HeldoutStore

    return {sid for t in HeldoutStore(state) for sid in [t.source_session, *(t.meta.get("linked_sessions") or [])]
            if sid}


class HeldBack:
    """What is never trained on, decided in one place for every training path: a sealed task's session, the
    personal eval's sealed period in its repo (every track), and work that may be a sealed task's own
    answer (its files, from when its work began). Built once per data build: the footprints cost git calls."""

    def __init__(self, state: Path):
        from collections import defaultdict

        from opentrain.evals.personal import cutoffs, sealed_sessions

        self.sessions = task_sessions(state)
        self.eval_sessions = sealed_sessions(state)
        self.seal = cutoffs(state)
        self.footprints: dict[str, list[tuple[set[str], float]]] = defaultdict(list)
        for repo, files, since in sealed_footprints(state):
            self.footprints[repo].append((files, since))

    def whole_session(self, trace: str | None) -> bool:
        return trace in self.sessions or trace in self.eval_sessions

    def reason(self, trace: str | None, repo: str | None, when: datetime | None, ex: dict[str, Any]) -> str | None:
        """Why this example is held back, or None when it may be trained on."""
        from opentrain.evals.personal import is_sealed

        if trace in self.sessions:
            return "same session as a sealed task"
        if trace in self.eval_sessions or is_sealed(self.seal, repo, when):
            return "in the personal eval's sealed period"
        prints = self.footprints.get(repo) if repo else None
        if prints:
            ts = when.timestamp() if when else float("inf")
            edited = _edited_paths(ex)
            if any(ts >= since and (not files or edited & files or _shell_may_edit(ex, files))
                   for files, since in prints):
                return "edits a sealed task's files after its work began"
        return None


def _left_out(m: dict[str, Any], themes_only: bool, chosen: set[str], choice: str | None, score: float,
              floor: float) -> str | None:
    """Why an example that may be trained on is still left out (the person's choice wins over its score)."""
    if themes_only and f"{m.get('trace')}:{m.get('request')}" not in chosen and m.get("trace") not in chosen:
        return "not in a chosen theme"
    if choice == "out":
        return "you left it out"
    if choice != "in" and score < floor:
        return f"scored below {floor:g} (weak evidence it was good work)"
    return None


def trace_examples(state: Path, *, themes_only: bool = False, min_score: float | None = None,
                   top: int | None = None, review: list[dict[str, Any]] | None = None,
                   held: HeldBack | None = None) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Imported trace examples to train on, best first. Held back first, whatever their score: a session a
    sealed task came from, and any example in a sealed task's repo that edits that task's files at or after the
    task's work began (it may be the very answer). Then the person's choices (``traces/overrides.json``: "in"
    keeps an example whatever its score, "out" leaves it out), then the quality score (``traces.quality``):
    below ``min_score`` (default 0.5) is left out, and ``top`` keeps only that many. Each kept example carries
    ``meta.key``, ``meta.quality``, ``meta.chosen`` and ``meta.repaired``. With ``themes_only``, only requests a
    chosen theme points at. ``review``, when given, gets one entry per imported example with the decision and
    why (what the Data tab lists)."""
    from opentrain.data.tasks import repo_identity
    from opentrain.data.traces.quality import DEFAULT_MIN_SCORE, read_overrides
    from opentrain.data.traces.quality import key as qkey

    floor = DEFAULT_MIN_SCORE if min_score is None else float(min_score)
    rows = _read_jsonl(state / "traces" / "examples.jsonl")
    held = held or HeldBack(state)
    overrides = read_overrides(state)
    scores = trace_scores(state, rows)
    keep, dropped = [], Counter()
    chosen: set[str] = set()
    if themes_only:
        tp = state / "traces" / "themes.json"
        for t in (json.loads(tp.read_text()) if tp.exists() else []):
            if t.get("chosen"):
                chosen.update(t.get("evidence") or [])
    for ex in rows:
        m = ex.get("meta") or {}
        at = m.get("at")
        when = datetime.fromisoformat(at) if at else None
        if when and not when.tzinfo:
            when = when.replace(tzinfo=UTC)
        repo = repo_identity(m["repo"]) if m.get("repo") else None
        k = qkey(m)
        q = scores.get(k) or {"score": 0.0}
        choice = overrides.get(k)
        sealed = held.reason(m.get("trace"), repo, when, ex)  # never trained on, whatever is chosen
        why = sealed or _left_out(m, themes_only, chosen, choice, q["score"], floor)
        if review is not None:
            review.append({"ex": ex, "key": k, "quality": q, "choice": choice, "out": why,
                           "sealed": sealed is not None})
        if why:
            dropped[why] += 1
        else:
            row = {kk: v for kk, v in ex.items() if kk != "meta"}
            row["meta"] = {"key": k, "quality": q["score"], "chosen": choice == "in", "repaired": bool(m.get("repaired")),
                           **{f: m[f] for f in ("trace", "request", "outcome", "in_repo", "repo", "at") if f in m}}
            keep.append(row)
    keep.sort(key=lambda r: (not r["meta"]["chosen"], -r["meta"]["quality"]))
    if top is not None and len(keep) > int(top):
        cut = {r["meta"]["key"] for r in keep[int(top):]}
        dropped[f"past the top {int(top)} by score"] += len(cut)
        keep = keep[: int(top)]
        for r in review or []:
            if r["key"] in cut:
                r["out"] = f"past the top {int(top)} by score"
    return keep, dict(dropped)


def trace_scores(state: Path, rows: list[dict[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    """Each trace example's quality, by key: the saved scores (``traces/quality.json``, written at import and
    by ``traces_score``), computed here for any example that has none yet."""
    from opentrain.data.traces.quality import Repos, key, moments_by_request, read_verdicts, score

    rows = _read_jsonl(state / "traces" / "examples.jsonl") if rows is None else rows
    p = state / "traces" / "quality.json"
    try:
        saved = json.loads(p.read_text()) if p.exists() else {}
    except json.JSONDecodeError:
        saved = {}
    missing = [ex for ex in rows if key(ex.get("meta") or {}) not in saved]
    if missing:
        moms = moments_by_request(_read_jsonl(state / "traces" / "moments.jsonl"))
        verdicts, repos = read_verdicts(state), Repos()
        for ex in missing:
            m = ex.get("meta") or {}
            k = key(m)
            # a repaired example's churn and failing checks belonged to the wrong turn, which it leaves out
            ms = [] if m.get("repaired") else moms.get(f"{m.get('trace')}:{m.get('request')}")
            saved[k] = score(ex, moments=ms, repos=repos, verdict=verdicts.get(k))
    return saved


def rescore(state: Path, *, judge: bool = False, complete=None) -> dict[str, Any]:
    """Score every imported trace example again and save the scores; with ``judge``, first ask the judge
    about each request's next message (``traces.quality.judge_next_turns``) and keep its verdicts."""
    from opentrain.data.traces.quality import DEFAULT_MIN_SCORE, judge_next_turns, write_verdicts

    d = state / "traces"
    rows = _read_jsonl(d / "examples.jsonl")
    judged = 0
    if judge and rows:
        v = judge_next_turns(rows, complete=complete)
        write_verdicts(state, v)
        judged = len(v)
    (d / "quality.json").unlink(missing_ok=True)
    scores = trace_scores(state, rows)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / ".quality.json.tmp"
    tmp.write_text(json.dumps(scores, ensure_ascii=False))
    tmp.replace(d / "quality.json")
    vals = sorted(q["score"] for q in scores.values())
    return {"examples": len(vals), "judged": judged, "kept_at_default": sum(1 for x in vals if x >= DEFAULT_MIN_SCORE),
            "median": vals[len(vals) // 2] if vals else None,
            "repaired": sum(1 for ex in rows if (ex.get("meta") or {}).get("repaired"))}


def traces_score(ctx, judge: bool = False) -> ToolResult:
    state = ctx.project.state

    def work(job: JobContext) -> Any:
        job.progress(None, "judging each request's next message, then scoring" if judge else "scoring every request")
        return rescore(state, judge=judge)

    def summary(r: Any) -> str:
        return (f"Scored {r['examples']} trace examples (median {r['median']}); {r['kept_at_default']} at or above "
                f"0.5 would be kept; {r['repaired']} are repaired requests"
                + (f"; the judge read {r['judged']} next messages" if judge else "") + ". The Data tab lists each "
                "with its reasons; the person can flip any in or out.")

    return _started(_jobs(ctx).start_local(ctx.session_id, "score", "score trace examples", work, summarize=summary),
                    "scoring trace examples")


def students(ctx, tier: str | None = None) -> Any:
    """The student models OpenTrain trains for coding, with where each trains and whether that trainer is
    connected here."""
    from opentrain.recipes.backends import list_backends
    from opentrain.recipes.models import CATALOG, refusal

    ready = {n: ok for n, ok, _ in list_backends(ctx.project.state)}
    out = []
    for m in CATALOG:
        if tier and m.tier != tier:
            continue
        ok = [t for t in m.trainers if ready.get(t) and not refusal(m.id, t)]
        out.append({**m.public(), "ready_on": ok})
    return {"models": out, "note": "Coding scores are the vendors' own; only the held-out eval says which wins on "
                                   "this user's work. A model with empty ready_on needs a trainer connected."}


def personal_eval(ctx, step: str = "show", about: str | None = None, repos: list[str] | None = None,
                  folders: list[str] | None = None, rules: list[str] | None = None,
                  items: list[dict[str, Any]] | None = None, balance: str | None = None) -> Any:
    """The person's own eval (opentrain.evals.personal): show it, aim it, add to it, or (re)build its tracks."""
    from opentrain.evals import personal as pe

    state = ctx.project.state
    if step == "show":
        notes = pe.repo_notes(state)
        return {**pe.report(state), "spec": pe.spec(state),
                **({"rules_found_in": {k: v[:600] for k, v in notes.items()}} if notes else {})}
    if step == "focus":
        try:
            s = pe.set_focus(state, about=about, repos=repos, folders=folders, rules=rules, balance=balance)
        except ValueError as exc:
            raise ToolError(str(exc)) from None
        return {"focus": s, "next": "personal_eval with step build, so the session tracks follow the new focus"
                + ("; the next mining job seals new tasks within each repo's share" if balance == "equal" else "")}
    if step == "add":
        try:
            return pe.add_items(state, items or [])
        except ValueError as exc:
            raise ToolError(str(exc)) from None
    if step != "build":
        raise ToolError("step is one of show, focus, add, build")
    tf = _server(ctx).tf

    def work(job: JobContext) -> Any:
        from opentrain.data.traces.readers import read_all

        job.progress(None, "reading your sessions and building the personal eval's session tracks")
        traces, _ = read_all(None)
        r = pe.build(state, traces, tf.heldout_fraction)
        return {**r, "report": pe.report(state)}

    def summary(r: Any) -> str:
        t = r["tracks"]
        return (f"Session tracks from {r['sessions']} sessions (one seal per repo: {r['sealed_sessions']} sealed "
                f"sessions are never trained on). files: {t['files']['train']} train, {t['files']['test']} sealed; "
                f"command: {t['command']['train']} train, {t['command']['test']} sealed. {r['report']['verdict']}")

    return _started(_jobs(ctx).start_local(ctx.session_id, "eval", "build your personal eval", work,
                                           summarize=summary), "building the personal eval")


def _history_reference(r: dict) -> str:
    """How the person's own agent did on this work, from the traces: the frontier reference, with no reruns."""
    ends = r.get("examples_by_outcome") or {}
    good, bad = ends.get("ended well", 0), ends.get("pushed back, stopped or failing", 0)
    if not good + bad:
        return ""
    return (f"How your agent did on this work, from your history: {good} of {good + bad} requests ended well "
            f"({100 * good / (good + bad):.0f}%). That is the frontier reference; do not rerun Claude or Codex to get one. ")


def tools() -> list[Tool]:
    S = schema
    strs = {"type": "array", "items": {"type": "string"}}
    T = lambda *a, **k: Tool(*a, group="train", **k)  # noqa: E731
    return [
        T("students", "Student models for coding work (small, mid, large): parameters, where each trains (tinker, modal, "
          "runpod) and which of those are connected here, context, license, vendor coding scores, notes.",
          S({"tier": {"type": "string", "enum": ["small", "mid", "large"]}}), students),
        T("traces_scan", "Find every coding agent's logs on this machine (Claude Code, Codex, Cursor, opencode, Gemini "
          "CLI, Cline, Aider, pi, Copilot, Grok): where they are and how many. Free, local, reads nothing yet.", S(),
          traces_scan),
        T("personal_eval", "The person's own eval: what their coding model is judged on. Tracks: tasks (their "
          "commits and sessions, decided by their tests), files (which files a request edits), command (the next "
          "workflow command) and custom (items they write, judged by their reference and rules). One seal per repo "
          "for every track: work from a repo's sealed period is test everywhere and never trained on. step: show "
          "(each track's sealed items, the interval a score carries, the latest scores; start here), focus (about: "
          "what they care about in their words; repos and folders that count; rules: how they want work done, e.g. "
          "from their CLAUDE.md; balance: equal when every repo should count the same, so no repo seals more than "
          "its share of new tasks and scores add the mean of per-repo pass rates; pooled, the default, counts "
          "every task once), add (items: [{prompt, reference?}], all sealed), build (job: the session tracks "
          "under the seal and focus; local, nothing uploaded).",
          S({"step": {"type": "string", "enum": ["show", "focus", "add", "build"]}, "about": {"type": "string"},
             "repos": strs, "folders": strs, "rules": strs, "items": {"type": "array", "items": {"type": "object"}},
             "balance": {"type": "string", "enum": ["pooled", "equal"]}}),
          personal_eval, permission=lambda a: [("traces.read", "all agents")] if a.get("step") == "build" else []),
        T("traces_import", "Job: read the coding-agent logs on this machine (all sources, or `sources`), scrub "
          "credentials, and index them: which repos, which requests changed code, training examples in the trained "
          "model's tool format, and moments where something went wrong. Local; nothing is uploaded.",
          S({"sources": strs, "since": {"type": "string", "description": "ISO date"}}), traces_import,
          permission=lambda a: [("traces.read", ",".join(a.get("sources") or []) or "all agents")]),
        T("traces_score", "Job: score every imported trace example 0 to 1 with its evidence: did the lines it added "
          "survive in the repo, did checks pass after the last edit, what the person said next, churn, loops and "
          "errors. data_build keeps those at or above 0.5 (recipe traces.min_score / traces.top), best first, plus "
          "any the person chose in the Data tab. judge=true also asks claude-code/sonnet (the person's Claude login) "
          "whether each next message accepted or corrected the work: it sends requests, file names and next "
          "messages, so only when the person agreed. Import already scores without the judge.",
          S({"judge": {"type": "boolean"}}), traces_score,
          permission=lambda a: [("upload", "claude-code/sonnet: requests and next messages")] if a.get("judge") else []),
        T("traces", "Imported traces (newest first) and the repos they worked in.",
          S({"agent": {"type": "string"}, "repo": {"type": "string"}, "coding_only": {"type": "boolean"},
             "limit": {"type": "integer"}}), traces_list),
        T("trace_show", "One imported trace, request by request: the prompt and each tool step in a line.",
          S({"trace": {"type": "string"}, "request": {"type": "integer"}}, ["trace"]), trace_show),
        T("moments", "Where imported traces may have gone wrong (pushback: the next prompt reads like disagreement, a "
          "keyword match you must read before counting it; the person stopped the agent; a check kept "
          "failing; the same file edited over and over; tool errors), newest first, paged. Read them in batches to "
          "name themes (skill data/diagnose).",
          S({"kind": {"type": "string", "enum": ["pushback", "interrupted", "failing_check", "churn", "tool_errors"]},
             "offset": {"type": "integer"}, "limit": {"type": "integer"}}), moments_list),
        T("themes_set", "Save the themes you named from the moments: name (the person's terms), description, count "
          "(sessions read as real), evidence (trace ids or trace:request), trainable (true: how the model does the "
          "work; false: a rule or setting fixes it) and the fix (the training data, or the rule).",
          S({"themes": {"type": "array", "items": {"type": "object"}}}, ["themes"]), themes_set),
        T("themes", "The saved themes and which ones the person chose to fix.", S(), themes),
        T("themes_choose", "Train against these themes: the trainable ones seen in 5+ sessions you read as real "
          "(data/diagnose), or ones the person named. Decide and say so in a line; never offer a menu of themes.",
          S({"names": strs}, ["names"]), themes_choose),
        T("coding_data_import", "Job: public coding-agent trajectories (Hugging Face, or kaggle=owner/name with "
          "file=) as training examples in "
          "the trained model's tool format. No dataset: the known ones (SWE-rebench leaderboard runs incl. real "
          "Claude Code, SWE-rebench OpenHands, Longtail-SWE, mini-coder, SWE-smith, SWE-Gym, R2E-Gym) with license "
          "and producer. Known ones fetch only solved rows (scaffold/model narrow them, e.g. scaffold='claude-code'); "
          "any other id goes through the generic converter (messages + tool calls, conversations, bash blocks). "
          "Returns license, agents, models, model_output_terms for commercial models' outputs, and why rows did "
          "not convert. data_build includes them when the recipe's mix gives public a weight.",
          S({"dataset": {"type": "string"}, "limit": {"type": "integer", "description": "rows to read (default 500)"},
             "config": {"type": "string"}, "split": {"type": "string"},
             "scaffold": {"type": "string"}, "model": {"type": "string"},
             "where": {"type": "string", "description": "an extra dataset-viewer row filter, e.g. "
                       "\"programming_language\"='python'"},
             "include_unresolved": {"type": "boolean"}, "kaggle": {"type": "string"},
             "file": {"type": "string", "description": "Kaggle: which file (`data peek` with kaggle= lists them)"}}),
          coding_data_import,
          permission=lambda a: [("download", a.get("dataset") or f"kaggle:{a['kaggle']}")]
          if a.get("dataset") or a.get("kaggle") else []),
        T("tasks_rewrite", "Job: rewrite the instructions of tasks made from commits into the request a person "
          "would have typed, with claude-code/sonnet (the person's Claude login). Commit messages alone are often "
          "too vague for any model. Sends each commit's diff to Claude, so it needs an approved 'rewrite' step in "
          "the plan. All commit tasks by default (training and sealed alike, so tests match training; sealed text "
          "goes only to that call, never to you); task_ids to limit it. Tests are unchanged.",
          S({"task_ids": strs}), tasks_rewrite),
        T("tasks_from_history", "Job: short verified tasks from the repos' own commits: each commit that changed "
          "code and its tests, with an answer of at most max_lines (default 150) code lines in at most 5 files. The "
          "repo at the parent commit is the task; the commit's tests decide (reference passes, doing nothing fails). "
          "Local by default: the instruction is the commit message with leaks stripped. rewrite=true sends each "
          "accepted commit's diff to claude-code/sonnet (the person's Claude login) to turn it into the request a "
          "person would have typed: code leaves the machine, so only when the person agreed to that. Then the "
          "sealed split is refreshed (newest ~30% of each "
          "repo). Default repos: every repo the imported traces worked in, each once (worktrees and extra clones "
          "folded into the main clone). limit is per repo (default 200) and counts only commits not decided before, "
          "so mining again reaches older history. Each repo's test runner is read from the person's own sessions "
          "first. The result groups rejections by repo and reason with each one's command and output; "
          "environment and reference failures are retried on every run (retry=true retries all). author: an "
          "email to keep one person's commits (default every author). verifier: tests (default), auto (also "
          "code-only commits checked by a judge; training only, never sealed) or judge.",
          S({"repos": strs, "limit": {"type": "integer"}, "author": {"type": "string"},
             "since": {"type": "string"}, "rewrite": {"type": "boolean"}, "max_lines": {"type": "integer"},
             "verifier": {"type": "string", "enum": ["tests", "auto", "judge"]}, "checks": strs,
             "retry": {"type": "boolean"},
             "seal": {"type": "boolean", "description": "refresh the sealed split by date after mining (default "
                      "true); false keeps every task in training until `tasks pick` chooses the eval"}}),
          tasks_from_history,
          permission=lambda a: [("upload", "claude-code/sonnet: commit diffs")] if a.get("rewrite") else []),
        T("repo_env", "How one repo runs its tests here, and why its commits were rejected for the environment: "
          "the test runner per folder (read from the person's sessions, or set by you), and the latest "
          "environment and reference-fails rejections with their command and output. When the output shows a "
          "missing tool or dependency, fix the repo's environment in its clone with the shell, or set the runner it "
          "really uses: kind (python, js, go, rust) + runner (the command up to the test selection, e.g. "
          "'uv run pytest', 'poetry run pytest', 'pnpm vitest run'), folder for a monorepo subfolder; or "
          "test_command to run one command for every task from the repo; an empty string clears it. Then "
          "tasks_from_history again. Certification still decides every task.",
          S({"repo": {"type": "string"}, "kind": {"type": "string", "enum": ["python", "js", "go", "rust"]},
             "runner": {"type": "string"}, "folder": {"type": "string"}, "test_command": {"type": "string"},
             "note": {"type": "string"}}, ["repo"]), repo_env),
    ]



def request_training_examples(state: Path, **kwargs) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """The person's own requests to train on, one example per request: only requests that changed code and were
    seen to work (``traces_sft.left_out``); a follow-up with the requests it follows as untrained context, verified
    only on its own work. Held back, left out and low-scoring requests are decided first (``trace_examples``); a
    follow-up's context is checked too, so a sealed task's answer never comes in as context.

    From ``traces/episodes.jsonl`` (``traces_sft.episode_examples``: shell reads and writes as the tools they
    stand for, ending at the agent's own closing reply after its last work, a follow-up's context built at
    import), in the student's format, without long ones and repeats (``traces_sft.episode_rows``); the data
    recipe's request steps (``min_calls``, ``max_prose``, ``tiers``...) trim and pick from those. Traces imported
    before episodes existed have no such file: then each request from ``traces/examples.jsonl``, cut to its last
    verified work, a follow-up's context from ``traces/sessions.jsonl`` (``traces_sft.request_rows``)."""
    from opentrain.data.tasks import repo_identity
    from opentrain.recipes.data.traces_sft import episode_rows, request_rows

    held = kwargs.pop("held", None) or HeldBack(state)
    if (state / "traces" / "episodes.jsonl").exists():
        rows, dropped = session_training_examples(state, unit="episode", held=held, **kwargs)
        out, cut = episode_rows(rows)
    else:
        rows, dropped = trace_examples(state, held=held, **kwargs)
        sessions = state / "traces" / "sessions.jsonl"  # traces imported before sessions were kept: no follow-ups
        kept, cut = request_rows(rows, _read_jsonl(sessions) if sessions.exists() else None)
        out = []
        for ex in kept:
            m = ex["meta"]
            if m.get("follows"):
                when = datetime.fromisoformat(m["at"]) if m.get("at") else None
                if when and not when.tzinfo:
                    when = when.replace(tzinfo=UTC)
                why = held.reason(m.get("trace"), repo_identity(m["repo"]) if m.get("repo") else None, when, ex)
                if why:
                    cut[f"follow-up context: {why}"] = cut.get(f"follow-up context: {why}", 0) + 1
                    continue
            out.append(ex)
    for why, n in cut.items():
        dropped[why] = dropped.get(why, 0) + n
    return out, dropped


UNDECIDED = "no quality decision (not among the imported examples; import the traces again)"


def session_training_examples(state: Path, **kwargs) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply request decisions to the imported trace rows. Sealed material is removed; weak work is context only.

    ``unit`` is ``episode`` (default: ``traces/episodes.jsonl``, one standalone request per row) or ``session``
    (``traces/sessions.jsonl``, every request of a session in one row, earlier ones as context). Traces imported
    before episodes existed have no episodes file and train as sessions until they are imported again.

    A request with no decision (no row of its own in ``traces/examples.jsonl``, so no quality score and no
    choice of the person's) is left out like a low-scoring one whenever a score floor, ``themes_only`` or ``top``
    is in effect (the default floor is): it was never shown to be good work."""
    import copy

    from opentrain.data.tasks import repo_identity
    from opentrain.data.traces.quality import DEFAULT_MIN_SCORE

    held = kwargs.pop("held", None)
    chat_cap = kwargs.pop("max_chat_fraction", None)
    unit = kwargs.pop("unit", "episode")
    if unit not in ("episode", "session"):
        raise ValueError("unit is episode or session")
    note: dict[str, Any] = {}
    path = state / "traces" / ("episodes.jsonl" if unit == "episode" else "sessions.jsonl")
    if unit == "episode" and not path.exists():
        path = state / "traces" / "sessions.jsonl"
        if path.exists():
            note = {"warning": "imported before episodes: training on whole sessions; re-import traces for episodes"}
    if not path.exists():
        kept, dropped = trace_examples(state, **kwargs)
        return kept, {**dropped, "warning": "re-import traces for whole-session training"}
    held = held or HeldBack(state)
    review: list[dict[str, Any]] = []
    _, dropped = trace_examples(state, review=review, held=held, **kwargs)
    decisions = {r["key"]: r for r in review if not r["ex"].get("meta", {}).get("repaired")}
    floor = DEFAULT_MIN_SCORE if kwargs.get("min_score") is None else float(kwargs["min_score"])
    undecided = UNDECIDED if (floor > 0 or kwargs.get("themes_only") or kwargs.get("top") is not None) else None
    out = []
    for original in _read_jsonl(path):
        if held.whole_session(original["meta"]["trace"]):
            continue  # before the copy: a held-back session is dropped whole
        row = copy.deepcopy(original)
        meta = row["meta"]
        messages = row["messages"]
        repo = repo_identity(meta["repo"]) if meta.get("repo") else None
        part, spans = [messages[0]], []

        def flush(row=row, meta=meta, messages=messages):
            nonlocal part, spans
            if any(m.get("role") == "assistant" and m.get("train", True) for m in part):
                out.append({**row, "messages": part, "meta": {**meta, "requests": spans, "edits": any(s.get("edits") for s in spans)}})
            part, spans = [messages[0]], []

        for request in meta["requests"]:
            chunk = messages[request["start"]:request["end"]]
            decision = decisions.get(request["key"])
            at = request.get("at")
            when = datetime.fromisoformat(at) if at else None
            if when and not when.tzinfo:
                when = when.replace(tzinfo=UTC)
            if held.reason(meta["trace"], repo, when, {"messages": chunk}) or (decision and decision["sealed"]):
                flush()
                continue
            if (decision and decision["out"]) or (decision is None and undecided):
                if decision is None and any(m["role"] == "assistant" and m.get("train", True) for m in chunk):
                    dropped[undecided] = dropped.get(undecided, 0) + 1
                for m in chunk:
                    if m["role"] == "assistant":
                        m["train"] = False
            start = len(part)
            part.extend(chunk)
            spans.append({**request, "start": start, "end": len(part)})
        flush()
    if chat_cap is not None:
        if not 0 <= float(chat_cap) <= 1:
            raise ValueError("max_chat_fraction must be between 0 and 1")
        chat, other = [], 0
        for row in out:
            for request in row["meta"]["requests"]:
                chunk = row["messages"][request["start"]:request["end"]]
                if not any(m["role"] == "assistant" and m.get("train", True) for m in chunk):
                    continue
                if request.get("tag") == "chat":
                    chat.append(chunk)
                else:
                    other += 1
        limit = len(chat) if chat_cap == 1 else int(other * chat_cap / (1 - chat_cap))
        for chunk in chat[limit:]:
            for message in chunk:
                if message["role"] == "assistant":
                    message["train"] = False
        dropped["chat requests masked by cap"] = max(0, len(chat) - limit)
        out = [row for row in out if any(m["role"] == "assistant" and m.get("train", True)
                                        for m in row["messages"])]
    return out, {**dropped, **note}

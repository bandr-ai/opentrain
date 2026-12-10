"""The personal eval: what a person's own coding model is judged on, in one place.

A person's own model is only worth having if it is better at what *they* care about, so the eval is theirs:

- **Every signal their history holds**, not only commits with tests. Each kind is a track:

  =========  ==============================================================  ======================
  track      item                                                            needs
  =========  ==============================================================  ======================
  tasks      a commit or session, run in its repo; its tests decide          a repo that runs
  files      which files a request will edit (from their sessions; F1)       nothing to run
  command    the next workflow command in a session (exact or close)         nothing to run
  custom     items they write themselves, judged by their reference/rules    nothing to run
  =========  ==============================================================  ======================

- **Aimed where they point it**: ``focus`` says what they care about in their words and which repos (and
  folders) count; ``rules`` say how they want work done (their CLAUDE.md, the pushback they keep giving);
  ``balance: equal`` weighs each repo the same (no repo seals more than its share of tasks, and scores carry
  the mean of the per-repo pass rates beside the pooled one).

- **Sealed once, the same way for every track**: each repo has one cutoff date. Work in that repo from the
  cutoff on is test in every track (a sealed task, a sealed ``files`` row) and is never trained on in any
  form: not as a task, not as a trace example, not as a row. Without one seal, a session could be test in
  one track and training data in another, and the score would measure memory.

The cutoff is set when a repo is first seen (the newest ``sealed`` share of its work, from the Trainfile).
It may move earlier to seal more while nothing has been trained, and never moves after that.

State: ``<state>/personal_eval/{seal.json, spec.json, sealed_sessions.json}``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from opentrain.kernel.state import read_json, write_json

DIR = "personal_eval"
READY = 50
"""Sealed items a track needs before a before/after on it can be told from luck at a useful size: at 50, a
95% interval on a pass rate near 50% is about +/-14 points; at 15 it is +/-25."""
ROUGH = 15
DATASETS = {"files": "personal-files", "command": "personal-command", "custom": "personal-custom"}


def _path(state: Path, name: str) -> Path:
    return Path(state) / DIR / name


def _load(state: Path, name: str, default: Any) -> Any:
    return read_json(_path(state, name), default)


def _save(state: Path, name: str, data: Any) -> None:
    write_json(_path(state, name), data)


def _aware(when: datetime) -> datetime:
    return when if when.tzinfo else when.replace(tzinfo=UTC)


# ---------------------------------------------------------------------------------------------- the seal


def _seal(state: Path) -> dict[str, dict[str, str]]:
    """The seal as stored: repo identity -> {name, since}. Every reader goes through here."""
    return _load(state, "seal.json", {})


def _parse(raw: dict[str, dict[str, str]]) -> dict[str, datetime]:
    return {k: datetime.fromisoformat(v["since"]) for k, v in raw.items()}


def cutoffs(state: Path) -> dict[str, datetime]:
    """Each repo's cutoff (by repo identity): its work from then on is sealed."""
    return _parse(_seal(state))


def _trained(state: Path) -> bool:
    """Whether any model has been trained in this project: from then on cutoffs never move."""
    from opentrain.evals.registry import Registry

    try:
        return any(not getattr(v, "is_prompt", False) for v in Registry(state).versions())
    except Exception:  # noqa: BLE001 - an unreadable registry must not unseal anything
        return True


def ensure_cutoffs(state: Path, work: dict[str, list[datetime]], fraction: float,
                   names: dict[str, str] | None = None) -> dict[str, datetime]:
    """The cutoff of every repo in ``work`` (repo identity -> when each piece of its work happened).

    A repo seen for the first time gets the cutoff that seals its newest ``fraction`` of work. A known
    repo keeps its cutoff, except that it may move earlier (sealing more) while nothing has been trained."""
    from opentrain.data.bench.split import split_by_date
    from opentrain.data.tasks import store_lock

    with store_lock(state):  # one writer: the task split and a track build may run at once
        raw = _seal(state)
        frozen = None
        for ident, whens in work.items():
            if len(whens) < 2:
                continue  # one piece of work: training needs it more than a one-item test
            want = split_by_date([(str(i), _aware(w)) for i, w in enumerate(whens)], fraction).cutoff
            have = raw.get(ident)
            if have is None:
                raw[ident] = {"name": (names or {}).get(ident, ident), "since": want.isoformat()}
            elif want < datetime.fromisoformat(have["since"]):
                frozen = _trained(state) if frozen is None else frozen
                if not frozen:
                    have["since"] = want.isoformat()
        _save(state, "seal.json", raw)
    return _parse(raw)


def is_sealed(seal: dict[str, datetime], repo_ident: str | None, when: datetime | None) -> bool:
    """Whether work in this repo at this time belongs to the eval. Unknown repos and times are not sealed
    here (the task seal and the footprints still apply)."""
    if not repo_ident or when is None or repo_ident not in seal:
        return False
    return _aware(when) >= seal[repo_ident]


def sealed_sessions(state: Path) -> set[str]:
    """Sessions whose rows are test in a track: never trained on."""
    return set(_load(state, "sealed_sessions.json", []))


# ---------------------------------------------------------------------------------------------- the spec


BALANCES = ("pooled", "equal")


def spec(state: Path) -> dict[str, Any]:
    return _load(state, "spec.json", {"about": "", "repos": [], "folders": [], "rules": []})


def set_focus(state: Path, *, about: str | None = None, repos: list[str] | None = None,
              folders: list[str] | None = None, rules: list[str] | None = None,
              balance: str | None = None) -> dict[str, Any]:
    """What the person cares about. ``repos``: the repos that count (paths; empty = all their repos).
    ``folders``: repo-relative folders that count (``web/``, ``api/billing``). ``rules``: how they want work
    done, in their words; they judge their own items and are shown beside every score. ``balance``:
    "equal" weighs every repo the same in the sealed tasks and their score; "pooled" (the default) counts
    every task once, so a repo with more tasks weighs more."""
    if balance is not None and balance not in BALANCES:
        raise ValueError(f"balance is one of {', '.join(BALANCES)}")
    s = spec(state)
    if balance is not None:
        s["balance"] = balance
    if about is not None:
        s["about"] = about.strip()
    if repos is not None:
        s["repos"] = [str(Path(r).expanduser()) for r in repos if r.strip()]
    if folders is not None:
        s["folders"] = [f.strip().strip("/") for f in folders if f.strip()]
    if rules is not None:
        s["rules"] = [r.strip() for r in rules if r.strip()]
    s["updated"] = datetime.now(UTC).isoformat(timespec="seconds")
    _save(state, "spec.json", s)
    if rules is not None:  # the person's own items are judged by their current rules
        from opentrain.data.datasets import DatasetError, Datasets

        try:
            Datasets(state).update_meta(DATASETS["custom"], grader=custom_grader(state))
        except DatasetError:
            pass
    return s


def focus_repos(state: Path) -> list[str]:
    return list(spec(state).get("repos") or [])


def _in_folders(paths: Iterable[str], folders: list[str]) -> bool:
    return not folders or any(p == f or p.startswith(f + "/") for p in paths for f in folders)


def repo_notes(state: Path, limit: int = 3000) -> dict[str, str]:
    """The CLAUDE.md / AGENTS.md of each focus repo: where a person's rules usually already are."""
    out = {}
    for r in focus_repos(state):
        for name in ("CLAUDE.md", "AGENTS.md"):
            p = Path(r) / name
            if p.is_file():
                out[f"{Path(r).name}/{name}"] = p.read_text(errors="replace")[:limit]
    return out


# ---------------------------------------------------------------------------------------------- building


def build(state: Path, traces: list[Any], fraction: float) -> dict[str, Any]:
    """(Re)build the session tracks (files, command) under the one seal and the person's focus.

    Repos with no cutoff yet get one from their sessions' dates. Rows already in a track keep their side
    (once sealed, always sealed). With focus folders, a request counts only when it edited a file in one."""
    from opentrain.data.tasks import repo_identity
    from opentrain.evals import tracks as eval_tracks
    from opentrain.recipes.data.traces_sft import work_root

    s = spec(state)
    wanted = {repo_identity(r) for r in s.get("repos") or []}
    roots: dict[str, str | None] = {}
    ident: dict[str, str | None] = {}
    work: dict[str, list[datetime]] = {}
    names: dict[str, str] = {}
    for t in traces:
        root = roots[t.trace_id] = work_root(t)
        i = ident[t.trace_id] = repo_identity(root) if root else None
        if i and t.started_at:
            work.setdefault(i, []).append(t.started_at)
            names.setdefault(i, Path(root).name)
    seal = ensure_cutoffs(state, work, fraction, names)
    built = eval_tracks.build(traces, lambda t: is_sealed(seal, ident.get(t.trace_id), t.started_at),
                              keep=lambda t: not wanted or ident.get(t.trace_id) in wanted, roots=roots)
    folders = s.get("folders") or []
    if folders:  # a request outside the folders they care about is not their eval (nor this track's data)
        kept = {r["request"] for split in built["tracks"]["files"].values() for r in split
                if _in_folders(r["answer"].splitlines(), folders)}
        for split in built["tracks"].values():
            for side in split:
                split[side] = [r for r in split[side] if r["request"] in kept]
    saved = eval_tracks.save(state, built, {k: DATASETS[k] for k in ("files", "command")})
    _save(state, "sealed_sessions.json", sorted(sealed_sessions(state) | set(built["sealed_sessions"])))
    return {"sessions": built["sessions"], "sealed_sessions": len(built["sealed_sessions"]),
            "opentrain_own_skipped": built["opentrain_own_skipped"], "tracks": saved}


def add_items(state: Path, items: list[dict[str, Any]]) -> dict[str, Any]:
    """The person's own items: ``{prompt, reference?}`` each, all sealed (they are the eval, never training
    data). Judged against the reference and the person's rules."""
    from opentrain.data.datasets import Datasets

    rows = []
    for i, it in enumerate(items):
        prompt = str(it.get("prompt") or "").strip()
        if not prompt:
            raise ValueError(f"item {i + 1} has no prompt")
        rows.append({"prompt": prompt, "answer": str(it.get("reference") or "")})
    ds = Datasets(state)
    name = DATASETS["custom"]
    out = ds.add(name, rows, input_key="prompt", output_key="answer", heldout=1.0,
                 description="Items the person wrote for their own eval", source={"from": "the person"})
    ds.update_meta(name, grader=custom_grader(state))
    return {"dataset": name, "added": out["added_heldout"], "duplicates": out["duplicates"],
            "sealed": ds.meta(name)["counts"]["heldout"]}


def custom_grader(state: Path) -> dict[str, Any]:
    rules = spec(state).get("rules") or []
    rubric = ("Score the answer for this person. It passes when it does what the request asks, at least as well "
              "as the reference answer when there is one"
              + (", and follows their rules:\n" + "\n".join(f"- {r}" for r in rules) if rules else "."))
    return {"type": "judge", "rubric": rubric}


# ---------------------------------------------------------------------------------------------- the report


def _half(n: int) -> float | None:
    return round(100 * 1.96 * math.sqrt(0.25 / n), 1) if n else None


def _trust(n: int) -> str:
    return "ready" if n >= READY else "rough" if n >= ROUGH else "too small"


def report(state: Path) -> dict[str, Any]:
    """How good the personal eval is right now, track by track: sealed items, training items, repos, the
    interval a score on them carries, and the latest score of each model scored on it. Ids and counts only:
    nothing of a sealed item's content."""
    from collections import Counter

    from opentrain.data.datasets import DatasetError, Datasets
    from opentrain.data.tasks import HeldoutStore, Store, is_judged_task, store_mix, task_source
    from opentrain.evals.datasets import latest, list_evals

    tracks: dict[str, dict[str, Any]] = {}
    held = [t for t in HeldoutStore(state) if not is_judged_task(t) and not t.start_patch]
    s = spec(state)
    tracks["tasks"] = {"sealed": len(held), "training": len(Store(state).ids()), "repos": store_mix(state)["by_repo"],
                       "by_source": dict(Counter(task_source(t) for t in held)),
                       "balance": s.get("balance") or "pooled", "scored_with": "eval_request"}
    ds = Datasets(state)
    for track, name in DATASETS.items():
        try:
            counts = ds.meta(name).get("counts") or {}
        except DatasetError:
            continue
        scores: dict[str, float] = {}
        for target in dict.fromkeys(e["target"] for e in list_evals(state, name) if e["split"] == "heldout"):
            ev = latest(state, name, target)  # the eval that speaks for it: most rows, current grader
            if ev:
                scores[target] = round(ev["summary"].get("mean_score", 0.0), 3)
        tracks[track] = {"sealed": counts.get("heldout", 0), "training": counts.get("train", 0),
                         "dataset": name, "scores": scores, "scored_with": f"dataset_eval {name}"}
    for t in tracks.values():
        t["ci95_points"], t["trust"] = _half(t["sealed"]), _trust(t["sealed"])
    ready = [k for k, t in tracks.items() if t["trust"] == "ready"]
    total = sum(t["sealed"] for t in tracks.values())
    if not total:
        verdict = "No personal eval yet: build it (personal_eval with step build) and mine tasks from their history."
    else:
        parts = ", ".join(f"{k} {t['sealed']} ({t['trust']})" for k, t in tracks.items())
        verdict = (f"Personal eval: {parts}. "
                   + (f"Trustworthy on {', '.join(ready)}." if ready
                      else f"No track has {READY} sealed items yet: a difference on it may be luck."))
    if not (s.get("about") or s.get("repos") or s.get("rules")):
        verdict += " Focus not set: it measures all their work equally (personal_eval with step focus)."
    sealed_repos = {k: v["sealed"] for k, v in tracks["tasks"]["repos"].items() if v["sealed"]}
    if (len(sealed_repos) > 1 and s.get("balance") != "equal"
            and max(sealed_repos.values()) > len(held) / 2):
        top = max(sealed_repos, key=sealed_repos.__getitem__)
        verdict += (f" {sealed_repos[top]} of {len(held)} sealed tasks are from {top}: a pooled score mostly "
                    "measures that repo. If every repo should count the same, personal_eval step focus with "
                    "balance equal.")
    return {"focus": {k: s.get(k) for k in ("about", "repos", "folders", "balance")},
            "rules": len(s.get("rules") or []),
            "tracks": tracks, "sealed_total": total, "ready_tracks": ready, "verdict": verdict,
            "cutoffs": {v.get("name", k): v["since"][:10] for k, v in _seal(state).items()}}


def repo_scores(state: Path, scores: list[Any]) -> dict[str, Any]:
    """Pass rate on the sealed tasks of each repo; with balance equal, also their mean, each repo counted
    once (the macro pass rate), shown beside the pooled pass rate. Repo names and rates only."""
    from opentrain.data.tasks import HeldoutStore, repo_identity, repo_names

    held = list(HeldoutStore(state))
    repo = {t.task_id: repo_identity(t.repo) for t in held}  # by identity: two repos named "sdk" stay apart
    names = repo_names(t.repo for t in held)
    tally: dict[str, list[int]] = {}
    for sc in scores:
        if sc.graded and sc.task_id in repo:
            n = tally.setdefault(repo[sc.task_id], [0, 0])
            n[0] += bool(sc.passed)
            n[1] += 1
    rates = dict(sorted((names[r], round(p / n, 4)) for r, (p, n) in tally.items()))
    out: dict[str, Any] = {"pass_rate_by_repo": rates}
    if spec(state).get("balance") == "equal" and rates:
        out["macro_pass_rate"] = round(sum(rates.values()) / len(rates), 4)
    return out

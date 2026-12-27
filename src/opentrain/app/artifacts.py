"""Artifacts: the pages that lead the work. Each stage of post-training ends in one. A page asks the
person something only when it is theirs to decide (spending on a plan, what goes live); everything
else the agent decides and the page just shows.

An artifact is a versioned page of blocks, kept under ``<state>/artifacts/<id>/v<n>.json``. Two kinds
are built from what OpenTrain already knows (``data_card``: what the model will learn from;
``eval_comparison``: whether it got better). Any other kind (a recipe plan, a run page, a release, or
something no one planned for) is written by the agent from the same blocks, so a new artifact never
needs new code. Every save is a new version; a decision is recorded on the version it was made on.

A decision may carry ``approves: {needs, cost_usd}``: choosing its first option is the person's
go-ahead for that whole plan, so its gated actions and spending (up to about ``cost_usd``) are granted
to the session that made the page and nothing asks again for them.

Blocks (``type`` plus fields):

* ``text``     ``text``: paragraphs; ``**bold**`` and ``code`` render.
* ``stats``    ``items: [{label, value, note?}]``: the numbers that matter, large.
* ``bars``     ``title?``, ``items: [{label, value, max?, note?}]``: one bar per row.
* ``table``    ``columns: [..]``, ``rows: [[..]]``.
* ``samples``  ``items: [{title?, left_label, left, right_label, right}]``: two answers side by side.
* ``list``     ``title?``, ``items: [..]``.

Held-out tasks stay sealed here as everywhere: an artifact may name them and show pass or fail, never
their content or a model's answer to them.
"""

from __future__ import annotations

import functools
import json
import re
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from opentrain.kernel.state import read_jsonl, write_json

ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
BLOCKS = {
    "text": ("text",),
    "stats": ("items",),
    "bars": ("items",),
    "chart": ("series",),
    "flow": ("steps",),
    "funnel": ("items",),
    "split": ("items",),
    "matrix": ("rows", "columns", "values"),
    "table": ("columns", "rows"),
    "samples": ("items",),
    "list": ("items",),
    "callout": ("text",),
    "html": ("html",),
}
LISTS = {"stats": "items", "bars": "items", "table": "rows", "samples": "items", "list": "items", "chart": "series",
         "flow": "steps", "funnel": "items", "split": "items", "matrix": "values"}

MAX_HTML = 200_000
BUILTIN = ("data_card", "eval_comparison")
MAX_BYTES = 2_000_000


class ArtifactError(ValueError):
    pass


class StaleVersion(ArtifactError):
    """A decision made on a version that is no longer the latest: the page changed under the person."""

    def __init__(self, aid: str, seen: int, current: int):
        super().__init__(f"{aid} was updated to v{current} after you opened v{seen}. Read the current version, "
                         "then decide again.")
        self.id, self.seen, self.current = aid, seen, current


# ---------------------------------------------------------------------------- events
#
# The server wires each project's event stream here (``publish_to``), so a page saved or decided by the agent, a
# job or a click tells every open app at once (``artifact.saved`` / ``artifact.decided``) instead of waiting for
# its next poll. Without a stream (the CLI, most tests) nothing is sent.

_PUBLISH: dict[str, Callable[[str, dict[str, Any]], Any]] = {}


def publish_to(state: Path, fn: Callable[[str, dict[str, Any]], Any] | None) -> None:
    """Send this project's artifact events to ``fn(type, data)``; None stops them."""
    key = str(Path(state).resolve())
    if fn is None:
        _PUBLISH.pop(key, None)
    else:
        _PUBLISH[key] = fn


def _emit(state: Path, type: str, art: dict[str, Any]) -> None:
    fn = _PUBLISH.get(str(Path(state).resolve()))
    if fn is None:
        return
    data = {"id": art["id"], "version": art.get("version"), "kind": art.get("kind"),
            "session_id": art.get("session_id"), "tab": art.get("tab")}
    if type == "artifact.decided":
        data["chosen"] = (art.get("decision") or {}).get("chosen")
    try:
        fn(type, data)
    except Exception:  # noqa: BLE001 - telling the app is best effort; the saved page is what counts
        pass


def _root(state: Path) -> Path:
    return state / "artifacts"


_LOCK = threading.RLock()  # one writer at a time: a save and a click never overwrite each other


def _locked(fn):
    @functools.wraps(fn)
    def run(*a: Any, **kw: Any) -> Any:
        with _LOCK:
            return fn(*a, **kw)
    return run


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def check_blocks(blocks: Any) -> list[dict[str, Any]]:
    if not isinstance(blocks, list) or not blocks:
        raise ArtifactError("blocks must be a non-empty list")
    for i, b in enumerate(blocks):
        if not isinstance(b, dict) or b.get("type") not in BLOCKS:
            raise ArtifactError(f"block {i}: type must be one of {', '.join(BLOCKS)}")
        missing = [k for k in BLOCKS[b["type"]] if k not in b]
        if missing:
            raise ArtifactError(f"block {i} ({b['type']}): needs {', '.join(missing)}")
        key = LISTS.get(b["type"])
        if key and not isinstance(b.get(key), list):
            raise ArtifactError(f"block {i} ({b['type']}): {key} must be a list")
        if b["type"] == "chart":
            if b.get("kind", "line") not in ("line", "bar"):
                raise ArtifactError(f"block {i} (chart): kind is line or bar")
            for s in b["series"]:
                pts = s.get("points") if isinstance(s, dict) else None
                if not isinstance(pts, list) or not pts or not all(isinstance(p, list) and len(p) == 2 for p in pts):
                    raise ArtifactError(f"block {i} (chart): each series needs points: [[x, y], ...]")
        if b["type"] == "matrix":
            if not isinstance(b["rows"], list) or not isinstance(b["columns"], list) \
                    or len(b["values"]) != len(b["rows"]) \
                    or not all(isinstance(r, list) and len(r) == len(b["columns"]) for r in b["values"]):
                raise ArtifactError(f"block {i} (matrix): values has one list per row, one number per column")
        if b["type"] == "html":
            if not isinstance(b["html"], str) or len(b["html"]) > MAX_HTML:
                raise ArtifactError(f"block {i} (html): a string of static HTML and CSS, at most 200 KB")
            from opentrain.app.artifact_page import clean_html
            b["html"] = clean_html(b["html"])
        if b["type"] == "callout" and b.get("tone", "info") not in ("good", "warn", "bad", "info"):
            raise ArtifactError(f"block {i} (callout): tone is good, warn, bad or info")
    return blocks


def _decision(d: Any) -> dict[str, Any] | None:
    if d is None:
        return None
    if not isinstance(d, dict) or not d.get("question") or not isinstance(d.get("options"), list) \
            or not 2 <= len(d["options"]) <= 5 or not all(isinstance(o, str) and o for o in d["options"]):
        raise ArtifactError("decision needs a question and 2-5 option labels")
    if d.get("default") is not None:
        raise ArtifactError("a page asks only what the person must decide (spending, what goes live). If you "
                            "would pick a default, decide it yourself, leave out the decision and say what you chose")
    out = {"question": str(d["question"]), "options": list(d["options"])}
    if d.get("approves") is not None:
        from opentrain.kernel.proposals import GRANTABLE

        ap = d["approves"]
        needs = ap.get("needs") if isinstance(ap, dict) else None
        cost = ap.get("cost_usd", 0) if isinstance(ap, dict) else None
        if not isinstance(needs, list) or not needs or any(n not in GRANTABLE for n in needs) \
                or not isinstance(cost, (int, float)) or cost < 0:
            raise ArtifactError(f"approves is {{needs: [{', '.join(GRANTABLE)}], cost_usd}}: what choosing the "
                                "first option lets the plan do without asking again")
        out["approves"] = {"needs": list(dict.fromkeys(needs)), "cost_usd": round(float(cost), 4)}
    return out


@_locked
def save(state: Path, *, kind: str, title: str, blocks: list[dict[str, Any]], summary: str = "",
         decision: dict[str, Any] | None = None, links: list[str] | None = None, id: str | None = None,
         source: str = "agent", session_id: str | None = None, tab: str | None = None) -> dict[str, Any]:
    """Save a new artifact, or a new version of ``id``. Returns it.

    ``tab``: the chat tab the page belongs in (live, data, metrics, runs). A page with a tab shows inside
    that tab, not as a tab of its own, and making the same kind again in the same chat and tab updates
    it in place: one data page per run that keeps up, not a new page each time."""
    kind = (kind or "").strip()
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,40}", kind):
        raise ArtifactError("kind is a short snake_case name (data_card, recipe_plan, run_page, ...)")
    if not title or not str(title).strip():
        raise ArtifactError("an artifact needs a title")
    if tab is not None and tab not in TABS:
        raise ArtifactError(f"tab is one of {', '.join(TABS)}")
    if kind not in ("canonical_plan", "experiment") and session_id and not tab and not (id and (latest(state, id) or {}).get("tab")):
        tab = tab_for(kind)  # a chat's page always lives in one of its tabs, never as a page of its own
    if tab and not id and session_id and not decision:
        # a page that shows updates in place; one that asks a decision is its own record, never merged
        same = next((a for a in list_all(state) if a.get("session_id") == session_id and a.get("tab") == tab
                     and a["kind"] == kind and not a.get("decision")), None)
        id = same["id"] if same else None
    aid = id or _new_id(state, kind)
    if not ID.match(aid):
        raise ArtifactError(f"bad artifact id {aid!r}")
    prev = latest(state, aid)
    if prev and session_id and prev.get("session_id") and prev["session_id"] != session_id:
        # another chat's page: this chat gets its own, never a new version of theirs (or their decision)
        aid, prev = _new_id(state, kind), None
    if prev and prev["kind"] != kind:
        raise ArtifactError(f"{aid} is a {prev['kind']}, not a {kind}")
    known = {a["id"] for a in list_all(state)}
    links = [x for x in (links or []) if x != aid]
    unknown = [x for x in links if x not in known]
    if unknown:
        raise ArtifactError(f"no artifact {', '.join(unknown)} to link to")
    art = {"id": aid, "kind": kind, "title": str(title).strip()[:200], "summary": str(summary)[:2000],
           "version": (prev["version"] + 1) if prev else 1, "created": _now(), "source": source,
           "blocks": check_blocks(blocks), "decision": _decision(decision), "links": links}
    if session_id:
        art["session_id"] = session_id
    if tab or (prev or {}).get("tab"):
        art["tab"] = tab or prev["tab"]
    if len(json.dumps(art, default=str)) > MAX_BYTES:
        raise ArtifactError("artifact too large (2 MB): clip samples or tables")
    write_json(_root(state) / aid / f"v{art['version']}.json", art)
    _emit(state, "artifact.saved", art)
    return art


TABS = ("live", "data", "metrics", "runs")
"""The chat's own tabs a page can live in."""


def tab_for(kind: str) -> str:
    """The tab a kind of page belongs in when the agent did not say: data pages in Data, scores and
    comparisons in Metrics, runs and releases in Runs, everything else in Live."""
    k = kind.lower()
    if k.startswith(("data", "trace", "task", "dataset", "recipe_data")):
        return "data"
    if k.startswith(("eval", "score", "metric", "compar", "result", "chart")):
        return "metrics"
    if k.startswith(("run", "release", "job", "train", "version", "cost")):
        return "runs"
    return "live"


def delete_for_session(state: Path, session_id: str) -> int:
    """Remove every page a chat made (all versions). Pages without a chat (the data card) stay."""
    import shutil

    gone = 0
    with _LOCK:
        for d in _root(state).iterdir() if _root(state).is_dir() else []:
            a = latest(state, d.name)
            if a and a.get("session_id") == session_id:
                shutil.rmtree(d, ignore_errors=True)
                _emit(state, "artifact.deleted", a)
                gone += 1
    return gone


def _new_id(state: Path, kind: str) -> str:
    base = kind.replace("_", "-")
    n = 1
    while (_root(state) / f"{base}-{n}").exists():
        n += 1
    return f"{base}-{n}"


def _versions(state: Path, aid: str) -> list[Path]:
    d = _root(state) / aid
    if not ID.match(aid) or not d.is_dir():
        return []
    return sorted(d.glob("v*.json"), key=lambda p: int(p.stem[1:]) if p.stem[1:].isdigit() else 0)


def latest(state: Path, aid: str) -> dict[str, Any] | None:
    vs = _versions(state, aid)
    return json.loads(vs[-1].read_text()) if vs else None


def get(state: Path, aid: str, version: int | None = None) -> dict[str, Any]:
    vs = _versions(state, aid)
    if not vs:
        raise ArtifactError(f"no artifact {aid!r}")
    if version is None:
        return json.loads(vs[-1].read_text())
    p = _root(state) / aid / f"v{int(version)}.json"
    if not p.exists():
        raise ArtifactError(f"{aid} has no version {version} (latest {len(vs)})")
    return json.loads(p.read_text())


def list_all(state: Path) -> list[dict[str, Any]]:
    """Every artifact's latest version, newest first, without its blocks."""
    out = []
    root = _root(state)
    for d in root.iterdir() if root.is_dir() else []:
        try:
            a = latest(state, d.name)
        except (OSError, ValueError):
            continue  # a page that cannot be read (cut short, half written) is left out, the others listed
        if a:
            out.append({k: a.get(k) for k in ("id", "kind", "title", "summary", "version", "created", "source",
                                               "links", "session_id", "tab")} | {"decision": a.get("decision")})
    return sorted(out, key=lambda a: a["created"] or "", reverse=True)


@_locked
def decide(state: Path, aid: str, option: str, note: str = "", by: str = "person",
           version: int | None = None) -> dict[str, Any]:
    """Record the decision on the latest version (in place: it is part of that version's record).
    With ``version``, only if that is still the latest."""
    vs = _versions(state, aid)
    if not vs:
        raise ArtifactError(f"no artifact {aid!r}")
    art = json.loads(vs[-1].read_text())
    if version is not None and art["version"] != version:
        raise StaleVersion(aid, int(version), art["version"])
    d = art.get("decision")
    if not d:
        raise ArtifactError(f"{aid} asks for no decision")
    if not option and str(note).strip():  # they answered in their own words instead of picking an option
        option = IN_WORDS
    elif option not in d["options"]:
        raise ArtifactError(f"choose one of: {', '.join(d['options'])}")
    if d.get("chosen"):
        raise ArtifactError(f"{aid} was already decided: {d['chosen']}")
    d.update(chosen=option, note=str(note)[:2000], by=by, at=_now())
    write_json(vs[-1], art)
    _emit(state, "artifact.decided", art)
    return art


IN_WORDS = "Answered in their words"


def answer_in_words(state: Path, session_id: str, text: str) -> list[str]:
    """A message typed in the chat while this chat's pages wait on a decision is the answer to them: close
    each as answered in their words (no option, so nothing is approved), so none stays open as a question
    nobody can answer any more."""
    if _a_question(text):  # "how's it going?" asks something; it answers nothing
        return []
    open_ = [a for a in list_all(state) if a.get("session_id") == session_id
             and (a.get("decision") or {}) and not a["decision"].get("chosen")]
    if not open_:
        return []
    newest = max(open_, key=lambda a: (a.get("created") or "", a["id"]))
    try:
        decide(state, newest["id"], "", text)  # the page on screen now; older ones stay for the agent to settle
    except ArtifactError:
        return []
    return [newest["id"]]


_ASKS = re.compile(r"^\s*(how|what|why|when|where|which|who|is|are|was|were|can|could|did|does|do|will|any|status)\b",
                   re.I)


def _a_question(text: str) -> bool:
    t = (text or "").strip()
    return not t or t.endswith("?") or bool(_ASKS.match(t))


def approval(art: dict[str, Any]) -> dict[str, Any] | None:
    """What the decision just made approves: its ``approves`` when the first option (the go-ahead) was chosen."""
    d = art.get("decision") or {}
    if d.get("approves") and d.get("chosen") == d["options"][0]:
        return d["approves"]
    return None


# ---------------------------------------------------------------------------- built-in artifacts


AGENTS = {"claude-code": "Claude Code", "codex": "Codex", "opencode": "opencode", "gemini-cli": "Gemini CLI",
          "cursor": "Cursor", "cline": "Cline", "aider": "aider", "pi": "pi", "copilot": "GitHub Copilot",
          "grok": "Grok"}
MOMENTS = {"pushback": "pushback, to review", "interrupted": "stopped by you", "failing_check": "a check kept failing",
           "churn": "same file, again", "tool_errors": "tool errors"}


def dataset_card(state: Path, name: str, *, session_id: str | None = None) -> dict[str, Any]:
    """What the model will learn from when the data is a dataset: rows to train on and kept back, references,
    how answers are graded, how long prompts and answers are, and one example (a training row: held-out rows
    stay sealed)."""
    import statistics

    from opentrain.data.datasets import DatasetError, Datasets, prompt_text, reference_of

    ds = Datasets(state)
    try:
        meta, rows, held = ds.meta(name), ds.rows(name), ds.heldout_rows(name)
    except DatasetError as exc:
        raise ArtifactError(str(exc)) from None
    if not rows and not held:
        raise ArtifactError(f"{name} has no rows yet: data import or data add first")
    labelled = sum(1 for r in rows if reference_of(r))
    plen = [len(prompt_text(r)) for r in rows] or [0]
    rlen = [len(reference_of(r) or "") for r in rows if reference_of(r)] or [0]
    grader = meta.get("grader")
    blocks: list[dict[str, Any]] = [
        {"type": "stats", "items": [
            {"label": "rows to train on", "value": len(rows), "note": f"{labelled} with a reference answer"},
            {"label": "rows kept back", "value": len(held), "note": "sealed: only the evaluator reads them"},
            {"label": "graded by", "value": (grader or {}).get("type", "not set"),
             "tone": "good" if grader else "warn", "note": "" if grader else "set one with data edit grader="},
            {"label": "prompt length", "value": f"{int(statistics.median(plen))} chars",
             "note": f"longest {max(plen)}; reference median {int(statistics.median(rlen))} chars"}]},
    ]
    if rows:
        ex = rows[0]
        blocks.append({"type": "samples", "title": "One training row",
                       "items": [{"left_label": "prompt", "left": prompt_text(ex)[:1200],
                                   "right_label": "reference", "right": (reference_of(ex) or "(no reference)")[:1200]}]})
    if held and len(held) < 50:
        blocks.append({"type": "callout", "tone": "warn", "title": f"{len(held)} held-out rows is few",
                       "text": "A row or two either way is noise at this size: add evaluation rows before claiming a win."})
    return save(state, kind="data_card", id=None if session_id else f"data-card-{name}", source="opentrain",
                title=f"{name}: {len(rows)} rows to learn from",
                summary=f"{len(rows)} training rows ({labelled} labelled), {len(held)} held out; graded by "
                        f"{(grader or {}).get('type', 'nothing yet')}.",
                blocks=blocks, session_id=session_id, tab="data" if session_id else None)


def data_card(state: Path, *, id: str | None = None, session_id: str | None = None,
              dataset: str | None = None) -> dict[str, Any]:
    """What the model will learn from: a dataset's rows (``dataset``), or the imported traces, how each request
    ended, what is trained."""
    from collections import Counter

    if dataset:
        return dataset_card(state, dataset, session_id=session_id)
    d = state / "traces"
    index, examples, moments = (read_jsonl(d / f"{name}.jsonl", tolerant=True)
                                for name in ("index", "examples", "moments"))
    if not index:
        from opentrain.data.datasets import Datasets

        names = Datasets(state).names()
        if len(names) == 1:  # the data is a dataset, not traces: its card
            return dataset_card(state, names[0], session_id=session_id)
        raise ArtifactError("no traces imported, so name the dataset: data card dataset=<name>"
                            + (f" (one of {', '.join(names)})" if names else ""))
    coding = [r for r in index if r.get("edits")]
    ends = [(e.get("meta") or {}).get("outcome") or {} for e in examples]
    well = sum(1 for o in ends if o.get("ended_well", True))
    by_agent = Counter(r["agent"] for r in index)
    # one row per repo by name: several checkouts or worktrees of one repo are the same repo
    by_repo = Counter(Path(r["repo"]).name if r.get("repo") else "not in a repo (ops, research, scripts)" for r in coding)
    mom = Counter(m.get("kind") for m in moments)
    tasks = heldout = 0
    try:
        from opentrain.data.tasks import HeldoutStore, Store
        tasks, heldout = len(Store(state).ids()), len(HeldoutStore(state).ids())
    except Exception:  # noqa: BLE001 - no task store yet
        pass
    blocks: list[dict[str, Any]] = [
        {"type": "stats", "items": [
            {"label": "sessions read", "value": len(index),
             "note": ", ".join(f"{n} {AGENTS.get(a, a)}" for a, n in by_agent.most_common())},
            {"label": "requests to learn from", "value": well, "tone": "good", "note": f"of {len(examples)}; the rest ended badly"},
            {"label": "tasks to test on", "value": tasks + heldout, "note": f"{heldout} kept back for the final score"}]},
        {"type": "bars", "title": "Where the work happened",
         "items": [{"label": r, "value": n, "max": max(by_repo.values())} for r, n in by_repo.most_common(6)]},
    ]
    themes = []
    try:
        themes = json.loads((d / "themes.json").read_text())
    except (OSError, ValueError):
        pass
    if themes:
        blocks.append({"type": "bars", "title": "What went wrong (sessions)", "items": [
            {"label": t.get("name", ""), "value": t.get("sessions", t.get("count", 0)) or 0,
             "tone": "info" if t.get("trainable", True) else "warn",
             "note": "" if t.get("trainable", True) else "a setting fixes it"} for t in themes]})
    elif mom:
        blocks.append({"type": "bars", "title": "Worth a closer look",
                       "items": [{"label": MOMENTS.get(k, k), "value": n, "max": max(mom.values())} for k, n in mom.most_common(5)]})
    public = {p: len(read_jsonl(p, tolerant=True)) for p in sorted(d.glob("public-*.jsonl"))}
    if public:  # public trajectories: name, size and provider terms, always on the card
        from opentrain.kernel.tools.coding import public_sources

        src = {s["dataset"]: s for s in public_sources(state)}
        rows = []
        for p, n in public.items():
            s = src.get(p.stem.removeprefix("public-").replace("__", "/"), {})
            note = " provider terms may apply" if s.get("model_output_terms") else ""
            rows.append({"label": s.get("dataset", p.stem), "value": n, "max": max(public.values()), "note": note})
        blocks.append({"type": "bars", "title": "Public trajectories imported (examples; in a build only when the "
                       "recipe's mix gives public a weight)", "items": rows})
    if heldout and heldout < 50:
        blocks.append({"type": "callout", "tone": "warn", "title": f"{heldout} test tasks is too few",
                       "text": "One task more or less right is luck at this size. Mine more before trusting a score."})
    return save(state, kind="data_card", id=id if (id or session_id) else "data-card", source="opentrain",
                title=f"Your coding data: {well} requests to learn from",
                summary=f"{len(index)} sessions read; {well} requests to learn from; {tasks + heldout} tasks to test on.",
                blocks=blocks, session_id=session_id, tab="data" if session_id else None)


def eval_comparison(state: Path, *, before: str = "base", after: str, id: str | None = None,
                    links: list[str] | None = None, session_id: str | None = None) -> dict[str, Any]:
    """Did it get better: two score sets on the same held-out tasks, task by task; or, for a version scored on a
    dataset (any eval recorded for it, under any of its names), its held-out eval against ``before``'s on the same
    dataset (``dataset_comparison``)."""
    from opentrain.web.api import version_scores

    pair = dataset_pair(state, before, after)
    if pair is not None:
        return dataset_comparison(state, pair[0], pair[1], before=before, after=after, id=id, links=links,
                                  session_id=session_id)
    a, b = version_scores(state, before), version_scores(state, after)
    if not b:
        raise ArtifactError(f"no held-out scores for {after!r} yet: run eval_request first")
    if not a:
        raise ArtifactError(f"no held-out scores for {before!r} yet: score it first")
    tasks = sorted(set(a) | set(b))
    both = [t for t in tasks if t in a and t in b]
    pa = sum(1 for t in both if a[t]["passed"])
    pb = sum(1 for t in both if b[t]["passed"])
    fixed = [t for t in both if b[t]["passed"] and not a[t]["passed"]]
    broke = [t for t in both if a[t]["passed"] and not b[t]["passed"]]
    n = max(len(both), 1)

    def secs(s: dict, t: str) -> str:
        v = s.get(t, {}).get("seconds")
        return f"{v:.0f}s" if isinstance(v, (int, float)) else "-"

    mark = lambda s, t: "pass" if s.get(t, {}).get("passed") else ("fail" if t in s else "-")  # noqa: E731
    order = broke + fixed + [t for t in both if t not in fixed and t not in broke]
    verdict = ("better" if pb > pa and not broke else "worse" if pb < pa else
               "mixed" if broke and fixed else "the same")
    blocks = [
        {"type": "stats", "items": [
            {"label": before, "value": f"{pa}/{len(both)}", "note": f"{pa / n:.0%} of held-out tasks"},
            {"label": after, "value": f"{pb}/{len(both)}", "note": f"{pb / n:.0%} of held-out tasks"},
            {"label": "fixed", "value": len(fixed), "note": "failed before, pass now"},
            {"label": "regressed", "value": len(broke), "note": "passed before, fail now"}]},
        {"type": "chart", "kind": "bar", "title": "Held-out pass rate", "unit": "%", "max": 100,
         "series": [{"name": "pass rate", "points": [[before, round(pa / n * 100)], [after, round(pb / n * 100)]]}]},
        {"type": "table", "columns": ["task", before, after, f"{before} time", f"{after} time"],
         "rows": [[t, mark(a, t), mark(b, t), secs(a, t), secs(b, t)] for t in order[:200]]},
        {"type": "text", "text": "Regressions are listed first. The held-out tasks stay sealed: their content and the "
                                 "models' answers never reach the agent that writes training data, so these scores "
                                 "cannot be trained on. Only pass, fail and time leave the evaluator."},
    ]
    ta = [a[t].get("tokens") for t in both if a[t].get("tokens")]
    tb = [b[t].get("tokens") for t in both if b[t].get("tokens")]
    if ta and tb:  # the other half of "better": the same work in fewer tokens
        ma, mb = sum(ta) / len(ta), sum(tb) / len(tb)
        blocks[0]["items"].append({"label": "tokens per task", "value": f"{mb:,.0f}",
                                   "note": f"{before}: {ma:,.0f} ({(mb - ma) / ma:+.0%})"})
    tone = {"better": "good", "worse": "bad"}.get(verdict, "warn")
    say = {"better": f"{after} passes {len(fixed)} more held-out task(s) and breaks none.",
           "worse": f"{after} passes fewer held-out tasks than {before}.",
           "mixed": f"{after} fixes {len(fixed)} task(s) but breaks {len(broke)}.",
           "the same": f"{after} passes the same held-out tasks as {before}."}[verdict]
    if len(both) < 10:
        say += (f"\n\nWith {len(both)} held-out tasks, one task is {100 / n:.0f} points: a difference of one or two "
                "tasks can be chance.")
    blocks.insert(0, {"type": "callout", "tone": tone, "title": f"{after} is {verdict}", "text": say})
    if len(both) < len(tasks):
        blocks.insert(2, {"type": "text", "text": f"{len(tasks) - len(both)} task(s) were scored for only one of the "
                                                  "two and are not counted."})
    return save(state, kind="eval_comparison", id=id or f"eval-{_slug(before)}-vs-{_slug(after)}", source="opentrain",
                title=f"{after} vs {before}: {verdict}",
                summary=f"{after} passes {pb}/{len(both)} held-out tasks, {before} {pa}/{len(both)}; "
                        f"{len(fixed)} fixed, {len(broke)} regressed.",
                blocks=blocks, links=links, session_id=session_id, tab="metrics" if session_id else None,
                decision={"question": f"Ship {after}?",
                          "options": ["Ship it", "Not yet: keep improving"],
                          "approves": {"needs": ["promote"], "cost_usd": 0}})


def dataset_pair(state: Path, before: str, after: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """(``after``'s held-out eval, ``before``'s) on the newest dataset both were evaluated on under its grader, rows
    and settings now (``evals.datasets.latest``, which reads a version's evals under every name it is recorded
    under). ``before`` "base": the untrained base model ``after`` was trained from, as that dataset recorded it.
    None when there is no such pair."""
    from opentrain.evals.datasets import Scan, _records, latest
    from opentrain.evals.general import is_general
    from opentrain.evals.registry import Registry
    from opentrain.kernel.complete import is_version

    if not (state / "models" / "registry.json").exists():
        return None
    reg = Registry(state)
    names = reg.names_map()
    who = names.get(after, after)
    from opentrain.evals.registry import version_of

    order = list(dict.fromkeys(r["dataset"] for r in _records(state)
                               if r.get("split") == "heldout" and not is_general(r["dataset"])  # not the task
                               and (version_of(r, names) or r["target"]) == who))
    base_model = None
    if before == "base" and is_version(who):
        try:
            base_model = reg.get(who).base_model
        except Exception:  # noqa: BLE001 - not a version: no base to look for
            base_model = None
    for ds in order:
        scan = Scan(state, ds)
        a = latest(state, ds, after, scan=scan)
        if a is None:
            continue
        if before == "base":
            if not base_model:
                continue
            bases = sorted({r["target"] for r in scan.heldout() if not is_version(scan.of(r))
                            and (r["target"] == base_model or r["target"].endswith("/" + base_model))})
            found = [x for x in (latest(state, ds, t, scan=scan) for t in bases) if x]
            b = max(found, key=lambda r: r["time"]) if found else None
        else:
            b = latest(state, ds, before, scan=scan)
        if b is not None:
            return a, b
    return None


def dataset_comparison(state: Path, a: dict[str, Any], b: dict[str, Any], *, before: str, after: str,
                       id: str | None = None, links: list[str] | None = None,
                       session_id: str | None = None) -> dict[str, Any]:
    """Two held-out evals on one dataset as the comparison page: the scores, the paired result on the rows both
    graded (two-sided, as ``compare_paired`` says it), in the metric's direction. Counts only: held-out rows are
    never named."""
    import statistics

    from opentrain.evals.datasets import NOISE_P, _graded, compare_paired
    from opentrain.evals.harness.decisions.stats import paired_test
    from opentrain.kernel import metric

    sa, sb = a["summary"], b["summary"]
    higher = metric.higher_better(a)
    if higher is None or metric.higher_better(b) != higher:
        higher = None
    ga, gb = _graded(a), _graded(b)
    common = sorted(set(ga) & set(gb))
    line = compare_paired(a, b, label=f"{b['target']} ({b['id']})")
    verdict = "not comparable"
    stats: list[dict[str, Any]] = []
    if sa.get("metric") or sb.get("metric"):  # a scoring command's metric: one value each, its direction
        va, vb = sa.get("value"), sb.get("value")
        if (sa.get("metric") == sb.get("metric") and isinstance(va, (int, float)) and isinstance(vb, (int, float))
                and higher is not None and not sa.get("mismatch") and not sb.get("mismatch")):
            verdict = "the same" if va == vb else "better" if metric.meets(va, vb, higher) else "worse"
        line = (f"{sa.get('metric')} {va} ({after}) against {sb.get('metric')} {vb} ({before})"
                + (f", {'higher' if higher else 'lower'} is better" if higher is not None else
                   ", no direction recorded"))
        stats = [{"label": after, "value": f"{va:.4g}" if isinstance(va, (int, float)) else "-",
                  "note": str(sa.get("metric"))},
                 {"label": before, "value": f"{vb:.4g}" if isinstance(vb, (int, float)) else "-",
                  "note": str(sb.get("metric"))}]
    elif common:
        ca, cb = [ga[i]["score"] for i in common], [gb[i]["score"] for i in common]
        p = min(1.0, 2 * min(paired_test(ca, cb)["p"], paired_test(cb, ca)["p"]))
        gain = statistics.fmean(ca) - statistics.fmean(cb)
        if higher is False:
            gain = -gain
        verdict = ("better" if gain > 0 else "worse") if p <= NOISE_P and abs(gain) > 1e-12 else \
            ("the same" if abs(gain) <= 1e-12 else "inconclusive")
        up = sum(1 for i in common if ga[i]["score"] != gb[i]["score"]
                 and ((ga[i]["score"] > gb[i]["score"]) == (higher is not False)))
        down = sum(1 for i in common if ga[i]["score"] != gb[i]["score"]) - up
        stats = [{"label": after, "value": f"{statistics.fmean(ca):.3f}", "note": f"mean score, eval {a['id']}"},
                 {"label": before, "value": f"{statistics.fmean(cb):.3f}", "note": f"mean score, eval {b['id']}"},
                 {"label": "better", "value": up, "note": f"of {len(common)} held-out rows both graded"},
                 {"label": "worse", "value": down, "note": f"of {len(common)} held-out rows both graded"}]
    tone = {"better": "good", "worse": "bad"}.get(verdict, "warn")
    blocks: list[dict[str, Any]] = [
        {"type": "callout", "tone": tone, "title": f"{after} against {before} on {a['dataset']}: {verdict}",
         "text": line},
        *([{"type": "stats", "items": stats}] if stats else []),
        {"type": "text", "text": f"{after}: eval {a['id']} (recorded as {a['target']}); {before}: eval {b['id']} "
                                 f"(recorded as {b['target']}). Both on {a['dataset']}'s held-out rows under the same "
                                 "grader, rows and answering settings. The rows stay sealed: only counts and scores "
                                 "leave the evaluator."}]
    return save(state, kind="eval_comparison", id=id or f"eval-{_slug(before)}-vs-{_slug(after)}", source="opentrain",
                title=f"{after} vs {before}: {verdict}", summary=f"On {a['dataset']}: {line}", blocks=blocks,
                links=links, session_id=session_id, tab="metrics" if session_id else None,
                decision={"question": f"Ship {after}?", "options": ["Ship it", "Not yet: keep improving"],
                          "approves": {"needs": ["promote"], "cost_usd": 0}})


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9.-]+", "-", s.lower()).strip("-")[:24] or "x"


# ---------------------------------------------------------------------------- a page to share


def to_html(art: dict[str, Any], *, embed: bool = False, theme: str | None = None) -> str:
    """The artifact as one self-contained page (no scripts, no outside files): shown in the app and shared."""
    from opentrain.app.artifact_page import page

    return page(art, embed=embed, theme=theme)

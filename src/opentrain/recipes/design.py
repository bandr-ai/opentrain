"""One training recipe, designed for a goal: what to train on, how, and how to tell it worked.

The recipe agent writes it after searching datasets, papers and practice, and comparing what it found with
the recipes that already exist (``library.existing``). ``check`` refuses a recipe that cannot be acted on or traced: a dataset with
no link, licence or size, a training method with no source, no way to evaluate it. Every choice points to
where it came from, so the recipe can be checked, trained from and published.

It is the recipe that runs, not a description of one: ``data_recipe`` is the data builder's own recipe (filters
and mix, ``recipes.data.recipe``) and ``training`` the method and settings ``run dataset`` trains with. Only a
``custom`` recipe, which runs its own script, has steps in words (``data_steps``).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from opentrain.recipes.defaults import METHODS

CUSTOM = "custom"
"""A method OpenTrain has no built-in for (a speech model, another framework): run with ``run command``."""

MAX_WORDS = 900


class RecipeError(ValueError):
    pass


@dataclass
class Dataset:
    name: str
    url: str
    license: str
    size: str
    """Rows, hours, tokens: as the card states it."""
    use: str
    """What it is for in this recipe: 'train', 'eval', or a short role ('accent coverage', 'hard cases')."""


@dataclass
class Source:
    claim: str
    """What this source backs: 'lr 1e-4 and 2 epochs', 'mixing 30% synthetic data'."""
    url: str
    """A link the agent read or found (https://...), ``project:<name>`` for the person's own data here,
    ``library:<id>`` for a saved recipe, ``run:<name>`` or
    ``measured:<note>`` for a measured run, ``said:<their words>`` for what the person said, or
    ``default:<what>`` for an OpenTrain default (shown as a default, not as evidence)."""


@dataclass
class Recipe:
    id: str
    goal: str
    kind: str
    base_model: str
    datasets: list[Dataset]
    data_steps: list[str]
    """Custom recipes only: what its own script does to the data, in words."""
    method: str
    settings: dict[str, Any]
    why: str
    sources: list[Source]
    eval: str
    starts_from: str = ""
    """The existing recipe it reuses (``library:<id>``, ``run:<name>``, a measured run), or empty."""
    alternatives: list[dict[str, str]] = field(default_factory=list)
    """Options looked at and not picked: ``{"option": ..., "why_not": ...}``."""
    gaps: str = ""
    """What could not be confirmed, in a line."""
    how: str = ""
    """For a custom method: how it is run (framework, script, hardware)."""
    model_why: dict[str, str] = field(default_factory=dict)
    """When the chat had no model: why the recipe chose ``base_model``, ``{why, url}``, from the evidence (papers,
    benchmarks, past runs here, the budget). Filing makes it the chat's model."""
    suggest_model: dict[str, str] = field(default_factory=dict)
    """Optional: another model the evidence favours, ``{model, why, url}``. Shown as a suggestion; nothing switches
    to it. The recipe trains the chat's model (``base_model``) either way."""
    data_recipe: dict[str, Any] = field(default_factory=dict)
    """The data builder's recipe the training set is built with: ``{filters, mix, traces}``; empty for the default."""
    replaces: str = ""
    """The recipe this chat had before this one (set when it is filed): a redesign after a run fell short."""

    def public(self) -> dict[str, Any]:
        d = asdict(self)
        d["training"] = {"method": self.method, "settings": self.settings, "why": self.why}
        return d


def _text(v: Any, name: str, cap: int = 400, required: bool = True) -> str:
    s = " ".join(str(v or "").split())
    if required and not s:
        raise RecipeError(f"{name} is missing")
    if len(s) > cap:  # refused, not cut: a sentence cut short says something it did not mean
        raise RecipeError(f"{name} is too long ({len(s)} characters): say it in under {cap}")
    return s


SOURCE_KINDS = ("https://", "http://", "project:", "library:", "run:", "measured:", "said:", "default:")
DATA_KINDS = ("https://", "http://", "project:", "library:", "run:", "measured:")
"""``project:<name>`` is the person's own data here: a dataset in this project by name, or ``project:traces``,
``project:attempts``, ``project:tasks`` for a coding project's sessions, agent attempts and mined tasks."""
PROJECT_SOURCES = ("traces", "attempts", "tasks")


def _link(v: Any, name: str, kinds: tuple[str, ...] = SOURCE_KINDS) -> str:
    s = _text(v, name, 300)
    if not s.startswith(kinds):
        raise RecipeError(f"{name} is one of: {', '.join(k.rstrip(':/') + ('...' if k.endswith('/') else '<...>') for k in kinds)}")
    return s


def recipe_id(goal: str, base_model: str, content: dict[str, Any] | None = None) -> str:
    """The goal as words, then a hash of everything that changes what trains: the same goal redesigned with other
    data, steps, method or settings is another recipe, so it never inherits the first one's result."""
    slug = "-".join(re.findall(r"[a-z0-9]+", goal.lower()))[:40].strip("-") or "recipe"
    body = json.dumps({"goal": goal, "base_model": base_model, **(content or {})}, sort_keys=True, default=str)
    return f"{slug}-{hashlib.sha1(body.encode()).hexdigest()[:8]}"


def _data_recipe(v: Any, kind: str) -> dict[str, Any]:
    if v in (None, {}, ""):
        return {}
    if not isinstance(v, dict):
        raise RecipeError("data_recipe is the data builder's recipe: {filters: [...], mix: {...}}")
    from opentrain.recipes.data.recipe import DataRecipe

    try:
        DataRecipe.parse(v, "coding" if kind == "coding" else "dataset")
    except ValueError as exc:
        raise RecipeError(f"data_recipe: {exc}") from None
    return v


def check(payload: dict[str, Any]) -> Recipe:
    """A recipe as the agent filed it, checked. Raises ``RecipeError`` saying what to fix."""
    goal = _text(payload.get("goal"), "goal", 300)
    base = _text(payload.get("base_model"), "base_model", 120, required=False)
    sm = payload.get("suggest_model") or {}
    if sm and not isinstance(sm, dict):
        raise RecipeError("suggest_model is {model, why, url}: another model the evidence favours, with its source")
    mw = payload.get("model_why") or {}
    if mw and not isinstance(mw, dict):
        raise RecipeError("model_why is {why, url}: why this model, and the source that says so")
    model_why = ({"why": _text(mw.get("why"), "model_why.why", 300), "url": _link(mw.get("url"), "model_why.url")}
                 if mw else {})
    suggest = {}
    if sm:
        suggest = {"model": _text(sm.get("model"), "suggest_model.model", 120),
                   "why": _text(sm.get("why"), "suggest_model.why", 300),
                   "url": _link(sm.get("url"), "suggest_model.url")}
    ds_in = payload.get("datasets")
    if not isinstance(ds_in, list) or not ds_in:
        raise RecipeError("datasets is a list of the data to use, each with name, url, license, size and use")
    datasets = []
    for i, d in enumerate(ds_in):
        if not isinstance(d, dict):
            raise RecipeError(f"datasets[{i}] is an object")
        where = f"datasets[{i}]"
        datasets.append(Dataset(name=_text(d.get("name"), f"{where}.name", 120),
                                url=_link(d.get("url"), f"{where}.url", DATA_KINDS),
                                license=_text(d.get("license"), f"{where}.license (write 'unknown' if the card has none)", 80),
                                size=_text(d.get("size"), f"{where}.size", 80),
                                use=_text(d.get("use") or "train", f"{where}.use", 120)))
    steps = payload.get("data_steps") or []
    if not isinstance(steps, list):
        raise RecipeError("data_steps is a list of short steps, in order ('drop clips under 1s', 'mix 70/30')")
    steps = [_text(s, f"data_steps[{i}]", 200) for i, s in enumerate(steps)]
    kind = _text(payload.get("kind") or "other", "kind", 40)
    data_recipe = _data_recipe(payload.get("data_recipe"), kind)
    t = payload.get("training") or {}
    if not isinstance(t, dict):
        raise RecipeError("training is {method, settings, why}")
    method = str(t.get("method") or "").strip().lower()
    if method not in (*METHODS, CUSTOM):
        raise RecipeError(f"training.method is one of {', '.join(METHODS)}, or {CUSTOM} (with `how`) when "
                          "OpenTrain has no built-in for it")
    how = _text(payload.get("how") or t.get("how"), "how", 400, required=method == CUSTOM)
    if steps and method != CUSTOM:  # words are not run: a built-in method's data goes through the data builder
        raise RecipeError("data_steps in words are for a custom recipe, whose own script runs them. For a built-in "
                          "method write them as data_recipe {filters: [...], mix: {...}}: filters dedup, "
                          "near_dedup:0.9, decontaminate, format, min_chars:N, grader, teacher, rejection (datasets), "
                          "or dedup, drop_tool_loops, max_turns:N, in_repo, edits_only, ended_well (coding); mix "
                          "weighs sources by share. A step neither can do makes the method custom")
    settings = t.get("settings") or {}
    if not isinstance(settings, dict):
        raise RecipeError("training.settings is an object: {\"lr\": 1e-4, \"epochs\": 2, ...}")
    src_in = payload.get("sources")
    if not isinstance(src_in, list) or not src_in:
        raise RecipeError("sources lists where each choice came from: {claim, url}; at least one for the training")
    sources = [Source(claim=_text(s.get("claim") if isinstance(s, dict) else None, f"sources[{i}].claim", 200),
                      url=_link(s.get("url") if isinstance(s, dict) else None, f"sources[{i}].url"))
               for i, s in enumerate(src_in)]
    alts = []
    for i, a in enumerate(payload.get("alternatives") or []):
        if not isinstance(a, dict):
            raise RecipeError(f"alternatives[{i}] is {{option, why_not}}")
        alts.append({"option": _text(a.get("option"), f"alternatives[{i}].option", 160),
                     "why_not": _text(a.get("why_not"), f"alternatives[{i}].why_not", 240)})
    starts = str(payload.get("starts_from") or "").strip()
    if starts:
        starts = _link(starts, "starts_from", DATA_KINDS)
    settings = {str(k)[:40]: v for k, v in settings.items() if v not in (None, "")}
    rid = recipe_id(goal, base, {"datasets": [[d.name, d.url] for d in datasets], "data_recipe": data_recipe,
                                 "data_steps": steps, "method": method, "settings": settings, "how": how})
    r = Recipe(id=rid, goal=goal, kind=kind,
               base_model=base, datasets=datasets, data_steps=steps, method=method, settings=settings,
               why=_text(t.get("why"), "training.why", 400), sources=sources,
               eval=_text(payload.get("eval"), "eval (held-out data and the score that says it worked)", 400),
               starts_from=starts, alternatives=alts, gaps=_text(payload.get("gaps"), "gaps", 400, False), how=how,
               data_recipe=data_recipe, replaces=str(payload.get("replaces") or "")[:80], suggest_model=suggest,
               model_why=model_why)
    n = len(render(r).split())
    if n > MAX_WORDS:
        raise RecipeError(f"{n} words: keep the recipe under {MAX_WORDS}")
    return r


def _settings(s: dict[str, Any]) -> str:
    return ", ".join(f"{k} {v}" for k, v in s.items()) or "the method's defaults"


def _data(d: dict[str, Any]) -> str:
    if not d:
        return "OpenTrain's default (exact and near duplicates out, nothing close to a held-out row, well-formed rows)"
    parts = []
    if d.get("preset"):
        parts.append(f"preset {d['preset']}")
    if d.get("filters"):
        parts.append("filters " + ", ".join(map(str, d["filters"])))
    if d.get("mix"):
        parts.append("mix " + ", ".join(f"{k} {v}" for k, v in d["mix"].items()))
    if d.get("traces"):
        parts.append("traces " + ", ".join(f"{k} {v}" for k, v in d["traces"].items()))
    return "; ".join(parts) or "OpenTrain's default"


def _source(url: str) -> str:
    """How a source reads on the page: a default says it is one."""
    if url.startswith("default:"):
        return f"OpenTrain default ({url[8:]})"
    if url.startswith("said:"):
        return f"you said: \u201c{url[5:].strip()}\u201d"
    if url.startswith("project:"):
        return f"your own data: {url[8:].strip()} (only its name and size are in the recipe)"
    return url


def _ds_link(d: Dataset) -> str:
    """A dataset as it reads: a link when it is on the web, else what it is (the person's data, a saved recipe)."""
    if d.url.startswith(("https://", "http://")):
        return f"[{d.name}]({d.url})"
    return f"{d.name} ({_source(d.url)})"


def render(r: Recipe) -> str:
    """The recipe as Markdown: the chat's text, the export, and the page all say the same thing."""
    lines = [f"# {r.goal}", "", f"**Trains:** {r.base_model or 'the chat model'} · **Kind:** {r.kind}"]
    if r.model_why:
        lines.append(f"**Why this model:** {r.model_why['why']} ({_source(r.model_why['url'])})")
    if r.suggest_model:
        sm = r.suggest_model
        lines.append(f"**Suggested model:** {sm['model']}: {sm['why']} ({_source(sm['url'])}). Only a "
                     "suggestion: nothing switches to it.")
    if r.starts_from:
        lines.append(f"**Starts from:** {r.starts_from}")
    lines += ["", "## Datasets", ""]
    lines += [f"- {_ds_link(d)} · {d.size} · {d.license} · {d.use}" for d in r.datasets]
    if r.method != CUSTOM:
        lines += ["", "## Data recipe", "", _data(r.data_recipe)]
    if r.data_steps:
        lines += ["", "## Data steps (its own script)", ""] + [f"{i + 1}. {s}" for i, s in enumerate(r.data_steps)]
    lines += ["", "## Training", "", f"**{r.method}**, {_settings(r.settings)}", "", r.why]
    if r.how:
        lines += ["", f"How: {r.how}"]
    lines += ["", "## Eval", "", r.eval, "", "## Sources", ""]
    lines += [f"- {s.claim}: {_source(s.url)}" for s in r.sources]
    if r.alternatives:
        lines += ["", "## Also considered", ""] + [f"- {a['option']}: {a['why_not']}" for a in r.alternatives]
    if r.gaps:
        lines += ["", f"**Not confirmed:** {r.gaps}"]
    return "\n".join(lines)


def page(r: Recipe) -> dict[str, Any]:
    """The recipe as a page for the chat's Live tab: the recommended recipe, then what else was considered and
    why it lost. The same content as ``render``."""
    blocks: list[dict[str, Any]] = [
        {"type": "text", "text": f"**Goal.** {r.goal}  \n**Trains.** {r.base_model or 'the chat model'}"
                                 + (f"  \n**Starts from.** {r.starts_from}" if r.starts_from else "")},
        {"type": "table", "title": "Datasets", "columns": ["Dataset", "Size", "Licence", "Use"],
         "rows": [[_ds_link(d), d.size, d.license, d.use] for d in r.datasets]},
    ]
    if r.model_why:
        blocks.append({"type": "text", "text": f"**Why this model.** {r.model_why['why']} "
                                               f"({_source(r.model_why['url'])})"})
    if r.suggest_model:
        sm = r.suggest_model
        blocks.append({"type": "callout", "tone": "info", "title": f"Suggested model: {sm['model']}",
                       "text": f"{sm['why']} ({_source(sm['url'])}). Only a suggestion: the recipe trains "
                               f"{r.base_model or 'the chat model'} unless you switch."})
    if r.method != CUSTOM:
        blocks.append({"type": "text", "text": f"**Data recipe.** {_data(r.data_recipe)}"})
    if r.data_steps:
        blocks.append({"type": "text", "text": "**Data steps (its own script)**\n\n" + "\n".join(
            f"{i + 1}. {s}" for i, s in enumerate(r.data_steps))})
    blocks.append({"type": "callout", "tone": "info", "title": f"Training: {r.method}",
                   "text": f"{_settings(r.settings)}. {r.why}" + (f" How: {r.how}" if r.how else "")})
    blocks.append({"type": "text", "text": f"**Eval.** {r.eval}"})
    blocks.append({"type": "table", "title": "Sources", "columns": ["Backs", "Source"],
                   "rows": [[s.claim, _source(s.url)] for s in r.sources]})
    if r.alternatives:
        blocks.append({"type": "table", "title": "Also considered", "columns": ["Option", "Why not"],
                       "rows": [[a["option"], a["why_not"]] for a in r.alternatives]})
    if r.gaps:
        blocks.append({"type": "callout", "tone": "warn", "title": "Not confirmed", "text": r.gaps})
    if r.replaces:
        from opentrain.recipes.library import find

        before = (find(r.replaces) or {}).get("goal")
        blocks.append({"type": "text", "text": f"Replaces the earlier recipe “{before}”." if before
                       else f"Replaces `{r.replaces}`."})
    return {"kind": "recipe_design", "title": f"Recipe: {r.goal[:60]}",
            "summary": f"{r.method} on {r.base_model or 'the chat model'} with {len(r.datasets)} dataset"
                       f"{'s' if len(r.datasets) != 1 else ''}" + (f", from {r.starts_from}" if r.starts_from else ""),
            "blocks": blocks}

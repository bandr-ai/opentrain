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


_METHOD_NAME = {"prompt": "Prompt optimisation", "sft": "Supervised fine-tuning", "rejection": "Rejection sampling",
                "opd": "On-policy distillation", "rl": "Reinforcement learning", CUSTOM: "Its own training script"}
_SETTING = {"lr": "learning rate", "epochs": "epochs", "lora_rank": "LoRA rank", "rank": "LoRA rank",
            "batch": "batch size", "batch_size": "batch size", "steps": "steps", "prompts_per_step": "prompts per step",
            "samples": "samples per prompt", "temperature": "temperature", "max_new_tokens": "max new tokens",
            "rounds": "rounds", "keep": "kept per prompt", "teacher": "teacher", "grader": "grader",
            "warmup": "warmup", "max_len": "max length", "max_seq_len": "max length"}
_FILTER = {"dedup": "exact duplicates out", "near_dedup": "near-duplicates out", "decontaminate": "no overlap with eval",
           "format": "well-formed rows", "min_chars": "at least {} characters", "max_turns": "at most {} turns",
           "drop_tool_loops": "no tool loops", "in_repo": "inside the repo", "edits_only": "edits only",
           "ended_well": "ended well", "grader": "passes the grader", "teacher": "teacher answers",
           "rejection": "rejection-sampled"}


def _filter_words(f: Any) -> str:
    name, _, arg = str(f).partition(":")
    words = _FILTER.get(name, name.replace("_", " "))
    if "{}" in words:
        return words.format(arg or "?")
    return f"{words} ({arg})" if arg else words


_METHOD_PLAIN = {
    "prompt": "No weight training: the system prompt is rewritten from graded answers.",
    "sft": "The model learns to give the reference answers.",
    "rejection": "The model answers each prompt several times; the answers the grader passes become its training data.",
    "opd": "A bigger model of the same family grades the student's own answers, word by word.",
    "rl": "The model answers each prompt several times and is pushed toward the answers that score higher.",
}


def _short(text: str, n: int) -> str:
    """``text`` cut at a word before ``n`` characters."""
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0].rstrip(",.;:") + "…"


def _gist(r: Recipe) -> str:
    """The recipe in one sentence: what trains, on what, judged how."""
    model = (r.base_model or "the chat model").rsplit("/", 1)[-1]
    train = [d for d in r.datasets if d.use.strip().lower() != "eval"] or r.datasets
    on = (" and ".join(f"{d.name} ({d.size})" for d in train) if len(train) <= 2
          else f"{len(train)} datasets")
    what = {"prompt": "Prompt optimisation for", CUSTOM: "Custom training of"}.get(
        r.method, f"{_METHOD_NAME.get(r.method, r.method)} of")
    return f"{what} {model} on {on}, judged by {_short(r.eval, 90).rstrip('.')}."


def _use_words(use: str) -> str:
    u = use.strip().lower()
    return {"train": "for training", "eval": "for eval"}.get(u, use)


def _value(v: Any) -> str:
    if isinstance(v, dict):
        return str(v.get("type") or ", ".join(f"{k} {x}" for k, x in v.items()))
    if isinstance(v, float) and v and abs(v) < 1e-2:
        return f"{v:.0e}".replace("e-0", "e-")
    return str(v)


def _source_html(url: str) -> str:
    from urllib.parse import urlparse

    from opentrain.app.artifact_page import esc, inline

    if url.startswith(("https://", "http://")):
        u = urlparse(url)
        host = u.netloc.removeprefix("www.")
        tail = u.path.rstrip("/").rsplit("/", 1)[-1]
        label = f"{host}/…/{tail}" if tail and u.path.count("/") > 1 else f"{host}{u.path.rstrip('/')}"
        return f'<a href="{esc(url)}" title="{esc(url)}">{esc(label[:48])}</a>'
    return f"<span>{inline(_source(url))}</span>"


def _sec(label: str, body: str, tone: str = "") -> str:
    return f'<section class="rs-sec{" " + tone if tone else ""}"><h3>{label}</h3><div class="rs-body">{body}</div></section>'


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def page(r: Recipe) -> dict[str, Any]:
    """The recipe as a page for the chat's Live tab, laid out like a spec sheet: every recipe has the same parts
    (Data, Training, Eval), each a labelled section; what is not confirmed, the evidence and what lost follow.
    The same content as ``render``."""
    from opentrain.app.artifact_page import esc, inline

    model = r.base_model or "the chat model"
    short_model = model.rsplit("/", 1)[-1]
    blocks: list[dict[str, Any]] = []
    secs = []
    if len(r.goal) > 80:
        secs.append(_sec("Goal", f"<p>{inline(_cap(r.goal))}</p>"))

    data = '<ul class="rs-rows">' + "".join(
        f'<li><span class="rs-name">{inline(_ds_link(d))}</span>'
        f'<span class="rs-meta">{esc(d.size)} · licence {esc(d.license)} · {esc(_use_words(d.use))}</span></li>'
        for d in r.datasets) + "</ul>"
    if r.method != CUSTOM:
        d = r.data_recipe or {}
        words = ([_filter_words(f) for f in d["filters"]] if d.get("filters") else
                 ["exact duplicates out", "near-duplicates out", "no overlap with eval", "well-formed rows"])
        data += (f'<p class="rs-line"><span class="rs-k">Cleaned</span>{esc(", ".join(words))}'
                 + ("" if d.get("filters") else ' <span class="rs-meta">(OpenTrain default)</span>') + "</p>")
        for key, label in (("mix", "Mix"), ("traces", "Traces")):
            if d.get(key):
                data += (f'<p class="rs-line"><span class="rs-k">{label}</span>'
                         + esc(", ".join(f"{k} {_value(v)}" for k, v in d[key].items())) + "</p>")
        if d.get("preset"):
            data += f'<p class="rs-line"><span class="rs-k">Preset</span>{esc(d["preset"])}</p>'
    if r.data_steps:
        data += '<p class="rs-line"><span class="rs-k">Steps</span>its own script</p><ol class="rs-steps">' + "".join(
            f"<li>{inline(s)}</li>" for s in r.data_steps) + "</ol>"
    secs.append(_sec("Data", data))

    specs = [(short_model, "model")] + ([(r.starts_from, "starts from")] if r.starts_from else [])
    specs += [(_value(v), _SETTING.get(k, k.replace("_", " "))) for k, v in r.settings.items()]
    train = (f'<p class="rs-title">{esc(_METHOD_NAME.get(r.method, r.method))}</p>'
             + (f'<p class="rs-meta">{esc(_METHOD_PLAIN[r.method])}</p>' if r.method in _METHOD_PLAIN else "")
             + '<dl class="rs-specs">' + "".join(f"<div><dd>{esc(v)}</dd><dt>{esc(k)}</dt></div>" for v, k in specs)
             + "</dl>"
             + ("" if r.settings else '<p class="rs-meta">Settings: the method\'s defaults.</p>')
             + (f"<p>{inline(_cap(r.why))}</p>" if r.why else "")
             + (f"<p><b>How.</b> {inline(r.how)}</p>" if r.how else "")
             + (f'<p><b>Why {esc(short_model)}.</b> {inline(r.model_why["why"])} '
                f'<span class="rs-meta">{_source_html(r.model_why["url"])}</span></p>' if r.model_why else ""))
    secs.append(_sec("Training", train))
    secs.append(_sec("Eval", f"<p>{inline(_cap(r.eval))}</p>"))
    if r.suggest_model:
        sm = r.suggest_model
        secs.append(_sec("Suggested", f'<p><b>{esc(sm["model"])}</b>. {inline(sm["why"])} '
                                      f'<span class="rs-meta">{_source_html(sm["url"])}</span></p>'
                                      f'<p class="rs-meta">Only a suggestion: the recipe trains {esc(model)} '
                                      "unless you switch.</p>"))
    if r.gaps:
        secs.append(_sec("Not confirmed", f"<p>{inline(_cap(r.gaps))}</p>", "warn"))

    folds = ""
    if r.sources:
        folds += (f'<details><summary>Sources ({len(r.sources)})</summary><ul class="rs-rows">' + "".join(
            f'<li><span>{inline(_cap(s.claim))}</span><span class="rs-meta">{_source_html(s.url)}</span></li>'
            for s in r.sources) + "</ul></details>")
    if r.alternatives:
        folds += (f'<details><summary>Also considered ({len(r.alternatives)})</summary><ul class="rs-rows">'
                  + "".join(f'<li><span>{inline(_cap(a["option"]))}</span>'
                            f'<span class="rs-meta">{inline(a["why_not"])}</span></li>' for a in r.alternatives)
                  + "</ul></details>")
    if r.replaces:
        from opentrain.recipes.library import find

        before = (find(r.replaces) or {}).get("goal")
        folds += '<p class="rs-meta">' + (f"Replaces the earlier recipe “{esc(before)}”." if before
                                          else f"Replaces <code>{esc(r.replaces)}</code>.") + "</p>"
    if folds:
        secs.append(_sec("Evidence", folds))
    blocks.append({"type": "html", "html": '<div class="rs">' + "".join(secs) + "</div>"})
    goal = _short(r.goal, 80)
    return {"kind": "recipe_design", "title": goal[:1].upper() + goal[1:], "summary": _gist(r),
            "blocks": blocks}

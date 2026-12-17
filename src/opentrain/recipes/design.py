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
    ``measured:<note>`` for a measured run, ``said:<their words>`` for what the person said,
    ``approved:<step words>`` for a plan step the person approved, or ``default:<what>`` for an OpenTrain default
    (shown as a default, not as evidence)."""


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
    benchmarks, past runs here). Filing makes it the chat's model."""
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


LIMITS = {"goal": 300, "base_model": 120, "model_why.why": 300, "suggest_model.why": 300, "datasets[].name": 120,
          "datasets[].license": 80, "datasets[].size": 80, "datasets[].use": 120, "data_steps[]": 200, "how": 400,
          "training.why": 400, "sources[].claim": 200, "alternatives[].option": 160, "alternatives[].why_not": 240,
          "eval": 400, "gaps": 400}
"""The longest each text may be, in characters: shown to the recipe agent before it writes (`recipe_help file`), so
a recipe is written short once, not cut down one refusal at a time."""


def limits_text() -> str:
    return ", ".join(f"{k} {v}" for k, v in LIMITS.items())


class _Problems(list):
    """What is wrong with a recipe, collected while it is read: one refusal lists every one, so one more filing
    fixes them all."""

    def raise_any(self) -> None:
        if self:
            raise RecipeError("; ".join(dict.fromkeys(self)))


def _text(v: Any, name: str, cap: int = 400, required: bool = True, problems: list[str] | None = None) -> str:
    s = " ".join(str(v or "").split())
    why = (f"{name} is missing" if required and not s else
           # refused, not cut: a sentence cut short says something it did not mean
           f"{name} is too long ({len(s)} characters): say it in under {cap}" if len(s) > cap else None)
    if why and problems is None:
        raise RecipeError(why)
    if why:
        problems.append(why)
    return s


SOURCE_KINDS = ("https://", "http://", "project:", "library:", "run:", "measured:", "said:", "approved:",
                "default:")
DATA_KINDS = ("https://", "http://", "project:", "library:", "run:", "measured:")
"""``project:<name>`` is the person's own data here: a dataset in this project by name, or ``project:traces``,
``project:attempts``, ``project:tasks`` for a coding project's sessions, agent attempts and mined tasks."""


LINK_FORMS = {"https://": "https://…", "http://": "http://…", "project:": "project:<name>",
              "library:": "library:<id>", "run:": "run:<name>", "measured:": "measured:<note>",
              "said:": "said:<their words>", "approved:": "approved:<step words>", "default:": "default:<what>"}
"""Each source kind as it is written, prefix included: the refusal shows these, so the fix is copied, not guessed."""


def _link(v: Any, name: str, kinds: tuple[str, ...] = SOURCE_KINDS, problems: list[str] | None = None) -> str:
    s = _text(v, name, 300, problems=problems)
    if s and not s.startswith(kinds):
        why = f"{name} is one of: {', '.join(LINK_FORMS[k] for k in kinds)}"
        if problems is None:
            raise RecipeError(why)
        problems.append(why)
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
    """A recipe as the agent filed it, checked. Raises ``RecipeError`` listing everything to fix at once: a part
    whose shape is wrong (not a list, not an object) stops the reading there, everything else is collected."""
    P = _Problems()
    L = LIMITS

    def text(v: Any, name: str, key: str, required: bool = True) -> str:
        return _text(v, name, L[key], required, P)

    def link(v: Any, name: str, kinds: tuple[str, ...] = SOURCE_KINDS) -> str:
        return _link(v, name, kinds, P)

    goal = text(payload.get("goal"), "goal", "goal")
    base = text(payload.get("base_model"), "base_model", "base_model", required=False)
    sm = payload.get("suggest_model") or {}
    if sm and not isinstance(sm, dict):
        raise RecipeError("suggest_model is {model, why, url}: another model the evidence favours, with its source")
    mw = payload.get("model_why") or {}
    if mw and not isinstance(mw, dict):
        raise RecipeError("model_why is {why, url}: why this model, and the source that says so")
    model_why = ({"why": text(mw.get("why"), "model_why.why", "model_why.why"), "url": link(mw.get("url"), "model_why.url")}
                 if mw else {})
    suggest = {}
    if sm:
        suggest = {"model": text(sm.get("model"), "suggest_model.model", "base_model"),
                   "why": text(sm.get("why"), "suggest_model.why", "suggest_model.why"),
                   "url": link(sm.get("url"), "suggest_model.url")}
    ds_in = payload.get("datasets")
    if not isinstance(ds_in, list) or not ds_in:
        raise RecipeError("datasets is a list of the data to use, each with name, url, license, size and use")
    datasets = []
    for i, d in enumerate(ds_in):
        if not isinstance(d, dict):
            raise RecipeError(f"datasets[{i}] is an object")
        where = f"datasets[{i}]"
        datasets.append(Dataset(name=text(d.get("name"), f"{where}.name", "datasets[].name"),
                                url=link(d.get("url"), f"{where}.url", DATA_KINDS),
                                license=text(d.get("license"), f"{where}.license (write 'unknown' if the card has none)",
                                             "datasets[].license"),
                                size=text(d.get("size"), f"{where}.size", "datasets[].size"),
                                use=text(d.get("use") or "train", f"{where}.use", "datasets[].use")))
    steps = payload.get("data_steps") or []
    if not isinstance(steps, list):
        raise RecipeError("data_steps is a list of short steps, in order ('drop clips under 1s', 'mix 70/30')")
    steps = [text(s, f"data_steps[{i}]", "data_steps[]") for i, s in enumerate(steps)]
    kind = _text(payload.get("kind") or "other", "kind", 40)
    try:
        data_recipe = _data_recipe(payload.get("data_recipe"), kind)
    except RecipeError as exc:
        P.append(str(exc))
        data_recipe = {}
    t = payload.get("training") or {}
    if not isinstance(t, dict):
        raise RecipeError("training is {method, settings, why}")
    method = str(t.get("method") or "").strip().lower()
    if method not in (*METHODS, CUSTOM):
        P.append(f"training.method is one of {', '.join(METHODS)}, or {CUSTOM} (with `how`) when OpenTrain has no "
                 "built-in for it")
    how = text(payload.get("how") or t.get("how"), "how", "how", required=method == CUSTOM)
    if steps and method != CUSTOM:  # words are not run: a built-in method's data goes through the data builder
        P.append("data_steps in words are for a custom recipe, whose own script runs them. For a built-in "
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
    sources = [Source(claim=text(s.get("claim") if isinstance(s, dict) else None, f"sources[{i}].claim",
                                 "sources[].claim"),
                      url=link(s.get("url") if isinstance(s, dict) else None, f"sources[{i}].url"))
               for i, s in enumerate(src_in)]
    alts = []
    for i, a in enumerate(payload.get("alternatives") or []):
        if not isinstance(a, dict):
            raise RecipeError(f"alternatives[{i}] is {{option, why_not}}")
        alts.append({"option": text(a.get("option"), f"alternatives[{i}].option", "alternatives[].option"),
                     "why_not": text(a.get("why_not"), f"alternatives[{i}].why_not", "alternatives[].why_not")})
    starts = str(payload.get("starts_from") or "").strip()
    if starts:
        starts = link(starts, "starts_from", DATA_KINDS)
    why = text(t.get("why"), "training.why", "training.why")
    ev = text(payload.get("eval"), "eval (held-out data and the score that says it worked)", "eval")
    gaps = text(payload.get("gaps"), "gaps", "gaps", required=False)
    P.raise_any()
    settings = {str(k)[:40]: v for k, v in settings.items() if v not in (None, "")}
    rid = recipe_id(goal, base, {"datasets": [[d.name, d.url] for d in datasets], "data_recipe": data_recipe,
                                 "data_steps": steps, "method": method, "settings": settings, "how": how})
    r = Recipe(id=rid, goal=goal, kind=kind,
               base_model=base, datasets=datasets, data_steps=steps, method=method, settings=settings,
               why=why, sources=sources, eval=ev, starts_from=starts, alternatives=alts, gaps=gaps, how=how,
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
    if url.startswith("approved:"):
        return f"you approved: \u201c{url[9:].strip()}\u201d (plan)"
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


def _card(n: int, name: str, body: str, wide: bool = False) -> str:
    return f'<div class="rc-card{" wide" if wide else ""}"><div class="rc-h">{n}. {name}</div>{body}</div>'


def page(r: Recipe) -> dict[str, Any]:
    """The recipe as a page for the chat's Live tab. Every recipe has the same three parts, so the page is those
    three: Data (what goes in and how it is cleaned), Training (the method and its settings), Eval. The evidence
    and what lost sit folded below. The same content as ``render``."""
    from opentrain.app.artifact_page import esc, inline

    model = r.base_model or "the chat model"
    blocks: list[dict[str, Any]] = []
    if len(r.goal) > 80:
        blocks.append({"type": "text", "text": f"**Goal.** {r.goal}"})

    rows = "".join(
        f'<li><div class="rc-ds">{inline(_ds_link(d))}</div><div class="rc-meta">'
        f'{esc(d.size)} · licence {esc(d.license)} · {esc(_use_words(d.use))}</div></li>'
        for d in r.datasets)
    data = f'<ul class="rc-list">{rows}</ul>'
    if r.method != CUSTOM:
        d = r.data_recipe or {}
        if d.get("filters"):
            items = "".join(f'<li title="{esc(f)}">{esc(_filter_words(f))}</li>' for f in d["filters"])
        else:
            items = "".join(f"<li>{w}</li>" for w in
                            ("exact duplicates out", "near-duplicates out", "no overlap with eval", "well-formed rows"))
        data += f'<div class="rc-sub">Cleaning{"" if d.get("filters") else " (OpenTrain default)"}</div>' \
                f'<ul class="rc-plain">{items}</ul>'
        for key, label in (("mix", "Mix"), ("traces", "Traces")):
            if d.get(key):
                data += f'<div class="rc-sub">{label}</div><dl class="rc-kv">' + "".join(
                    f"<dt>{esc(k)}</dt><dd>{esc(_value(v))}</dd>" for k, v in d[key].items()) + "</dl>"
        if d.get("preset"):
            data += f'<div class="rc-sub">Preset</div><p class="rc-note">{esc(d["preset"])}</p>'
    if r.data_steps:
        data += '<div class="rc-sub">Steps (its own script)</div><ol class="rc-steps">' + "".join(
            f"<li>{inline(s)}</li>" for s in r.data_steps) + "</ol>"

    kv = [("model", esc(model))] + ([("starts from", esc(r.starts_from))] if r.starts_from else [])
    kv += [(_SETTING.get(k, k.replace("_", " ")), esc(_value(v))) for k, v in r.settings.items()]
    train = (f'<div class="rc-method">{esc(_METHOD_NAME.get(r.method, r.method))}</div>'
             + (f'<p class="rc-muted">{esc(_METHOD_PLAIN[r.method])}</p>' if r.method in _METHOD_PLAIN else "")
             + '<dl class="rc-kv">' + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in kv) + "</dl>"
             + (f'<p class="rc-note">{inline(r.why[:1].upper() + r.why[1:])}</p>' if r.why else "")
             + (f'<p class="rc-note"><b>How.</b> {inline(r.how)}</p>' if r.how else "")
             + (f'<p class="rc-note"><b>Why {esc(model)}.</b> {inline(r.model_why["why"])} '
                f'{_source_html(r.model_why["url"])}</p>' if r.model_why else ""))
    if not r.settings:
        train = train.replace('<dl class="rc-kv">', '<dl class="rc-kv"><dt>settings</dt><dd>the method\'s defaults</dd>', 1)
    blocks.append({"type": "html", "html": '<div class="rc">' + _card(1, "Data", data) + _card(2, "Training", train)
                   + _card(3, "Eval", f"<p>{inline(r.eval[:1].upper() + r.eval[1:])}</p>", wide=True) + "</div>"})
    if r.suggest_model:
        sm = r.suggest_model
        blocks.append({"type": "callout", "tone": "info", "title": f"Suggested model: {sm['model']}",
                       "text": f"{sm['why']} ({_source(sm['url'])}). Only a suggestion: the recipe trains "
                               f"{model} unless you switch."})
    if r.gaps:
        blocks.append({"type": "callout", "tone": "warn", "title": "Not confirmed", "text": r.gaps[:1].upper() + r.gaps[1:]})

    folds = []
    if r.sources:
        folds.append(f'<details class="rc-fold"><summary>Sources <span>{len(r.sources)}</span></summary>'
                     '<ul class="rc-list">' + "".join(
                         f'<li><div class="rc-ds">{inline(s.claim)}</div><div class="rc-meta">{_source_html(s.url)}</div></li>'
                         for s in r.sources) + "</ul></details>")
    if r.alternatives:
        folds.append(f'<details class="rc-fold"><summary>Also considered <span>{len(r.alternatives)}</span></summary>'
                     '<ul class="rc-list">' + "".join(
                         f'<li><div class="rc-ds">{inline(a["option"])}</div><div class="rc-muted">'
                         f'{inline(a["why_not"])}</div></li>' for a in r.alternatives) + "</ul></details>")
    if r.replaces:
        from opentrain.recipes.library import find

        before = (find(r.replaces) or {}).get("goal")
        folds.append('<p class="rc-muted">' + (f"Replaces the earlier recipe “{esc(before)}”." if before
                                                else f"Replaces <code>{esc(r.replaces)}</code>.") + "</p>")
    if folds:
        blocks.append({"type": "html", "html": '<div class="rc-folds">' + "".join(folds) + "</div>"})
    goal = _short(r.goal, 80)
    return {"kind": "recipe_design", "title": goal[:1].upper() + goal[1:], "summary": _gist(r),
            "blocks": blocks}

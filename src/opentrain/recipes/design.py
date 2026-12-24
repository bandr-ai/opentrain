"""One training recipe, designed for a goal: what to train on, how, and how to tell it worked.

The recipe agent writes it after searching datasets, papers and practice, and comparing what it found with
the recipes that already exist (``library.existing``). ``check`` refuses only a recipe that cannot be acted on or
traced: a dataset with no link, a training method with no source, no way to evaluate it, a mix that is no shares.
Everything else is taken as written: no length limits, alternatives under any key names, links in any common form
(``arXiv:2610.17205``, ``huggingface.co/...``), a mix value in words kept as a note. Every choice points to where
it came from, so the recipe can be checked, trained from and published.

It is the recipe that runs, not a description of one: ``data_recipe`` is the data builder's own recipe (filters
and mix, ``recipes.data.recipe``) and ``training`` the method and settings ``run dataset`` trains with. Steps in
words (``data_steps``) are run by a ``custom`` recipe's own script; with a built-in method the train agent builds
them before training. Each step, and every field the executor cannot apply (``unread``), becomes an item on the
chat's work list (``kernel.worklist``), so no part of a recipe is dropped without a record.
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

class RecipeError(ValueError):
    pass


@dataclass
class Dataset:
    name: str
    url: str
    license: str = ""
    """Kept for recipes filed before 2026-12-17; no longer asked for or shown."""
    size: str = ""
    """Rows, hours, tokens: as the card states it, when it does."""
    use: str = "train"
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
    """How the training data is made and prepared, in words, in order: found, generated (a teacher, an open model
    on GPUs, the student's own samples) or both. The train agent builds them before training, by whatever the
    method needs; ``data_recipe`` then filters what goes in."""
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
    meant: dict[str, str] = field(default_factory=dict)
    """What the recipe took the person's term to mean, ``{term, means, url}``: shown first, so a misreading is seen
    and corrected in a line. Required when their words hold a term models are tagged with."""
    asked_for: dict[str, Any] = field(default_factory=dict)
    """What kind of model the person's words name and whether this recipe builds it, ``{what, main, instead, url}``:
    ``main`` true when the training builds that kind; when false, ``instead`` is the reason and ``url`` the opened
    source that shows it. Shown first, so a substitution is never quiet."""
    baseline: dict[str, str] = field(default_factory=dict)
    """The conventional option the eval compares the main experiment against, ``{option, why}``."""
    keep: str = ""
    """Which of the two is kept, and by what measure (accuracy, latency, calibration, cost on their task)."""
    data_recipe: dict[str, Any] = field(default_factory=dict)
    """The data builder's recipe the training set is built with: ``{filters, mix, traces}``; empty for the default."""
    replaces: str = ""
    """The recipe this chat had before this one (set when it is filed): a redesign after a run fell short."""
    options: list[dict[str, Any]] = field(default_factory=list)
    """Choices only a measurement on this task settles, each with runnable candidates:
    ``{"choice": "base model" | "data" | "teacher style" | "method" | "framework" | <a setting>, "values": [...],
    "why": ..., "compare": how to tell them apart}``. The recipe's own pick is the first value. The train
    agent pilots them when time allows, else trains the first; nothing here is run on its own."""
    unread: dict[str, str] = field(default_factory=dict)
    """Fields the recipe gave that the executor does not read (``training.reward``, a dataset's ``format``), each
    with its value as text: kept, shown, and put on the work list as not run (unsupported), never dropped."""

    def public(self) -> dict[str, Any]:
        d = asdict(self)
        d["training"] = {"method": self.method, "settings": self.settings, "why": self.why}
        return d


class _Problems(list):
    """What is wrong with a recipe, collected while it is read: one refusal lists every one, so one more filing
    fixes them all."""

    def raise_any(self) -> None:
        if self:
            raise RecipeError("; ".join(dict.fromkeys(self)))


def _text(v: Any, name: str, required: bool = True, problems: list[str] | None = None) -> str:
    s = " ".join(str(v or "").split())
    why = f"{name} is missing" if required and not s else None
    if why and problems is None:
        raise RecipeError(why)
    if why:
        problems.append(why)
    return s


SOURCE_KINDS = ("https://", "http://", "project:", "library:", "run:", "measured:", "said:", "approved:",
                "default:")
DATA_KINDS = ("https://", "http://", "project:", "library:", "run:", "measured:", "generated:")
"""``project:<name>`` is the person's own data here: a dataset in this project by name, or ``project:traces``,
``project:attempts``, ``project:tasks`` for a coding project's sessions, agent attempts and mined tasks."""


LINK_FORMS = {"https://": "https://…", "http://": "http://…", "project:": "project:<name>",
              "library:": "library:<id>", "run:": "run:<name>", "measured:": "measured:<note>",
              "said:": "said:<their words>", "approved:": "approved:<step words>", "default:": "default:<what>",
              "generated:": "generated:<how it is made>"}
"""Each source kind as it is written, prefix included: the refusal shows these, so the fix is copied, not guessed."""


_ARXIV_REF = re.compile(r"^(?:arxiv\s*:?\s*|(?:https?://)?(?:www\.)?arxiv\.org/(?:abs|pdf|html)/)"
                        r"(\d{4}\.\d{4,5}(?:v\d+)?)", re.I)
_DOI_REF = re.compile(r"^(?:doi\s*:\s*)?(10\.\d{4,9}/\S+)$", re.I)
_BARE_HOST = re.compile(r"^(?:www\.)?[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,}(?:/\S*)?$", re.I)
_REPO_ID = re.compile(r"^(?:hf:)?([A-Za-z0-9][\w.-]*/[\w.-]+)$")
_PREFIXES = {k[:-1]: k for k in ("said:", "approved:", "project:", "library:", "run:", "measured:", "default:",
                                  "generated:")}
_URL_HEAD = re.compile(r"^(https?://\S+?)[,;.]?\s+(.+)$")


def normalize_link(v: Any, dataset: bool = False) -> str:
    """A source as the agent wrote it, in the form filing reads: an arXiv id (``arXiv:2610.17205``, ``2610.17205``)
    is its arxiv.org page, a DOI its doi.org page, a bare address (``huggingface.co/x``) gets ``https://``, a
    Hugging Face id (``org/name``) its Hub page (a dataset's page under ``datasets``), ``Said: ...`` is ``said:``."""
    s = " ".join(str(v or "").split())
    if not s or s.startswith(SOURCE_KINDS):
        return s
    head, colon, rest = s.partition(":")
    if colon and head.strip().lower() in _PREFIXES:
        return _PREFIXES[head.strip().lower()] + rest.strip()
    if m := _ARXIV_REF.match(s) or re.fullmatch(r"(\d{4}\.\d{4,5}(?:v\d+)?)", s):
        return f"https://arxiv.org/abs/{m.group(1)}"
    if m := _DOI_REF.match(s):
        return f"https://doi.org/{m.group(1)}"
    if _BARE_HOST.match(s):
        return f"https://{s}"
    if m := _REPO_ID.match(s):
        return f"https://huggingface.co/{'datasets/' if dataset else ''}{m.group(1)}"
    return s


def split_note(v: Any) -> tuple[Any, str]:
    """A link followed by words ("https://github.com/x/y (the 1.18 tag)") as the link and the words."""
    s = " ".join(str(v or "").split())
    m = _URL_HEAD.match(s)
    return (m.group(1), m.group(2).strip("()[] ")) if m else (v, "")


_MADE = re.compile(r"\b(generat\w*|synthe\w*|built|build\w*|made|mak\w*|creat\w*|writ\w*|llm|tts|script\w*|"
                   r"augment\w*|distill\w*|collect\w*|record\w*|label\w*|scrap\w*|extract\w*|convert\w*)\b", re.I)
"""Words that say a dataset is made by the recipe ("generated: LLM sentences + open TTS", "built from the tag")."""


def _link(v: Any, name: str, kinds: tuple[str, ...] = SOURCE_KINDS, problems: list[str] | None = None,
          made: bool = False) -> str:
    s = normalize_link(_text(v, name, problems=problems), dataset=kinds == DATA_KINDS)
    if made and s and not s.startswith((*SOURCE_KINDS, "generated:")) and _MADE.search(s):
        s = f"generated:{s}"  # data the recipe makes (a script, an LLM, a TTS): its words say how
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


_OPTION_KEYS = ("option", "name", "title", "alternative", "choice", "approach", "method", "model", "what", "idea")
_WHY_KEYS = ("why_not", "whynot", "why", "reason", "because", "rejected_because", "why_rejected", "tradeoff",
             "cons", "note", "notes", "verdict")
_LABEL_KEYS = ("shown", "evidence", "expected", "evidence_kind")


def _as_list(v: Any) -> list[Any]:
    if v in (None, "", {}):
        return []
    return list(v) if isinstance(v, (list, tuple)) else [v]


def _flat(x: Any) -> str:
    return " ".join((json.dumps(x, default=str) if isinstance(x, (dict, list)) else str(x)).split())


def _option(o: Any) -> dict[str, Any] | None:
    """One open choice with its candidates, ``{choice, values, why, compare}``, from however it was written. Shown
    and kept, never refused: an option with fewer than two candidates is not a choice and is dropped."""
    if not isinstance(o, dict):
        return None
    vals = {str(k).lower().replace("-", "_").replace(" ", "_"): v for k, v in o.items() if v not in (None, "")}
    choice = _flat(next((vals[k] for k in ("choice", "what", "name", "option") if k in vals), ""))
    raw = next((vals[k] for k in ("values", "candidates", "options", "try") if k in vals), [])
    values = [_flat(v) for v in (raw if isinstance(raw, list) else [raw]) if _flat(v)]
    if not choice or len(values) < 2:
        return None
    return {"choice": choice, "values": values, "why": _flat(vals.get("why", "")),
            "compare": _flat(next((vals[k] for k in ("compare", "how", "measure", "test") if k in vals), ""))}


def _alternative(a: Any) -> dict[str, str]:
    """One option considered, ``{option, why_not}``, from however it was written: ``{name, why}``, a sentence, or
    any object (its other fields kept as text). Shown on the card only, so nothing is refused here."""
    if not isinstance(a, dict):
        return {"option": _flat(a), "why_not": ""}
    vals = {str(k).lower().replace("-", "_").replace(" ", "_"): v for k, v in a.items() if v not in (None, "")}
    for k in _LABEL_KEYS:  # shown or expected is decided at filing from what was opened: the agent's own label goes
        vals.pop(k, None)
    opt = next((k for k in _OPTION_KEYS if k in vals), None)
    why = next((k for k in _WHY_KEYS if k in vals and k != opt), None)
    rest = [f"{k}: {_flat(v)}" for k, v in vals.items() if k not in (opt, why)]
    if opt:
        return {"option": _flat(vals[opt]), "why_not": "; ".join([_flat(vals[why])] * bool(why) + rest)}
    if rest:
        return {"option": "; ".join(rest), "why_not": _flat(vals[why]) if why else ""}
    return {"option": _flat(vals[why]) if why else "", "why_not": ""}


def _mix_notes(dr: Any) -> tuple[Any, list[str]]:
    """The data recipe with each mix value that is words, not a share ("20000 queries from v1.1"), taken as share 1,
    and those words kept as notes (``data_steps``): what to take of a dataset is set when it is imported."""
    if not isinstance(dr, dict) or not isinstance(dr.get("mix"), dict):
        return dr, []
    mix, notes = {}, []
    for k, v in dr["mix"].items():
        try:
            if isinstance(v, bool):
                raise TypeError
            float(v)
            mix[k] = v
        except (TypeError, ValueError):
            mix[k] = 1
            notes.append(f"{k}: {_flat(v)}")
    return {**dr, "mix": mix}, notes


_IMPORT_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
"""The name a dataset is imported under (``data.datasets.NAME``)."""


def _slug(v: str) -> str:
    v = re.sub(r"^(project|generated):", "", v.strip().lower())
    return re.sub(r"[^a-z0-9._-]+", "-", v).strip("-.")[:64] or "data"


def _mix_names(datasets: list[Dataset], dr: Any) -> tuple[list[Dataset], Any]:
    """The mix and the datasets naming the same data the same way. A mix key is matched to the dataset it means:
    its name, its url (``project:chats/x``), or the same words in another case or form (``tech-sentences`` for
    ``danielrosehill/Tech-Sentences``); that dataset then gets the importable name (lowercase letters, digits,
    . - _) both use. A key that names no dataset is left for the check that says so."""
    if not isinstance(dr, dict) or not isinstance(dr.get("mix"), dict):
        return datasets, dr
    ds = list(datasets)

    def find(k: str) -> int | None:
        for test in (lambda d: d.name == k, lambda d: d.url == k,
                     lambda d: _slug(k) in (_slug(d.name), _slug(d.name.rsplit("/", 1)[-1]), _slug(d.url))):
            hit = [i for i, d in enumerate(ds) if test(d)]
            if len(hit) == 1:
                return hit[0]
        return None

    mix = {}
    for k, v in dr["mix"].items():
        i = find(str(k))
        if i is None:
            mix[k] = v
            continue
        own = ds[i].name
        name = str(k) if _IMPORT_NAME.match(str(k)) else (
            own if _IMPORT_NAME.match(own) else _slug(own if own.startswith("project:") else own.rsplit("/", 1)[-1]))
        ds[i] = Dataset(name=name, url=ds[i].url, size=ds[i].size, use=ds[i].use)
        mix[name] = v
    return ds, {**dr, "mix": mix}


def check(payload: dict[str, Any]) -> Recipe:
    """A recipe as the agent filed it, checked. Raises ``RecipeError`` listing everything to fix at once: a part
    whose shape is wrong (not a list, not an object) stops the reading there, everything else is collected."""
    P = _Problems()

    def text(v: Any, name: str, _key: str = "", required: bool = True) -> str:
        return _text(v, name, required, P)

    def link(v: Any, name: str, kinds: tuple[str, ...] = SOURCE_KINDS, made: bool = False) -> str:
        return _link(v, name, kinds, P, made)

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
    mt = payload.get("meant") or {}
    if isinstance(mt, list):  # one per term: the one that names what they want is the reading, "none" ones say no
        mt = next((m for m in mt if isinstance(m, dict) and str(m.get("term", "")).lower().strip() != "none"),
                  next(iter(mt), {}))
    if mt and not isinstance(mt, dict):
        raise RecipeError("meant is {term, means, url}: what their term means today, and the model or page that says so")
    meant = ({"term": text(mt.get("term"), "meant.term", "meant.term"), "means": text(mt.get("means"), "meant.means",
              "meant.means"), "url": link(mt.get("url"), "meant.url") if mt.get("url") else ""} if mt else {})
    af = payload.get("asked_for") or {}
    if af and not isinstance(af, dict):
        raise RecipeError("asked_for is {what, main, instead, url}: the kind of model their words name, whether "
                          "this recipe builds it, and if not the reason and the source that shows it")
    asked_for: dict[str, Any] = {}
    if af:
        main = af.get("main")
        main = main if isinstance(main, bool) else str(main).strip().lower() in ("true", "yes", "1")
        asked_for = {"what": text(af.get("what"), "asked_for.what", "asked_for.what"), "main": main,
                     "instead": text(af.get("instead"), "asked_for.instead", "asked_for.instead", required=not main),
                     "url": link(af.get("url"), "asked_for.url") if af.get("url") else ""}
        q = af.get("quotes")
        if q:
            asked_for["quotes"] = [str(x).strip() for x in ([q] if isinstance(q, str) else q) if str(x).strip()]
    bl = payload.get("baseline") or {}
    if bl and not isinstance(bl, dict):
        bl = {"option": _flat(bl)}
    baseline = ({"option": text(bl.get("option") or bl.get("name") or bl.get("model"), "baseline.option",
                                "baseline.option"), "why": text(bl.get("why"), "baseline.why", required=False)}
                if bl else {})
    keep = text(payload.get("keep"), "keep", "keep", required=False)
    suggest = {}
    if sm:
        suggest = {"model": text(sm.get("model"), "suggest_model.model", "base_model"),
                   "why": text(sm.get("why"), "suggest_model.why", "suggest_model.why"),
                   "url": link(sm.get("url"), "suggest_model.url")}
    ds_in = payload.get("datasets")
    if not isinstance(ds_in, list) or not ds_in:
        raise RecipeError("datasets is a list of the data to use, each with name, url, size and use")
    datasets = []
    for i, d in enumerate(ds_in):
        if not isinstance(d, dict):
            raise RecipeError(f"datasets[{i}] is an object")
        where = f"datasets[{i}]"
        url, note = split_note(d.get("url"))
        use = text(d.get("use") or "train", f"{where}.use")
        datasets.append(Dataset(name=text(d.get("name"), f"{where}.name", "datasets[].name"),
                                url=link(url, f"{where}.url", DATA_KINDS, made=True),
                                size=text(d.get("size"), f"{where}.size", required=False),
                                use=f"{use} ({note})" if note else use))
    steps = payload.get("data_steps") or []
    if isinstance(steps, str):
        steps = [steps]
    if not isinstance(steps, list):
        raise RecipeError("data_steps is a list of short steps, in order ('drop clips under 1s', 'mix 70/30')")
    steps = [s for s in (text(x, f"data_steps[{i}]", required=False) for i, x in enumerate(steps)) if s]
    kind = _text(payload.get("kind") or "other", "kind")
    dr, notes = _mix_notes(payload.get("data_recipe"))
    steps += notes
    datasets, dr = _mix_names(datasets, dr)
    try:
        data_recipe = _data_recipe(dr, kind)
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
    settings = t.get("settings") or {}
    if not isinstance(settings, dict):
        raise RecipeError("training.settings is an object: {\"lr\": 1e-4, \"epochs\": 2, ...}")
    src_in = payload.get("sources")
    if not isinstance(src_in, list) or not src_in:
        raise RecipeError("sources lists where each choice came from: {claim, url}; at least one for the training")
    sources = []
    for i, x in enumerate(src_in):
        url, note = split_note(x.get("url") if isinstance(x, dict) else None)
        claim = text(x.get("claim") if isinstance(x, dict) else None, f"sources[{i}].claim", "sources[].claim")
        sources.append(Source(claim=f"{claim} ({note})" if note else claim, url=link(url, f"sources[{i}].url")))
    alts = [a for a in map(_alternative, _as_list(payload.get("alternatives"))) if a["option"]]
    opts = [o for o in map(_option, _as_list(payload.get("options"))) if o]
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
               model_why=model_why, meant=meant, asked_for=asked_for, baseline=baseline, keep=keep, options=opts,
               unread=_unread(payload))
    return r


READ_FIELDS = ("goal", "base_model", "suggest_model", "model_why", "meant", "asked_for", "baseline", "keep",
               "datasets", "data_steps", "kind", "data_recipe", "training", "how", "sources", "alternatives",
               "options", "starts_from", "eval", "gaps", "replaces")
"""The recipe's fields ``check`` reads; ``training`` is read for these keys only."""
TRAINING_FIELDS = ("method", "settings", "why", "how", "design")
DATASET_FIELDS = ("name", "url", "size", "use", "license")


def _unread(payload: dict[str, Any]) -> dict[str, str]:
    """Every field of the filing that nothing reads, by its path, with its value as text."""
    out = {k: _flat(v) for k, v in payload.items() if k not in READ_FIELDS and v not in (None, "", [], {})}
    t = payload.get("training")
    if isinstance(t, dict):
        out |= {f"training.{k}": _flat(v) for k, v in t.items() if k not in TRAINING_FIELDS and v not in (None, "", [], {})}
    for i, d in enumerate(payload.get("datasets") or []):
        if isinstance(d, dict):
            out |= {f"datasets[{i}].{k}": _flat(v) for k, v in d.items()
                    if k not in DATASET_FIELDS and v not in (None, "", [], {})}
    return {k: v[:400] for k, v in out.items()}


LEAD = 300
"""How much of a long field the card shows before "more": the recipe keeps every word (it is what runs), and the
card stays readable in a minute. Nothing is rewritten, so no number changes on the way."""


def _lead(text: str) -> tuple[str, str]:
    """A long text split into what the card shows (whole sentences, about ``LEAD`` characters) and the rest."""
    text = " ".join(str(text or "").split())
    if len(text) <= LEAD + 100:
        return text, ""
    cut = 0
    for m in re.finditer(r"[.!?](?=\s+[A-Z0-9(\"“])", text):
        if m.end() > LEAD + 100:
            break
        cut = m.end()
    if cut < 80:  # one long sentence: cut at a word
        cut = text.rfind(" ", 0, LEAD) if text.rfind(" ", 0, LEAD) > 0 else LEAD
    return text[:cut].rstrip(), text[cut:].strip()


def _folded(text: str, prefix: str = "", after: str = "", cls: str = "rc-note") -> str:
    """A field on the card: its first sentences, then the rest under "more"."""
    from opentrain.app.artifact_page import inline

    head, rest = _lead(text)
    attr = f' class="{cls}"' if cls else ""
    more = f'<details class="rc-more"><summary>more</summary><p>{inline(rest)}</p></details>' if rest else ""
    return f"<p{attr}>{prefix}{inline(head)}{after}</p>{more}"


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
    if url.startswith("generated:"):
        return f"made by the recipe: {url[10:].strip()}"
    return url


def _ds_link(d: Dataset) -> str:
    """A dataset as it reads: a link when it is on the web, else what it is (the person's data, a saved recipe)."""
    if d.url.startswith(("https://", "http://")):
        return f"[{d.name}]({d.url})"
    return f"{d.name} ({_source(d.url)})"


def _read_as(m: dict[str, str]) -> str:
    """How the recipe read the person's words, first on the card: a misreading is corrected in a line."""
    src = f" ({_source(m['url'])})" if m.get("url") else ""
    if m["term"].lower().strip() == "none":
        return f"**Read their words as plain words:** {m['means']}{src}"
    return f"**Read \u201c{m['term']}\u201d as:** {m['means']}{src}"


def _asked_line(r: Recipe) -> str:
    """What they asked for against what this recipe builds, and what it is compared with: one line, first."""
    a = r.asked_for
    if not a:
        return ""
    if a["main"]:
        out = f"**You asked for:** {a['what']}. This recipe builds it as the main experiment."
    else:
        src = f" ({_source(a['url'])})" if a.get("url") else ""
        out = f"**You asked for:** {a['what']}. This recipe builds something else instead: {a['instead']}{src}"
    if r.baseline:
        out += f" **Compared with:** {r.baseline['option']}" + (f" ({r.baseline['why']})" if r.baseline.get("why") else "") + "."
    if r.keep:
        out += f" **Kept:** {r.keep}"
    return out


def _alt_line(a: dict[str, str]) -> str:
    tag = {"shown": " (shown by a source)", "expected": " (expected, not shown by a source)"}.get(a.get("evidence", ""), "")
    return a.get("why_not", "") + tag if a.get("why_not") else ""


def render(r: Recipe) -> str:
    """The recipe as Markdown: the chat's text, the export, and the page all say the same thing."""
    lines = [f"# {r.goal}", ""]
    if r.meant:
        lines += [_read_as(r.meant), ""]
    if r.asked_for:
        lines += [_asked_line(r), ""]
    lines += [f"**Trains:** {r.base_model or 'the chat model'} · **Kind:** {r.kind}"]
    if r.model_why:
        lines.append(f"**Why this model:** {r.model_why['why']} ({_source(r.model_why['url'])})")
    if r.suggest_model:
        sm = r.suggest_model
        lines.append(f"**Suggested model:** {sm['model']}: {sm['why']} ({_source(sm['url'])}). Only a "
                     "suggestion: nothing switches to it.")
    if r.starts_from:
        lines.append(f"**Starts from:** {r.starts_from}")
    lines += ["", "## Datasets", ""]
    lines += ["- " + " · ".join(x for x in (_ds_link(d), d.size, d.use) if x) for d in r.datasets]
    if r.method != CUSTOM:
        lines += ["", "## Data recipe", "", _data(r.data_recipe)]
    if r.data_steps:
        head = "## Data steps (its own script)" if r.method == CUSTOM else "## How the data is made"
        lines += ["", head, ""] + [f"{i + 1}. {s}" for i, s in enumerate(r.data_steps)]
    lines += ["", "## Training", "", f"**{r.method}**, {_settings(r.settings)}", "", r.why]
    if r.how:
        lines += ["", f"How: {r.how}"]
    lines += ["", "## Eval", "", r.eval, "", "## Sources", ""]
    lines += [f"- {s.claim}: {_source(s.url)}" for s in r.sources]
    if r.options:
        lines += ["", "## Open choices (a measurement settles them)", ""] + [
            f"- **{o['choice']}**: {' · '.join(o['values'])}" + (f". {o['why']}" if o.get("why") else "")
            + (f" Compare: {o['compare']}" if o.get("compare") else "") for o in r.options]
    if r.alternatives:
        lines += ["", "## Also considered", ""] + [f"- {a['option']}" + (f": {_alt_line(a)}" if a.get("why_not") else "")
                                                   for a in r.alternatives]
    if r.gaps:
        lines += ["", f"**Not confirmed:** {r.gaps}"]
    if r.unread:
        lines += ["", "## Not applied by OpenTrain's built-ins (each on the work list, to build another way or record why not)",
                  ""] + [f"- {k}: {v}" for k, v in r.unread.items()]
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
    """The recipe as a page for the chat's Live view. Every recipe has the same three parts, so the page is those
    three: Data (what goes in and how it is cleaned), Training (the method and its settings), Eval. The evidence
    and what lost sit folded below. The same content as ``render``."""
    from opentrain.app.artifact_page import esc, inline

    model = r.base_model or "the chat model"
    blocks: list[dict[str, Any]] = []
    if r.meant:
        title, _, text = _read_as(r.meant).partition(":** ")
        blocks.append({"type": "callout", "tone": "info", "title": title.strip("*"), "text": text})
    if r.asked_for:
        blocks.append({"type": "callout", "tone": "info" if r.asked_for["main"] else "warn", "title": "You asked for",
                       "text": _asked_line(r).removeprefix("**You asked for:** ")})
    if len(r.goal) > 80:
        blocks.append({"type": "text", "text": f"**Goal.** {r.goal}"})

    rows = "".join(
        f'<li><div class="rc-ds">{inline(_ds_link(d))}</div><div class="rc-meta">'
        f'{" · ".join(esc(x) for x in (d.size, _use_words(d.use)) if x)}</div></li>'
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
        label = "Steps (its own script)" if r.method == CUSTOM else "Steps (built before training; each on the work list)"
        data += f'<div class="rc-sub">{label}</div><ol class="rc-steps">' + "".join(
            f"<li>{inline(s)}</li>" for s in r.data_steps) + "</ol>"

    kv = [("model", esc(model))] + ([("starts from", esc(r.starts_from))] if r.starts_from else [])
    kv += [(_SETTING.get(k, k.replace("_", " ")), esc(_value(v))) for k, v in r.settings.items()]
    train = (f'<div class="rc-method">{esc(_METHOD_NAME.get(r.method, r.method))}</div>'
             + (f'<p class="rc-muted">{esc(_METHOD_PLAIN[r.method])}</p>' if r.method in _METHOD_PLAIN else "")
             + '<dl class="rc-kv">' + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in kv) + "</dl>"
             + (_folded(r.why[:1].upper() + r.why[1:]) if r.why else "")
             + (_folded(r.how, "<b>How.</b> ") if r.how else "")
             + (_folded(r.model_why["why"], f"<b>Why {esc(model)}.</b> ", " " + _source_html(r.model_why["url"]))
                if r.model_why else ""))
    if not r.settings:
        train = train.replace('<dl class="rc-kv">', '<dl class="rc-kv"><dt>settings</dt><dd>the method\'s defaults</dd>', 1)
    blocks.append({"type": "html", "html": '<div class="rc">' + _card(1, "Data", data) + _card(2, "Training", train)
                   + _card(3, "Eval", _folded(r.eval[:1].upper() + r.eval[1:], cls=""), wide=True) + "</div>"})
    if r.suggest_model:
        sm = r.suggest_model
        blocks.append({"type": "callout", "tone": "info", "title": f"Suggested model: {sm['model']}",
                       "text": f"{sm['why']} ({_source(sm['url'])}). Only a suggestion: the recipe trains "
                               f"{model} unless you switch."})
    if r.gaps:
        blocks.append({"type": "callout", "tone": "warn", "title": "Not confirmed", "text": r.gaps[:1].upper() + r.gaps[1:]})
    if r.unread:
        blocks.append({"type": "callout", "tone": "warn", "title": "Not applied by the built-ins",
                       "text": "; ".join(f"{k}: {_short(v, 120)}" for k, v in r.unread.items())
                               + ". Each is on the work list, to build another way or record why not."})

    folds = []
    if r.sources:
        folds.append(f'<details class="rc-fold"><summary>Sources <span>{len(r.sources)}</span></summary>'
                     '<ul class="rc-list">' + "".join(
                         f'<li><div class="rc-ds">{inline(s.claim)}</div><div class="rc-meta">{_source_html(s.url)}</div></li>'
                         for s in r.sources) + "</ul></details>")
    if r.options:
        folds.append(f'<details class="rc-fold" open><summary>Open choices <span>{len(r.options)}</span></summary>'
                     '<ul class="rc-list">' + "".join(
                         f'<li><div class="rc-ds">{inline(o["choice"])}: {inline(" · ".join(o["values"]))}</div>'
                         f'<div class="rc-muted">{inline(" ".join(x for x in (o.get("why"), o.get("compare") and "Compare: " + o["compare"]) if x))}</div></li>'
                         for o in r.options) + "</ul></details>")
    if r.alternatives:
        folds.append(f'<details class="rc-fold"><summary>Also considered <span>{len(r.alternatives)}</span></summary>'
                     '<ul class="rc-list">' + "".join(
                         f'<li><div class="rc-ds">{inline(a["option"])}</div><div class="rc-muted">'
                         f'{_folded(_alt_line(a), cls="")}</div></li>' for a in r.alternatives)
                     + "</ul></details>")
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

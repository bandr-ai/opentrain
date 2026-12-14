"""The Trainfile: the one file a user edits.

It sits at the repo root, in the family of Makefile and Dockerfile. The server enforces it; the
engine reads it and can never change it mid-run. One setting per line, ``key  value``, ``#`` for
comments. Keys may contain a space (``base model``); the value is everything after the first run
of two or more spaces, or after the key when the key is known.

    # Trainfile
    goal         speed
    budget       $40 a week
    promote      beats current on held-out, by more than chance
    runtime      claude -p
    trainer      tinker
    base model   qwen-27b
    data         my agent sessions, redacted, local until I approve
    watch        when 30 new sessions arrive, or nightly
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

GOALS = ("speed", "fix", "cost", "quality")
"""Goals with a built-in recipe for coding-agent work. Any other goal is written in plain words
(``goal  draft support replies in our tone``) and is measured on the project's datasets."""
RUNTIMES = {"claude -p": "claude", "claude": "claude", "codex exec": "codex", "codex": "codex", "direct": "direct"}
PERIODS = {"run": None, "day": 1, "week": 7, "month": 30}

KEYS = ("goal", "budget", "promote", "runtime", "trainer", "framework", "base model", "models", "data", "watch",
        "serve", "serve gpu", "train gpu", "heldout", "eval cap", "provider")
NAMES = {"sealed": "heldout", "scores per run": "eval cap"}
"""Plain names a person writes, for settings whose internal names are older: both are accepted."""
SHOWN = {v: k for k, v in NAMES.items()}

EXPLAIN = {
    "goal": "What the promotion gate weighs besides the pass rate: speed (time per task), cost (tokens), fix, or plain words. In the app each chat has its own goal.",
    "budget": "Optional: the most OpenTrain may spend on GPU time (training, serving, scoring), per chat or a day, week or month. Left out: no cap, and spend is still shown.",
    "base model": "For the command line only: the model it trains. In the app each chat picks its own, from its goal.",
    "models": "Which base models a chat may post-train: any, or a list separated by commas.",
    "trainer": "For the command line only: where it trains (modal, runpod, tinker, river or fireworks). Chats pick their own.",
    "framework": "Whose training loop runs on the trainer: left out, the trainer's own; on modal also trl, art or skyrl.",
    "heldout": "Share of your tasks kept sealed: used only to score models, never trained on.",
    "eval cap": "How many times one chat may score a model on the sealed tasks (so nothing is tuned to them).",
    "promote": "When a trained model may replace the current one. By default: higher on the sealed rows by at least 5 points, by more than chance gives 1 time in 20, lost rows weighed against fixed ones. Say 'no row may regress', 'chance 1 in 100' or 'gain of at least 2 points' to change it.",
    "data": "Whether your data may leave this machine.",
    "runtime": "What runs the coding agent during attempts: claude, codex or direct.",
    "provider": "For the direct runtime: an OpenAI-compatible URL or a named provider.",
    "serve": "Where a trained version answers.",
    "serve gpu": "The default GPU that serves a chat's model for scoring and use (Modal, RunPod): one name or a fallback list, e.g. L40S or H100. A chat may pick its own. Left out: picked by model size.",
    "train gpu": "The default GPU that trains (Modal, RunPod): one name or a fallback list, e.g. H100. A chat may pick its own. On Modal an H100 named here is that GPU exactly, never upgraded to an H200. Left out: picked by model size and method.",
    "watch": "Start a run by itself when this happens.",
}
ORDER = ("goal", "budget", "base model", "trainer", "models", "heldout", "eval cap", "promote", "data", "runtime",
         "provider", "serve", "serve gpu", "train gpu", "watch")

HEAD = """\
# What OpenTrain may do for you in this project. Change it here or in Settings in the app.
# Every line is a rule the server keeps, not a suggestion.
"""


def render(raw: dict[str, str]) -> str:
    """The Trainfile for these settings, each line under one sentence that says what it means."""
    out = [HEAD]
    for key in sorted(raw, key=lambda k: ORDER.index(k) if k in ORDER else len(ORDER)):
        name, value = SHOWN.get(key, key), raw[key]
        if key == "eval cap":
            value = re.sub(r"\s*(requests?\s+)?per run$", "", value)
        out.append(f"# {EXPLAIN.get(key, '')}\n{name:<15} {value}\n")
    return "\n".join(out)


DEFAULT = render({"heldout": "30%", "eval cap": "8",
                  "promote": "beats current on held-out by more than chance", "data": "local until I approve"})


def ready_trainer() -> str:
    """The trainer a new project starts with: the first of Modal and RunPod that is set up here, else Tinker."""
    try:
        from opentrain.recipes.backends import missing_modules
        from opentrain.recipes.backends.modal_backend import configured
        from opentrain.recipes.backends.runpod_backend import api_key

        if not missing_modules("modal") and configured()[0]:
            return "modal"
        if api_key():
            return "runpod"
    except Exception:  # noqa: BLE001 - a default must never fail
        pass
    return "tinker"


def default_text() -> str:
    """``DEFAULT``: the project's rules only. What to post-train is each chat's choice, not the project's."""
    return DEFAULT


class TrainfileError(ValueError):
    pass


@dataclass(frozen=True)
class Budget:
    """A cap on GPU spend (``kernel.budget``). ``dollars`` None: no cap (the default)."""
    dollars: float | None
    period_days: int | None
    """None: the budget is per run."""
    text: str

    @property
    def capped(self) -> bool:
        return self.dollars is not None

    def describe(self) -> str:
        if self.dollars is None:
            return "no GPU budget"
        if self.period_days is None:  # a run is one chat: its own budget
            return f"${self.dollars:g} GPU budget per chat"
        return f"${self.dollars:g} GPU budget a {({1: 'day', 7: 'week', 30: 'month'})[self.period_days]}"


NO_BUDGET = Budget(None, None, "")


@dataclass(frozen=True)
class Watch:
    new_sessions: int | None = None
    nightly: bool = False
    flagged: bool = True


@dataclass(frozen=True)
class Trainfile:
    goal: str = "custom"
    """A built-in recipe (``speed``, ``fix``, ``cost``, ``quality``) or ``custom``, judged as ``quality`` (the
    held-out pass rate): see ``objective``."""
    objective: str = ""
    """The goal in the user's words."""
    budget: Budget = NO_BUDGET
    """Optional GPU spend cap; NO_BUDGET when the Trainfile has no budget line."""
    promote: str = "beats current on held-out by more than chance"
    """In plain words: when a candidate counts as better (``opentrain.evals.rule``; ``gate`` reads it)."""
    runtime: str = "claude"
    trainer: str = "tinker"
    framework: str = ""
    """Whose training loop runs on the trainer (``opentrain.recipes.frameworks``); empty: the trainer's own."""
    base_model: str = "Qwen/Qwen3-8B"
    allowed_models: tuple[str, ...] = ()
    """Base models a chat may train; empty: any."""
    chosen: bool = True
    """False in a chat that has not picked what it post-trains yet (``for_chat``): the trainer and base model
    above are then only the command line's defaults, and paid work refuses until the chat picks."""
    data: str = "local until I approve"
    heldout_fraction: float = 0.3
    eval_cap: int = 8
    watch: Watch | None = None
    serve: str | None = None
    serve_gpu: str | None = None
    """The GPU(s) that serve the model, in order of preference (``L40S or H100``); None: picked by model size.
    ``serve_gpus`` gives the list."""
    train_gpu: str | None = None
    """The GPU(s) that train, in order of preference (``H100``); None: picked by model size and method."""
    provider: str | None = None
    """For the direct runtime: an OpenAI-compatible base URL or a named provider."""
    path: str | None = None
    raw: dict[str, str] = field(default_factory=dict)

    @property
    def uploads_need_approval(self) -> bool:
        return not data_may_leave(self.data)

    @property
    def serve_gpus(self) -> list[str] | None:
        """``serve gpu`` as Modal's GPU names in order of preference; None when it is left out."""
        return gpu_list(self.serve_gpu) if self.serve_gpu else None

    @property
    def train_gpus(self) -> list[str] | None:
        """``train gpu`` as Modal's GPU names in order of preference; None when it is left out."""
        return gpu_list(self.train_gpu) if self.train_gpu else None

    @property
    def gate(self) -> Any:
        """The gate's bar (``opentrain.evals.rule.Rule``) the promote line sets."""
        from opentrain.evals.rule import parse

        return parse(self.promote)

    @property
    def allow_regressions(self) -> bool:
        """Whether the promote line lets a lost row pass on its own (``regressions allowed``)."""
        return self.gate.regressions == "allow"

    def allows(self, base_model: str) -> bool:
        """Whether a chat may train ``base_model`` (a trainer suffix such as ``:peft:65536`` is ignored)."""
        if not self.allowed_models:
            return True
        bare = base_model.split(":")[0].lower()
        return any(m.split(":")[0].lower() == bare for m in self.allowed_models)


def data_may_leave(text: str) -> bool:
    """Only a plain yes lets data leave; anything else keeps it here until the person approves."""
    low = " ".join(text.lower().split())
    return low in {"may leave", "may leave this machine", "allowed", "can leave", "can leave this machine"}


def regressions_allowed(text: str) -> bool:
    """A promote rule allows regressions only when it says so. Any other mention of regressing blocks them, so
    'never let a task regress' and 'no task regresses' both block; a rule that does not mention it allows them."""
    low = " ".join(text.lower().split())
    if re.search(r"\b(not|never|no|don't|dont|without|nothing)\b[^,;.]*\ballow\w*\s+(\w+\s+)?regress"
                 r"|regress\w*\s+(is|are)\s+(not|never)\b", low):
        return False
    if re.search(r"regress\w*\s+(is\s+|are\s+)?(allowed|ok|fine)|may regress|allow\w*\s+(\w+\s+)?regress", low):
        return True
    return "regress" not in low


def _budget(text: str) -> Budget:
    if text.strip().lower() in ("none", "no", "off", "no cap", "unlimited"):
        return NO_BUDGET
    m = re.search(r"\$\s*(\d+(?:\.\d+)?)", text)
    if not m:
        raise TrainfileError(f"budget needs a dollar amount, like '$40 a week': {text!r}")
    period = None
    low = text.lower()
    for word, days in PERIODS.items():
        if re.search(rf"\b(a|per|each|/)\s*{word}\b|\b{word}ly\b", low) or (word == "day" and "daily" in low):
            period = days
            break
    return Budget(float(m.group(1)), period, text.strip())


def gpu_list(text: str) -> list[str]:
    """``L40S or H100`` / ``H100, A100-80GB`` / ``l40s`` -> Modal's GPU names, checked against the ones
    OpenTrain can price (``modal_backend.RATES``)."""
    from opentrain.recipes.backends.modal_backend import RATES

    known = {k.upper(): k for k in RATES}
    out: list[str] = []
    for part in re.split(r"\s*(?:,|/|\bor\b|\bthen\b)\s*", text.strip(), flags=re.I):
        part = part.strip()
        if not part:
            continue
        name = known.get(part.upper().removeprefix("NVIDIA").strip().replace(" ", "-"))
        if name is None:
            raise TrainfileError(f"serve gpu: {part!r} is not a GPU OpenTrain knows. Known: {', '.join(RATES)} "
                                 "(one name, or a fallback list like 'L40S or H100')")
        if name not in out:
            out.append(name)
    if not out:
        raise TrainfileError("serve gpu needs a GPU name, like L40S, or a fallback list like 'L40S or H100'")
    return out


def _watch(text: str) -> Watch:
    low = text.lower()
    m = re.search(r"(\d+)\s+new sessions?", low)
    return Watch(
        new_sessions=int(m.group(1)) if m else None,
        nightly="nightly" in low or "every night" in low,
        flagged="no flags" not in low,
    )


def _split(line: str) -> tuple[str, str]:
    low = line.lower()
    for key in sorted((*KEYS, *NAMES), key=len, reverse=True):
        if low.startswith(key) and (len(line) == len(key) or line[len(key)].isspace()):
            return key, line[len(key):].strip()
    parts = re.split(r"\s{2,}|\t", line, maxsplit=1)
    if len(parts) != 2:
        raise TrainfileError(f"cannot read line: {line!r} (expected 'key  value')")
    return parts[0].strip().lower(), parts[1].strip()


def parse(text: str, path: str | None = None) -> Trainfile:
    raw: dict[str, str] = {}
    for n, line in enumerate(text.splitlines(), 1):
        line = line.split(" #", 1)[0].strip() if not line.lstrip().startswith("#") else ""
        if not line:
            continue
        key, value = _split(line)
        key = NAMES.get(key, key)
        if key not in KEYS:
            raise TrainfileError(f"line {n}: unknown setting {key!r}. Known: "
                                 f"{', '.join(SHOWN.get(k, k) for k in KEYS)}")
        if key in raw:
            raise TrainfileError(f"line {n}: {SHOWN.get(key, key)!r} is set twice")
        raw[key] = value

    kw: dict = {"raw": raw, "path": path}
    if "goal" in raw:
        words = raw["goal"].split()
        if not words:
            raise TrainfileError("goal needs words: what should the model get better at?")
        first = words[0].lower().removeprefix("goal/") if words else ""
        kw["goal"] = first if first in GOALS and len(words) == 1 else "custom"
        kw["objective"] = raw["goal"].strip()
    if "budget" in raw:
        kw["budget"] = _budget(raw["budget"])
    if "promote" in raw:
        from opentrain.evals.rule import RuleError, parse

        try:
            parse(raw["promote"])
        except RuleError as exc:
            raise TrainfileError(str(exc)) from None
        kw["promote"] = raw["promote"]
    if "runtime" in raw:
        rt = RUNTIMES.get(raw["runtime"].lower())
        if rt is None:
            raise TrainfileError(f"runtime must be one of {', '.join(RUNTIMES)}, not {raw['runtime']!r}")
        kw["runtime"] = rt
    if raw.get("framework"):
        from opentrain.recipes.frameworks import FRAMEWORKS

        if raw["framework"].strip().lower() not in FRAMEWORKS:
            raise TrainfileError(f"framework must be one of {', '.join(FRAMEWORKS)}, not {raw['framework']!r}")
        kw["framework"] = raw["framework"].strip().lower()
    for key, attr in (("trainer", "trainer"), ("base model", "base_model"), ("data", "data"),
                      ("serve", "serve"), ("provider", "provider")):
        if key in raw:
            kw[attr] = raw[key]
    if raw.get("serve gpu"):
        gpu_list(raw["serve gpu"])
        kw["serve_gpu"] = raw["serve gpu"].strip()
    if raw.get("train gpu"):
        gpu_list(raw["train gpu"])
        kw["train_gpu"] = raw["train gpu"].strip()
    if "models" in raw:
        items = tuple(x.strip() for x in raw["models"].split(",") if x.strip())
        if not items:
            raise TrainfileError("models needs 'any' or a list of base models separated by commas")
        if not (len(items) == 1 and items[0].lower() == "any"):
            kw["allowed_models"] = items
    if "heldout" in raw:
        m = re.match(r"(\d+(?:\.\d+)?)\s*%?", raw["heldout"])
        if not m:
            raise TrainfileError("sealed must be a percentage, like 30%")
        frac = float(m.group(1)) / (100 if float(m.group(1)) > 1 else 1)
        if not 0 < frac < 1:
            raise TrainfileError("sealed must be between 0% and 100%")
        kw["heldout_fraction"] = frac
    if "eval cap" in raw:
        m = re.match(r"(\d+)", raw["eval cap"])
        if not m or int(m.group(1)) < 1:
            raise TrainfileError("scores per run must be a positive number")
        kw["eval_cap"] = int(m.group(1))
    if "watch" in raw:
        kw["watch"] = _watch(raw["watch"])
    tf = Trainfile(**kw)
    if "base model" in raw and not tf.allows(tf.base_model):  # the built-in default is only the CLI's
        raise TrainfileError(f"base model {tf.base_model!r} is not one of the allowed models ({raw['models']})")
    return tf


def _scope(p: Path) -> list[Path]:
    """The folders whose Trainfile governs ``p``: ``p`` and its parents up to its git repo's root, never the
    home folder or above (a Trainfile in ~ would quietly govern every project under it). Outside a repo: ``p``."""
    home = Path.home().resolve()
    out: list[Path] = []
    for d in (p, *p.parents):
        if out and (d == home or d in home.parents):
            break
        out.append(d)
        if (d / ".git").exists():
            return out
    return out[:1]


def find(start: Path | None = None) -> Path | None:
    p = (start or Path.cwd()).resolve()
    for d in _scope(p):
        if (d / "Trainfile").is_file():
            return d / "Trainfile"
    return None


def ignored(start: Path) -> Path | None:
    """A Trainfile above the project's scope (such as ~/Trainfile) that earlier versions obeyed and this one
    does not: shown in Settings so the person can copy it in."""
    p = Path(start).resolve()
    scope = set(_scope(p))
    for d in (p, *p.parents):
        if d not in scope and (d / "Trainfile").is_file():
            return d / "Trainfile"
    return None


def for_project(directory: Path) -> Trainfile:
    """The Trainfile governing ``directory``, or the defaults. Never looks at the process's cwd."""
    path = find(Path(directory))
    tf = parse(path.read_text(), str(path)) if path else parse(default_text())
    if "trainer" not in tf.raw:  # the command line's default: the trainer that can run here
        from dataclasses import replace

        tf = replace(tf, trainer=ready_trainer())
    if "base model" not in tf.raw and not tf.allows(tf.base_model):  # the default must keep the models rule too
        from dataclasses import replace

        tf = replace(tf, base_model=tf.allowed_models[0])
    return tf


def chat_choice(project: Any, session_id: str | None) -> dict[str, str]:
    """The trainer, base model and GPUs a chat chose (a subagent shares its parent's); empty before it chooses.
    A GPU of ``auto`` means picked by model size, whatever the Trainfile's default."""
    if not session_id:
        return {}
    try:
        s = project.session(session_id) or {}
        if s.get("parent_id"):
            try:
                s = project.session(s["parent_id"]) or s
            except KeyError:
                pass
    except KeyError:
        return {}
    got = (s.get("metadata") or {}).get("model") or {}
    return {k: str(v) for k, v in got.items() if k in ("trainer", "base_model", "serve_gpu", "train_gpu") and v}


def for_chat(project: Any, session_id: str | None) -> Trainfile:
    """The project's rules (budget, sealed share, gate, data, allowed models) with this chat's own trainer, base
    model and GPUs (each GPU left unpicked is the Trainfile's default). What to post-train is decided in the chat, from its goal: until it picks (``trainer_set``), ``chosen`` is
    False. Without a chat (the command line) the Trainfile's own lines apply."""
    from dataclasses import replace

    tf = for_project(project.directory)
    if not session_id:
        return tf
    pick = chat_choice(project, session_id)
    base = pick.get("base_model")
    trainer = pick.get("trainer", tf.trainer)
    gpus = {k: (None if pick[k].lower() in AUTO_GPU else pick[k]) for k in ("serve_gpu", "train_gpu") if k in pick}
    if not base or not tf.allows(base):  # not picked, or no longer allowed since it was
        return replace(tf, trainer=trainer, chosen=False, **gpus)
    return replace(tf, trainer=trainer, base_model=base, **gpus)


AUTO_GPU = ("auto", "default", "by size", "by model size")
"""A chat's GPU choice that means: picked by model size (it overrides the Trainfile's default)."""


NOT_CHOSEN = ("this chat has not picked the model it post-trains. Decide it from the goal (what calls the model, "
              "its size and speed budget, the trainer that is set up: `cook backends`), say it in the plan, then "
              "`cook trainer base_model=... trainer=...`")


def load(path: Path | None = None) -> Trainfile:
    path = path or find()
    if path is None:
        return parse(default_text())
    return parse(path.read_text(), str(path))


def set_value(directory: Path, key: str, value: str) -> Path:
    """Set one setting of the project's Trainfile (writing the defaults first if there is none).

    The file is written back in the explained layout (one sentence above each line), so a file from an
    older version comes out readable; the result must still parse.
    """
    key = NAMES.get(key, key)
    if key not in KEYS:
        raise TrainfileError(f"unknown setting {key!r}")
    return set_values(directory, {key: value})


OLD_HEAD = "# Trainfile: what OpenTrain may do on your behalf."
"""How files written by earlier versions start: those come back in the explained layout."""


def set_values(directory: Path, values: dict[str, str]) -> Path:
    """Set several settings at once (an empty value removes an optional one).

    A new file, or one still in an earlier version's stock layout, is written in the explained layout
    (one sentence above each line). A file the person has shaped keeps its comments and order: only
    the lines that change are rewritten, and a new setting is added at the end with its sentence.
    """
    path = find(Path(directory)) or Path(directory) / "Trainfile"
    text = path.read_text() if path.exists() else default_text()
    raw = dict(parse(text, str(path)).raw)
    clean: dict[str, str | None] = {}
    for key, value in values.items():
        key = NAMES.get(key, key)
        if key not in KEYS:
            raise TrainfileError(f"unknown setting {key!r}")
        v = str(value).strip()
        if not v and key in ("trainer", "base model"):
            raise TrainfileError(f"{SHOWN.get(key, key)} cannot be empty")
        clean[key] = v or None
    if not path.exists() or text.startswith(OLD_HEAD) or text.startswith(HEAD.splitlines()[0]) and _stock(text):
        if text.startswith(OLD_HEAD) and "goal" not in clean:
            raw.pop("goal", None)  # the old project-wide goal: in the app each chat has its own
        for key, v in clean.items():
            if v is None:
                raw.pop(key, None)
            else:
                raw[key] = v
        new = render(raw)
    else:
        lines = text.splitlines()
        for key, v in clean.items():
            at = next((i for i, line in enumerate(lines) if line.strip() and not line.lstrip().startswith("#")
                       and NAMES.get(_split(line.split(" #", 1)[0].strip())[0], _split(line.split(" #", 1)[0].strip())[0]) == key), None)
            if v is None:
                if at is not None:
                    del lines[at]
                    if at and lines[at - 1].strip() in _ours():  # its sentence, and the gap above it
                        del lines[at - 1]
                        if at - 1 and not lines[at - 2].strip():
                            del lines[at - 2]
            elif at is not None:
                lines[at] = f"{SHOWN.get(key, key):<15} {v}"
            else:
                lines += ["", f"# {EXPLAIN.get(key, '')}", f"{SHOWN.get(key, key):<15} {v}"]
        new = "\n".join(lines) + "\n"
    parse(new, str(path))
    path.write_text(new)
    return path


FORMER = ("What the model should get better at, in your words.",)
"""Sentences earlier versions wrote above a line."""


def _ours() -> set[str]:
    return ({line.strip() for line in HEAD.splitlines()} | {f"# {e}" for e in EXPLAIN.values()}
            | {f"# {e}" for e in FORMER})


def _stock(text: str) -> bool:
    """Every comment in the file is one OpenTrain wrote (so rewriting it loses nothing of the person's)."""
    ours = _ours()
    return all(line.strip() in ours for line in text.splitlines() if line.lstrip().startswith("#"))

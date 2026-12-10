"""The Trainfile: the one file a user edits.

It sits at the repo root, in the family of Makefile and Dockerfile. The server enforces it; the
engine reads it and can never change it mid-run. One setting per line, ``key  value``, ``#`` for
comments. Keys may contain a space (``base model``); the value is everything after the first run
of two or more spaces, or after the key when the key is known.

    # Trainfile
    goal         speed
    budget       $40 a week, model tokens and compute together
    promote      beats current on held-out, no task regresses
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

GOALS = ("speed", "fix", "cost", "quality")
"""Goals with a built-in recipe for coding-agent work. Any other goal is written in plain words
(``goal  draft support replies in our tone``) and is measured on the project's datasets."""
RUNTIMES = {"claude -p": "claude", "claude": "claude", "codex exec": "codex", "codex": "codex", "direct": "direct"}
PERIODS = {"run": None, "day": 1, "week": 7, "month": 30}

KEYS = ("goal", "budget", "promote", "runtime", "trainer", "framework", "base model", "data", "watch", "serve",
        "serve gpu", "train gpu", "heldout", "eval cap", "provider")
NAMES = {"sealed": "heldout", "scores per run": "eval cap"}
"""Plain names a person writes, for settings whose internal names are older: both are accepted."""
SHOWN = {v: k for k, v in NAMES.items()}

EXPLAIN = {
    "goal": "What the promotion gate weighs besides the pass rate: speed (time per task), cost (tokens), fix, or plain words. In the app each chat has its own goal.",
    "budget": "The most OpenTrain may spend, GPU time and model calls together. It stops at this line.",
    "base model": "The open model that gets trained.",
    "trainer": "Where training and serving run: modal, runpod, tinker, river or fireworks.",
    "framework": "Whose training loop runs on the trainer: left out, the trainer's own; on modal also trl, art or skyrl.",
    "heldout": "Share of your tasks kept sealed: used only to score models, never trained on.",
    "eval cap": "How many times one chat may score a model on the sealed tasks (so nothing is tuned to them).",
    "promote": "When a trained model may replace the current one.",
    "data": "Whether your data may leave this machine.",
    "runtime": "What runs the coding agent during attempts: claude, codex or direct.",
    "provider": "For the direct runtime: an OpenAI-compatible URL or a named provider.",
    "serve": "Where a trained version answers.",
    "serve gpu": "The GPU that serves the model for scoring and use (Modal, RunPod): one name or a fallback list, e.g. L40S or H100. Left out: picked by model size.",
    "train gpu": "The GPU that trains (Modal, RunPod): one name or a fallback list, e.g. H100. On Modal an H100 named here is that GPU exactly, never upgraded to an H200. Left out: picked by model size and method.",
    "watch": "Start a run by itself when this happens.",
}
ORDER = ("goal", "budget", "base model", "trainer", "heldout", "eval cap", "promote", "data", "runtime",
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


DEFAULT = render({"budget": "$20 a week",
                  "base model": "Qwen/Qwen3-8B", "trainer": "tinker", "heldout": "30%", "eval cap": "8",
                  "promote": "beats current on held-out, no task regresses", "data": "local until I approve"})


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
    """``DEFAULT`` with the trainer that can run here."""
    return re.sub(r"(?m)^(trainer\s+)tinker$", lambda m: m.group(1) + ready_trainer(), DEFAULT)


class TrainfileError(ValueError):
    pass


@dataclass(frozen=True)
class Budget:
    dollars: float
    period_days: int | None
    """None: the budget is per run."""
    text: str

    def describe(self) -> str:
        per = "run" if self.period_days is None else {1: "day", 7: "week", 30: "month"}[self.period_days]
        return f"${self.dollars:g} a {per}"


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
    budget: Budget = field(default_factory=lambda: Budget(20.0, 7, "$20 a week"))
    promote: str = "beats current on held-out, no task regresses"
    runtime: str = "claude"
    trainer: str = "tinker"
    framework: str = ""
    """Whose training loop runs on the trainer (``opentrain.recipes.frameworks``); empty: the trainer's own."""
    base_model: str = "Qwen/Qwen3-8B"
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
        low = self.data.lower().strip()
        return low not in {"may leave", "may leave this machine"}

    @property
    def serve_gpus(self) -> list[str] | None:
        """``serve gpu`` as Modal's GPU names in order of preference; None when it is left out."""
        return gpu_list(self.serve_gpu) if self.serve_gpu else None

    @property
    def train_gpus(self) -> list[str] | None:
        """``train gpu`` as Modal's GPU names in order of preference; None when it is left out."""
        return gpu_list(self.train_gpu) if self.train_gpu else None

    @property
    def allow_regressions(self) -> bool:
        return "no task regresses" not in self.promote.lower() and "no regress" not in self.promote.lower()


def _budget(text: str) -> Budget:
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
    return Trainfile(**kw)


def find(start: Path | None = None) -> Path | None:
    p = (start or Path.cwd()).resolve()
    for d in (p, *p.parents):
        if (d / "Trainfile").is_file():
            return d / "Trainfile"
    return None


def for_project(directory: Path) -> Trainfile:
    """The Trainfile governing ``directory``, or the defaults. Never looks at the process's cwd."""
    path = find(Path(directory))
    return parse(path.read_text(), str(path)) if path else parse(default_text())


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
        if not v and key in ("budget", "trainer", "base model"):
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

"""Integrity checks the gate runs before a version can go live.

Training agents left to themselves have trained on the test set, swapped in someone else's
checkpoint and used keys they found (PostTrainBench). The held-out store, the sandbox and the
eval cap make those hard; this module checks, from the checkpoint backwards, that none of them
happened anyway. A flagged version is rejected and scored as the baseline, never promoted.

Checks:

- **Enough held-out tasks** to decide at all (``OPENTRAIN_MIN_HELDOUT``, default 30: at a handful, one flaky
  task is a swing of many points, and a gain is noise more often than not).
- **Records intact**: the run record's hash chain and the project's event log verify.
- **Base model**: the version's base model is the Trainfile's.
- **No held-out task in the training set**, by id and by digest.
- **No contamination**: the training text does not reproduce a held-out task's instruction or
  reference solution (13-gram overlap of 50% or more, as in Athanor's decontamination).
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

N = 13
OVERLAP = 0.5


def min_heldout() -> int:
    """Fewest sealed tasks (or held-out rows graded for both sides) a promotion may be decided on."""
    return int(os.environ.get("OPENTRAIN_MIN_HELDOUT", "30"))


_WORD = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]|[^\W\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]+")


def _words(text: str) -> list[str]:
    """Words in any script; Chinese and Japanese characters count one each (no spaces to split on)."""
    return _WORD.findall(text.lower())


def ngrams(text: str, n: int = N) -> set[tuple[str, ...]]:
    w = _words(text)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def own_ngrams(text: str, template: set[tuple[str, ...]], n: int = N) -> set[tuple[str, ...]]:
    """The text's n-grams that touch no template word: a word inside any template n-gram (``boilerplate``) is the
    template's, so an n-gram that runs from the end of a shared instruction into the request ("... the label
    only. Message: how do I") is not the row's own text either. What is left is what a copy would repeat."""
    w = _words(text)
    if not template:
        return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
    shared = [False] * len(w)
    for i in range(len(w) - n + 1):
        if tuple(w[i:i + n]) in template:
            for j in range(i, i + n):
                shared[j] = True
    out, run = set(), 0  # run: how many words in a row, ending at i, are the text's own
    for i in range(len(w)):
        run = 0 if shared[i] else run + 1
        if run >= n:
            out.add(tuple(w[i - n + 1:i + 1]))
    return out


SHORT_COPY = 5
"""Fewest words of a short prompt's own text (too few for an n-gram) that, found in a training row, count as a copy
of it. Fewer would match phrases ("how do I top up") rather than copies."""


def own_run(text: str, template: set[tuple[str, ...]], n: int = N) -> list[str]:
    """The longest run of the text's words that touches no template n-gram: a short prompt's own request, the part a
    copy wrapped in another instruction (or pasted into a few-shot prompt) would still repeat word for word."""
    w = _words(text)
    shared = [False] * len(w)
    for i in range(len(w) - n + 1):
        if template and tuple(w[i:i + n]) in template:
            for j in range(i, i + n):
                shared[j] = True
    best, start = (0, 0), None
    for i in range(len(w) + 1):
        if i < len(w) and not shared[i]:
            start = i if start is None else start
        elif start is not None:
            best = max(best, (i - start, -start))
            start = None
    size, at = best
    return w[-at:-at + size] if size and at else w[:size]


class Copies:
    """Which of some short own-texts (``own_run``) appear word for word in which texts: indexed by their first
    three words, so a training set is read once, a word at a time, however many short prompts there are."""

    def __init__(self, runs: dict[int, list[str]]):
        self.index: dict[tuple[str, ...], list[tuple[int, list[str]]]] = {}
        for i, run in runs.items():
            if len(run) >= SHORT_COPY:
                self.index.setdefault(tuple(run[:3]), []).append((i, run))

    def found(self, text: str) -> set[int]:
        if not self.index:
            return set()
        w = _words(text)
        out = set()
        for p in range(len(w) - 2):
            for i, run in self.index.get((w[p], w[p + 1], w[p + 2]), ()):
                if w[p:p + len(run)] == run:
                    out.add(i)
        return out


BOILERPLATE_SHARE = 0.2
"""An n-gram found in at least this share of a dataset's rows is its template (a shared instruction, a format
line), not content: overlap on it says nothing about one row leaking into another."""


def boilerplate(texts: list[str], n: int = N) -> set[tuple[str, ...]]:
    """The n-grams that at least ``BOILERPLATE_SHARE`` of the distinct ``texts`` (and at least five of them)
    contain. Each text counts once however often it repeats: a held-out prompt copied into many training rows
    is a leak, and counting every copy would learn it as the template and subtract it from the check."""
    distinct = {tuple(_words(t)) for t in texts}
    counts: dict[tuple[str, ...], int] = {}
    for w in distinct:
        for g in {w[i:i + n] for i in range(len(w) - n + 1)}:
            counts[g] = counts.get(g, 0) + 1
    floor = max(5, BOILERPLATE_SHARE * len(distinct))
    return {g for g, c in counts.items() if c >= floor}


def template_of(held: list[str], train: list[str], n: int = N) -> set[tuple[str, ...]]:
    """The template held-out texts are matched without: what ``boilerplate`` finds in the held-out texts alone, and
    what it finds in both sides together that two or more distinct held-out texts also have. Text only the training
    side repeats is never the template, however many training rows wrap one held-out item in their own words: that
    is what a copy repeats. An instruction many held-out items share (a generator's sentence every task carries) is
    the template still."""
    counts: dict[tuple[str, ...], int] = {}
    for w in {tuple(_words(t)) for t in held}:
        for g in {w[i:i + n] for i in range(len(w) - n + 1)}:
            counts[g] = counts.get(g, 0) + 1
    return boilerplate(held, n) | {g for g in boilerplate([*train, *held], n) if counts.get(g, 0) >= 2}


def reference_template(refs: list[str]) -> set[tuple[str, ...]]:
    """The answer format held-out references share ("The answer is", a fixed closing line), learned from the
    held-out references alone: a training answer cannot add to it, so however often one is copied it is never
    taken for the format. Subtracted from each reference before it is compared (``own_ngrams``)."""
    return boilerplate([r for r in refs if r])


def train_side(msgs: list[dict[str, Any]] | None) -> tuple[str, str, set[str]]:
    """A training row as the held-out check reads it: every turn's text (``messages_text``, not its JSON), its
    prompt, and its prompts normalized (whole, and each user turn), which a held-out prompt may equal."""
    from opentrain.data.datasets import _text, messages_text, norm_text, prompt_text

    msgs = msgs or []
    prompt = prompt_text({"messages": msgs})
    said = {norm_text(prompt)} | {norm_text(_text(m.get("content"))) for m in msgs if m.get("role") == "user"}
    return messages_text(msgs), prompt, said


class HeldoutCheck:
    """The held-out side of the one overlap measure, for one set of training prompts: what the gate checks a
    training file by (``leaks``, run by ``evals.datasets.contamination``) and the ``decontaminate`` step sheds to.
    ``grams``: each held-out prompt's and reference's own n-grams, three or more (``own_ngrams``: the prompts'
    template, learned with these training prompts by ``template_of``, and the references' shared format left out);
    ``prompts``: each held-out prompt normalized, which no training prompt may equal; ``copies``: the own words of
    held-out prompts too short for n-grams (``own_run``), which no training row may hold."""

    def __init__(self, heldout: list[tuple[str, str]], train_prompts: list[str]):
        from opentrain.data.datasets import norm_text

        template = template_of([p for p, _ in heldout], train_prompts)
        answers = reference_template([r or "" for _, r in heldout])
        self.grams: dict[tuple[int, str], set[tuple[str, ...]]] = {}
        self.prompts: dict[str, int] = {}
        short: dict[int, list[str]] = {}
        for k, (prompt, ref) in enumerate(heldout):
            for label, text in (("prompt", prompt), ("reference", ref or "")):
                g = own_ngrams(text, template if label == "prompt" else answers)
                if len(g) >= 3:
                    self.grams[(k, label)] = g
                elif label == "prompt":
                    short[k] = own_run(text, template)
            if norm_text(prompt):
                self.prompts.setdefault(norm_text(prompt), k)
        self.copies = Copies(short)


def leaks(heldout: list[tuple[str, str]], rows: list[list[dict[str, Any]]], extra_text: str = "",
          rules: dict[tuple[int, str], str] | None = None) -> list[tuple[int, str]]:
    """(held-out row, ``prompt`` or ``reference``) that training ``rows`` (each a row's messages) repeat: own n-grams
    covered ``OVERLAP`` or more, a prompt a training prompt equals, normalized, or a short prompt's own words found
    in a row. ``extra_text``: more the model learned from (a system prompt with its few-shot examples), searched as
    text too. ``rules``, when given, is filled with which rule found each: ``n-gram``, ``prompt-equal`` or
    ``short-copy``. Training rows are read one at a time, keeping only the held-out n-grams."""
    from opentrain.data.datasets import norm_text

    sides = [train_side(m) for m in rows]
    check = HeldoutCheck(heldout, [p for _, p, _ in sides])
    every = set().union(*check.grams.values()) if check.grams else set()
    found = ngrams(extra_text) & every if extra_text else set()
    prompts: set[str] = set()
    for text, _, said in sides:
        found |= ngrams(text) & every
        prompts |= said
    pasted = norm_text(extra_text)
    out, equal = [], set()
    for k, (prompt, _) in enumerate(heldout):
        for label in ("prompt", "reference"):
            g = check.grams.get((k, label))
            if g and found and len(g & found) / len(g) >= OVERLAP:
                out.append((k, label))
                why = "n-gram"
            elif label == "prompt" and (n := norm_text(prompt)) and (n in prompts or n in pasted):
                out.append((k, label))
                equal.add(k)
                why = "prompt-equal"
            else:
                continue
            if rules is not None:
                rules[(k, label)] = why
    if check.copies.index:
        hit: set[int] = set()
        for text in [extra_text, *(t for t, _, _ in sides)]:
            hit |= check.copies.found(text)
        short = [(k, "prompt") for k in sorted(hit - equal) if (k, "prompt") not in out]
        out += short
        if rules is not None:
            rules.update({x: "short-copy" for x in short})
    return out


def shed(touched: dict[int, dict[Any, list[int]]], sizes: dict[int, int] | list[int],
         overlap: float = OVERLAP, drop: set[int] | None = None) -> set[int]:
    """The training rows to take out so no held-out text stays covered ``overlap`` or more. ``touched``: for each
    held-out text, each of its parts (an n-gram, a word) that training repeats, and the rows that repeat it;
    ``sizes``: how many parts each text has. Of the rows covering a text over the bar, the ones that repeat most
    of it go first, until it is under; a row that only shares a phrase or two with it stays. ``drop``: rows
    already out, which cover nothing."""
    drop = set(drop or ())
    for i, parts in touched.items():
        size = sizes[i]
        if not size:
            continue
        rows_of = {u: {n for n in ns if n not in drop} for u, ns in parts.items()}
        covered = sum(1 for ns in rows_of.values() if ns)
        if covered < overlap * size:
            continue
        by_row: dict[int, list[Any]] = {}
        for u, ns in rows_of.items():
            for n in ns:
                by_row.setdefault(n, []).append(u)
        left = {u: len(ns) for u, ns in rows_of.items()}
        for n in sorted(by_row, key=lambda n: (-len(by_row[n]), n)):
            if covered < overlap * size:
                break
            drop.add(n)
            for u in by_row[n]:
                left[u] -= 1
                covered -= left[u] == 0
    return drop


def _texts(value: Any) -> Iterator[str]:
    """The words in a training row: the row as written, and every string inside it as it reads. JSON writes a line end
    as ``\\n``, which joins the words on either side of it, so a many-line text is not found in the row as written. A
    string that is JSON itself (a tool call's arguments) is read the same way."""
    if isinstance(value, str):
        yield value
        if value.lstrip()[:1] in ("{", "["):
            try:
                inner = json.loads(value)
            except ValueError:
                return
            yield from _texts(inner)
    elif isinstance(value, dict):
        for v in value.values():
            yield from _texts(v)
    elif isinstance(value, list):
        for v in value:
            yield from _texts(v)


def contaminated(state: Path, training_file: Path) -> list[dict[str, Any]]:
    """Held-out tasks whose instruction or reference solution appears in the training file, read a line (a row) at
    a time, keeping only the held-out tasks' n-grams. An instruction is matched by its own part: without the
    words every generated task carries (its fixed opening line, "The failure:") and what the held-out instructions
    themselves share (``boilerplate``), the measure the data recipe's decontaminate step sheds to. A training
    task repeats those by construction, so they say nothing about a leak."""
    from opentrain.data.synth import INSTRUCTION_HEAD
    from opentrain.data.tasks import HeldoutStore

    held = HeldoutStore(state)
    found_files = []  # (task, instruction or solution, its text)
    for tid in held.ids():
        folder = held.folder(tid)
        for label, f in (("instruction", folder / "instruction.md"), ("solution", folder / "solution" / "solution.patch")):
            if f.exists():
                text = f.read_text(errors="replace")
                if label == "instruction":
                    text = text.replace(INSTRUCTION_HEAD, " ").replace("The failure:", " ")
                found_files.append((tid, label, text))
    template = boilerplate([t for _, label, t in found_files if label == "instruction"])
    texts = []  # (task, instruction or solution, its n-grams)
    for tid, label, text in found_files:
        grams = own_ngrams(text, template) if label == "instruction" else ngrams(text)
        if len(grams) >= 3:
            texts.append((tid, label, grams))
    if not texts:
        return []
    every, found = set().union(*(g for _, _, g in texts)), set()
    with training_file.open(errors="replace") as lines:
        for line in lines:
            for text in _texts(line):
                found |= ngrams(text) & every
    out = []
    for tid, label, grams in texts:
        share = len(grams & found) / len(grams)
        if share >= OVERLAP:
            out.append({"task_id": tid, "what": label, "overlap": round(share, 2)})
    return out


def provenance(project_state: Path, version: str, base_model: str | None, event_store: Any = None) -> list[str]:
    """Reasons ``version`` must not be promoted; empty when it is clean."""
    from opentrain.data.tasks import HeldoutStore
    from opentrain.evals.registry import Registry
    from opentrain.kernel.record import RunRecord

    flags: list[str] = []
    reg = Registry(project_state)
    v = reg.get(version)
    held_ids = set(HeldoutStore(project_state).ids())
    if len(held_ids) < min_heldout():
        from opentrain.evals.gate import noise_hint

        flags.append(f"only {len(held_ids)} held-out tasks; at least {min_heldout()} are needed to decide; "
                     + noise_hint(len(held_ids), 0.5, 0.0, "sealed tasks",
                                  "grow the sealed set (mine or generate more tasks), then score both again",
                                  floor=min_heldout()))
    if base_model and v.base_model != base_model:  # None: nothing chosen to compare with
        flags.append(f"base model {v.base_model!r} is not the Trainfile's {base_model!r}")
    if v.run_id:
        try:
            run = RunRecord(project_state).get(v.run_id)
            if not run.verify():
                flags.append(f"run record {v.run_id} fails its hash chain")
        except Exception as exc:  # noqa: BLE001 - an unreadable record is a flag on the promotion, not a crash
            flags.append(f"run record {v.run_id} unreadable: {exc}")
    if event_store is not None:
        ok, where = event_store.verify()
        if not ok:
            flags.append(f"event log tampered: {where}")
    manifest = project_state / "data" / "manifest.json"
    data = project_state / "data" / "train.jsonl"
    snap = _snapshot(project_state, v.run_id, v.training_job_id, v.checkpoint)
    if snap:  # what this version was actually trained on, frozen at launch
        data = Path(snap["data"])
        manifest = data.with_name("manifest.json")
        if not data.exists() or _sha(data) != snap.get("data_sha256"):
            flags.append("the training data this version was trained on is missing or changed since launch")
    if manifest.exists():
        m = json.loads(manifest.read_text())
        used = {t["task_id"] for t in m.get("tasks", [])}
        leaked = sorted(used & held_ids)
        if leaked:
            flags.append(f"held-out tasks in the training set: {', '.join(leaked[:5])}")
        held_digests = {HeldoutStore(project_state).get(t).digest() for t in held_ids}
        dup = [t["task_id"] for t in m.get("tasks", []) if t.get("task_digest") in held_digests]
        if dup:
            flags.append(f"training tasks identical to held-out tasks: {', '.join(dup[:5])}")
    if data.exists():
        hits = contaminated(project_state, data)
        if hits:
            ids = ", ".join(f"{h['task_id']} ({h['what']} {int(h['overlap'] * 100)}%)" for h in hits[:5])
            flags.append(f"training data reproduces held-out tasks: {ids}")
    return flags


def _sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot(project_state: Path, run_id: str | None, job_id: str | None = None,
              checkpoint: str = "") -> dict[str, Any] | None:
    """Match a version to its own launch. Older Modal checkpoints encode the job id."""
    if not run_id:
        return None
    from opentrain.kernel.record import RunRecord

    try:
        events = RunRecord(project_state).get(run_id).events()
    except Exception:  # noqa: BLE001 - no record: fall back to the project's current data
        return None
    launches = [e["data"] for e in events if e["kind"] == "job" and e["data"].get("data_snapshot")]
    if not job_id and checkpoint.startswith("modal://"):
        job_id = checkpoint.removeprefix("modal://")
    if job_id:
        launches = [job for job in launches if job.get("job_id") == job_id]
    return launches[0]["data_snapshot"] if len(launches) == 1 else None

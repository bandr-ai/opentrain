"""Did training on one task cost the model its general ability? A fixed set of public questions, asked of the base
model and the trained version alike: 150 of MMLU's test questions (knowledge) and 150 of IFEval's prompts
(following instructions). Nothing here is ever trained on: every row is evaluation-only.

IFEval's rows are graded by the rules each prompt states, written here from its paper (Zhou et al., 2023). Only
prompts whose every rule is checked here are used, so scores are not IFEval's published numbers; the base model's
score on the same rows is what a version is compared with.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable
from typing import Any

NAME = "general-check"
ROWS = 150
SOURCES = {"knowledge": ("cais/mmlu", "all", "test"), "instructions": ("google/IFEval", "default", "train")}


def is_general(name: str | None) -> bool:
    return (name or "").startswith(NAME)


def _than(n: int, relation: str | None, want: int) -> bool:
    return n < want if relation == "less than" else n >= want


def _json(a: str) -> bool:
    try:
        json.loads(re.sub(r"^```(?:json)?|```$", "", a.strip(), flags=re.I).strip())
        return True
    except ValueError:
        return False


def _sections(a: str, k: dict[str, Any]) -> bool:
    return len(re.split(rf"\s?{re.escape(k['section_spliter'])}\s?\d+\s?", a)) - 1 >= k["num_sections"]


def _paragraphs(a: str, k: dict[str, Any]) -> bool:
    parts = [p.strip() for p in re.split(r"\s?\*\*\*\s?", a)]
    inner = parts[1 if not parts[0] else 0:len(parts) - (1 if len(parts) > 1 and not parts[-1] else 0)]
    return all(inner) and len(inner) == k["num_paragraphs"]


def _two(a: str) -> bool:
    parts = [p.strip() for p in a.split("******")]
    parts = [p for i, p in enumerate(parts) if p or 0 < i < len(parts) - 1]
    return len(parts) == 2 and all(parts) and parts[0] != parts[1]


def _postscript(a: str, k: dict[str, Any]) -> bool:
    mark = k["postscript_marker"]
    pat = (r"\s*p\.\s?p\.\s?s.*$" if mark == "P.P.S" else r"\s*p\.\s?s\..*$" if mark == "P.S."
           else r"\s*" + re.escape(mark.lower()) + r".*$")
    return bool(re.search(pat, a.lower(), re.M))


def _letter(a: str, k: dict[str, Any]) -> bool:
    """The last letter given as the answer: ``Answer: B`` however it is marked up (bold, brackets, code, a box), else
    "the answer is B" (a capital: "is a good one" names none), else a letter alone on a line."""
    mark = r"[\s*_`'\"<(\[{$]*(?:\\(?:boxed|text|mathbf)\s*\{\s*)*"
    end = r"(?![A-Za-z'])"
    said = (re.findall(rf"(?i:answer)[\s*_]*(?i:is)?[\s*_]*[:=]{mark}([A-Da-d]){end}", a)
            or re.findall(rf"(?i:answer)\s+(?i:is)\s+(?i:option\s+)?{mark}([A-D]){end}", a)
            or re.findall(rf"^{mark}([A-D])[\s*_`'\">)\]}}$.:]*$", a, re.M))
    return bool(said) and said[-1].upper() == k["letter"]


RULES: dict[str, Callable[[str, dict[str, Any]], bool]] = {
    "choice": _letter,
    "punctuation:no_comma": lambda a, k: "," not in a,
    "length_constraints:number_words": lambda a, k: _than(len(re.findall(r"\w+", a)), k["relation"], k["num_words"]),
    "length_constraints:number_paragraphs": _paragraphs,
    "keywords:existence": lambda a, k: all(re.search(re.escape(w), a, re.I) for w in k["keywords"]),
    "keywords:forbidden_words": lambda a, k: not any(re.search(rf"\b{re.escape(w)}\b", a, re.I)
                                                     for w in k["forbidden_words"]),
    "keywords:frequency": lambda a, k: _than(len(re.findall(re.escape(k["keyword"]), a, re.I)), k["relation"],
                                             k["frequency"]),
    "keywords:letter_frequency": lambda a, k: _than(a.lower().count(k["letter"].lower()), k["let_relation"],
                                                    k["let_frequency"]),
    "change_case:english_lowercase": lambda a, k: a.islower(),
    "change_case:english_capital": lambda a, k: a.isupper(),
    "detectable_format:title": lambda a, k: any(t.strip("<> ") for t in re.findall(r"<<[^\n]+>>", a)),
    "detectable_format:number_highlighted_sections": lambda a, k: (
        sum(bool(h.strip("*").strip()) for h in [*re.findall(r"\*[^\n*]*\*", a), *re.findall(r"\*\*[^\n*]*\*\*", a)])
        >= k["num_highlights"]),
    "detectable_format:number_bullet_lists": lambda a, k: (
        len(re.findall(r"^\s*\*[^*].*$", a, re.M)) + len(re.findall(r"^\s*-.*$", a, re.M)) == k["num_bullets"]),
    "detectable_format:json_format": lambda a, k: _json(a),
    "detectable_format:multiple_sections": _sections,
    "detectable_format:constrained_response": lambda a, k: bool(re.search(r"My answer is (?:yes|no|maybe)\.", a)),
    "detectable_content:number_placeholders": lambda a, k: len(re.findall(r"\[.*?\]", a)) >= k["num_placeholders"],
    "detectable_content:postscript": _postscript,
    "startend:quotation": lambda a, k: len(a.strip()) > 1 and a.strip()[0] == a.strip()[-1] == '"',
    "startend:end_checker": lambda a, k: a.strip().strip('"').lower().endswith(k["end_phrase"].strip().lower()),
    "combination:two_responses": lambda a, k: _two(a),
    "combination:repeat_prompt": lambda a, k: a.strip().lower().startswith(k["prompt_to_repeat"].strip().lower()),
}


def broken(answer: str, reference: str) -> list[str]:
    """The rules of ``reference`` (a JSON list of ``{rule, ...}``) the answer breaks; all of them when it is empty."""
    rules = json.loads(reference)
    return [r["rule"] for r in rules if not (answer or "").strip() or not RULES[r["rule"]](answer, r)]


def _knowledge(r: dict[str, Any]) -> dict[str, Any]:
    options = "\n".join(f"{x}. {c}" for x, c in zip("ABCD", r["choices"]))
    return {"messages": [{"role": "user", "content": f"{r['question']}\n\n{options}\n\nThink it through briefly, then "
                                                     "end with one line: Answer: <letter>"},
                         {"role": "assistant", "content": json.dumps([{"rule": "choice", "letter": "ABCD"[r["answer"]]}])}],
            "skill": "knowledge"}


def _instructions(r: dict[str, Any]) -> dict[str, Any] | None:
    if not all(i in RULES for i in r["instruction_id_list"]):
        return None
    rules = [{"rule": i, **{k: v for k, v in (kw or {}).items() if v is not None}}
             for i, kw in zip(r["instruction_id_list"], r["kwargs"])]
    return {"messages": [{"role": "user", "content": r["prompt"]},
                         {"role": "assistant", "content": json.dumps(rules)}], "skill": "instructions"}


def rows(read: Callable[..., tuple[list[dict[str, Any]], dict[str, Any]]] | None = None) -> list[dict[str, Any]]:
    """The check's rows, the same ones every time: a seeded sample of each source."""
    if read is None:
        from opentrain.data.datasets import read_hf as read
    out: list[dict[str, Any]] = []
    for skill, make in (("knowledge", _knowledge), ("instructions", _instructions)):
        hf, config, split = SOURCES[skill]
        raw, _ = read(hf, config=config, split=split, limit=2000)
        made = [x for x in map(make, raw) if x]
        out += random.Random(NAME).sample(made, min(ROWS, len(made)))
    return out


def ensure(state: Any, thinking: bool | None) -> str:
    """The check's dataset in this project, made on first use, its answers asked for with ``thinking`` as the
    version was trained (a separate dataset for thinking on, so both sides are always asked the same way)."""
    from opentrain.data.datasets import Datasets

    ds, name = Datasets(state), NAME + ("-thinking" if thinking else "")
    if not ds.exists(name) or not ds.heldout_ids(name):
        ds.add(name, rows(), heldout=1.0, group_by=["skill"], source={"hf": "cais/mmlu + google/IFEval"},
               description="General ability before and after training: MMLU questions and IFEval prompts. "
                           "Evaluation only.")
        ds.update_meta(name, grader={"type": "rules"},
                       inference={"max_tokens": 8192 if thinking else 2048, "thinking": bool(thinking)})
    return name


def compared(state: Any, name: str, version: str, base: str) -> dict[str, Any] | None:
    """The version against the base on the rows both answered, per skill and over all; None until both are scored."""
    from opentrain.evals.datasets import latest
    from opentrain.evals.harness.decisions.stats import paired_test

    recs = [latest(state, name, m) for m in (version, base)]
    if None in recs:
        return None
    mine, theirs = ({r["id"]: r for r in rec["rows"] if r.get("score") is not None} for rec in recs)
    both = sorted(set(mine) & set(theirs))
    out: dict[str, Any] = {"version": version, "base": base, "dataset": name, "skills": {}}
    for skill in ("all", *SOURCES):
        ids = [i for i in both if skill == "all" or (mine[i].get("groups") or {}).get("skill") == skill]
        if not ids:
            continue
        a, b = [mine[i]["score"] for i in ids], [theirs[i]["score"] for i in ids]
        t = paired_test(a, b, chance=0.025)
        out["skills"][skill] = {"rows": len(ids), "base": round(sum(b) / len(b), 4), "version": round(sum(a) / len(a), 4),
                                "change": t["gain"], "interval_95": list(t["interval"])}
    return out if out["skills"] else None


def said(c: dict[str, Any]) -> str:
    def one(skill: str, s: dict[str, Any]) -> str:
        lo, hi = s["interval_95"]
        call = "a loss beyond noise" if hi < 0 else "a gain beyond noise" if lo > 0 else "no change these rows can tell"
        return (f"{skill} {100 * s['base']:.1f}% to {100 * s['version']:.1f}% ({100 * s['change']:+.1f} points, 95% "
                f"interval {100 * lo:+.1f} to {100 * hi:+.1f}, {s['rows']} rows: {call})")

    return (f"General ability, {c['base']} to {c['version']}: "
            + "; ".join(one(k, v) for k, v in c["skills"].items()) + ".")


def of_version(state: Any, version: str, bases: list[str]) -> dict[str, Any] | None:
    """A version's check when it has one, on either dataset, against the first of ``bases`` scored there."""
    from opentrain.data.datasets import Datasets

    ds = Datasets(state)
    for name in (NAME, NAME + "-thinking"):
        for base in bases:
            if ds.exists(name) and (c := compared(state, name, version, base)):
                return c
    return None

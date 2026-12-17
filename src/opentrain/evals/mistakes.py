"""Where a model fails on a visible eval, grouped by what can be seen, and what data would help.

Reads one saved eval on a dataset's training rows (``split="train"``: answers there are the person's to read) and
groups its failed rows by observable patterns: an empty answer, an answer that ran to the token limit, an answer
far longer or shorter than the reference, a final number that differs from the reference's, the prompt's length,
and each low-cardinality field the rows carry (``meta``: a category, a source, a difficulty). Each group says its
denominator (failed of graded in the group), its pass rate against the whole eval's, a few row ids, and what
training data would address it.

Held-out evals are refused: which held-out rows fail is part of the seal (``opentrain.evals.datasets``). Only
training rows are read (``Datasets.rows``), never held-out ones. Ungraded rows (an infrastructure error, no
verdict about the model) are counted on their own, never as failures; a row whose reference changed since the
eval (its recorded ``ref`` hash differs) is stale and left out.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from opentrain.data.datasets import DatasetError, Datasets, _text, prompt_text, reference_hash, reference_of

MIN_GROUP = 3  # a group smaller than this says nothing about a pattern
MAX_META_VALUES = 12  # a field with more distinct values than this is an id or free text, not a category
LIMIT_SHARE = 0.98  # an answer using this share of max_tokens ran to the limit
LONG, SHORT = 3.0, 1 / 3  # an answer this many times the reference's length (or this fraction of it)
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")

ADVICE = {
    "empty": "Add rows whose reference is a complete answer to prompts like these, and check the prompts are "
             "answerable as written; an empty answer is often a refusal or a template problem, not missing knowledge.",
    "hit_limit": "Answers ran to max_tokens: add rows with concise references for these prompts (or raise "
                 "max_tokens for the eval if long answers are the task).",
    "too_long": "Answers are far longer than the references: add rows that answer in the reference's length and "
                "format, so the model learns where to stop.",
    "too_short": "Answers are far shorter than the references: add rows with full worked references for prompts "
                 "like these.",
    "wrong_number": "The final number differs from the reference's: add rows with step-by-step worked solutions "
                    "ending in the number, and check a few of these references are right.",
    "prompt_length": "Failures concentrate on prompts of this length: add more training rows of this length.",
    "meta": "Failures concentrate here: add more training rows with this value, or check its references.",
}


def _num(text: str | None) -> str | None:
    found = _NUM.findall(text or "")
    return found[-1].replace(",", "").rstrip(".") if found else None


def _length_buckets(rows: dict[str, dict[str, Any]]) -> dict[str, str]:
    """Each row's prompt length as short / medium / long by the eval's own terciles."""
    lens = sorted((len(prompt_text(r)), rid) for rid, r in rows.items())
    n = len(lens)
    if n < 3 * MIN_GROUP:
        return {}
    cut1, cut2 = lens[n // 3][0], lens[2 * n // 3][0]
    return {rid: "short" if ln < cut1 else "long" if ln >= cut2 else "medium" for ln, rid in lens}


def analyse(state: Any, eval_id: str, *, examples: int = 5) -> dict[str, Any]:
    """The failure patterns of one visible eval, worst first, each with its denominator and data advice."""
    from opentrain.evals.datasets import answers, get, settings

    rec = get(state, eval_id)
    if rec.get("split") != "train":
        raise DatasetError("error analysis reads visible evals only (split=train): which held-out rows fail is "
                           "part of the seal. Run dataset_eval with split=train to get one.")
    rows = {r["id"]: r for r in Datasets(state).rows(rec["dataset"])}
    said = {a["id"]: a.get("answer") for a in answers(state, eval_id)}
    max_tokens = settings(rec.get("inference"))["max_tokens"]

    graded, ungraded, stale, gone = {}, 0, 0, 0
    for r in rec.get("rows") or []:
        if r.get("error") or r.get("score") is None:
            ungraded += 1
        elif r["id"] not in rows:
            gone += 1  # removed from the training rows since
        elif r.get("ref") and r["ref"] != reference_hash(rows[r["id"]]):
            stale += 1  # relabelled since: this verdict was against another reference
        else:
            graded[r["id"]] = r
    n = len(graded)
    failed = {i for i, r in graded.items() if r.get("passed") is False}
    out: dict[str, Any] = {"eval": eval_id, "dataset": rec["dataset"], "target": rec["target"], "graded": n,
                           "failed": len(failed), "ungraded": ungraded, "stale": stale, "removed": gone,
                           "pass_rate": round(1 - len(failed) / n, 4) if n else None, "patterns": []}
    if not n:
        out["note"] = "no graded rows to analyse"
        return out

    groups: dict[tuple[str, str], set[str]] = defaultdict(set)
    buckets = _length_buckets({i: rows[i] for i in graded})
    meta_vals: dict[str, set[Any]] = defaultdict(set)
    for i in graded:
        for k, v in (rows[i].get("meta") or {}).items():
            meta_vals[k].add(v)
    cats = {k for k, vs in meta_vals.items() if 1 < len(vs) <= MAX_META_VALUES}
    for i, r in graded.items():
        ans, ref = _text(said.get(i)), _text(reference_of(rows[i]))  # an agent turn may be a list of parts
        if not ans.strip():
            groups[("empty", "answer is empty")].add(i)
        if r.get("tokens") and r["tokens"] >= LIMIT_SHARE * max_tokens:
            groups[("hit_limit", f"answer reached max_tokens ({max_tokens})")].add(i)
        if ref and ans.strip():
            ratio = len(ans) / max(len(ref), 1)
            if ratio >= LONG:
                groups[("too_long", f"answer {LONG:g}x or more the reference's length")].add(i)
            elif ratio <= SHORT:
                groups[("too_short", "answer a third or less of the reference's length")].add(i)
            rn, an = _num(ref), _num(ans)
            if rn is not None and an is not None and rn != an:
                groups[("wrong_number", "final number differs from the reference's")].add(i)
        if i in buckets:
            groups[("prompt_length", f"{buckets[i]} prompts")].add(i)
        for k in cats:
            if k in (rows[i].get("meta") or {}):
                groups[("meta", f"{k} = {rows[i]['meta'][k]}")].add(i)

    base = len(failed) / n
    for (kind, label), ids in groups.items():
        bad = sorted(ids & failed)
        if len(ids) < MIN_GROUP or not bad:
            continue
        rate = len(bad) / len(ids)
        # the answer patterns are failures in themselves; a row group is only a pattern where it fails more
        if kind in ("prompt_length", "meta") and rate <= base:
            continue
        out["patterns"].append({"pattern": label, "kind": kind, "failed": len(bad), "of": len(ids),
                                "fail_rate": round(rate, 4), "overall_fail_rate": round(base, 4),
                                "share_of_failures": round(len(bad) / len(failed), 4),
                                "examples": bad[:examples], "advice": ADVICE[kind]})
    # the most failures explained first, then the most concentrated
    out["patterns"].sort(key=lambda p: (-p["failed"], -p["fail_rate"], p["pattern"]))
    if failed and not out["patterns"]:
        out["note"] = (f"no observable pattern of {MIN_GROUP}+ rows: read the failed rows' answers "
                       "(evals eval_id=) to see what they share")
    if n < 30:
        out["caution"] = f"only {n} graded rows: these rates move a lot with one row; evaluate more rows to be sure"
    return out


def said(report: dict[str, Any]) -> str:
    """The report in a few lines, for the agent and the person."""
    r = report
    if r["graded"] == 0:
        return f"{r['eval']}: {r.get('note')}."
    head = (f"{r['target']} on {r['dataset']} (training rows, {r['eval']}): {r['failed']} of {r['graded']} graded "
            f"rows failed" + (f"; {r['ungraded']} ungraded (not counted)" if r["ungraded"] else "")
            + (f"; {r['stale']} stale (reference changed since)" if r["stale"] else "")
            + (f"; {r['removed']} no longer in the data" if r["removed"] else "") + ".")
    lines = [head]
    for p in r["patterns"]:
        lines.append(f"- {p['pattern']}: {p['failed']}/{p['of']} failed ({p['fail_rate']:.0%} vs "
                     f"{p['overall_fail_rate']:.0%} overall; {p['share_of_failures']:.0%} of failures), e.g. "
                     f"{', '.join(p['examples'])}. {p['advice']}")
    for k in ("note", "caution"):
        if r.get(k):
            lines.append(r[k][0].upper() + r[k][1:] + ".")
    return "\n".join(lines)

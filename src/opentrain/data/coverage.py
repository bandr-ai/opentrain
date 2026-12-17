"""How well a training set covers a visible target (dev) set: lengths, labels, counts, and what data to add.

Both sides are visible rows (``Datasets.rows``). Held-out rows are sealed and never read here.
Separate from the data recipe's filter warnings: this compares two sets, it does not judge a filter.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from opentrain.data.datasets import prompt_text, reference_of

LABEL_SHARE = 0.25
"""Answers count as labels when distinct answers are at most this share of rows (and at least two rows give one)."""
SHORT_LABEL = 12
"""A label this many characters or fewer is short: a ``min_chars`` filter can drop it whole."""
UNDER = 0.5
"""A bin or label is under-covered when its training share is below this fraction of its target share."""


def _words(text: str | None) -> int:
    return len((text or "").split())


def _quantiles(xs: list[int]) -> dict[str, int] | None:
    if not xs:
        return None
    s = sorted(xs)

    def q(p: float) -> int:
        return s[min(len(s) - 1, int(p * (len(s) - 1) + 0.5))]

    return {"p10": q(0.1), "median": q(0.5), "p90": q(0.9), "max": s[-1]}


def _labels(answers: list[str]) -> Counter | None:
    c = Counter(a.strip() for a in answers if a and a.strip())
    if len(c) < 2 or len(c) > max(2, LABEL_SHARE * len(answers)) or max(c.values()) < 2:
        return None
    return c


def _to_share(share: float, have: int, n: int) -> int:
    """Rows to add to a set of ``n`` with ``have`` matching, so matching rows make up ``share`` of it."""
    if share >= 1:
        return max(0, n - have) or 1
    return max(0, math.ceil(round((share * n - have) / (1 - share), 6)))


def _bins(target: list[int]) -> list[tuple[int, int]]:
    """Up to four length bins from the target's quartiles, as [lo, hi] word ranges."""
    s = sorted(set(target))
    if len(s) < 2:
        return [(s[0], s[0])] if s else []
    qs = sorted({sorted(target)[min(len(target) - 1, int(p * len(target)))] for p in (0.25, 0.5, 0.75)})
    edges = [s[0]] + [e for e in qs if s[0] < e <= s[-1]] + [s[-1] + 1]
    edges = sorted(set(edges))
    return [(edges[i], edges[i + 1] - 1) for i in range(len(edges) - 1)]


def _length_gaps(name: str, train: list[int], target: list[int]) -> tuple[list[dict[str, Any]], list[str]]:
    rows, says = [], []
    for lo, hi in _bins(target):
        t = sum(lo <= x <= hi for x in target)
        h = sum(lo <= x <= hi for x in train)
        ts, hs = t / len(target), (h / len(train) if train else 0.0)
        gap = t >= 3 and hs < UNDER * ts
        rows.append({"words": f"{lo}-{hi}", "target_share": round(ts, 3), "train_share": round(hs, 3),
                     "target_rows": t, "train_rows": h, "under_covered": gap})
        if gap:
            says.append(f"add about {_to_share(ts, h, len(train))} training rows whose {name} is {lo}-{hi} words "
                        f"({ts:.0%} of the target, {hs:.0%} of training)")
    return rows, says


def coverage(train: list[dict[str, Any]], target: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare training rows with visible target rows. No row text is returned except label values."""
    tp = [_words(prompt_text(r)) for r in train]
    gp = [_words(prompt_text(r)) for r in target]
    ta = [reference_of(r) or "" for r in train]
    ga = [reference_of(r) or "" for r in target]
    out: dict[str, Any] = {
        "rows": {"train": len(train), "target": len(target),
                 "train_answered": sum(bool(a.strip()) for a in ta),
                 "target_answered": sum(bool(a.strip()) for a in ga)},
        "prompt_words": {"train": _quantiles(tp), "target": _quantiles(gp)},
        "answer_words": {"train": _quantiles([_words(a) for a in ta if a.strip()]),
                         "target": _quantiles([_words(a) for a in ga if a.strip()])},
    }
    if not target:
        return {**out, "suggestions": ["the target has no visible rows to compare against"]}
    if not train:
        return {**out, "suggestions": [f"training has no visible rows; add rows like the target's ({len(target)} "
                                       "visible) before comparing coverage"]}
    says: list[str] = []
    if len(train) < len(target):
        says.append(f"training has fewer rows ({len(train)}) than the target ({len(target)}); add rows before "
                    "reading much into the gaps below")
    out["prompt_length_bins"], s = _length_gaps("prompt", tp, gp)
    says += s
    ga_n = [a for a in ga if a.strip()]
    if ga_n:
        out["answer_length_bins"], s = _length_gaps("answer", [_words(a) for a in ta if a.strip()],
                                                    [_words(a) for a in ga_n])
        says += s
    g_labels = _labels(ga_n)
    if g_labels:
        t_labels = Counter(a.strip() for a in ta if a.strip())
        n_t = sum(t_labels[k] for k in t_labels) or 0
        missing, under, rows = [], [], []
        for lab, gc in g_labels.most_common():
            hc = t_labels.get(lab, 0)
            gs, hs = gc / len(ga_n), (hc / n_t if n_t else 0.0)
            row = {"label": lab[:80], "target_rows": gc, "train_rows": hc, "target_share": round(gs, 3),
                   "train_share": round(hs, 3), "short": len(lab) <= SHORT_LABEL}
            rows.append(row)
            if hc == 0:
                missing.append(row)
            elif hs < UNDER * gs:
                under.append(row)
        out["labels"] = {"target_labels": len(g_labels), "per_label": rows[:50],
                         "missing_from_train": [r["label"] for r in missing],
                         "under_covered": [r["label"] for r in under],
                         "train_only": sorted(k[:80] for k in t_labels if k not in g_labels)[:20]}
        for r in missing + under:
            what = "has none" if r["train_rows"] == 0 else f"has {r['train_rows']}"
            says.append(f"add about {max(2, _to_share(r['target_share'], r['train_rows'], n_t))} training rows "
                        f"answered '{r['label']}' (target has {r['target_rows']}, training {what})")
        short_missing = [r["label"] for r in missing if r["short"]]
        if short_missing:
            says.append(f"short labels missing from training ({', '.join(short_missing[:5])}): check that no "
                        "min_chars filter or import step dropped them")
    out["suggestions"] = says or ["no gap found: training covers the target's lengths and labels"]
    return out

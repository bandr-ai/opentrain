"""The gate's bar: when a candidate counts as better than its baseline, read from the Trainfile's ``promote`` line.

The defaults need no statistics from the person; each comes from the situation:

- pass/fail rows are tested exactly (a sign test on the rows that changed), continuous scores by a sign-flip
  permutation test of the mean difference; both hold at a few dozen rows (``stats.paired_test``);
- a gain counts when chance alone would give one this size at most 1 time in 20 (``chance``), and the mean
  is at least 5 points higher (``min_gain``), or a quarter of what the baseline has left to gain when that is less
  (``HEADROOM``): from 92% a 2-point gain counts, where 5 points would leave nothing a version could ever do;
- regressions are weighed against fixes by that test: a row lost costs what a row fixed gains;
- every version scored on the same held-out rows is another try at a lucky draw, so the 1-in-20 is split over
  the versions tried (Bonferroni): the best of 5 must clear 1 in 100. Picking on training rows (a ladder's dev
  slice) and confirming once on held-out spends one try.

The person overrides any of it in plain words on the ``promote`` line (docs/REFERENCE.md, "The gate's bar"):

    promote  beats current on held-out, no row may regress          strict: any lost row refuses
    promote  beats current on held-out, regressions allowed         only the net gain counts
    promote  beats current on held-out, chance 1 in 10              lenient on luck
    promote  beats current on held-out, chance 1 in 100             strict on luck
    promote  beats current on held-out, gain of at least 2 points   a smaller gain is enough
    promote  beats current on held-out, any gain                    no size, only beyond chance
    promote  beats current on held-out, each version on its own     no split over versions tried
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any

DEFAULT_TEXT = "beats current on held-out by more than chance"
LEGACY_DEFAULT = "beats current on held-out, no task regresses"
"""Older Trainfiles' default line, not the person's choice: it reads as ``DEFAULT_TEXT``."""

CHANCE = 0.05
MIN_GAIN = 0.05
HEADROOM = 0.25
"""The default size floor is at most this share of what the baseline has left to gain (1 - its score): five points
are a quarter of the room above 80%, all of the room above 95%."""
LEAST_GAIN = 0.01
"""Never less than a point by default, however little room is left: a size floor is there so a trivial gain that is
real does not ship."""
CHANCE_RANGE = (0.001, 0.25)


class RuleError(ValueError):
    pass


@dataclass(frozen=True)
class Rule:
    regressions: str = "weigh"
    """``weigh`` (fixes against regressions, by the paired test), ``none`` (any lost row refuses) or ``allow``
    (lost rows never refuse on their own: the coding gate's speed and cost goals stop vetoing them too)."""
    chance: float = CHANCE
    """How often chance alone may give the gain, one-sided, before splitting over versions tried."""
    min_gain: float = MIN_GAIN
    """How much higher the mean must be (0 to 1), at most; by default less near the top (``floor``)."""
    gain_set: bool = False
    """The promote line named the size (a gain of N points, any gain): then it holds whatever the baseline."""
    per_try: bool = True
    """Split ``chance`` over the versions scored on the same held-out rows."""
    text: str = DEFAULT_TEXT

    def bar(self, tries: int = 1) -> float:
        """The chance a gain must clear after ``tries`` versions were scored on the same rows."""
        return self.chance / max(1, tries) if self.per_try else self.chance

    def floor(self, baseline: float | None = None) -> float:
        """How much higher the mean must be over a ``baseline`` scoring this (0 to 1): the default size
        (``MIN_GAIN``), or a quarter of what the baseline has left to gain when that is less (never under a point,
        ``LEAST_GAIN``). A size the promote
        line named, or any other ``min_gain`` given, holds as it is."""
        if self.gain_set or self.min_gain != MIN_GAIN or baseline is None:
            return self.min_gain
        return min(self.min_gain, max(LEAST_GAIN, round(HEADROOM * max(0.0, 1.0 - baseline), 4)))

    def describe(self, tries: int = 1, baseline: float | None = None) -> str:
        """The bar in plain words, the size for a ``baseline`` scoring this (``floor``)."""
        need = self.floor(baseline)
        size = f"a gain of at least {need * 100:.3g} points" if need > 0 else "any gain"
        if 0 < need < self.min_gain and baseline is not None:
            size += (f" (a quarter of the {(1 - baseline) * 100:.3g} points above the baseline's {baseline:.0%})"
                     if need > LEAST_GAIN else f" (the least there is: the baseline is at {baseline:.0%})")
        parts = [size, f"that chance alone gives at most 1 time in {_n(self.chance)}"]
        if self.per_try and tries > 1:
            parts[-1] += f", split over the {tries} versions tried on these rows in this chat (1 in {_n(self.bar(tries))})"
        parts.append({"weigh": "lost rows weighed against fixed ones",
                      "none": "no row may regress",
                      "allow": "lost rows allowed if the net gain holds"}[self.regressions])
        return "; ".join(parts)

    def gained(self, gain: float, baseline: float | None = None) -> bool:
        """Whether a mean ``gain`` over a ``baseline`` scoring this is big enough: at least ``floor``, and above 0
        when any gain will do."""
        return gain > 0 and gain >= self.floor(baseline) - 1e-9

    def needs(self, tries: int = 1) -> str:
        """The chance bar in words, naming the versions tried when it was split over them."""
        return f"1 in {1 / self.bar(tries):.0f}" + (
            f" ({tries} versions tried on these rows in this chat)" if self.per_try and tries > 1 else "")

    def verdict(self, counts: str, test: dict[str, Any], tries: int = 1) -> str:
        """The paired ``test``'s outcome in plain words, after ``counts`` (which rows went which way)."""
        return (f"{counts}; {luck(test['p'])}, " + ("so it counts" if test["better"] else "so it does not count yet")
                + f" (the bar is {self.needs(tries)})")


def luck(p: float) -> str:
    """How often chance alone gives a gain this size, in words."""
    from opentrain.evals.harness.decisions.stats import one_in

    return f"a gain this size happens by chance {one_in(p)}"


def _n(p: float) -> str:
    return f"{1 / p:.0f}" if 1 / p >= 10 else f"{1 / p:.1f}".rstrip("0").rstrip(".")


PHRASES = ("beats current on held-out", "by more than chance", "no row may regress", "regressions allowed",
           "regressions weighed against fixes", "chance 1 in 100", "gain of at least 2 points", "any gain",
           "each version on its own")
"""What a promote line can say, joined by commas; anything else is refused, never read as the default."""

_KNOWN = [r"\bbeats?\s+(the\s+)?current(\s+(one|version|model))?(\s+(on|in)\s+(the\s+)?held-?out(\s+(rows|tasks|set))?)?",
          r"\b((by\s+)?more\s+than|beyond)\s+chance\b",
          r"\b((a|the)\s+)?(chance|luck)?\s*(of\s+)?(at\s+most\s+|under\s+|below\s+)?1\s+(time\s+)?in\s+\d[\d,]*",
          r"\bp\s*(<=?|≤|=)\s*0?\.\d+", r"\bany\s+(real\s+)?gain\b",
          r"(gain|better|higher)\s+(of\s+|by\s+)?(at\s+least\s+)?\d+(\.\d+)?\s*(points?|pts?|%)",
          r"(at\s+least|\bby)\s+\d+(\.\d+)?\s*(points?|pts?|%)",
          r"each version on its own|no correction|don'?t (split|correct)"]
_FILLER = re.compile(r"\b(and|only|if|but|with|the|a|an|is|are|by|on|of)\b")


def _unread(clause: str) -> str:
    """What of one clause no phrase reads ('' when all of it is read)."""
    if "regress" in clause:
        ok = re.search(r"weigh|outweigh|offset|\b(no|not|never|without|nothing|don'?t|zero|none)\b|allow|\bok\b|fine|"
                       r"may regress|can regress", clause)
        return "" if ok else clause
    for k in _KNOWN:
        clause = re.sub(k, " ", clause)
    return " ".join(_FILLER.sub(" ", clause).split())


def parse(text: str | None) -> Rule:
    """The bar a ``promote`` line sets. Anything it does not mention keeps its default; a phrase it cannot read,
    or a chance outside 1 in 4 to 1 in 1000, is refused (``RuleError``) rather than guessed."""
    raw = (text or "").strip()
    low = " ".join(raw.lower().split())
    rule = Rule(text=raw or DEFAULT_TEXT)
    if not low or low.rstrip(" .;,!") == LEGACY_DEFAULT:
        return rule
    unread = [u for c in re.split(r"[,;]|\.(?!\d)|\band\b", low) if (u := _unread(c.strip()))]
    if unread:
        raise RuleError(f"the promote line says {', '.join(repr(u) for u in unread)}, which the gate cannot read, "
                        f"so it would not do what you meant. Write it with these, joined by commas: "
                        f"{'; '.join(PHRASES)}. Leave the line out for the default ({DEFAULT_TEXT})")
    for clause in re.split(r"[,;.]", low):
        if "regress" not in clause:
            continue
        if re.search(r"weigh|outweigh|offset", clause):
            rule = replace(rule, regressions="weigh")
        elif re.search(r"\b(no|not|never|without|nothing|don'?t|zero|none)\b", clause):
            rule = replace(rule, regressions="none")
        elif re.search(r"allow|\bok\b|fine|may regress|can regress", clause):
            rule = replace(rule, regressions="allow")
    m = re.search(r"\b1\s+(?:time\s+)?in\s+(\d[\d,]*)", low) or re.search(r"\bp\s*(?:<=?|≤|=)\s*(0?\.\d+)", low)
    if m:
        v = m.group(1).replace(",", "")
        chance = 1 / float(v) if m.re.pattern.startswith(r"\b1") and float(v) > 0 else float(v)
        lo, hi = CHANCE_RANGE
        if not lo <= chance <= hi:
            raise RuleError(f"the promote line asks for a chance of {chance:.3g}; the gate takes 1 in 4 (lenient) to "
                            "1 in 1000 (strict). The default is 1 in 20")
        rule = replace(rule, chance=chance)
    if re.search(r"\bany\s+(real\s+)?gain\b", low):
        rule = replace(rule, min_gain=0.0, gain_set=True)
    m = re.search(r"(?:gain|better|higher)\s+(?:of\s+|by\s+)?(?:at\s+least\s+)?(\d+(?:\.\d+)?)\s*(?:points?|pts?|%)", low) \
        or re.search(r"(?:at\s+least|\bby)\s+(\d+(?:\.\d+)?)\s*(?:points?|pts?|%)", low)
    if m:
        gain = float(m.group(1)) / 100
        if not 0 <= gain <= 0.5:
            raise RuleError(f"the promote line asks for a gain of {m.group(1)} points; the gate takes 0 to 50")
        rule = replace(rule, min_gain=gain, gain_set=True)
    if re.search(r"each version on its own|no correction|don'?t (split|correct)", low):
        rule = replace(rule, per_try=False)
    return rule

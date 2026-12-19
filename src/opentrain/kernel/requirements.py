"""The request lock: OpenTrain's record of what the person asked for, in their own words.

One file per project, ``<state>/requirements.json``. Each entry is one thing the person asked for:

- ``quote``: their exact words. Code checks the words appear in one of their own messages (``quote_supported``);
  a quote it cannot find is refused. A quote is never rewritten or removed: a later message of theirs can only
  replace it with a new entry (``supersedes``), and the old one stays on record, marked replaced.
- ``readings``: what an agent takes the words to mean, each with who read it and, for a term that is not plain
  English (a named model kind, a method, a metric), the source the reading came from. Agents add readings; the
  latest is the current one.
- ``ambiguous``: whether the words can fairly be read more than one way.
- ``checks``: how the delivered model is tested against the words. Agents add checks; only OpenTrain's own
  checker records a result (``record_result``): ``check_delivered``, run when the report is built, compares each
  check that carries a structured ``measure`` (``{metric, op, value, unit}``, op one of < <= > >= or beats_base,
  value in the recorded metric's own units) with the delivered model's recorded score of that metric. Units are
  compared as written, never converted or guessed: a value is compared only when the check and the test state the
  same unit, else the check stays UNVERIFIED, saying why, so "under 5" in percent never passes against a fraction. A check in words
  only needs a judgment and stays UNVERIFIED; its words are never parsed for numbers.
- ``built``: what each filed recipe builds for these words (``asked_for``/``meant``), so a recipe that builds
  another kind shows as an alternative against the quote, never as the thing asked for. Whether it was built
  "as asked" is read from the checks' results, never from the recipe's own fields.

The record is hashed. A record whose hash does not match was changed outside OpenTrain: it is marked so for good,
and every quote is checked against the person's messages again.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import types
from pathlib import Path
from typing import Any

from opentrain.kernel.state import read_json, write_json

FILE = "requirements.json"
UNVERIFIED = "UNVERIFIED"
NOTHING = frozenset({"", "none", "n/a", "na", "-", "no", "nothing", "null"})
"""What an ``instead`` says when it swaps nothing."""


class RequestError(ValueError):
    """A change the record refuses: it would make what the person said false. The message says how to succeed."""


# ------------------------------------------------------------------ the person's words


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", (text or "").lower())


def person_messages(project: Any, chat: str) -> list[str]:
    """What the person typed in ``chat``, oldest first (``recipe_design.person_messages``)."""
    from opentrain.kernel.tools.recipe_design import person_messages as pm

    return pm(types.SimpleNamespace(project=project), chat)


def _chats(project: Any) -> list[str]:
    try:
        return [s["id"] for s in project.sessions()]
    except Exception:  # noqa: BLE001 - a project without sessions has no words
        return []


def where(messages: list[str], quote: str) -> list[int]:
    """The numbers (from 1) of the messages that hold ``quote`` word for word, in order."""
    w = " ".join(_words(quote))
    if not w:
        return []
    return [n for n, m in enumerate(messages, 1) if f" {w} " in f" {' '.join(_words(m))} "]


def quote_supported(project: Any, text: str, chat: str | None = None) -> bool:
    """``text`` is a quote from the person: it appears word for word in one of their own messages, in ``chat`` or,
    without one, in any chat of the project. The one check every "the person said so" claim goes through."""
    return any(where(person_messages(project, c), text) for c in ([chat] if chat else _chats(project)))


# ------------------------------------------------------------------ the record


def _path(project: Any) -> Path:
    return Path(project.state) / FILE


def _digest(rec: dict[str, Any]) -> str:
    body = {k: v for k, v in rec.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def _entry_id(chat: str, quote: str) -> str:
    return "q" + hashlib.sha256(f"{chat}\n{' '.join(_words(quote))}".encode()).hexdigest()[:8]


def load(project: Any) -> dict[str, Any]:
    """The record as it stands. A hash that does not match marks it changed outside OpenTrain (for good), and each
    quote is checked against the person's messages again: one no longer found is marked unverified."""
    rec = read_json(_path(project))
    if not isinstance(rec, dict) or not isinstance(rec.get("entries"), list):
        return {"entries": [], "hash": ""}
    if rec.get("hash") != _digest(rec):
        rec["tampered"] = rec.get("tampered") or time.time()
    if rec.get("tampered"):
        for e in rec["entries"]:
            e["verified"] = bool(where(person_messages(project, e.get("chat", "")), e.get("quote", "")))
    return rec


def _save(project: Any, rec: dict[str, Any]) -> dict[str, Any]:
    rec["hash"] = _digest(rec)
    write_json(_path(project), rec)
    return rec


def entries(project: Any, chat: str | None = None, current: bool = True) -> list[dict[str, Any]]:
    """The entries of ``chat`` (every chat without one); ``current``: only those no later message replaced."""
    return [e for e in load(project)["entries"]
            if (chat is None or e.get("chat") == chat) and not (current and e.get("superseded_by"))]


def _find(rec: dict[str, Any], key: str, chat: str | None = None) -> dict[str, Any] | None:
    """An entry by id, or by its quote's words."""
    words = " ".join(_words(key))
    for e in rec["entries"]:
        if e["id"] == key.strip() or (words and " ".join(_words(e["quote"])) == words
                                      and (chat is None or e.get("chat") == chat)):
            return e
    return None


def lock(project: Any, chat: str, quote: str, *, by: str, supersedes: str = "") -> dict[str, Any]:
    """The entry for ``quote``, added when it is new. Refused when the words are not in the person's messages in
    ``chat``. ``supersedes``: the entry (id or quote) these words replace, only when they come from a later
    message of theirs than the one it quotes; the old entry stays on record, marked replaced."""
    quote = " ".join(str(quote or "").split())
    msgs = person_messages(project, chat)
    found = where(msgs, quote)
    if not found:
        raise RequestError(f"\"{quote[:80]}\" isn't in the person's messages; quote their exact words "
                           "(`recipe chat` reads them)")
    rec = load(project)
    entry = _find(rec, quote, chat)
    if entry is None:
        entry = {"id": _entry_id(chat, quote), "chat": chat, "quote": quote, "message": found[0], "by": by,
                 "at": time.time(), "ambiguous": None, "readings": [], "checks": [], "built": []}
        rec["entries"].append(entry)
    if supersedes:
        old = _find(rec, supersedes, chat)
        if old is None or old is entry:
            raise RequestError(f"supersedes {supersedes!r} names no other entry of this chat: give its id or quote")
        if found[-1] <= int(old.get("message") or 0):
            raise RequestError(f"\"{quote[:80]}\" is not in a message of theirs later than the one {old['id']} "
                               "quotes: only a later message of the person's changes what they asked for; record "
                               "your own view as a reading instead")
        old["superseded_by"] = entry["id"]
        entry["message"] = found[-1]
        entry["supersedes"] = old["id"]
    _save(project, rec)
    return entry


def note(project: Any, chat: str, key: str, *, by: str, reading: str = "", source: str = "",
         ambiguous: bool | None = None, check: str = "", opened: bool | None = None,
         measure: dict[str, Any] | None = None) -> dict[str, Any]:
    """Add a reading (with its source) and/or a check to an entry. Nothing already there is changed or removed."""
    rec = load(project)
    e = _find(rec, key, chat)
    if e is None:
        raise RequestError(f"no entry {key!r} in this chat's request record: lock the quote first")
    now = time.time()
    if reading := " ".join(str(reading or "").split()):
        e["readings"].append({"reading": reading, "source": source.strip(), "by": by, "at": now,
                              **({"opened": opened} if opened is not None and source else {})})
    if ambiguous is not None:
        e["ambiguous"] = bool(ambiguous)
    m = _measure(measure) if measure else None
    check = " ".join(str(check or "").split()) or (f"{m['metric']} {m['op']} {m.get('value', 'base')}" if m else "")
    if check:
        if check.lower() not in {c["check"].lower() for c in e["checks"]}:
            e["checks"].append({"id": f"{e['id']}.c{len(e['checks']) + 1}", "check": check, "by": by, "at": now,
                                "result": None, "evidence": "", **({"measure": m} if m else {})})
    _save(project, rec)
    return e


def record_result(project: Any, check_id: str, result: str, evidence: str, *, by: str) -> dict[str, Any]:
    """OpenTrain's checker records a check's result (``pass``, ``fail`` or ``unverified``) with the record it rests
    on. For code that runs the checks (``check_delivered``), never for an agent's own claim: no tool calls it."""
    result = str(result).lower().strip()
    if result not in ("pass", "fail", "unverified"):
        raise RequestError("result is pass, fail or unverified")
    if not str(evidence or "").strip():
        raise RequestError("a check's result needs the record it rests on (a score, a job, a scored answer)")
    rec = load(project)
    for e in rec["entries"]:
        for c in e["checks"]:
            if c["id"] == check_id:
                c.update(result=None if result == "unverified" else result, evidence=str(evidence).strip(),
                         checked_by=by, checked_at=time.time())
                _save(project, rec)
                return c
    raise RequestError(f"no check {check_id!r}")


def swaps(asked_for: dict[str, Any] | None) -> bool:
    """``asked_for`` builds something other than what their words name: ``main`` false, or an ``instead``."""
    if not asked_for:
        return False
    return not asked_for.get("main") or str(asked_for.get("instead") or "").strip().lower() not in NOTHING


def built(project: Any, chat: str, recipe: str, asked_for: dict[str, Any], meant: dict[str, str],
          by: str = "recipe", ids: list[str] | None = None) -> list[dict[str, Any]]:
    """A filed recipe, against the quotes it answers: the entries it names by id (``ids``, the recipe's
    ``asked_for.quotes``). A recipe that names none answers none. Each gets what the recipe builds (as asked, or
    an alternative) and its reading of the term."""
    rec = load(project)
    want = set(ids or [])
    hit = [e for e in rec["entries"] if e.get("chat") == chat and not e.get("superseded_by") and e["id"] in want]
    now = time.time()
    for e in hit:
        if asked_for:
            alt = swaps(asked_for)
            e["built"].append({"recipe": recipe, "what": asked_for.get("what", ""), "as_asked": not alt,
                               "instead": str(asked_for.get("instead") or "") if alt else "",
                               "url": asked_for.get("url", ""), "at": now})
        if meant and meant.get("means") and meant.get("term"):
            e["readings"].append({"reading": f"\u201c{meant['term']}\u201d: {meant['means']}",
                                  "source": meant.get("url", ""), "by": by, "at": now})
    if hit:
        _save(project, rec)
    return hit


# ------------------------------------------------------------------ checking the delivered model


OPS = ("<", "<=", ">", ">=", "beats_base")


def _measure(m: Any) -> dict[str, Any]:
    """A check's structured measure: ``{metric, op, value, unit, test}`` (``value`` not needed for beats_base;
    ``unit``, optional, what ``value`` is counted in; ``test``, optional, the frozen test it is read on)."""
    if not isinstance(m, dict) or not str(m.get("metric") or "").strip() or m.get("op") not in OPS:
        raise RequestError(f"measure is {{metric, op, value}}: op one of {', '.join(OPS)}, value a number in the "
                           "recorded metric's own units (not needed for beats_base)")
    out = {"metric": " ".join(str(m["metric"]).split()).lower(), "op": m["op"]}
    if m["op"] != "beats_base":
        v = m.get("value")
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            raise RequestError("measure.value: a number in the recorded metric's own units")
        out["value"] = float(v)
    if str(m.get("test") or "").strip():
        out["test"] = str(m["test"]).strip()
    if str(m.get("unit") or "").strip():
        out["unit"] = " ".join(str(m["unit"]).split())[:40]
    return out


_ROW_METRICS = {"pass_rate": "pass_rate", "mean_score": "mean_score"}
"""What a per-row test's final records, by the names it records them under (no aliases: a measure names the
recorded field)."""


def _delivered(project: Any, chat: str) -> list[dict[str, Any]]:
    """The delivered model's recorded scores: each scored frozen final's pick(s), with that final's bases. Nothing
    else stands in for them (another version's eval is not the delivered model's)."""
    from opentrain.evals.frozen import report

    r = report(Path(project.state), chat)
    out = []
    for t in r["tests"]:
        f = t["final"]
        if not f["scored"]:
            continue
        bases = {m: s for m, s in f["scores"].items() if m not in f["picks"]}
        for m in f["picks"]:
            if s := f["scores"].get(m):
                out.append({"model": m, "test": t["id"], "score": s, "bases": bases})
    return out


def _metrics(score: dict[str, Any]) -> dict[str, tuple[float, bool | None, str | None]]:
    """A recorded score's metrics by name: (value, higher is better or None when the record does not say, the unit
    the test records it in or None). A per-row test's pass rate and mean score are fractions from 0 to 1."""
    if score.get("mismatch") or score.get("comparable") is False:
        return {}  # a run that printed another metric or direction than the test froze: never compared
    if score.get("metric"):
        hib = score.get("higher_is_better")
        return {str(score["metric"]).lower(): (float(score["value"]), hib if isinstance(hib, bool) else None,
                                               score.get("unit") or None)}
    return {name: (float(score[k]), True, "fraction") for name, k in _ROW_METRICS.items() if score.get(k) is not None}


def _unit_clash(m: dict[str, Any], recorded: str | None) -> str | None:
    """Why this check's value cannot be compared with this record: the check and the test do not state the same
    unit (as written). Nothing is converted or guessed."""
    if not recorded:
        return (f"the test does not state the unit it records {m['metric']} in (a scorer test states it at the "
                "freeze: scorer.unit)")
    if not m.get("unit"):
        return f"the check does not state its unit: the test records {m['metric']} in {recorded}"
    if m["unit"].casefold() != recorded.casefold():
        return (f"the check is in {m['unit']}, the test records {m['metric']} in {recorded}: restate the check's "
                f"value in {recorded}")
    return None


def judge_check(check: Any, delivered: list[dict[str, Any]]) -> tuple[str, str]:
    """One check against the delivered model's recorded scores: (``pass``|``fail``|``unverified``, the numbers).
    Only a check's structured ``measure`` is compared, on the recorded metric of exactly that name (on its
    ``test`` when it names one; else on every delivered test that records it, all of which must hold); a check in
    words, or a measure no recorded metric matches, stays unverified, saying so."""
    m = check.get("measure") if isinstance(check, dict) else None
    if not m:
        return "unverified", "needs a judgment: this check is in words, with no structured measure"
    if not delivered:
        return "unverified", "not checkable yet: no recorded score of a delivered model (no final scored)"
    if m.get("test"):
        delivered = [d for d in delivered if d["test"] == m["test"]]
    if m["op"] != "beats_base":
        thr, said, oks = m["value"], [], []
        for d in delivered:
            if (got := _metrics(d["score"]).get(m["metric"])) is None:
                continue
            if clash := _unit_clash(m, got[2]):
                return "unverified", f"{d['model']} {m['metric']} {got[0]:.4g} on {d['test']}: {clash}"
            value, unit = got[0], got[2]
            oks.append({"<=": value <= thr, ">=": value >= thr, "<": value < thr, ">": value > thr}[m["op"]])
            said.append(f"{d['model']} {m['metric']} {value:.4g} on {d['test']}")
        if oks:
            return ("pass" if all(oks) else "fail"), (f"{'; '.join(said)} (recorded), against {m['op']} {thr:g} "
                                                      f"{unit}")
        return "unverified", f"no recorded score of the delivered model names the metric {m['metric']!r}"
    said, oks = [], []
    for d in delivered:
        mine = _metrics(d["score"])
        if m["metric"] not in mine:
            continue
        value, way, _ = mine[m["metric"]]
        if way is None:
            return "unverified", f"{m['metric']}: the record does not say whether higher or lower is better"
        from opentrain.evals.frozen import better

        res = [(b, bv[0], better(value, bv[0], way)) for b, s in d["bases"].items()
               if (bv := _metrics(s).get(m["metric"])) is not None]
        if not res or any(r[2] is None for r in res):
            continue
        oks.append(all(r[2] for r in res))
        said.append(f"{d['model']} {m['metric']} {value:.4g} on {d['test']} against "
                    + ", ".join(f"{b} {v:.4g}" for b, v, _ in res))
    if oks:  # every delivered pick, on every test that records it, must beat its bases
        return ("pass" if all(oks) else "fail"), "; ".join(said)
    return "unverified", f"no recorded score of the delivered model names the metric {m['metric']!r}"


def check_delivered(project: Any, chat: str) -> list[dict[str, Any]]:
    """Run each current check of ``chat`` against the delivered model's recorded scores (``judge_check``) and record
    the result with its numbers. Cheap: no model call. A result already recorded the same way is left as it is,
    and so is another checker's where the numbers cannot decide."""
    delivered = _delivered(project, chat)
    out = []
    for e in entries(project, chat):
        for c in e.get("checks") or []:
            result, evidence = judge_check(c, delivered)
            want = None if result == "unverified" else result
            if want is None and c.get("result") and c.get("checked_by") != "opentrain":
                out.append(c)  # a judgment recorded by a checker stands where the numbers cannot decide
                continue
            if c.get("result") != want or c.get("evidence") != evidence:
                c = record_result(project, c["id"], result, evidence, by="opentrain")
            out.append(c)
    return out


# ------------------------------------------------------------------ what it says


def _result(c: dict[str, Any]) -> str:
    return {"pass": "PASS", "fail": "FAIL"}.get(c.get("result") or "", UNVERIFIED)


def _reading(e: dict[str, Any]) -> str:
    if not e.get("readings"):
        return "no reading recorded"
    r = e["readings"][-1]
    src = f" (source: {r['source']})" if r.get("source") else ""
    return r["reading"] + src


def as_asked(e: dict[str, Any]) -> str:
    """Whether what was delivered is what these words asked for, from the checks' recorded results only."""
    res = [c.get("result") for c in e.get("checks") or []]
    if "fail" in res:
        return "FAIL (a check failed)"
    if res and all(r == "pass" for r in res):
        return "PASS (every check passed)"
    return f"{UNVERIFIED} (no check passed on the delivered model)"


def built_words(e: dict[str, Any]) -> str:
    if not e.get("built"):
        return "no recipe filed against it"
    b = e["built"][-1]
    if b["as_asked"]:
        return f"{b['what'] or 'what they asked for'}; as asked: {as_asked(e)}"
    return (f"an alternative to {b['what'] or 'what they asked for'}: {b['instead'] or 'another kind'}"
            + (f" ({b['url']})" if b.get("url") else ""))


def brief_lines(project: Any, chat: str) -> list[str]:
    """The record for an agent's brief: each quote, its readings so far, and its checks."""
    es = entries(project, chat)
    if not es:
        return []
    out = ["The request record: their words, with the readings and checks so far (add a reading or a check "
           "with `recipe request`; a reading can be wrong, so cite its source):"]
    for e in es:
        amb = {True: ", ambiguous", False: ""}.get(e.get("ambiguous"), "")
        out.append(f"- {e['id']} \u201c{e['quote']}\u201d{amb}: read as {_reading(e)}"
                   + ("; checks: " + "; ".join(c["check"] for c in e["checks"]) if e.get("checks") else ""))
    return out


def asked_lines(project: Any, chat: str | None = None, check: bool = True) -> list[str]:
    """Asked versus built, for the report: each quote with its reading, what was built for it, and each check
    with its result (``check``: run first on the delivered model, ``check_delivered``); a check not run yet, or
    none at all, is UNVERIFIED. Empty when nothing was locked."""
    if check and chat:
        try:
            check_delivered(project, chat)
        except Exception:  # noqa: BLE001 - the record is reported as it stands
            pass
    rec = load(project)
    es = [e for e in rec["entries"] if (chat is None or e.get("chat") == chat) and not e.get("superseded_by")]
    if not es:
        return []
    out = []
    if rec.get("tampered"):
        out.append("(the request record was edited outside its tools; its quotes were checked again against the "
                   "person's messages)")
    for e in es:
        unv = "" if e.get("verified", True) else " [quote no longer found in their messages]"
        checks = "; ".join(f"{c['check']}: {_result(c)}" + (f" ({c['evidence']})" if c.get("evidence") else "")
                           for c in e.get("checks") or []) or f"none: {UNVERIFIED}"
        out.append(f"- \u201c{e['quote']}\u201d{unv}: read as {_reading(e)}. Built: {built_words(e)}. "
                   f"Checks: {checks}.")
    return out

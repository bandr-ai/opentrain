"""Datasets: the general way to tell OpenTrain what a model should do.

A dataset is a set of examples, each a conversation whose last assistant turn is the reference
answer (it may be missing: a prompt-only row is labelled by a teacher later). It comes from
anywhere: a file you have (JSONL, JSON, CSV), a Hugging Face dataset, rows the agent writes or
generates from your description, or traces of an agent at work (coding sessions are one kind and
have their own, richer pipeline in ``opentrain.data.mine``).

On disk::

    .opentrain/datasets/<name>/meta.json     name, description, source, grader, counts, system prompt
    .opentrain/datasets/<name>/train.jsonl   the rows a trainer may see
    .opentrain/heldout/datasets/<name>.jsonl the held-out rows (sealed: only the evaluator reads them)

Every row has a stable ``id`` (a hash of its content unless given), so the split is deterministic
and the provenance check can prove that no held-out row reached the training data. What a row *is* is its whole
model input (``model_input_key``: system text, tools, every turn); whether its words reached training is a separate
question (``prompt_key``: the words alone). Each imported row records where it came from (``provenance``).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from opentrain import jsonl

NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
PROMPT_KEYS = ("prompt", "input", "question", "instruction", "query", "text", "source", "problem", "user",
               "message", "ticket", "email", "content", "sentence", "document", "request", "body")
ANSWER_KEYS = ("completion", "output", "answer", "response", "target", "label", "solution", "chosen",
               "assistant", "reference", "category", "class", "reply", "summary", "translation", "result",
               "expected", "ground_truth")
SYSTEM_KEYS = ("system", "system_prompt")
MAX_ROWS = 200_000
HF_ROWS = "https://datasets-server.huggingface.co"


class DatasetError(ValueError):
    pass


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _text(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, list) and all(isinstance(x, dict) and "text" in x for x in v):
        return "".join(str(x["text"]) for x in v)
    return json.dumps(v, ensure_ascii=False)


class _Row(dict):
    """A source row for templates, with ready-made fields for multiple choice: ``<list or dict>_lettered``
    ("A. ...\nB. ...") and ``<small int>_letter`` (0 -> "A")."""

    def __missing__(self, key: str) -> Any:
        base, _, kind = key.rpartition("_")
        v = dict.get(self, base)
        if kind == "lettered" and isinstance(v, (list, dict)):
            items = list(v.values()) if isinstance(v, dict) else v
            keys = list(v.keys()) if isinstance(v, dict) and all(len(str(k)) == 1 for k in v) else \
                [chr(65 + i) for i in range(len(items))]
            return "\n".join(f"{k}. {_text(x)}" for k, x in zip(keys, items))
        if kind == "letter" and isinstance(v, int) and 0 <= v < 26:
            return chr(65 + v)
        if kind == "letter" and isinstance(v, str) and v.isdigit() and int(v) < 26:
            return chr(65 + int(v))
        raise DatasetError(f"no column {key!r} for the template; have: {', '.join(sorted(self)[:15])}")


def apply_template(raw: dict[str, Any], input_template: str | None, output_template: str | None) -> dict[str, Any]:
    """Build the prompt and answer from a row's columns: ``"{question}\n\n{options_lettered}"``,
    ``"{answer_idx}"``, ``"{cop_letter}"``, ``"{choices[0]}"``. Columns only, no attributes."""
    out = dict(raw)
    for key, tpl in (("prompt", input_template), ("completion", output_template)):
        if not tpl:
            continue
        if "__" in tpl or re.search(r"\{[^}]*\.[A-Za-z_]", tpl):
            raise DatasetError("templates may name columns and indexes ({col}, {col[0]}, {col[key]}), not attributes")
        try:
            out[key] = tpl.format_map(_Row(raw))
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            raise DatasetError(f"template: {exc}") from None
    return out


MESSAGE_READ = ("role", "from", "content", "value", "tool_calls", "tool_call_id", "name")
"""The message keys ``normalize`` reads into a turn's own fields; every other key of a message is kept as it is
(``reasoning_content``, ``thinking``, ``images``...), for the chat templates and loops that read it."""


def normalize(raw: dict[str, Any], *, input_key: str | None = None, output_key: str | None = None,
              system: str | None = None, keep: Iterable[str] = ()) -> dict[str, Any]:
    """One source row as ``{id, messages, meta}``. Raises DatasetError when no prompt can be found. ``meta`` holds the
    row's other scalar fields; ``keep`` names fields that stay in it even when a prompt or answer column has that name
    (a dataset's ``group_by`` fields, such as a class label beside the answer). A conversation's messages keep
    every key they came with (``MESSAGE_READ``'s are read into the turn)."""
    if not isinstance(raw, dict):
        raise DatasetError("a row must be an object")
    msgs: list[dict[str, str]] = []
    ik = ok = None
    convo = raw.get("messages") or raw.get("conversations") or raw.get("conversation")
    if isinstance(convo, list) and convo and not input_key:
        for m in convo:
            if not isinstance(m, dict):
                raise DatasetError("messages must be objects with role and content")
            role = m.get("role") or {"human": "user", "gpt": "assistant", "system": "system"}.get(m.get("from", ""))
            if role not in ("system", "user", "assistant", "tool"):
                continue
            msg: dict[str, Any] = {"role": role, "content": _text(m.get("content", m.get("value")))}
            # every other key the turn came with (a reasoning block, images, audio...), kept as it is
            msg.update({k: v for k, v in m.items() if k not in MESSAGE_READ and v is not None})
            # a function-calling row's calls and their results are what it teaches: dropping them leaves an
            # empty assistant turn
            if role == "assistant" and (calls := _json_list(m.get("tool_calls"))):
                msg["tool_calls"] = calls
            if role == "tool":
                msg.update({k: str(m[k]) for k in ("tool_call_id", "name") if m.get(k)})
            msgs.append(msg)
    else:
        if not output_key and _pick(raw, ("rejected",)) and (
                not (input_key or _pick(raw, PROMPT_KEYS)) or _transcript(raw.get(_pick(raw, ("chosen",)) or ""))):
            raise DatasetError("this is a preference dataset (chosen/rejected transcripts), not prompts with answers; "
                               "pick a dataset with prompt and answer columns, or name them with input_key/output_key")
        ik = input_key or _pick(raw, PROMPT_KEYS)
        ok = output_key or _pick(raw, ANSWER_KEYS, exclude=ik)
        if ik is None:  # unfamiliar names: with one or two text columns the meaning is still clear
            cols = [k for k, v in raw.items() if isinstance(v, str) and k != "id" and k not in SYSTEM_KEYS]
            if 1 <= len(cols) <= 2 and (ok is None or ok in cols):
                rest = [c for c in cols if c != ok]
                ik = rest[0] if rest else None
                if ok is None and len(cols) == 2:
                    ok = cols[1]
        if ik is None or raw.get(ik) in (None, ""):
            raise DatasetError(f"no prompt column among {', '.join(sorted(raw)[:12])}: say which one with input_key")
        sk = next((k for k in SYSTEM_KEYS if raw.get(k)), None)
        if sk:
            msgs.append({"role": "system", "content": _text(raw[sk])})
        prompt = _text(raw[ik])
        if not input_key and ik == "input" and isinstance(raw.get("instruction"), str) and raw["instruction"].strip():
            prompt = f"{raw['instruction'].strip()}\n\n{prompt}"  # Alpaca: the instruction, then its input
        msgs.append({"role": "user", "content": prompt})
        if ok and raw.get(ok) not in (None, ""):
            msgs.append({"role": "assistant", "content": _text(raw[ok])})
    if system and not any(m["role"] == "system" for m in msgs):
        msgs.insert(0, {"role": "system", "content": system})
    if not any(m["role"] == "user" for m in msgs):
        raise DatasetError("a row needs at least one user turn")
    tools = _json_list(raw.get("tools"))  # the functions the row's model could call (a JSON string in many)
    # a conversation row reads no prompt or answer column, so a field such as ``label`` or ``category`` beside its
    # turns is the row's own data; a column row's prompt and answer columns are its turns already
    named = (ik, ok) if isinstance(convo, list) and convo and not input_key else (ik, ok, *PROMPT_KEYS, *ANSWER_KEYS)
    used = {"messages", "conversations", "conversation", "id", *named, *SYSTEM_KEYS,
            *(("tools",) if tools else ())} - set(keep)
    meta = {k: v for k, v in raw.items() if k not in used and isinstance(v, (str, int, float, bool))}
    rid = str(raw.get("id") or "")[:80] or _sha(msgs)[:16]
    return {"id": rid, "messages": msgs, **({"tools": tools} if tools else {}), **({"meta": meta} if meta else {})}


def _json_list(v: Any) -> list[dict[str, Any]]:
    """A list of objects, also when a dataset stores it as a JSON string; [] for anything else."""
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except ValueError:
            return []
    return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []


def with_system(row: dict[str, Any], system: str | None) -> dict[str, Any]:
    """The row with the dataset's system prompt in front, unless the row has its own."""
    if not system or any(m["role"] == "system" for m in row["messages"]):
        return row
    return {**row, "messages": [{"role": "system", "content": system}, *row["messages"]]}


def _transcript(v: Any) -> bool:
    """A whole conversation (a list of turns, or "Human: ... Assistant: ..." text), not one answer."""
    return isinstance(v, list) or (isinstance(v, str) and bool(re.search(r"(^|\n)\s*(Human|User):", v))
                                   and bool(re.search(r"\n\s*Assistant:", v)))


def _pick(raw: dict[str, Any], keys: tuple[str, ...], exclude: str | None = None) -> str | None:
    lower = {k.lower(): k for k in raw}
    for k in keys:
        real = lower.get(k)
        if real and real != exclude and raw.get(real) not in (None, ""):
            return real
    return None


def prompt_of(row: dict[str, Any]) -> list[dict[str, str]]:
    """The conversation up to (not including) the reference answer."""
    msgs = row["messages"]
    return msgs[:-1] if msgs and msgs[-1]["role"] == "assistant" else list(msgs)


def reference_of(row: dict[str, Any]) -> str | None:
    msgs = row["messages"]
    return msgs[-1]["content"] if msgs and msgs[-1]["role"] == "assistant" else None


def answered(row: dict[str, Any]) -> bool:
    """Whether the row has something to learn from: an assistant turn (text or tool calls) after the last user
    turn. An agent session ends in its work; a function-calling row with only a prompt and tools has nothing."""
    msgs = row.get("messages") or []
    last = max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=-1)
    return any(m.get("role") == "assistant" and (m.get("content") or m.get("tool_calls")) for m in msgs[last + 1:])


def reference_hash(row: dict[str, Any]) -> str:
    """The row's reference as a short hash: a training-row eval records it, so a later relabel shows."""
    return _sha(reference_of(row))[:16]


def prompt_text(row: dict[str, Any]) -> str:
    """The prompt's text; an agent session's turns may be lists of content parts rather than strings."""
    return "\n\n".join(_text(m.get("content")) for m in prompt_of(row) if m["role"] != "system")


def messages_text(msgs: list[dict[str, Any]] | None) -> str:
    """Every turn's words as plain text (contents, content parts, tool-call arguments), one turn a line: what an
    overlap check reads. Not the row's JSON, where escapes (``\\n``) glue words across a line break and hide a
    verbatim copy of a multi-line prompt from a 13-gram match."""
    out = []
    for m in msgs or []:
        out.append(_text(m.get("content")))
        for call in m.get("tool_calls") or []:
            fn = call.get("function") if isinstance(call, dict) else None
            out.append(_text((fn or {}).get("arguments")))
    return "\n".join(out)


def norm_text(text: str) -> str:
    """Lowercased, spacing collapsed: the same prompt written twice compares equal."""
    return re.sub(r"\s+", " ", text or "").strip().lower()


def prompt_key(row: dict[str, Any]) -> str:
    """The row's prompt as a hash (normalized): what the split, the held-out side's one-row-per-question and the
    contamination check go by, not the id."""
    return hashlib.sha256(norm_text(prompt_text(row)).encode()).hexdigest()[:16]


NOT_INPUT = ("id", "messages", "meta", "provenance", "labels", "original_reference")
"""A row's fields that are not what its model is asked: its id, its turns (read apart: the answer is not asked),
facts about it, and its labelling history."""


def model_input_key(row: dict[str, Any]) -> str:
    """The row's whole model input as a hash: every turn before the reference answer (system text, roles, words,
    tool calls and tool results, content parts such as images or audio by reference), its tools, and any other field
    it carries beside ``NOT_INPUT``. Words are compared as ``prompt_key`` compares them (case and spacing ignored).
    Two rows are the same input only when this matches: the same user words with another tool list or system text
    are another input. What a row *is* goes by this; whether its words were seen in training (contamination) goes
    by ``prompt_key``."""
    turns = [{k: (norm_text(v) if k == "content" and isinstance(v, str) else v) for k, v in m.items()}
             for m in prompt_of(row)]
    return _sha({"turns": turns, "rest": {k: v for k, v in row.items() if k not in NOT_INPUT}})[:16]


def groups_of(row: dict[str, Any], fields: Iterable[str]) -> dict[str, str]:
    """The row's value of each of ``fields`` (its ``meta``, else the row itself), as text; a field the row lacks is
    left out."""
    meta = row.get("meta") or {}
    out = {}
    for f in fields:
        v = meta.get(f, row.get(f))
        if v is not None and not isinstance(v, (dict, list)):
            out[f] = str(v)
    return out


def row_key(row: dict[str, Any]) -> str:
    """The whole row as a hash: its question as ``prompt_key`` has it (lowercased, spacing collapsed), then every
    other turn (answers, tool calls) and its tools exactly as written: two answers that differ in case or spacing
    are two rows. Two training rows are the same row only when this matches: several answers to one question are
    several rows."""
    shown = prompt_of(row)
    # the question's turns past their words (which prompt_key has): roles, tool calls, system text, exactly
    turns = [m if m.get("role") == "system" else {k: v for k, v in m.items() if k != "content"} for m in shown]
    rest = (row.get("messages") or [])[len(shown):]
    return _sha({"question": prompt_key(row), "turns": turns, "rest": rest, "tools": row.get("tools")})[:16]


# ---------------------------------------------------------------------- reading sources


def read_file(path: Path) -> list[dict[str, Any]]:
    path = Path(path).expanduser()
    if not path.exists():
        raise DatasetError(f"no such file: {path}")
    return parse_bytes(path.read_bytes(), path.name)


def parse_bytes(data: bytes, filename: str) -> list[dict[str, Any]]:
    text = data.decode("utf-8-sig", errors="replace")
    name = filename.lower()
    if name.endswith(".csv") or name.endswith(".tsv"):
        return list(csv_rows(io.StringIO(text), tsv=name.endswith(".tsv")))
    stripped = text.lstrip()
    if stripped.startswith("["):
        rows = json.loads(text)
        if not isinstance(rows, list):
            raise DatasetError("a JSON file must hold a list of rows")
        return rows
    if stripped.startswith("{") and not name.endswith((".jsonl", ".ndjson")):
        try:
            obj = json.loads(text)
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            for k in ("rows", "data", "examples", "train"):
                if isinstance(obj.get(k), list):
                    return obj[k]
            return [obj]
    return list(json_lines(jsonl.lines(text)))


def csv_rows(fh: Iterable[str], *, tsv: bool = False) -> Iterator[dict[str, Any]]:
    """The rows of a CSV (or TSV) text stream, read as they are asked for."""
    csv.field_size_limit(1 << 30)
    return (dict(r) for r in csv.DictReader(fh, delimiter="\t" if tsv else ","))


def json_lines(lines: Iterable[str], label: str = "") -> Iterator[Any]:
    """One JSON value per non-blank line, read as they are asked for; ``label`` prefixes the error."""
    for n, line in enumerate(lines, 1):
        if line.strip():
            try:
                yield json.loads(line)
            except ValueError as exc:
                raise DatasetError(f"{label}line {n} is not JSON: {exc}") from None


def _get_json(url: str, timeout: float = 30) -> Any:
    """GET from the Hugging Face Hub, signed with the person's token when they connected one (gated
    and private datasets need it); errors become a DatasetError that says what to do."""
    headers = {"User-Agent": "opentrain"}
    host = urllib.parse.urlparse(url).hostname or ""
    hf = host.endswith("huggingface.co")
    gh = host == "api.github.com"
    token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")) if hf else None
    if gh:  # unsigned, GitHub allows 10 searches a minute; a token (or gh's login) raises that to 30
        from opentrain.recipes.research import github_token

        token = github_token()
        headers["Accept"] = "application/vnd.github+json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    site = "Hugging Face" if hf else "GitHub" if gh else "Kaggle"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as r:  # noqa: S310
            body = r.read().decode()
            return body if url.endswith(".md") else json.loads(body)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403, 404) and hf:
            hint = ("connect Hugging Face in Settings and accept the dataset's terms on its page"
                    if not token else "accept the dataset's terms on its Hugging Face page")
            raise DatasetError(f"Hugging Face cannot show this dataset (HTTP {exc.code}): check the name, or if it "
                               f"is private or gated, {hint}") from None
        raise DatasetError(f"{site} answered HTTP {exc.code}; check the name, or try again in a minute") from None
    except (urllib.error.URLError, TimeoutError) as exc:
        raise DatasetError(f"could not reach {site}: {getattr(exc, 'reason', exc)}") from None


def hf_split(dataset: str, *, config: str | None = None, split: str | None = None,
             fetch=_get_json) -> dict[str, Any]:
    """The config and split of a Hugging Face dataset to read: among those matching ``config``/``split``
    (either may be left out), its train split, else the first."""
    splits = (fetch(f"{HF_ROWS}/splits?dataset={urllib.parse.quote(dataset)}") or {}).get("splits") or []
    if not splits:
        raise DatasetError(f"Hugging Face has no viewable splits for {dataset!r} (private, gated or not converted)")
    pick = [s for s in splits if (not config or s["config"] == config) and (not split or s["split"] == split)]
    if not pick:
        avail = ", ".join(sorted({f"{s['config']}/{s['split']}" for s in splits}))
        raise DatasetError(f"no split {config or '*'}/{split or '*'} in {dataset}; available: {avail}")
    return next((x for x in pick if x["split"] == "train"), pick[0])


def read_hf(dataset: str, *, split: str | None = None, config: str | None = None, limit: int = 2000,
            fetch=_get_json) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Rows of a public Hugging Face dataset through the datasets server (no extra install): the whole split
    when it holds at most ``limit`` rows, else pages of 100 spread at random across it, seeded by the dataset,
    config and split so importing it again takes the same rows. Splits are often sorted (by label, source or
    date), so their first rows can be one class; a spread sample says ``rows_total`` in what comes back."""
    q = urllib.parse.quote
    dataset = dataset.strip().strip("/")
    s = hf_split(dataset, config=config, split=split, fetch=fetch)
    base = f"{HF_ROWS}/rows?dataset={q(dataset)}&config={q(s['config'])}&split={q(s['split'])}"
    first = fetch(f"{base}&offset=0&length={min(100, limit)}")
    total = int(first.get("num_rows_total") or 0)
    src = {"hf": dataset, "config": s["config"], "split": s["split"]}
    want = -(-limit // 100)  # pages of 100 rows
    if total > limit and total // 100 >= want:  # only whole pages, so every page asked for comes back full
        picks = sorted(random.Random(f"{dataset}/{s['config']}/{s['split']}").sample(range(total // 100), want))
        rows: list[dict[str, Any]] = []
        for p in picks:
            n = min(100, limit - len(rows))
            page = first if p == 0 else fetch(f"{base}&offset={p * 100}&length={n}")
            rows += [r["row"] for r in (page.get("rows") or [])[:n]]
        return rows, {**src, "rows_total": total}
    rows = [r["row"] for r in first.get("rows") or []]
    offset = len(rows)
    while len(rows) < limit and len(rows) == offset and offset < total:
        n = min(100, limit - len(rows))
        got = [r["row"] for r in fetch(f"{base}&offset={offset}&length={n}").get("rows") or []]
        rows += got
        offset += n
    return rows, src


HF_API = "https://huggingface.co/api"
SEARCH_TIMEOUT = 10.0  # seconds per request; the whole search waits at most twice that
_STOP = {"a", "an", "and", "the", "of", "for", "to", "in", "on", "with", "by", "or", "from", "at", "as", "is",
         "are", "be", "dataset", "datasets", "data", "set", "my", "our", "that", "this", "which", "into", "about"}
_FILTERS = (("task", "task_categories"), ("license", "license"), ("language", "language"),
            ("size", "size_categories"))


def _tag(tags: list[str], prefix: str) -> list[str]:
    return [t.split(":", 1)[1] for t in tags if t.startswith(prefix + ":")]


def _stem(w: str) -> str:
    """A word cut to a rough stem: replies, reply -> reply; answering, answers -> answe; coding, code -> cod."""
    w = re.sub(r"ies$", "y", w)
    w = re.sub(r"(ing|ed|es|s|e)$", "", w) if len(w) > 3 else w
    return w[:5]


def _terms(query: str) -> list[str]:
    """The words of a query that carry meaning, as stems."""
    words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if w not in _STOP and len(w) > 1]
    return list(dict.fromkeys(_stem(w) for w in words))


def _stems(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[a-z0-9]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", text or "").lower())}


def _parallel(calls: dict[str, str], fetch, timeout: float) -> tuple[dict[str, Any], dict[str, str]]:
    """GET every url at once; what answered, and why each other one did not (a slow one is given up on)."""
    from concurrent.futures import ThreadPoolExecutor, wait

    if not calls:
        return {}, {}
    pool = ThreadPoolExecutor(max_workers=min(8, len(calls)))
    futs = {pool.submit(fetch, url): name for name, url in calls.items()}
    done, late = wait(futs, timeout=timeout)
    pool.shutdown(wait=False, cancel_futures=True)
    got, errors = {}, {}
    for f in done:
        try:
            got[futs[f]] = f.result()
        except Exception as exc:  # noqa: BLE001 - one source failing must not hide the others
            errors[futs[f]] = str(exc) or type(exc).__name__
    for f in late:
        errors[futs[f]] = f"no answer within {timeout:g}s"
    return got, errors


def _hf_card(d: dict[str, Any]) -> dict[str, Any]:
    """One dataset of the Hub's listing (or full-text hit) as a search result."""
    tags = d.get("tags") or []
    if isinstance(tags, str):  # full-text hits carry tags as one comma-separated string
        tags = [t.strip() for t in tags.split(",") if t.strip()]
    card = d.get("cardData") if isinstance(d.get("cardData"), dict) else {}
    lic = (_tag(tags, "license") or [""])[0] or (card.get("license") if isinstance(card.get("license"), str) else "")
    gated = d.get("gated")
    return {"source": "hf", "id": d.get("id") or d.get("name"), "downloads": d.get("downloads"),
            "downloads_all_time": d.get("downloadsAllTime"), "likes": d.get("likes", 0),
            "gated": gated if isinstance(gated, str) else bool(gated),
            "license": lic or "none declared", "size": (_tag(tags, "size_categories") or [""])[0],
            "tasks": _tag(tags, "task_categories")[:4], "languages": _tag(tags, "language")[:4],
            "modified": (d.get("lastModified") or "")[:10], "_tags": tags,
            "about": " ".join((d.get("description") or "").split())[:300]}


def _snippet(hit: dict[str, Any]) -> str:
    parts = ((hit.get("formatted") or {}).get("fileContent") or [])
    return " ".join("".join(p.get("text", "") for p in parts if isinstance(p, dict)).split())[:300]


def _passes(r: dict[str, Any], want: list[str], author: str | None) -> bool:
    return all(t in r["_tags"] for t in want) and (not author or str(r["id"]).startswith(author + "/"))


def _relevance(r: dict[str, Any], terms: list[str]) -> float:
    """How much of the query a dataset speaks to: the share of its words found in the id, tags or card, and
    a little more for those in the name itself."""
    if not terms:
        return 0.0
    in_id = _stems(str(r["id"]).split("/")[-1])
    anywhere = in_id | _stems(str(r["id"])) | _stems(" ".join(r["_tags"])) | _stems(r.get("about") or "")
    cover = sum(t in anywhere for t in terms) / len(terms)
    cover_id = sum(t in in_id for t in terms) / len(terms)
    return round(0.75 * cover + 0.25 * cover_id, 3)


def _usage(r: dict[str, Any]) -> float:
    import math

    return math.log10((r.get("downloads") or 0) + 1) + math.log10((r.get("likes") or 0) + 1)


def search_hf(query: str | list[str], limit: int = 8, fetch=None, *, task: str | None = None,
              license: str | None = None, language: str | None = None, size: str | None = None,
              author: str | None = None, errors: list[str] | None = None) -> list[dict[str, Any]]:
    """Public Hugging Face datasets for one or more queries: the Hub's full-text search over dataset cards
    merged with its id search (the whole query and its word pairs), filtered by task, license, language,
    size and author, the best candidates looked up for downloads, license and card text, then ranked by
    relevance first (in quarter steps) and usage (downloads, likes) within it. Bounded: at most four
    queries, a few requests each, all at once with a timeout; a source that fails is named in ``errors``
    and the rest still answers."""
    fetch = fetch or (lambda url: _get_json(url, timeout=SEARCH_TIMEOUT))
    q = urllib.parse.quote
    queries = [x.strip() for x in ([query] if isinstance(query, str) else list(query or [])) if x and x.strip()][:4]
    if not queries:
        raise DatasetError("give a query")
    limit = max(1, min(int(limit), 20))
    want = [f"{tag}:{v}" for key, tag in _FILTERS for v in [{"task": task, "license": license, "language": language,
                                                               "size": size}[key]] if v]
    filt = "".join(f"&filter={q(t)}" for t in want) + (f"&author={q(author)}" if author else "")
    expand = "".join(f"&expand[]={k}" for k in ("downloads", "downloadsAllTime", "likes", "gated", "tags",
                                                 "description", "lastModified", "cardData"))
    calls: dict[str, str] = {}
    for i, text in enumerate(queries):
        calls[f"fulltext:{i}"] = f"{HF_API}/search/full-text?q={q(text)}&type=dataset&limit=30&skip=0"
        words = [w for w in re.findall(r"[A-Za-z0-9]+", text) if w.lower() not in _STOP]
        pairs = [" ".join(words[j:j + 2]) for j in range(len(words) - 1)][:2]
        phrases = [text, *pairs, *sorted(words, key=len, reverse=True)[:1 if len(words) > 1 else 0]]
        for j, p in enumerate(dict.fromkeys(phrases)):
            calls[f"id:{i}:{j}"] = (f"{HF_API}/datasets?search={q(p)}&sort=downloads&direction=-1&limit=20"
                                    f"{filt}{expand}")
    got, failed = _parallel(calls, fetch, SEARCH_TIMEOUT * 1.5)
    found: dict[str, dict[str, Any]] = {}
    terms_of = [_terms(t) for t in queries]
    for name, res in got.items():
        i = int(name.split(":")[1])
        if name.startswith("fulltext"):
            items = res.get("hits") if isinstance(res, dict) else None
        else:
            items = res if isinstance(res, list) else None
        for d in items or []:
            if not isinstance(d, dict) or d.get("private") or d.get("isPrivate") or d.get("disabled"):
                continue
            r = _hf_card(d)
            if not r["id"] or not _passes(r, want, author):
                continue
            have = found.setdefault(r["id"], r)
            if have is not r:  # the listing knows more than a full-text hit: keep what each one has
                for k, v in r.items():
                    if v not in (None, "", [], "none declared") and have.get(k) in (None, "", [], "none declared"):
                        have[k] = v
            if name.startswith("fulltext"):
                have["_fulltext"] = True
                have["about"] = have["about"] or _snippet(d)
            have.setdefault("_queries", set()).add(i)
    # relevance first, in quarter steps (0.8 and 0.9 are equally relevant), then how much the dataset is used
    rank = lambda r: (max(int(_relevance(r, terms_of[i]) * 4 + 0.5) / 4 for i in r["_queries"]), _usage(r))  # noqa: E731
    # look up the most promising ones the full-text search alone found (it knows no downloads or license)
    todo = [r for r in sorted(found.values(), key=rank, reverse=True) if r["downloads"] is None][: limit + 4]
    more, late = _parallel({r["id"]: f"{HF_API}/datasets/{r['id']}?{expand[1:]}" for r in todo}, fetch,
                           SEARCH_TIMEOUT * 1.5)
    for rid, d in more.items():
        if isinstance(d, dict):
            fresh = _hf_card({**d, "id": rid})
            for k, v in fresh.items():
                if v not in (None, "", []) and not (k == "license" and v == "none declared"):
                    found[rid][k] = v
            found[rid]["about"] = fresh["about"] or found[rid]["about"]
            if not _passes(found[rid], want, author):
                del found[rid]
    failed.update({f"details:{k}": v for k, v in late.items()})
    out = []
    for r in sorted(found.values(), key=rank, reverse=True)[:limit]:
        rel = max(_relevance(r, terms_of[i]) for i in r["_queries"])
        r["relevance"] = int(rel * 4 + 0.5) / 4
        r["matched"] = [queries[i] for i in sorted(r["_queries"])] if len(queries) > 1 else None
        r["found_by"] = "card text" if r.get("_fulltext") else "name"
        out.append({k: v for k, v in r.items() if not k.startswith("_") and v is not None})
    if failed:
        msg = [f"{k}: {v}" for k, v in sorted(failed.items())]
        if errors is not None:
            errors.extend(msg)
        if not got:
            raise DatasetError("Hugging Face search failed: " + "; ".join(msg[:3]))
    return out


KAGGLE_LICENSES = {"cc": "cc", "cc0": "cc", "cc-by": "cc", "cc-by-4.0": "cc", "cc-by-sa": "cc", "gpl": "gpl",
                   "odbl": "odb", "odb": "odb", "other": "other"}
"""Kaggle filters licenses by family only (cc, gpl, odb, other); MIT or Apache cannot be asked for."""
KAGGLE_FILETYPES = ("csv", "json", "sqlite", "parquet", "bigQuery")


def kaggle_license(license: str | None) -> str | None:
    """The Kaggle license family for a license filter, or None when Kaggle cannot filter on it."""
    return KAGGLE_LICENSES.get((license or "").lower().strip())


def search_kaggle(query: str | list[str], limit: int = 8, fetch=None, *, filetype: str | None = None,
                  license: str | None = None, sort: str = "hottest") -> list[dict[str, Any]]:
    """Public Kaggle datasets matching one or more queries (no key needed to search). Kaggle ranks by its
    own relevance-weighted "hottest" order by default; several queries are interleaved by rank, so each
    query's best matches come first. ``filetype`` (csv, json, sqlite, parquet, bigQuery) and ``license`` (a
    license family: cc, gpl, odb, other) narrow it on Kaggle's side."""
    fetch = fetch or (lambda url: _get_json(url, timeout=SEARCH_TIMEOUT))
    queries = [x for x in ([query] if isinstance(query, str) else list(query or [])) if x and x.strip()][:4]
    extra = "".join(f"&{k}={urllib.parse.quote(v)}" for k, v in
                    (("filetype", filetype), ("license", kaggle_license(license)), ("sortBy", sort)) if v)
    got, failed = _parallel({x: f"{KAGGLE}/datasets/list?search={urllib.parse.quote(x)}{extra}" for x in queries},
                            fetch, SEARCH_TIMEOUT * 1.5)
    if failed and not got:
        raise DatasetError("Kaggle search failed: " + "; ".join(failed.values()))
    merged: dict[str, dict[str, Any]] = {}
    for rank in range(max((len(got.get(x) or []) for x in queries), default=0)):
        for x in queries:  # round robin: every query's first hit before any query's second
            hits = got.get(x) or []
            if rank < len(hits):
                merged.setdefault(hits[rank].get("ref"), hits[rank])
    return [_kaggle_row(d) for d in list(merged.values())[: int(limit)]]


def _nn(d: dict[str, Any], k: str) -> Any:
    """A Kaggle field, from ``k`` or its ``kNullable`` twin (the API fills one or the other)."""
    return d.get(k) if d.get(k) not in (None, "") else d.get(f"{k}Nullable")


def _kaggle_row(d: dict[str, Any]) -> dict[str, Any]:
    def f(k: str) -> Any:
        return _nn(d, k)

    return {"source": "kaggle", "id": d.get("ref"), "title": f("title"), "downloads": d.get("downloadCount", 0),
            "votes": d.get("voteCount", 0), "bytes": f("totalBytes"), "license": f("licenseName") or "none declared",
            "updated": str(d.get("lastUpdated") or "")[:10],
            "usability": round(float(f("usabilityRating") or 0), 2),
            "about": " ".join((f("subtitle") or "").split())[:240]}


GITHUB_API = "https://api.github.com"


def search_github(query: str | list[str], limit: int = 8, fetch=None) -> list[dict[str, Any]]:
    """Public GitHub repositories that hold datasets for one or more queries: for data that lives with a
    paper's code, or nowhere on Hugging Face or Kaggle. Each query asks for repositories that say
    "dataset" in their name, description or topics, GitHub's best match first; several queries are
    interleaved by rank. ``GITHUB_TOKEN``, ``GH_TOKEN`` or the gh CLI's login raises GitHub's search rate limit."""
    fetch = fetch or (lambda url: _get_json(url, timeout=SEARCH_TIMEOUT))
    queries = [x.strip() for x in ([query] if isinstance(query, str) else list(query or [])) if x and x.strip()][:4]
    if not queries:
        raise DatasetError("give a query")
    # best match on name, description and topics: matching READMEs, or sorting by stars, puts huge
    # "awesome" lists first; stars are shown so the agent can judge health itself
    calls = {x: (f"{GITHUB_API}/search/repositories?q={urllib.parse.quote(x + ' dataset in:name,description,topics')}"
                 f"&per_page={max(1, min(int(limit), 20))}") for x in queries}
    got, failed = _parallel(calls, fetch, SEARCH_TIMEOUT * 1.5)
    if failed and not got:
        raise DatasetError("GitHub search failed: " + "; ".join(failed.values()))
    merged: dict[str, dict[str, Any]] = {}
    for rank in range(max((len((got.get(x) or {}).get("items") or []) for x in queries), default=0)):
        for x in queries:
            hits = (got.get(x) or {}).get("items") or []
            if rank < len(hits) and hits[rank].get("full_name") and not hits[rank].get("archived"):
                merged.setdefault(hits[rank]["full_name"], hits[rank])
    return [{"source": "github", "id": r["full_name"], "url": r.get("html_url"),
             "stars": r.get("stargazers_count", 0),
             "license": ((r.get("license") or {}).get("spdx_id") or "none declared"),
             "updated": str(r.get("pushed_at") or "")[:10], "topics": (r.get("topics") or [])[:6],
             "about": " ".join((r.get("description") or "").split())[:240]}
            for r in list(merged.values())[: int(limit)]]


def format_of(raw: dict[str, Any]) -> dict[str, Any]:
    """Whether a source row imports as a training row as it is: ``prompt+answer`` (or chat turns that end in
    an answer), ``prompt only`` (it needs labels), ``preference`` (chosen/rejected), else ``unclear``; with the
    columns that would be read."""
    try:
        r = normalize(raw)
    except DatasetError as exc:
        kind = "preference" if "preference" in str(exc) else "unclear"
        return {"match": kind, "importable": False, "columns": sorted(raw)[:12]}
    convo = isinstance(raw.get("messages") or raw.get("conversations") or raw.get("conversation"), list)
    ik = None if convo else (_pick(raw, PROMPT_KEYS) or "?")
    ok = None if convo else _pick(raw, ANSWER_KEYS, exclude=ik)
    labelled = reference_of(r) is not None
    out: dict[str, Any] = {"match": "prompt+answer" if labelled else "prompt only", "importable": labelled}
    out["columns"] = "chat turns" if convo else {"prompt": ik, **({"answer": ok} if ok else {})}
    return out


def _first_row(dataset: str, fetch) -> dict[str, Any]:
    """One row of a Hugging Face dataset (its train split when it has one), for a search result's sample."""
    q = urllib.parse.quote
    splits = (fetch(f"{HF_ROWS}/splits?dataset={q(dataset)}") or {}).get("splits") or []
    if not splits:
        raise DatasetError("no viewable rows")
    s = next((x for x in splits if x.get("split") == "train"), splits[0])
    page = fetch(f"{HF_ROWS}/first-rows?dataset={q(dataset)}&config={q(s['config'])}&split={q(s['split'])}") or {}
    rows = page.get("rows") or []
    if not rows:
        raise DatasetError("no viewable rows")
    return rows[0]["row"]


def _human_bytes(n: Any) -> str | None:
    if not isinstance(n, (int, float)) or n <= 0:
        return None
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return None


def rank_candidates(queries: list[str], found: dict[str, list[dict[str, Any]]], limit: int = 8, fetch=None,
                    samples: int = 5) -> list[dict[str, Any]]:
    """Search results from every source as one ranked list: relevance to the queries first (in quarter steps),
    then whether a row imports as prompt and answer, then usage. Each has its license, size, and, for the best
    ``samples`` Hugging Face ones, one sample row with its format match (fetched side by side, bounded)."""
    import math

    fetch = fetch or (lambda url: _get_json(url, timeout=SEARCH_TIMEOUT))
    terms = [_terms(x) for x in queries] or [[]]
    pool: list[dict[str, Any]] = []
    for src, items in found.items():
        for r in items if isinstance(items, list) else []:
            if not isinstance(r, dict) or not r.get("id"):
                continue
            rel = r.get("relevance")
            if rel is None:  # Kaggle and GitHub: the same measure, on the title and description
                probe = {"id": r["id"], "_tags": r.get("topics") or [], "about": f"{r.get('title') or ''} {r.get('about') or ''}"}
                rel = int(max(_relevance(probe, t) for t in terms) * 4 + 0.5) / 4
            use = math.log10((r.get("downloads") or 0) + 1) + math.log10((r.get("likes") or r.get("votes")
                                                                         or r.get("stars") or 0) + 1)
            pool.append({"source": src, "id": r["id"], "relevance": rel, "license": r.get("license") or "none declared",
                         "size": r.get("size") or _human_bytes(r.get("bytes")), "downloads": r.get("downloads"),
                         **({"gated": r["gated"]} if r.get("gated") else {}),
                         "about": (r.get("about") or r.get("title") or "")[:200], "_use": use})
    pool.sort(key=lambda c: (c["relevance"], c["_use"]), reverse=True)
    pool = pool[: max(limit, 1) * 2]
    look = [c for c in pool if c["source"] == "hf" and not c.get("gated")][:samples]
    got, failed = _parallel({c["id"]: c["id"] for c in look}, lambda d: _first_row(d, fetch), SEARCH_TIMEOUT * 1.5)
    for c in look:
        if c["id"] in got and isinstance(got[c["id"]], dict):
            c["format"] = format_of(got[c["id"]])
            c["sample"] = _cells(got[c["id"]], 160)
        else:
            c["format"] = {"match": "unknown", "why": (failed.get(c["id"]) or "no rows")[:120]}
    fit = {True: 2, None: 1, False: 0}
    pool.sort(key=lambda c: (c["relevance"], fit[(c.get("format") or {}).get("importable")], c["_use"]), reverse=True)
    return [{k: v for k, v in c.items() if not k.startswith("_") and v is not None} for c in pool[:limit]]


def peek_kaggle(dataset: str, fetch=None) -> dict[str, Any]:
    """Before importing a Kaggle dataset: size, description, tags and its files (no key needed)."""
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", dataset or ""):
        raise DatasetError(f"{dataset!r} is not a Kaggle dataset id (owner/name)")
    fetch = fetch or (lambda url: _get_json(url, timeout=SEARCH_TIMEOUT * 2))
    view = fetch(f"{KAGGLE}/datasets/view/{dataset}") or {}
    if not view:
        raise DatasetError(f"Kaggle shows nothing for {dataset!r} (private, removed or misspelled)")
    out = {**{k: v for k, v in _kaggle_row(view).items() if k != "license"}, "id": dataset, "url": view.get("url"),
           "tags": [t.get("name") for t in view.get("tags") or [] if t.get("name")][:8],
           "description": " ".join(str(_nn(view, "description") or "").split())[:1500]}
    try:
        files = (fetch(f"{KAGGLE}/datasets/list/{dataset}") or {}).get("datasetFiles") or []
        out["files"] = [{"name": _nn(x, "name"), "bytes": x.get("totalBytes")}
                        for x in files[:20]]
    except DatasetError as exc:
        out["unavailable"] = {"files": str(exc)[:160]}
    out["next"] = ("dataset_import kaggle=<id> (file= one of the files) to read rows; coding_data_import kaggle=<id> "
                   "for agent trajectories. Downloading needs a Kaggle key.")
    return out


def _dtype(feature: Any) -> str:
    """A column's type as Hugging Face describes it (a list feature is a JSON list, not a dict)."""
    if isinstance(feature, list):
        return f"list[{_dtype(feature[0])}]" if feature else "list"
    if isinstance(feature, dict):
        if feature.get("dtype") or feature.get("_type") not in (None, "Sequence", "List", "LargeList"):
            return str(feature.get("dtype") or feature.get("_type"))
        inner = feature.get("feature")
        return f"list[{_dtype(inner)}]" if inner is not None else "struct"
    return str(feature)


def card_excerpt(text: Any, n: int = 1500) -> str:
    """The start of a dataset card (its README) without the YAML frontmatter, HTML or blank runs."""
    if not isinstance(text, str):
        return ""
    body = re.sub(r"\A\s*---\n.*?\n---\s*\n", "", text, flags=re.DOTALL)
    body = re.sub(r"<[^>]+>", "", body)
    body = re.sub(r"\n\s*\n+", "\n\n", body).strip()
    return body[:n] + ("…" if len(body) > n else "")


def _cells(row: dict[str, Any], n: int = 400) -> dict[str, Any]:
    return {k: (v if isinstance(v, (int, float, bool)) or v is None else str(v)[:n]) for k, v in row.items()}


def _stats(res: Any, max_columns: int = 12) -> dict[str, Any]:
    """The viewer's statistics, cut to what helps choose a filter: small categorical columns with their most
    common values, booleans, and the range of small numbers."""
    out: dict[str, Any] = {}
    for c in (res or {}).get("statistics") or []:
        st, kind = c.get("column_statistics") or {}, c.get("column_type")
        if kind in ("string_label", "class_label", "bool") and (st.get("n_unique") or 99) <= 40:
            freq = sorted((st.get("frequencies") or {}).items(), key=lambda kv: -kv[1])
            out[c["column_name"]] = {"values": dict(freq[:8]), **({"more": len(freq) - 8} if len(freq) > 8 else {}),
                                     **({"missing": st["nan_count"]} if st.get("nan_count") else {})}
        elif kind in ("int", "float") and st.get("max") is not None:
            out[c["column_name"]] = {k: st.get(k) for k in ("min", "max", "mean") if st.get(k) is not None}
        if len(out) >= max_columns:
            break
    return out


def _named(asked: str | None, names: list[str]) -> str | None:
    """The asked config or split among ``names``: exact, else the one that differs only in case, else as asked
    (the viewer then says it does not exist); None when nothing was asked."""
    if not asked:
        return None
    if asked in names:
        return asked
    return next((n for n in names if n.lower() == asked.lower()), asked)


_WHERE_EQ = re.compile(r"""["`]?(\w+)["`]?\s*(?:==?|\bi?like\b|\bin\b)\s*\(?\s*'([^']*)'""", re.I)


def _no_match(where: str | None, looked: dict[str, Any], others: dict[str, Any], configs: list[str],
              splits: list[str], summary: dict[str, Any]) -> str:
    """One line for a search or filter that matched nothing: what was looked at, and where else to look."""
    at = f"config {looked['config']!r}, split {looked['split']!r}"
    if looked.get("rows") is not None:
        at += f" ({looked['rows']} rows)"
    line = f"Matched nothing in {at}"
    if looked.get("partial"):
        line += ", and the viewer indexed only the first part of that split, so later rows were not searched"
    hits = {k: v for k, v in others.items() if v}
    if hits:
        line += "; the same filter matches rows in " + ", ".join(f"config {k!r} ({v} rows)" for k, v in hits.items())
    tries = []
    if rest := [s for s in splits if s != looked["split"]]:
        tries.append("other splits: " + ", ".join(rest))
    if rest := [n for n in configs if n != looked["config"] and n not in hits]:
        tries.append(f"{len(rest)} other configs: " + ", ".join(rest))
    for col, val in _WHERE_EQ.findall(where or ""):
        seen = (summary.get(col) or {}).get("values") or {}
        if same := [v for v in seen if str(v).lower() == val.lower() and str(v) != val]:
            tries.append(f"{col!r} holds {same[0]!r} here (case differs)")
        elif seen and val not in seen:
            tries.append(f"common {col!r} values here: " + ", ".join(map(str, list(seen)[:6]))
                         + (f" (+{len(seen) - 6} more)" if len(seen) > 6 else ""))
    return line + (". Try " + "; ".join(tries) if tries else "") + \
        ". No match here does not mean the dataset has no such rows."


def peek_hf(dataset: str, fetch=_get_json, *, config: str | None = None, split: str | None = None,
            query: str | None = None, where: str | None = None, stats: bool = True) -> dict[str, Any]:
    """Before importing: the start of the card, configs and splits with row counts and columns,
    whether the viewer can search and filter rows, and three example rows. ``query`` searches the rows'
    text, ``where`` filters them (SQL-like: ``"resolved"=1 AND "lang"='en'``); each gives the count that
    match and a few of them, and the config, split and rows it looked at. A filter that matches nothing is
    tried on up to three other configs that have the same columns, and the result says where else to look
    (other configs and splits, a value that differs only in case, a viewer index that covers only the first
    part of a large split): the default config of a dataset with many is often not the one holding the rows.
    ``stats`` adds the common values of small categorical columns. Every part but the schema is optional:
    one that fails says so and the rest still shows."""
    q = urllib.parse.quote
    dataset = dataset.strip().strip("/")
    d = q(dataset)
    meta, failed = _parallel({
        "info": f"{HF_ROWS}/info?dataset={d}", "valid": f"{HF_ROWS}/is-valid?dataset={d}",
        "size": f"{HF_ROWS}/size?dataset={d}",
        "hub": f"{HF_API}/datasets/{dataset}?expand[]=cardData&expand[]=gated&expand[]=downloads&expand[]=likes"
               f"&expand[]=tags&expand[]=lastModified",
        "card": f"https://huggingface.co/datasets/{dataset}/raw/main/README.md"}, fetch, 30)
    info = (meta.get("info") or {}).get("dataset_info") or {}
    if not info:
        why = failed.get("info") or "private, gated or not converted"
        raise DatasetError(f"Hugging Face shows nothing for {dataset!r} ({why})")
    sizes = {(s.get("config"), s.get("split")): s.get("num_rows")
             for s in ((meta.get("size") or {}).get("size") or {}).get("splits") or []}

    def described(name: str) -> dict[str, Any]:
        c = info.get(name) or {}
        return {"splits": {k: sizes.get((name, k), v.get("num_examples")) for k, v in (c.get("splits") or {}).items()},
                "columns": {k: _dtype(v) for k, v in (c.get("features") or {}).items()}}

    names = list(info)
    first = _named(config, names) or names[0]
    shown = names[:8] if first in names[:8] or first not in info else [*names[:7], first]
    configs = {name: described(name) for name in shown}
    if len(names) > len(shown):
        configs["…"] = {"more_configs": len(names) - len(shown), "names": [n for n in names if n not in shown][:40]}
    splits = configs.get(first, {}).get("splits") or {}
    split = _named(split, list(splits)) or ("train" if "train" in splits else next(iter(splits), "train"))
    valid = meta.get("valid") or {}
    hub = meta.get("hub") or {}
    out: dict[str, Any] = {
        "dataset": dataset,
        "gated": hub.get("gated") or False, "downloads": hub.get("downloads"), "likes": hub.get("likes"),
        "modified": (hub.get("lastModified") or "")[:10],
        "viewer": {k: bool(valid.get(k)) for k in ("preview", "search", "filter", "statistics")} if valid else None,
        "configs": configs, "card": card_excerpt(meta.get("card"))}
    if config and first not in info:
        out["config_note"] = f"no config {config!r} is listed; configs: {', '.join(names)[:300]}"
    if (meta.get("info") or {}).get("pending") or (meta.get("info") or {}).get("failed"):
        out["configs_not_ready"] = [*(meta["info"].get("pending") or []), *(meta["info"].get("failed") or [])][:20]

    def at(cfg: str, spl: str) -> str:
        return f"dataset={d}&config={q(cfg)}&split={q(spl)}"

    base = at(first, split)
    calls = {"rows": f"{HF_ROWS}/first-rows?{base}"}
    if query:
        calls["search"] = f"{HF_ROWS}/search?{base}&query={q(query)}&offset=0&length=3"
    if where:
        calls["filter"] = f"{HF_ROWS}/filter?{base}&where={q(where)}&offset=0&length=3"
    if stats and valid.get("statistics"):
        calls["stats"] = f"{HF_ROWS}/statistics?{base}"
    # searching or filtering a large dataset can take the viewer a minute (it reads whole rows)
    slow = (lambda url: _get_json(url, timeout=90)) if fetch is _get_json else fetch
    rows, late = _parallel(calls, slow, 95)
    failed.update(late)
    sample = [_cells(r["row"]) for r in ((rows.get("rows") or {}).get("rows") or [])[:3]]
    if not sample and "rows" in late:  # some datasets have no preview; the rows endpoint may still read them
        try:
            page = fetch(f"{HF_ROWS}/rows?{base}&offset=0&length=3")
            sample = [_cells(r["row"]) for r in (page.get("rows") or [])[:3]]
            failed.pop("rows", None)
        except DatasetError as exc:
            failed["rows"] = str(exc)
    out["sample"] = {"config": first, "split": split, "rows": sample}
    if "stats" in rows:
        out["columns_summary"] = _stats(rows["stats"])
    for key in ("search", "filter"):
        if key not in rows:
            continue
        res = rows[key] or {}
        looked = {"config": first, "split": split, "rows": splits.get(split),
                  **({"partial": True} if res.get("partial") else {})}
        out[key] = {("query" if key == "search" else "where"): query if key == "search" else where,
                    "matching_rows": res.get("num_rows_total"), "looked_at": looked,
                    "rows": [_cells(r["row"], 200) for r in (res.get("rows") or [])[:3]]}
        if res.get("error"):
            out[key]["error"] = str(res["error"])[:200]
        if not res.get("num_rows_total"):
            others: dict[str, Any] = {}
            if key == "filter":  # the same filter on up to three other configs that have its columns, a row each
                cols = set(re.findall(r'"(\w+)"', where or "")) or set(described(first)["columns"])
                alt = [n for n in names if n != first and set(described(n)["columns"]) >= cols][:3]
                tried, _ = _parallel({n: f"{HF_ROWS}/filter?{at(n, _named(split, list(described(n)['splits'])) or split)}"
                                         f"&where={q(where or '')}&offset=0&length=1" for n in alt}, slow, 95)
                others = {n: (r or {}).get("num_rows_total") for n, r in tried.items()}
            out[key]["no_match"] = _no_match(where if key == "filter" else None, looked, others, names, list(splits),
                                             out.get("columns_summary") or {})
    if failed:
        out["unavailable"] = {k: v[:200] for k, v in failed.items()}
    return out


KAGGLE = "https://www.kaggle.com/api/v1"


def kaggle_auth() -> dict[str, str]:
    """Kaggle's API auth: a token (``KAGGLE_API_TOKEN``, Bearer) or ``KAGGLE_USERNAME`` + ``KAGGLE_KEY``
    (Basic), as Kaggle's own client reads them. ``/connect kaggle`` stores ``username:key`` or a token."""
    import base64
    import os

    token = os.environ.get("KAGGLE_API_TOKEN")
    key = os.environ.get("KAGGLE_KEY") or ""
    if not token and ":" in key and not os.environ.get("KAGGLE_USERNAME"):
        user, key = key.split(":", 1)
    else:
        user = os.environ.get("KAGGLE_USERNAME") or ""
    if token or (key and not user):
        return {"Authorization": f"Bearer {token or key}"}
    if user and key:
        return {"Authorization": "Basic " + base64.b64encode(f"{user}:{key}".encode()).decode()}
    raise DatasetError("Kaggle needs a key: connect Kaggle in Settings (username:key from kaggle.com/settings, or an API token)")


def read_kaggle(dataset: str, *, file: str | None = None, limit: int = 2000,
                cache: Path | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Rows of a Kaggle dataset (``owner/name``) or competition (``competitions/<name>``): downloaded to disk
    and unpacked (``data/sources.py``), then one table read (the one named, else the largest), ``limit`` rows
    spread across it when it holds more (``rows_total`` then says how many)."""
    import tempfile

    from opentrain.data import sources

    rows, got = sources.read(f"kaggle:{dataset}", cache or Path(tempfile.gettempdir()) / "opentrain-sources",
                             file=file, limit=limit, spread=True)
    return rows, {"kaggle": dataset, "file": got["file"], **({"rows_total": got["rows_total"]} if "rows_total" in got else {})}


# ---------------------------------------------------------------------- the store


_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def _locked(fn: Any) -> Any:
    """Run a method that changes a dataset with that dataset's lock held. Its files are read, changed and written
    back (rows appended against a snapshot of what is there, meta.json rewritten whole), so two subagents adding to
    the same dataset at once would otherwise drop one's rows or its sources."""
    import functools

    @functools.wraps(fn)
    def run(self: Datasets, name: str, *args: Any, **kwargs: Any) -> Any:
        key = str(self._dir(name).resolve())
        with _LOCKS_GUARD:
            lock = _LOCKS.setdefault(key, threading.RLock())
        with lock:
            return fn(self, name, *args, **kwargs)

    return run


class Datasets:
    def __init__(self, state: Path):
        self.state = Path(state)
        self.root = self.state / "datasets"
        self.sealed = self.state / "heldout" / "datasets"

    def _dir(self, name: str) -> Path:
        if not NAME.match(name or ""):
            raise DatasetError("a dataset name is lowercase letters, digits, dot, dash or underscore")
        return self.root / name

    def names(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir() if (p / "meta.json").exists()) if self.root.exists() else []

    TRACES = "traces"
    """The mix name for the person's agent sessions, already turned into chat examples (``traces import``): a dataset
    run can mix them in as rows. A dataset named ``traces`` is read as itself."""

    def traces(self) -> list[dict[str, Any]]:
        """The person's agent sessions as rows ``{id, messages, tools}``: the examples ``traces import`` made."""
        rows = []
        for i, ex in enumerate(_read(self.state / "traces" / "examples.jsonl")):
            if isinstance(ex.get("messages"), list) and ex["messages"]:
                rows.append({"id": str(ex.get("id") or f"trace-{i}"), "messages": ex["messages"],
                             **({"tools": ex["tools"]} if ex.get("tools") else {})})
        return rows

    def exists(self, name: str) -> bool:
        return (self._dir(name) / "meta.json").exists()

    def meta(self, name: str) -> dict[str, Any]:
        p = self._dir(name) / "meta.json"
        if not p.exists():
            raise DatasetError(f"no dataset {name!r}" + (f"; have: {', '.join(self.names())}" if self.names() else ""))
        return json.loads(p.read_text())

    def list(self) -> list[dict[str, Any]]:
        return [self.meta(n) for n in self.names()]

    def _write_meta(self, name: str, meta: dict[str, Any]) -> dict[str, Any]:
        d = self._dir(name)
        d.mkdir(parents=True, exist_ok=True)
        meta["counts"] = {"train": _count(d / "train.jsonl"), "heldout": _count(self.sealed / f"{name}.jsonl")}
        meta["counts"]["labelled"] = sum(1 for r in self.rows(name) if reference_of(r) is not None)
        meta["updated"] = time.time()
        (d / "meta.json").write_text(json.dumps(meta, indent=2))
        return meta

    @_locked
    def update_meta(self, name: str, **fields: Any) -> dict[str, Any]:
        m = self.meta(name)
        m.update({k: v for k, v in fields.items() if v is not None})
        return self._write_meta(name, m)

    def rows(self, name: str) -> list[dict[str, Any]]:
        """Training rows only; held-out rows are never returned here."""
        return _read(self._dir(name) / "train.jsonl")

    def heldout_ids(self, name: str) -> list[str]:
        return [r["id"] for r in _read(self.sealed / f"{name}.jsonl")]

    def heldout_rows(self, name: str) -> list[dict[str, Any]]:
        """For the evaluator only."""
        return _read(self.sealed / f"{name}.jsonl")

    @_locked
    def add(self, name: str, raw_rows: Iterable[dict[str, Any]], *, description: str | None = None,
            source: dict[str, Any] | None = None, input_key: str | None = None, output_key: str | None = None,
            system: str | None = None, heldout: float = 0.3, seed: int = 0,
            group_by: Iterable[str] | None = None) -> dict[str, Any]:
        """Normalize, de-duplicate and split rows into a dataset (created if new).

        New rows are split train/held-out by a seeded hash of their prompt's words (lowercased, spacing
        collapsed), so the same words always land on the same side, whatever the id: every answer to a question,
        and every variant of it with other tools or system text, is on one side. Skipped, and counted by reason in
        ``dropped`` and listed in ``dropped_rows`` (id, reason, the row's ``meta`` fields): on the held-out side a
        second row with the same whole model input as one there (``model_input_key``: one row per input); on the training
        side only the same whole row again (``row_key``: same input and same answer), so several answers to one
        question are all kept; and, when this call adds no held-out rows (``heldout=0``), a row whose words are a
        held-out row's (it is never trained on). A training row asked for again with ``heldout=1`` moves to the
        held-out side: a cutoff that moved, or a benchmark re-added as eval-only. A new row whose id is taken by a
        different row gets its content hash appended to the id. ``group_by``: fields of the rows that evals break
        their scores down by (kept in each row's ``meta`` and recorded on the dataset). Each new row records where
        it came from (``provenance``: the ``source`` given, without its counts).
        """
        d = self._dir(name)
        meta = self.meta(name) if self.exists(name) else {
            "name": name, "description": description or "", "created": time.time(), "sources": [],
            "grader": {"type": "judge"}, "system": system or ""}
        if description:
            meta["description"] = description
        if group_by is not None:
            meta["group_by"] = clean_fields(group_by)
        keep = meta.get("group_by") or []
        origin = {k: v for k, v in (source or {}).items() if k not in ("rows", "time", "rows_total")}
        old_train = self.rows(name) if self.exists(name) else []
        old_held = self.heldout_rows(name) if self.exists(name) else []
        held_ids, held_keys = {r["id"] for r in old_held}, {prompt_key(r) for r in old_held}
        held_inputs = {model_input_key(r) for r in old_held}
        train_ids, train_keys = {r["id"] for r in old_train}, {prompt_key(r) for r in old_train}
        train_rows = {row_key(r): r["id"] for r in old_train}
        move_ids: set[str] = set()
        move_keys: set[str] = set()
        train, held, errors, dup, skipped = [], [], [], 0, 0
        dropped = {"same_row_in_training": 0, "same_input_held_out": 0, "question_already_held_out": 0}
        dropped_rows: list[dict[str, Any]] = []

        def drop(row: dict[str, Any], why: str, same_as: str | None = None) -> None:
            nonlocal dup
            dup += 1
            dropped[why] += 1
            dropped_rows.append({"id": row["id"], "reason": why, **({"same_as": same_as} if same_as else {}),
                                 **({"meta": {k: (v[:120] if isinstance(v, str) else v)
                                              for k, v in row["meta"].items()}} if row.get("meta") else {})})

        for i, raw in enumerate(raw_rows):
            if len(held_ids) + len(train_ids) >= MAX_ROWS:
                errors.append(f"stopped at {MAX_ROWS} rows")
                break
            try:
                row = normalize(raw, input_key=input_key, output_key=output_key, system=system or meta.get("system"),
                                keep=keep)
            except (DatasetError, ValueError) as exc:
                msg = str(exc)
                if not any(e.endswith(msg) for e in errors) and len(errors) < 20:
                    errors.append(f"row {i + 1}: {msg}")
                skipped += 1
                continue
            if origin and "provenance" not in row:
                row["provenance"] = origin
            key, whole, given = prompt_key(row), row_key(row), model_input_key(row)
            # which held-out row a dropped row matched is never said: the held-out side stays sealed
            if given in held_inputs or (row["id"] in held_ids and heldout >= 1):
                drop(row, "same_input_held_out")  # one held-out row per model input, and never a training row
                continue
            if key in held_keys and heldout <= 0:
                drop(row, "question_already_held_out")  # its words are held out: never trained on
                continue
            if key in train_keys and heldout >= 1:
                move_ids.add(row["id"])  # asked for on the sealed side: it leaves training
                move_keys.add(key)
            elif whole in train_rows:
                drop(row, "same_row_in_training", train_rows[whole])  # the same whole row again
                continue
            if row["id"] in train_ids or row["id"] in held_ids:
                row = {**row, "id": f"{row['id'][:60]}-{whole[:8]}"}  # another row's id: kept under its own
            # a question already on one side keeps every new answer there, whatever this call's share
            to_held = key in move_keys or key in held_keys or (key not in train_keys and _side(key, seed) < heldout)
            (held_ids if to_held else train_ids).add(row["id"])
            (held_keys if to_held else train_keys).add(key)
            if to_held:
                held_inputs.add(given)
            else:
                train_rows[whole] = row["id"]
            (held if to_held else train).append(row)
        if not train and not held and not self.exists(name):
            raise DatasetError("no usable rows" + (f" ({errors[0].split(': ', 1)[1]})" if errors else ""))
        d.mkdir(parents=True, exist_ok=True)
        self.sealed.mkdir(parents=True, exist_ok=True)
        moved = 0
        if move_ids:
            keep = [r for r in old_train if r["id"] not in move_ids and prompt_key(r) not in move_keys]
            moved = len(old_train) - len(keep)
            _write(d / "train.jsonl", keep)
        _append(d / "train.jsonl", train)
        _append(self.sealed / f"{name}.jsonl", held)
        if source:
            meta.setdefault("sources", []).append({**source, "rows": len(train) + len(held), "time": time.time()})
        meta = self._write_meta(name, meta)
        return {"dataset": name, "added_train": len(train), "added_heldout": len(held), "duplicates": dup,
                "dropped": {k: v for k, v in dropped.items() if v},
                **({"dropped_rows": dropped_rows} if dropped_rows else {}),
                "skipped": skipped, "errors": errors, "counts": meta["counts"],
                **({"moved_to_heldout": moved} if moved else {})}

    @_locked
    def label(self, name: str, row_id: str, answer: str, *, by: str = "agent", how: str = "edit") -> None:
        """Set the reference answer of a training row (a teacher's, ``how="teacher"``, or one written by hand).
        The row keeps the reference it came with (``original_reference``, None when it had none) and a
        history of who labelled it and when (``labels``)."""
        rows = self.rows(name)
        for r in rows:
            if r["id"] == row_id:
                if "original_reference" not in r:
                    r["original_reference"] = reference_of(r)
                if r["messages"][-1]["role"] == "assistant":
                    r["messages"][-1]["content"] = answer
                else:
                    r["messages"].append({"role": "assistant", "content": answer})
                r["labels"] = [*(r.get("labels") or []), {"by": by, "how": how, "at": time.time()}][-20:]
                break
        else:
            raise DatasetError(f"no training row {row_id} in {name}")
        _write(self._dir(name) / "train.jsonl", rows)
        self._write_meta(name, self.meta(name))

    @_locked
    def remove_rows(self, name: str, ids: list[str]) -> int:
        """Remove training rows. Held-out rows stay: dropping the ones a model fails would raise its score."""
        drop = set(ids)
        if drop & set(self.heldout_ids(name)):
            raise DatasetError(f"{len(drop & set(self.heldout_ids(name)))} of those rows are held out, and held-out "
                               "rows are never removed (it would change what the scores measure); only training "
                               "rows can be removed. To evaluate on different rows, make a new dataset.")
        rows = self.rows(name)
        keep = [r for r in rows if r["id"] not in drop]
        _write(self._dir(name) / "train.jsonl", keep)
        self._write_meta(name, self.meta(name))
        return len(rows) - len(keep)

    def heldout_hash(self, name: str) -> str:
        """What the held-out rows are, as a hash: two evals compare only when it is the same. The dataset's
        system prompt goes in front of every row, so it is part of what was asked."""
        rows = sorted(self.heldout_rows(name), key=lambda r: r["id"])
        body: list[Any] = [[r["id"], r["messages"]] for r in rows]
        system = self.meta(name).get("system")
        return _sha([*body, ["system", system]] if system else body)[:16]  # no system prompt: the hash it always had

    def heldout_content(self, name: str) -> str | None:
        """What the held-out rows ask and expect, as a hash that ignores the dataset's name and the rows' ids and
        order: each row's whole model input (the dataset's system prompt in front) and its reference. The same rows
        imported again under another name have the same hash, so their seal and eval history carry over. None
        without held-out rows."""
        system = self.meta(name).get("system")
        rows = self.heldout_rows(name)
        if not rows:
            return None
        return _sha(sorted([model_input_key(with_system(r, system)), reference_hash(r)] for r in rows))[:16]

    @_locked
    def delete(self, name: str) -> None:
        import shutil

        self.meta(name)
        shutil.rmtree(self._dir(name))
        (self.sealed / f"{name}.jsonl").unlink(missing_ok=True)
        (self.sealed / f"{name}.seal.json").unlink(missing_ok=True)

    def training_file(self, name: str, out: Path, recipe: Any = None, *, grade: Any = None,
                      exclude: Iterable[str] = (), directory: Path | None = None) -> dict[str, Any]:
        """Write the training set through a data recipe (``recipes.data.recipe``, ``kind="dataset"``; default:
        the ``clean`` preset) and return its manifest: what the recipe was, its hash, what each step dropped and
        why (with a few training ids, never held-out ones), and rows per dataset. The recipe's ``mix`` names
        other datasets to draw from. Rows with no answer, and rows whose prompt is a held-out row's, never go
        in, whichever dataset of the project holds the held-out row. ``grade(row, answer, reference) -> bool | None`` is the grader the grading steps use (and the rejection
        step, to grade a sample again when its verdict is stale). ``directory`` is the project, where a python or
        command grader's code lives: a saved verdict is trusted only while that code is unchanged. ``exclude``:
        row ids of ``name`` kept out (a ladder's dev slice)."""
        from opentrain.recipes.data.recipe import DataRecipe, apply

        recipe = recipe if isinstance(recipe, DataRecipe) else DataRecipe.parse(recipe, "dataset")
        names = [name, *[n for n in (recipe.mix or {}) if n != name]]
        rows: list[tuple[str, dict[str, Any]]] = []
        heldout: list[tuple[str, str]] = []
        held_keys: set[str] = set()
        for n in names:
            if n == self.TRACES and n != name and not self.exists(n):  # the agent sessions, as chat rows
                rows += [(n, r) for r in self.traces()]
                continue
            if not self.exists(n):
                raise DatasetError(f"the data recipe mixes in {n!r}, which is not a dataset"
                                   + (f"; have: {', '.join(self.names())}" if self.names() else ""))
            system = self.meta(n).get("system")
            rows += [(n, with_system(r, system)) for r in self.rows(n)]
        # every held-out row in the project is checked against, not only the mixed datasets': an evaluation-only
        # dataset or a frozen test the mix never names is still sealed
        for n in self.names():
            sealed = self.heldout_rows(n)
            held_keys |= {prompt_key(r) for r in sealed}
            heldout += [(prompt_text(r), reference_of(r) or "") for r in sealed]
        sealed_twins = [r for r in rows if prompt_key(r[1]) in held_keys]
        rows = [r for r in rows if prompt_key(r[1]) not in held_keys]  # never trained on, whatever the recipe
        skip = set(exclude)
        rows = [r for r in rows if not (r[0] == name and r[1]["id"] in skip)]

        def samples(eval_ids: list[str]) -> dict[tuple[str, str], list[dict[str, Any]]]:
            """Each sampled answer, its verdict and whether that verdict is current: graded with the dataset's
            grader as it is now (its spec and its code), against the reference the row has now. An eval saved
            with no grader fingerprint (older versions) is stale."""
            from opentrain.evals.datasets import answers, get
            from opentrain.evals.graders import fingerprints

            out: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for eid in eval_ids:
                rec = get(self.state, eid)
                if rec["split"] != "train":
                    raise DatasetError(f"{eid} is a held-out eval; rejection sampling uses training-row evals "
                                       "(dataset_eval split=train)")
                was = rec.get("grader_fingerprint")
                same = was is not None and was in fingerprints(
                    self.meta(rec["dataset"]).get("grader") or {"type": "judge"}, directory)
                now = {r["id"]: reference_hash(r) for r in self.rows(rec["dataset"])}
                seen = {r["id"]: r for r in rec["rows"]}
                for a in answers(self.state, eid):
                    r = seen.get(a["id"]) or {}
                    out.setdefault((rec["dataset"], a["id"]), []).append(
                        {"answer": a.get("answer"), "passed": r.get("passed"), "by": rec["target"], "eval": eid,
                         "current": same and r.get("ref") is not None and r.get("ref") == now.get(a["id"])})
            return out

        spec = self.meta(name).get("grader") or {"type": "judge"}

        # a stale sample is graded again where that is cheap: this dataset's own grader, run locally
        from opentrain.evals.graders import fingerprint as grader_fingerprint
        from opentrain.recipes.data.recipe import manifest_fields, split_id

        held_ids = [f"{n}/{r['id']}" for n in names for r in self.heldout_rows(n)]
        try:
            grader_id = grader_fingerprint(spec, directory)
        except Exception:  # noqa: BLE001 - the grader's identity is a record, never a reason to stop the build
            grader_id = None
        ctx = {"name": name, "heldout": heldout, "grade": grade, "samples": samples,
               "split": {"id": split_id(held_ids), "heldout": len(held_ids)},
               "grader": {"type": spec.get("type"), "fingerprint": grader_id},
               "regrade": {name} if grade is not None and spec.get("type") in LOCAL_GRADERS else set(),
               # a trace row is a whole agent session: its answer is the work it ends with, not a reference
               "require": ("labelled", lambda ex: reference_of(ex) is not None or (bool(ex.get("tools")) and answered(ex)),
                           "no answer yet (label it with a teacher, or sample answers and add a rejection step)")}
        try:
            kept, report = apply(recipe, rows, ctx)
        except ValueError as exc:
            raise DatasetError(f"data recipe: {exc}") from None
        if sealed_twins:  # counted only: which held-out row each one matched is never said
            report["steps"].insert(0, {"step": "sealed", "dropped": len(sealed_twins),
                                       "why": "the same prompt as a held-out row"})
        if not kept and not any(reference_of(r) is not None for _, r in rows) and "rejection" not in str(recipe.filters):
            raise DatasetError(f"{name} has no labelled training rows (every row needs a reference answer)")
        if not kept:
            took = "; ".join(f"{s['step']} dropped {s['dropped']}" for s in report["steps"] if s.get("dropped"))
            raise DatasetError(f"{name}'s data recipe left no training rows ({took or 'no rows with answers'}); every "
                               "row needs a reference answer, and a step that drops everything needs changing")
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            for _, r in kept:
                f.write(json.dumps({"messages": r["messages"], **({"tools": r["tools"]} if r.get("tools") else {})},
                                   ensure_ascii=False) + "\n")
        ids = [r["id"] if s == name else f"{s}/{r['id']}" for s, r in kept]
        return {"dataset": name, "rows": ids, "examples": len(kept), "tasks": [],
                "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "recipe": report["recipe"],
                "recipe_hash": report["recipe_hash"], "recipe_steps": report["steps"], "sources": report["out"],
                "file": str(out), **manifest_fields(report)}


def clean_fields(fields: Iterable[str] | str | None) -> list[str]:
    """Field names as a list (one name, or several), each stripped, empty ones and repeats left out."""
    if isinstance(fields, str):
        fields = [fields]
    return list(dict.fromkeys(str(f).strip() for f in fields or () if str(f).strip()))


LOCAL_GRADERS = ("exact", "contains", "regex", "json", "number", "command", "python")


def _side(row_id: str, seed: int) -> float:
    return int(hashlib.sha256(f"{seed}:{row_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def _count(p: Path) -> int:
    return sum(1 for ln in jsonl.lines(p.read_text()) if ln.strip()) if p.exists() else 0


def _read(p: Path) -> list[dict[str, Any]]:
    return jsonl.read(p)


def _append(p: Path, rows: list[dict[str, Any]]) -> None:
    if rows:
        with open(p, "a") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _write(p: Path, rows: list[dict[str, Any]]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.replace(p)


def spread(rows: Iterable[Any], n: int, seed: Any = 0) -> tuple[list[Any], int]:
    """``n`` of ``rows`` drawn evenly at random across all of them (seeded, so the same rows give the same
    draw), kept in their order, and how many there were; read once, holding only ``n`` (a reservoir)."""
    rng, keep, total = random.Random(seed), [], 0
    for i, r in enumerate(rows):
        total = i + 1
        if i < n:
            keep.append((i, r))
        elif (j := rng.randrange(i + 1)) < n:
            keep[j] = (i, r)
    return [r for _, r in sorted(keep, key=lambda x: x[0])], total


def sample(rows: list[dict[str, Any]], n: int, seed: int = 0) -> list[dict[str, Any]]:
    if len(rows) <= n:
        return rows
    return random.Random(seed).sample(rows, n)

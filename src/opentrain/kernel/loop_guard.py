"""Keeps one turn from going round in circles.

Three things, per turn:

- A call identical (same tool, same arguments) to one that already failed twice is refused before it runs:
  the same input fails the same way, and a third try only spends a step. The refusal says so and what to do
  instead. For a call whose input includes files (``FILE_INPUT``: a shell command, a script run as a job) the
  input is its arguments and the files it could read (``inputs``: the files its command names, but not the ones it
  writes by shell syntax such as ``> out.log``), so an edit between two runs makes them different calls and is never refused.
- A cycle of two to five calls repeated back to back (A, B, A, B) gets one reminder, added to the result of
  the call that closed the cycle. If the cycle comes round again after that, the turn stops.
- The existing last resort stays: the same call returning the same result again and again ends the turn.
- Watching a running job (its status or log while it still runs, or ``sleep`` in the shell) gets one reminder
  at the third check and ends the turn at the sixth: the job wakes the agent when it ends. On 2026-12-08 an
  engine checked one eval 84 times, re-sending ~100k tokens each time.
- Failures of the same kind in a row from one tool (``walls.signature``: the same key or missing tool, the same
  failure class, or the same error with only numbers, paths or names changed) get one note at the ``walls.STREAK``th: change approach. The streak is kept in ``streak_hits`` for
  the loop to record. The call still runs; nothing is refused for it.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FAILS_ALLOWED = 2
"""Identical failing calls let through before the next identical one is refused."""

FILE_INPUT = frozenset({"shell", "job_command"})
"""Tools whose input includes the files they run: the same arguments are the same input only while those files
are unchanged (``inputs``)."""

CYCLE_LENGTHS = range(2, 6)
"""Cycle lengths watched for: A,B,A,B up to A..E,A..E."""

REPEATS_TO_STOP = 3
"""The same call with the same result this many times in a row ends the turn (the last resort)."""

CYCLE_NOTE = ("You have made the same {n} calls in the same order twice now ({names}). Going round again will not "
              "change the outcome. Stop, say what you are trying to find out and what is blocking it, and take a "
              "different route (another tool, different arguments, or ask for the one thing you are missing).")


WATCHES_TO_REMIND = 3
WATCHES_TO_STOP = 6
WATCH_NOTE = ("The job is still running, and checking it again and again does not bring its end closer: it runs on "
              "the OpenTrain server and you are woken with its result when it ends (and, for a job's attempts, as "
              "`wake_on_attempts` says). Act on what the last look showed, do other useful work that does not "
              "depend on it, or end your turn now with one line on what you are waiting for.")
_RUNNING = re.compile(r'"status":\s*"(running|queued|pending)"|^status:\s*(running|queued)', re.I | re.M)
_SLEEP = re.compile(r"(^|[;&|\s])sleep\s+\d|while\s.*sleep", re.S)


def _watching(name: str, args: dict[str, Any], output: str) -> bool:
    if name in ("job_status", "job_logs", "job_wait", "jobs"):
        return bool(_RUNNING.search(output[:2000]))
    return name == "shell" and bool(_SLEEP.search(str(args.get("command") or "")))


def _said(name: str) -> str:
    """A call as the model makes it: the internal ``job_status`` the loop records is ``jobs status`` to it."""
    from opentrain.ot import SAY

    return SAY.get(name, name)


def _key(name: str, args: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps([name, args], sort_keys=True, default=str).encode()).hexdigest()[:16]


def inputs(args: dict[str, Any], root: Path | None) -> str:
    """What a shell command or job script reads, as a fingerprint: each file its command names (size and
    modification time). Changes when one of them is edited. Not the rest of the tree, and not the files the
    command writes by shell syntax (``> f``, ``>> f``, ``2> f``, ``tee f``): a failing command that writes a log
    would otherwise look new every time."""
    import os
    import shlex

    if root is None:
        return ""
    cwd = Path(root) / str(args.get("workdir") or "") if args.get("workdir") else Path(root)
    command = str(args.get("command") or "")
    try:
        words = shlex.split(command)
    except ValueError:
        words = command.split()
    seen, writes, teeing, redirect = [], set(), False, False
    for w in words:
        if redirect:
            writes.add(w)
            redirect = False
        elif m := re.fullmatch(r"\d*&?>>?(.*)", w):
            if m.group(1) and not m.group(1).startswith("&"):
                writes.add(m.group(1))
            redirect = not m.group(1)
        elif w in ("|", ";", "&&", "||", "&"):
            teeing = False
        elif teeing and not w.startswith("-"):
            writes.add(w)
        elif w == "tee" or w.endswith("/tee"):
            teeing = True
    for w in words:
        if w in writes:
            continue
        for part in {w, w.split("=", 1)[-1]}:
            try:
                f = (cwd / part) if not os.path.isabs(part) else Path(part)
                if f.is_file():
                    st = f.stat()
                    seen.append(f"{f}:{st.st_size}:{st.st_mtime_ns}")
            except (OSError, ValueError):
                continue
    return hashlib.sha256("|".join(sorted(set(seen))).encode()).hexdigest()[:16]


@dataclass
class LoopGuard:
    root: Path | None = None  # where shell commands and job scripts run: their files are part of their input
    failures: dict[str, int] = field(default_factory=dict)
    file_failures: dict[str, tuple[str, int]] = field(default_factory=dict)  # FILE_INPUT key -> (inputs, failed)
    calls: list[tuple[str, str]] = field(default_factory=list)  # (call key, tool name), in order
    outcomes: list[str] = field(default_factory=list)  # (call + result) hashes, for the last resort
    reminded_at: int | None = None  # len(calls) when the cycle reminder was given
    refused: int = 0  # calls refused for having failed twice already
    stop: bool = False
    reason: str = ""  # why the turn stops, for the note the person sees
    watches: int = 0  # checks on a job that was still running
    streaks: dict[str, tuple[str, int]] = field(default_factory=dict)  # tool -> (failure signature, in a row)
    streak_hits: list[dict[str, Any]] = field(default_factory=list)  # streaks that reached walls.STREAK, to record

    def refusal(self, name: str, args: dict[str, Any]) -> str | None:
        """Why this call must not run, or None. Refused calls are not recorded."""
        if self.stop:
            return ("Not run: this turn was stopped because it kept repeating the same calls. Say what you were "
                    "trying to do and what blocked it.")
        key = _key(name, args)
        if name in FILE_INPUT:
            was, n = self.file_failures.get(key, ("", 0))
            if n >= FAILS_ALLOWED and inputs(args, self.root) != was:
                n = 0  # a file it reads changed since: another input
        else:
            n = self.failures.get(key, 0)
        if n >= FAILS_ALLOWED:
            self.refused += 1
            if self.refused > FAILS_ALLOWED:  # it keeps asking for calls it was told will not run
                self._halt("the agent kept retrying a call that had already failed with the same arguments")
            return (f"Not run: this exact `{_said(name)}` call already failed {n} times with these arguments, and the same "
                    "input fails the same way. Read the last error, then change the arguments, use another tool, "
                    "or say what is blocking you.")
        return None

    def record(self, name: str, args: dict[str, Any], output: str, failed: bool) -> str | None:
        """Note a call that ran. Returns a reminder to add to its result (it closed a cycle, or a failure streak),
        else None."""
        notes = [n for n in (self._streak(name, output, failed), self._record(name, args, output, failed)) if n]
        return "\n\n".join(notes) or None

    def _streak(self, name: str, output: str, failed: bool) -> str | None:
        from opentrain.kernel import walls

        if not failed:
            self.streaks.pop(name, None)
            return None
        sig = walls.signature(output)
        prev, n = self.streaks.get(name, ("", 0))
        n = n + 1 if prev == sig else 1
        self.streaks[name] = (sig, n)
        if n % walls.STREAK:
            return None
        self.streak_hits.append({"source": "tool", "tool": _said(name), "kind": sig, "n": n})
        return walls.STREAK_NOTE.format(n=n, kind=walls.say(sig))

    def _record(self, name: str, args: dict[str, Any], output: str, failed: bool) -> str | None:
        key = _key(name, args)
        if failed and name in FILE_INPUT:
            now = inputs(args, self.root)
            was, n = self.file_failures.get(key, ("", 0))
            self.file_failures[key] = (now, n + 1 if was == now else 1)
        elif failed:
            self.failures[key] = self.failures.get(key, 0) + 1
        self.calls.append((key, name))
        self.outcomes.append(hashlib.sha256(f"{key}{output}".encode()).hexdigest()[:16])
        if len(self.outcomes) >= REPEATS_TO_STOP and len(set(self.outcomes[-REPEATS_TO_STOP:])) == 1:
            self._halt("the agent made the same tool call and got the same result several times in a row")
            return None
        if _watching(name, args, output):
            self.watches += 1
            if self.watches >= WATCHES_TO_STOP:
                self._halt("the agent kept checking a running job instead of waiting to be woken when it ends")
                return None
            if self.watches == WATCHES_TO_REMIND:
                return WATCH_NOTE
        k = self._cycle()
        if not k:
            return None
        if self.reminded_at is None:
            self.reminded_at = len(self.calls)
            names = ", ".join(_said(n) for _, n in self.calls[-k:])
            return CYCLE_NOTE.format(n=k, names=names)
        if len(self.calls) - self.reminded_at >= k:  # went round once more after the reminder
            self._halt("the agent repeated the same few calls in the same order after a reminder to change course")
        return None

    def _halt(self, reason: str) -> None:
        if not self.stop:
            self.stop, self.reason = True, reason

    def _cycle(self) -> int:
        """The length of a cycle the last calls repeat back to back (at least two distinct calls), or 0."""
        keys = [k for k, _ in self.calls]
        for k in CYCLE_LENGTHS:
            if len(keys) >= 2 * k and keys[-k:] == keys[-2 * k:-k] and len(set(keys[-k:])) > 1:
                return k
        return 0

"""Keeps one turn from going round in circles.

Three things, per turn:

- A call identical (same tool, same arguments) to one that already failed twice is refused before it runs:
  the same input fails the same way, and a third try only spends a step. The refusal says so and what to do
  instead.
- A cycle of two to five calls repeated back to back (A, B, A, B) gets one reminder, added to the result of
  the call that closed the cycle. If the cycle comes round again after that, the turn stops.
- The existing last resort stays: the same call returning the same result again and again ends the turn.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

FAILS_ALLOWED = 2
"""Identical failing calls let through before the next identical one is refused."""

CYCLE_LENGTHS = range(2, 6)
"""Cycle lengths watched for: A,B,A,B up to A..E,A..E."""

REPEATS_TO_STOP = 3
"""The same call with the same result this many times in a row ends the turn (the last resort)."""

CYCLE_NOTE = ("You have made the same {n} calls in the same order twice now ({names}). Going round again will not "
              "change the outcome. Stop, say what you are trying to find out and what is blocking it, and take a "
              "different route (another tool, different arguments, or ask for the one thing you are missing).")


def _key(name: str, args: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps([name, args], sort_keys=True, default=str).encode()).hexdigest()[:16]


@dataclass
class LoopGuard:
    failures: dict[str, int] = field(default_factory=dict)
    calls: list[tuple[str, str]] = field(default_factory=list)  # (call key, tool name), in order
    outcomes: list[str] = field(default_factory=list)  # (call + result) hashes, for the last resort
    reminded_at: int | None = None  # len(calls) when the cycle reminder was given
    refused: int = 0  # calls refused for having failed twice already
    stop: bool = False
    reason: str = ""  # why the turn stops, for the note the person sees

    def refusal(self, name: str, args: dict[str, Any]) -> str | None:
        """Why this call must not run, or None. Refused calls are not recorded."""
        if self.stop:
            return ("Not run: this turn is going round in circles and has been stopped. Say what you were "
                    "trying to do and what blocked it.")
        n = self.failures.get(_key(name, args), 0)
        if n >= FAILS_ALLOWED:
            self.refused += 1
            if self.refused > FAILS_ALLOWED:  # it keeps asking for calls it was told will not run
                self._halt("it kept repeating a call that had already failed with the same arguments")
            return (f"Not run: this exact {name} call already failed {n} times with these arguments, and the same "
                    "input fails the same way. Read the last error, then change the arguments, use another tool, "
                    "or say what is blocking you.")
        return None

    def record(self, name: str, args: dict[str, Any], output: str, failed: bool) -> str | None:
        """Note a call that ran. Returns a reminder to add to its result when it closed a cycle, else None."""
        key = _key(name, args)
        if failed:
            self.failures[key] = self.failures.get(key, 0) + 1
        self.calls.append((key, name))
        self.outcomes.append(hashlib.sha256(f"{key}{output}".encode()).hexdigest()[:16])
        if len(self.outcomes) >= REPEATS_TO_STOP and len(set(self.outcomes[-REPEATS_TO_STOP:])) == 1:
            self._halt("the same tool call returned the same result several times in a row")
            return None
        k = self._cycle()
        if not k:
            return None
        if self.reminded_at is None:
            self.reminded_at = len(self.calls)
            names = ", ".join(n for _, n in self.calls[-k:])
            return CYCLE_NOTE.format(n=k, names=names)
        if len(self.calls) - self.reminded_at >= k:  # went round once more after the reminder
            self._halt("it kept repeating the same few calls in the same order after being told to change course")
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

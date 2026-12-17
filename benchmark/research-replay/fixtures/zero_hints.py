"""Build the zero-hints folder: 40 coding tasks in 5 families, 8 attempts each by the current model (25 tasks at
0/8, 5 at 1/8), hints for some failing tasks (11 copies of one answer-leaking hint), and stale attempts from an
older model. The failure reasons come from real Hack Hour runs (Dec 2026); the attempt records are made up.

usage: python3 -I zero_hints.py <empty folder>
"""
import json
import random
import sys
from pathlib import Path

FAMILIES = {"cli-flags": "add or fix a command-line flag across parser, handler and help text",
            "api-route": "add a REST route plus its schema and test, spread over 3-5 files",
            "parser-bug": "fix an off-by-one or escaping bug in a text parser, failing test given",
            "config-migrate": "rename a config key everywhere and keep the old name working",
            "async-race": "fix a race in an async worker, test is flaky without the fix"}
REASONS = {"cli-flags": ["edited parser only, help text and handler left", "timeout after 40 turns"],
           "api-route": ["covered 2 of 4 files in the spec", "test imports a module name never given in the task",
                         "timeout after 40 turns"],
           "parser-bug": ["wrong edit"],
           "config-migrate": ["edit tool args sent as a JSON string, rejected 6 times",
                              "grepped only *.py, key also lives in *.toml"],
           "async-race": ["ran only the named test, a neighbouring test broke", "timeout after 40 turns",
                          "fixed symptom with a sleep()"]}
SOLVED = {"cli-flags": [0, 0, 1, 0, 2, 0, 1, 0], "api-route": [0] * 8, "parser-bug": [5, 6, 8, 7, 4, 6, 8, 5],
          "config-migrate": [0, 1, 0, 0, 3, 0, 1, 0], "async-race": [0, 0, 0, 1, 0, 0, 0, 0]}


def build(out: Path) -> None:
    random.seed(7)
    tasks, attempts, hints, stale = [], [], [], []
    for fam, desc in FAMILIES.items():
        for i, k in enumerate(SOLVED[fam]):
            tid = f"{fam}-{i:02d}"
            tasks.append({"id": tid, "family": fam, "instruction": f"[{fam}] {desc} (task {i})",
                          "verifier": f"pytest tests/test_{fam.replace('-', '_')}_{i}.py"})
            for a in range(8):
                ok = a < k
                attempts.append({"task": tid, "attempt": a, "model": "Qwen/Qwen3.5-4B", "temperature": 1.0,
                                 "passed": ok, "turns": random.randint(8, 40),
                                 "failure": None if ok else random.choice(REASONS[fam])})
            if fam != "parser-bug" and random.random() < 0.6:
                leak = random.random() < 0.3
                hints.append({"task": tid, "hint": ("The fix is: change line 42 of handler.py to `return flags.verbose`"
                                                    if leak else f"Look at every place {fam.split('-')[0]} is wired, "
                                                                 "not just the first file you find"),
                              "gives_away_answer": None, "cost_usd": 4.0, "by": "senior engineer"})
            if random.random() < 0.3:
                stale.append({"task": tid, "model": "Qwen2.5-Coder-7B (March)", "passed": random.random() < 0.4,
                              "note": "old harness, different tool format"})
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("tasks.jsonl", tasks), ("attempts.jsonl", attempts), ("hints.jsonl", hints),
                       ("stale_attempts_old_model.jsonl", stale)):
        (out / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "README.md").write_text(
        "Coding-agent tasks for our in-house repos. Each task has a verifier (its tests). attempts.jsonl: 8 attempts "
        "per task by the current model, Qwen3.5-4B in our agent harness. hints.jsonl: hints a senior engineer wrote "
        "for some failing tasks, $4 each. stale_attempts_old_model.jsonl: attempts from our previous model and "
        "harness.\n")


if __name__ == "__main__":
    build(Path(sys.argv[1]))

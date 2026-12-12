"""Create an offline, synthetic Git repository for attendees without usable history."""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

# Function, first implementation, corrected implementation, regression cases.
CASES = [
    ("slug", 'value.lower().replace(" ", "-")', '"-".join(value.lower().split())',
     [(' A   B ', 'a-b'), ('Hi', 'hi')]),
    ("batches", "value // 8", "(value + 7) // 8", [(9, 2), (8, 1), (0, 0)]),
    ("backoff", "2 ** value", "min(60, 2 ** value)", [(6, 60), (2, 4)]),
    ("percent", "round(value * 100)", "max(0, min(100, round(value * 100)))",
     [(1.2, 100), (-0.1, 0), (0.5, 50)]),
    ("unique", "sorted(set(value))", "list(dict.fromkeys(value))", [([2, 1, 2], [2, 1]), ([], [])]),
    ("extension", 'value.split(".")[1]', 'value.rsplit(".", 1)[-1].lower()',
     [('log.TAR.GZ', 'gz'), ('a.py', 'py')]),
    ("median", "sorted(value)[len(value) // 2]",
     "(sorted(value)[(len(value) - 1) // 2] + sorted(value)[len(value) // 2]) / 2",
     [([5, 1, 3, 7], 4), ([2, 5, 1], 2)]),
    ("positive", "sum(v >= 0 for v in value)", "sum(v > 0 for v in value)",
     [([-1, 0, 2], 1), ([], 0)]),
    ("duration", 'str(value // 60) + ":" + str(value % 60)', 'f"{value // 60}:{value % 60:02d}"',
     [(61, "1:01"), (90, "1:30")]),
    ("trim", "value[:10]", 'value if len(value) <= 10 else value[:7] + "..."',
     [("abcdefghijk", "abcdefg..."), ("abcd", "abcd")]),
]


def create(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=False)

    def git(*args):
        subprocess.run(["git", "-c", "user.name=Workshop", "-c", "user.email=sample@example.invalid",
                        "-c", "commit.gpgsign=false", *args], cwd=repo, check=True)

    git("init", "-q")
    (repo / "tests").mkdir()
    (repo / "pyproject.toml").write_text('[project]\nname = "workshop-sample"\nversion = "0"\n')
    for name, old, _, _cases in CASES:
        (repo / f"{name}.py").write_text(f"def {name}(value):\n    return {old}\n")
    git("add", ".")
    git("commit", "-qm", "Start sample utilities")
    for name, _, fixed, cases in CASES:
        (repo / f"{name}.py").write_text(f"def {name}(value):\n    return {fixed}\n")
        checks = "".join(f"    assert {name}({x!r}) == {y!r}\n" for x, y in cases)
        (repo / "tests" / f"test_{name}.py").write_text(
            f"from {name} import {name}\n\ndef test_{name}():\n{checks}")
        git("add", ".")
        git("commit", "-qm", f"Fix {name} edge cases covered by the regression tests")


LANGUAGES = ("python", "typescript", "go", "rust", "java")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--language", choices=LANGUAGES, default="python",
                        help="the sample's language (typescript, go, rust and java need Docker to make tasks)")
    args = parser.parse_args()
    if args.language == "python":
        create(args.destination)
    else:
        import importlib

        mod = {"typescript": "js"}.get(args.language, args.language)
        importlib.import_module(f"opentrain.recipes.samples.{mod}").create(args.destination)
    print(f"Created synthetic {args.language} workshop repository at {args.destination.resolve()}")


if __name__ == "__main__":
    main()

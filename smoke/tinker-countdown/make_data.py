"""32 Countdown puzzles, seed 0. Each target is built from a random expression over the numbers, so every
puzzle is solvable. Writes countdown.jsonl next to this file."""
import json
import random
from pathlib import Path

SYSTEM = ("You are playing Countdown. Combine some or all of the given numbers with + - * / and brackets to "
          "reach the target exactly. Use each number at most once. Think briefly, then give only the expression "
          "inside <answer></answer>, for example <answer>(25 - 5) * 3</answer>.")


def puzzle(rng):
    k = rng.choice([3, 4])
    nums = [rng.randint(1, 25) for _ in range(k)]
    while True:
        order = rng.sample(nums, k)
        expr = str(order[0])
        for n in order[1:]:
            op = rng.choice("+-*")
            expr = f"({expr} {op} {n})"
        target = eval(expr)  # noqa: S307 - our own integers
        if 10 <= target <= 300:
            return nums, target, expr


if __name__ == "__main__":
    rng = random.Random(0)
    rows = []
    for _ in range(32):
        nums, target, expr = puzzle(rng)
        user = f"Numbers: {', '.join(map(str, nums))}\nTarget: {target}"
        rows.append({"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user},
                                  {"role": "assistant", "content": f"{target}|{','.join(map(str, nums))}"}]})
    out = Path(__file__).with_name("countdown.jsonl")
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {len(rows)} puzzles to {out}")

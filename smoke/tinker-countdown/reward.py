"""Countdown reward: 1 if the answer's expression uses only the given numbers (each at most once) and equals
the target, else 0. The prompt carries the numbers and target; the reference is "target|n1,n2,...".
The expression is read from the last <answer>...</answer>, or the last line if there is none."""
import ast
import re


def _value(node):
    if isinstance(node, ast.Expression):
        return _value(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value, [node.value]
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        a, na = _value(node.left)
        b, nb = _value(node.right)
        if isinstance(node.op, ast.Add):
            v = a + b
        elif isinstance(node.op, ast.Sub):
            v = a - b
        elif isinstance(node.op, ast.Mult):
            v = a * b
        else:
            v = a / b
        return v, na + nb
    raise ValueError("only integers, + - * / and brackets")


def reward(prompt, answer, reference):
    target, nums = reference.split("|")
    target, pool = int(target), [int(x) for x in nums.split(",")]
    found = re.findall(r"<answer>(.*?)</answer>", answer, re.S)
    expr = (found[-1] if found else (answer.strip().splitlines() or [""])[-1]).strip()
    expr = expr.split("=")[0].replace("×", "*").replace("÷", "/").strip()
    try:
        value, used = _value(ast.parse(expr, mode="eval"))
    except (SyntaxError, ValueError, ZeroDivisionError, RecursionError):
        return 0.0, f"not an expression: {expr[:60]}"
    left = list(pool)
    for n in used:
        if n not in left:
            return 0.0, f"uses {n} not in {pool} (or twice)"
        left.remove(n)
    if abs(value - target) > 1e-9:
        return 0.0, f"{expr} = {value}, not {target}"
    return 1.0, "correct"

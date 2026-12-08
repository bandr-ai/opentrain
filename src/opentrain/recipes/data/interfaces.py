"""Public interfaces newly required by a task's tests, without implementation bodies."""
from __future__ import annotations

import ast
import subprocess


def required_interfaces(repo: str, base: str, reference: str, tests) -> str:
    def read(commit, path):
        result = subprocess.run(["git", "-C", repo, "show", f"{commit}:{path}"],
                                capture_output=True, text=True)
        return result.stdout if result.returncode == 0 else ""

    def parse(text):
        try:
            return ast.parse(text)
        except SyntaxError:
            return ast.Module(body=[], type_ignores=[])

    imports = set()
    for test in tests:
        if not test.endswith(".py"):
            continue
        for node in ast.walk(parse(read(reference, test))):
            if isinstance(node, ast.ImportFrom) and node.module and not node.level:
                imports.update((node.module, n.name) for n in node.names if not n.name.startswith("_"))
                # Explicit private imports are interfaces too: the test requires their exact name.
                imports.update((node.module, n.name) for n in node.names if n.name != "*")
    hints = []
    for module, name in sorted(imports):
        path = module.replace(".", "/")
        for candidate in (path + ".py", "src/" + path + ".py", path + "/__init__.py", "src/" + path + "/__init__.py"):
            text = read(reference, candidate)
            if not text:
                continue
            old = parse(read(base, candidate))
            if any(getattr(n, "name", None) == name for n in old.body):
                break
            new = next((n for n in parse(text).body if getattr(n, "name", None) == name), None)
            if isinstance(new, (ast.FunctionDef, ast.AsyncFunctionDef)):
                hints.append(f"{module}.{name}({ast.unparse(new.args)})")
            elif isinstance(new, ast.ClassDef):
                init = next((n for n in new.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
                if init:
                    args = init.args
                    if args.posonlyargs:
                        args.posonlyargs = args.posonlyargs[1:]
                    else:
                        args.args = args.args[1:]
                    hints.append(f"{module}.{name}({ast.unparse(args)})")
                else:
                    hints.append(f"{module}.{name}")
            break
    return "\n\nThe tests will call these interfaces:\n" + "\n".join(f"- `{h}`" for h in hints) if hints else ""

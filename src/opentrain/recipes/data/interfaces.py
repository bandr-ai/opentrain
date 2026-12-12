"""What a task's hidden tests need that its instruction cannot otherwise tell the agent.

Two things a correct fix can still fail on, both seen in real mined tasks:

- **A name the tests use that does not exist yet.** A test imports ``from util import sanitize``, or patches
  ``monkeypatch.setattr("bandits.store._id_of", ...)``, or reads ``store._id_of`` off an imported module. A fix
  that names its helper anything else fails, however right it is. :func:`required_interfaces` lists every such
  name with its signature (never its body).
- **Exact text the tests check.** ``assert "no recorded image" in html``: the answer must print exactly that.
  :func:`required_text` lists the strings the tests compare against that the answer introduces (they are in the
  reference's code and nowhere in the code before), so the agent is told the behaviour precisely instead of
  guessing the wording. Test inputs are not listed: they never appear in the answer's code.

Both are deterministic (no model) and read only the repo's history.
"""
from __future__ import annotations

import ast
import re
import subprocess

_PATCHERS = {"setattr", "patch", "patch.object", "object", "delattr"}
MAX_TEXTS = 12


def _read(repo: str, commit: str, path: str) -> str:
    result = subprocess.run(["git", "-C", repo, "show", f"{commit}:{path}"], capture_output=True)
    if result.returncode != 0 or b"\0" in result.stdout[:8000]:
        return ""  # missing, or a binary file
    return result.stdout.decode("utf-8", errors="replace")


def _parse(text: str) -> ast.Module:
    try:
        return ast.parse(text)
    except SyntaxError:
        return ast.Module(body=[], type_ignores=[])


def _call_name(func: ast.expr) -> str:
    if isinstance(func, ast.Attribute):
        inner = _call_name(func.value)
        return f"{inner}.{func.attr}" if inner in ("patch", "mock.patch") else func.attr
    return func.id if isinstance(func, ast.Name) else ""


def _test_names(tree: ast.Module) -> set[tuple[str, str]]:
    """(module, name) pairs a test file uses: imported names, patch targets, and attributes read off an
    imported module or class. ``name`` may be ``Class.attr``."""
    modules: dict[str, str] = {}   # local name -> module it is
    objects: dict[str, str] = {}   # local name -> "module:name" of an imported object
    used: set[tuple[str, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for n in node.names:
                if n.name == "*":
                    continue
                used.add((node.module, n.name))
                local = n.asname or n.name
                objects[local] = f"{node.module}:{n.name}"
                modules[local] = f"{node.module}.{n.name}"  # it may be a submodule (from pkg import store)
        elif isinstance(node, ast.Import):
            for n in node.names:
                if n.asname:
                    modules[n.asname] = n.name
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _call_name(node.func) in _PATCHERS and node.args:
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str) and "." in first.value \
                    and " " not in first.value:
                module, _, name = first.value.rpartition(".")
                used.add((module, name))
            elif len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) \
                    and isinstance(node.args[1].value, str) and isinstance(first, ast.Name):
                attr = node.args[1].value
                if first.id in objects:
                    mod, obj = objects[first.id].split(":")
                    used.add((mod, f"{obj}.{attr}"))
                    used.add((f"{mod}.{obj}", attr))
                elif first.id in modules:
                    used.add((modules[first.id], attr))
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            local = node.value.id
            if local in objects:
                mod, obj = objects[local].split(":")
                used.add((mod, f"{obj}.{node.attr}"))
                used.add((f"{mod}.{obj}", node.attr))
            elif local in modules:
                used.add((modules[local], node.attr))
    return used


def _keywords(tree: ast.Module) -> dict[tuple[str, str], set[str]]:
    """Keyword arguments the tests pass to imported functions and classes: ``make_label(..., source="model")``
    needs a ``source`` parameter even though ``make_label`` already exists."""
    objects: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for n in node.names:
                objects[n.asname or n.name] = f"{node.module}:{n.name}"
    out: dict[tuple[str, str], set[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in objects:
            kws = {k.arg for k in node.keywords if k.arg}
            if kws:
                mod, name = objects[node.func.id].split(":")
                out.setdefault((mod, name), set()).update(kws)
    return out


def _params(node: ast.AST | None) -> set[str] | None:
    """Parameter names of a function, or of a class's ``__init__`` (dataclass fields count); None when they
    cannot be read (``**kwargs`` takes anything)."""
    if isinstance(node, ast.ClassDef):
        init = next((n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
        if init is None:
            return {n.target.id for n in node.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}
        node = init
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    a = node.args
    if a.kwarg:
        return None
    return {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs}


def _module_files(module: str, roots: tuple[str, ...] = ("",)) -> tuple[str, ...]:
    """Where ``module`` may live, under each import root (``""`` is the repo itself; a monorepo's ``api/``
    when its tests run from there and import ``app.routers...``)."""
    path = module.replace(".", "/")
    return tuple(r + p for r in roots for p in (path + ".py", "src/" + path + ".py",
                                                 path + "/__init__.py", "src/" + path + "/__init__.py"))


def _import_roots(tests) -> tuple[str, ...]:
    """The repo first, then every folder above each test file, nearest the repo first: ``api/tests/test_x.py``
    adds ``api/`` and ``api/tests/``, so ``from app.routers import x`` finds ``api/app/routers/x.py``."""
    roots = [""]
    for test in tests:
        parts = test.split("/")[:-1]
        for i in range(1, len(parts) + 1):
            r = "/".join(parts[:i]) + "/"
            if r not in roots:
                roots.append(r)
    return tuple(roots)


def _find(tree: ast.Module, dotted: str) -> ast.AST | None:
    body: list[ast.stmt] = tree.body
    found: ast.AST | None = None
    for part in dotted.split("."):
        found = None
        for n in body:
            if getattr(n, "name", None) == part:
                found = n
            elif isinstance(n, (ast.Assign, ast.AnnAssign)):
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                if any(isinstance(t, ast.Name) and t.id == part for t in targets):
                    found = n
        if found is None:
            return None
        body = getattr(found, "body", [])
    return found


def _hide_defaults(args: ast.arguments) -> ast.arguments:
    """The arguments with each default shown as ``...``: which ones are optional is the interface, the value
    (``retries=3``) can be the answer."""
    return ast.arguments(**{**{f: getattr(args, f) for f in args._fields},
                            "defaults": [ast.Constant(...) for _ in args.defaults],
                            "kw_defaults": [None if d is None else ast.Constant(...) for d in args.kw_defaults]})


def _signature(module: str, name: str, node: ast.AST) -> str:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        args = node.args
        if "." in name and (args.posonlyargs or args.args) and \
                (args.posonlyargs or args.args)[0].arg in ("self", "cls"):
            args = ast.arguments(**{**{f: getattr(args, f) for f in args._fields}})
            if args.posonlyargs:
                args.posonlyargs = args.posonlyargs[1:]
            else:
                args.args = args.args[1:]
        return f"{module}.{name}({ast.unparse(_hide_defaults(args))})"
    if isinstance(node, ast.ClassDef):
        init = next((n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
        if init:
            args = init.args
            if args.posonlyargs:
                args.posonlyargs = args.posonlyargs[1:]
            else:
                args.args = args.args[1:]
            return f"{module}.{name}({ast.unparse(_hide_defaults(args))})"
    return f"{module}.{name}"


def required_interfaces(repo: str, base: str, reference: str, tests) -> str:
    """The names the tests use that the answer must create, with signatures, as a block for the instruction;
    empty when there are none."""
    used: set[tuple[str, str]] = set()
    keywords: dict[tuple[str, str], set[str]] = {}
    for test in tests:
        if test.endswith(".py"):
            tree = _parse(_read(repo, reference, test))
            used |= _test_names(tree)
            for key, kws in _keywords(tree).items():
                keywords.setdefault(key, set()).update(kws)
    hints: list[str] = []
    roots = _import_roots(tests)
    for module, name in sorted(used):
        for candidate in _module_files(module, roots):
            text = _read(repo, reference, candidate)
            if not text:
                continue
            new = _find(_parse(text), name)
            old = _find(_parse(_read(repo, base, candidate)), name)
            if old is not None:
                # it exists, but the tests may pass it a keyword the answer adds
                before, after = _params(old), _params(new)
                added = sorted(k for k in keywords.get((module, name), ())
                               if before is not None and after is not None and k not in before and k in after)
                if added:
                    hint = f"{_signature(module, name, new)} (new parameter{'s' if len(added) > 1 else ''}: " \
                           f"{', '.join(added)})"
                    if hint not in hints:
                        hints.append(hint)
                break
            if new is not None:
                hint = _signature(module, name, new)
                if hint not in hints:
                    hints.append(hint)
            break
    return "\n\nThe tests will call these interfaces:\n" + "\n".join(f"- `{h}`" for h in hints) if hints else ""


_JS_EXPECT = re.compile(r"""(?:toBe|toEqual|toContain|toMatch|toHaveTextContent|toThrow|getByText|findByText|"""
                        r"""queryByText|getByLabelText|getByRole)\(\s*(?:[^,()]*?name:\s*)?(['"`])([^'"`\n]{3,200})\1""")


def _asserted_strings(test_text: str, path: str) -> list[str]:
    """String constants a test compares against, in order: in ``assert`` statements, ``pytest.raises(match=)``
    and unittest ``assert*`` calls for Python; in ``expect(...)`` matchers and text queries for JS/TS."""
    out: list[str] = []
    if path.endswith(".py"):
        tree = _parse(test_text)
        roots: list[ast.AST] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                roots.append(node.test)
            elif isinstance(node, ast.Call):
                name = _call_name(node.func)
                if name.startswith("assert"):
                    roots.extend(node.args)
                for kw in node.keywords:
                    if kw.arg == "match":
                        roots.append(kw.value)
        for root in roots:
            for n in ast.walk(root):
                if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value not in out:
                    out.append(n.value)
    elif re.search(r"\.(c|m)?[jt]sx?$", path):
        for m in _JS_EXPECT.finditer(test_text):
            if m.group(2) not in out:
                out.append(m.group(2))
    return out


def _strings(repo: str, commit: str, paths: list[str]) -> list[str]:
    """The source text of ``paths`` at ``commit``, plus every Python string constant in them (the parser joins
    ``"a long message " "split over lines"`` into the one string a test compares against)."""
    out: list[str] = []
    for path in paths:
        text = _read(repo, commit, path)
        out.append(text)
        if path.endswith(".py"):
            out += [n.value for n in ast.walk(_parse(text)) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    return out


def required_text(repo: str, base: str, reference: str, tests, instruction: str = "") -> str:
    """The exact strings the tests check that the answer introduces, as a block for the instruction.

    A string counts when it is in the answer's code at the reference, in no non-test file before the change,
    and not already in the instruction: the agent could only guess it. Strings shorter than 4 characters, and
    pure punctuation or numbers, are left out (``"a"``, ``"--"``, ``"200"`` are not wording)."""
    from opentrain.data.bench.gitstate import TEST_FILE

    changed = subprocess.run(["git", "-C", repo, "diff", "--name-only", "--no-renames", base, reference],
                             capture_output=True, text=True).stdout.split()
    code = [f for f in changed if not TEST_FILE.search(f) and f not in tests]
    if not code:
        return ""
    after = _strings(repo, reference, code)
    new_tests = "\n".join(line[1:] for line in subprocess.run(
        ["git", "-C", repo, "diff", "--no-renames", base, reference, "--", *tests],
        capture_output=True, text=True).stdout.splitlines() if line.startswith("+") and not line.startswith("+++"))
    before_changed = _strings(repo, base, code)
    found: list[str] = []
    for test in tests:
        for s in _asserted_strings(_read(repo, reference, test), test):
            s = s.strip()
            if len(s) < 4 or "\n" in s or not re.search(r"[A-Za-z]{3}", s) or s in found or s in instruction:
                continue
            # compare on the string's core: code composes "auto-label-v3" + ":" or f"{n} sensitive value ..."
            core = re.sub(r"^\d+\s+", "", s).strip(" \t:;,.!?'\"()[]{}")
            if len(core) < 4 or not re.search(r"[A-Za-z]{3}", core):
                continue
            if not any(core in t for t in after):
                continue  # an input or a fixture value: the answer never writes it
            if any(core in t for t in before_changed):
                continue  # the code already had it: the agent can find it
            if re.fullmatch(r"[A-Za-z]+", core) and re.search(rf"[\"']{re.escape(s)}[\"']", new_tests):
                found.append(s)  # one plain word ("incomplete") elsewhere in the repo says nothing about using it here
                continue
            before = subprocess.run(["git", "-C", repo, "grep", "-F", "-l", "-e", core, base],
                                    capture_output=True, text=True).stdout.splitlines()
            if any(not TEST_FILE.search(line.split(":", 1)[-1]) for line in before):
                continue
            found.append(s)
    if not found:
        return ""
    shown = found[:MAX_TEXTS]
    more = f"\n- ...and {len(found) - MAX_TEXTS} more" if len(found) > MAX_TEXTS else ""
    return ("\n\nThe tests check for this exact text, so use it word for word:\n"
            + "\n".join(f"- `{s}`" for s in shown) + more)


def test_contract(repo: str, base: str, reference: str, tests, instruction: str = "") -> str:
    """Both blocks, as they are appended to an instruction."""
    return required_interfaces(repo, base, reference, tests) + required_text(repo, base, reference, tests,
                                                                             instruction)

"""Graders: how an answer is checked. Each returns a score in [0, 1] and a short reason.

A dataset names its grader in ``meta.json``::

    {"type": "exact"}                          same text as the reference (case and spacing ignored)
    {"type": "contains"}                       the reference appears in the answer (a reference of 3
                                               characters or fewer must stand alone, not inside a word;
                                               an option letter must be the only one: "A B C D" does
                                               not pass for "B")
    {"type": "regex", "pattern": "..."}        the answer matches the pattern (or the reference, if none);
                                               with a group named answer, (?P<answer>...), what it
                                               captures must equal the reference (or what it captures
                                               in the reference)
    {"type": "json"}                           the answer parses as JSON equal to the reference's JSON
    {"type": "number", "tolerance": 0.01}      the last number in the answer equals the reference's
    {"type": "judge", "rubric": "...",         a model grades against the rubric and the reference,
     "model": "claude-code/haiku"}             0-10, scaled to [0, 1]
    {"type": "command", "command": "..."}      a script: JSON {prompt, answer, reference} on stdin;
                                               it prints a score on its last line, counted when it
                                               exits 0 (no number: the row is ungraded, not a pass);
                                               with "exit_code": true the exit code is the verdict
    {"type": "python", "path": "reward.py"}    your environment's reward: a file in the project with
                                               ``def reward(prompt, answer, reference)`` returning a
                                               0-1 score (or a bool, or ``(score, reason)``). Unlike a
                                               command it also runs inside the RL and rejection loops:
                                               its source travels with the job to the GPU, with the
                                               project modules it imports (``reward_modules``).

``passed`` is ``score >= threshold`` (default 1.0 for exact kinds, 0.7 for the judge and scripts). A grader that
fails on an answer (a python reward that crashes or runs past its ``timeout``, a script that prints no score) is
``GraderError``: the row gets no verdict and is counted apart, with its error. A judge that could not be reached or gave no score is ``JudgeUnavailable``: nothing was
said about the answer, so the row is left out of both, like a model that gave no answer.

``controls`` tries a grader on answers whose verdict is known (an empty one, another row's reference, the
row's own reference) before it scores held-out rows.

A script (command or python) grading test rows (held-out, practice or final) is handed their prompts and
references, so it runs in a tighter sandbox: no network, no writes outside a scratch folder of its own
(``sandbox.confine``). Practice runs in the same wall as the final, so what the wall stops shows on practice.
And whatever the sandbox, the grader is frozen at the dataset's first held-out eval (``evals.datasets``).
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_JUDGE = "claude-code/haiku"
KINDS = ("exact", "contains", "regex", "json", "number", "judge", "command", "python", "rules")
JUDGE_PROMPT = """You are grading one answer. Be strict and consistent.

Rubric:
{rubric}

The task given to the model:
<task>
{prompt}
</task>

{reference_block}The model's answer:
<answer>
{answer}
</answer>

Reply with one line: SCORE: <0-10> | <one short reason>"""
DEFAULT_RUBRIC = ("Score 10 when the answer fully and correctly does what the task asks (as well as the reference "
                  "answer or better), 0 when it is wrong or off-task. Partial credit only for answers that are "
                  "mostly right with small flaws.")


class GraderError(ValueError):
    pass


class JudgeUnavailable(GraderError):
    """The judge model failed (network, rate limit, provider down) or replied with no score: no verdict on the
    answer, so it is never counted against it."""


@dataclass
class Grade:
    score: float
    passed: bool
    reason: str = ""
    cost: float = 0.0


def check(spec: dict[str, Any], directory: Path | None = None) -> dict[str, Any]:
    """Validate a grader spec; returns it normalized. With the project ``directory``, a python
    grader's file is read and compiled too (it must be a .py file in the project)."""
    if not isinstance(spec, dict) or spec.get("type") not in KINDS:
        raise GraderError(f"grader type must be one of {', '.join(KINDS)}")
    if spec["type"] == "regex" and spec.get("pattern"):
        try:
            re.compile(spec["pattern"])
        except re.error as exc:
            raise GraderError(f"bad pattern: {exc}") from None
    if spec["type"] == "command" and not spec.get("command"):
        raise GraderError("a command grader needs a command")
    if spec["type"] == "python":
        if not spec.get("path") and not spec.get("source"):
            raise GraderError("a python grader needs path: a .py file defining reward(prompt, answer, reference)")
        src = spec.get("source") or (reward_source(spec, directory) if directory is not None else "")
        try:
            compile(src, spec.get("path") or "reward.py", "exec")
        except SyntaxError as exc:
            raise GraderError(f"the reward file does not parse: {exc}") from None
    return spec


def needs_reference(spec: dict[str, Any]) -> bool:
    return spec.get("type") in ("exact", "contains", "json", "number", "rules") or (
        spec.get("type") == "regex" and not spec.get("pattern"))


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip()).lower()


def _strip_fence(s: str) -> str:
    m = re.search(r"```(?:json)?\s*(.*?)```", s or "", re.S)
    return m.group(1) if m else (s or "")


_NUMBER = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_MARKED = re.compile(rf"####\s*\$?\s*({_NUMBER})|\\boxed\{{\s*\$?\s*({_NUMBER})|answer\s*(?:is|:)\s*\$?\s*({_NUMBER})", re.I)


def _last_number(s: str) -> float | None:
    """The answer's number: the last one marked as the answer (after ``####``, in ``\\boxed{}``, after
    "answer:" or "answer is"), else the last number. "The answer is 42 (from 3 steps)" is 42."""
    marked = [next(g for g in m.groups() if g) for m in _MARKED.finditer(s or "")]
    found = marked or re.findall(_NUMBER, s or "")
    if not found:
        return None
    try:
        return float(found[-1].replace(",", ""))
    except ValueError:
        return None


_ALONE = r"(?<![^\W_])[A-Za-z](?![^\W_])"


def _other_letters(ref: str, answer: str, prompt: str = "") -> set[str]:
    """Option letters in the answer besides ``ref``: single letters standing alone. Lowercase "a" and "i" are
    words; so is a capital followed by a lowercase word ("I think", "A good one"), in any language written
    this way. When the prompt lists its options ("A. ...", "(B) ...") only those letters count."""
    answer = answer or ""
    out = {m.group().lower() for m in re.finditer(_ALONE, answer)
           if (m.group().isupper() and not re.match(r" [a-z]", answer[m.end():m.end() + 2]))
           or (m.group().islower() and m.group() not in "ai")}
    marked = {m.group(1).lower() for m in re.finditer(r"(?m)(?:^|\s)\(?([A-Z])[.):]\s", prompt or "")}
    return (out & marked if len(marked) >= 2 else out) - {ref}


def grade(spec: dict[str, Any], prompt: str, answer: str, reference: str | None, *,
          directory: Path | None = None, default_model: str | None = None,
          heldout_state: Path | None = None) -> Grade:
    """``heldout_state``: the project's state when the row is held out; a script grader then runs confined."""
    kind = spec.get("type")
    thr = float(spec.get("threshold", 0.7 if kind in ("judge", "command", "python") else 1.0))
    if needs_reference(spec) and reference is None:
        raise GraderError(f"the {kind} grader needs a reference answer; this row has none")
    if kind == "rules":  # the reference is the rules the prompt states (``evals.general``)
        from opentrain.evals.general import broken

        try:
            bad = broken(answer, reference or "")
        except (ValueError, KeyError, TypeError) as exc:
            raise GraderError(f"the rules grader needs a JSON list of rules it knows as the reference: {exc!r}") from None
        return Grade(float(not bad), not bad, "breaks " + ", ".join(bad) if bad else "")
    if kind == "exact":
        s = float(_norm(answer) == _norm(reference or ""))
        return Grade(s, s >= thr, "" if s else "differs from the reference")
    if kind == "contains":
        ref = _norm(reference or "")
        if not ref:
            raise GraderError("the contains grader needs a non-empty reference; this row's is blank")
        if len(ref) <= 3:  # a short reference ("B", "42") must stand on its own, not sit inside a word or number
            alone = rf"(?<![^\W_])(?<!\d[.,]){re.escape(ref)}(?![^\W_])(?![.,]\d)"  # "4" is not in "4.5"
            s = float(re.search(alone, _norm(answer)) is not None)
            if s and re.fullmatch(r"[a-z]", ref) and _other_letters(ref, answer, prompt):
                return Grade(0.0, False, "names more than one option letter")
        else:
            s = float(ref in _norm(answer))
        return Grade(s, s >= thr, "" if s else "reference not found in the answer")
    if kind == "regex":
        flags = re.S | (re.I if spec.get("ignore_case", True) else 0)
        ref = (reference or "").strip()
        # no pattern: the reference must stand on its own, as for contains ("4" is not in "14" or "4.5")
        pat = spec.get("pattern") or ((r"(?<![^\W_])(?<!\d[.,])" if ref[:1].isalnum() else "") + re.escape(ref)
                                      + (r"(?![^\W_])(?![.,]\d)" if ref[-1:].isalnum() else ""))
        m = re.search(pat, answer or "", flags)
        if "answer" in re.compile(pat).groupindex and reference is not None:
            # a group named answer extracts it (a letter, a number): it must equal the reference's
            got = m.group("answer") if m else None
            if got is None:
                return Grade(0.0, False, "no answer found")
            rm = re.search(pat, reference, flags)
            want = rm.group("answer") if rm and rm.group("answer") is not None else reference
            s = float(_norm(got) == _norm(want))
            return Grade(s, s >= thr, "" if s else f"extracted {_norm(got)!r}, expected {_norm(want)!r}")
        s = float(m is not None)
        return Grade(s, s >= thr, "" if s else "no match")
    if kind == "json":
        try:
            a, r = json.loads(_strip_fence(answer)), json.loads(_strip_fence(reference or ""))
        except ValueError as exc:
            return Grade(0.0, False, f"not JSON: {exc}")
        s = float(a == r)
        return Grade(s, s >= thr, "" if s else "JSON differs")
    if kind == "number":
        a, r = _last_number(answer), _last_number(reference or "")
        if a is None or r is None:
            return Grade(0.0, False, "no number found")
        tol = float(spec.get("tolerance", 1e-6))
        s = float(abs(a - r) <= tol * max(1.0, abs(r)))
        return Grade(s, s >= thr, "" if s else f"{a:g} != {r:g}")
    if kind == "judge":
        return _judge(spec, prompt, answer, reference, thr, default_model)
    if kind == "command":
        return _command(spec, prompt, answer, reference, thr, directory, heldout_state)
    if kind == "python":
        return _python(spec, prompt, answer, reference, thr, directory, heldout_state)
    raise GraderError(f"unknown grader {kind!r}")


def _head_and_tail(text: str, n: int) -> str:
    """``text`` within ``n`` characters: its start and its end (where a final answer is), the middle cut."""
    if len(text) <= n:
        return text
    return text[:n // 2] + f"\n[... {len(text) - n} characters cut ...]\n" + text[-(n // 2):]


def _judge(spec, prompt, answer, reference, thr, default_model) -> Grade:
    from opentrain.kernel.complete import CompletionError, complete

    model = spec.get("model") or default_model or DEFAULT_JUDGE
    ref_block = f"A reference answer (a good answer; others may also be right):\n<reference>\n{reference}\n</reference>\n\n" \
        if reference else ""
    text = JUDGE_PROMPT.format(rubric=spec.get("rubric") or DEFAULT_RUBRIC, prompt=prompt[:20000],
                               reference_block=ref_block, answer=_head_and_tail(answer or "", 20000))
    try:
        c = complete(model, [{"role": "user", "content": text}], max_tokens=200)
    except CompletionError as exc:
        raise JudgeUnavailable(f"the judge ({model}) failed: {exc}") from None
    m = re.search(r"SCORE:\s*(\d+(?:\.\d+)?)\s*\|?\s*(.*)", c.text)
    if not m:  # no verdict about the answer: ungraded, like a judge that errored
        raise JudgeUnavailable(f"the judge ({model}) gave no score: {c.text[:120]!r}")
    s = max(0.0, min(10.0, float(m.group(1)))) / 10
    return Grade(s, s >= thr, m.group(2).strip()[:200], c.cost)


@contextmanager
def _walled(argv: list[str], heldout_state: Path | None):
    """(argv, env) for a grader script: the usual sandbox, or for held-out rows the confined one, with a
    scratch folder under the sealed evaluator space that is removed afterwards."""
    from opentrain.kernel.sandbox import confine, wrap

    if heldout_state is None:
        yield wrap(argv, server=False), None
        return
    scratch = Path(heldout_state) / "evaluator" / f"grader-{uuid.uuid4().hex[:8]}"
    scratch.mkdir(parents=True, exist_ok=True)
    try:
        walled = confine(argv, scratch)
        # macOS: the scratch folder; Linux: bwrap's own empty /tmp
        env = {**os.environ, "TMPDIR": str(scratch) if walled[0] == "sandbox-exec" else "/tmp"} if walled else None
        yield (walled or wrap(argv, server=False)), env
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


WALL = ("no network and no writes outside its own scratch folder (so a local server or the Docker socket is out of "
        "reach)")
"""What the confined sandbox (``sandbox.confine``) a grader or predict command runs in forbids, as a fact."""


def _wall_note(argv0: str) -> str:
    """The wall a failed script ran in, said as a fact, so a failure the wall caused reads as one."""
    return f" (it ran in OpenTrain's eval sandbox: {WALL})" if argv0 in ("sandbox-exec", "bwrap") else ""


def _command(spec, prompt, answer, reference, thr, directory, heldout_state=None) -> Grade:
    argv = ["/bin/sh", "-c", spec["command"]] if isinstance(spec["command"], str) else list(spec["command"])
    try:
        with _walled(argv, heldout_state) as (argv, env):
            p = subprocess.run(argv, input=json.dumps({"prompt": prompt, "answer": answer, "reference": reference}),
                               capture_output=True, text=True, timeout=float(spec.get("timeout", 60)),
                               cwd=str(directory) if directory else None, env=env)
    except subprocess.TimeoutExpired:
        return Grade(0.0, False, "grader timed out")
    last = (p.stdout.strip().splitlines() or [""])[-1]
    if spec.get("exit_code"):  # declared: the exit code is the verdict
        s = 1.0 if p.returncode == 0 else 0.0
    elif p.returncode != 0:
        s = 0.0  # a script that failed gives no credit
    else:
        try:
            s = max(0.0, min(1.0, float(last)))
        except ValueError:  # exit 0 with no score is no verdict, never a pass
            raise GraderError(f"the grader script exited 0 but its last line is not a score ({last[:80]!r}); "
                              "print a 0-1 score on the last line, or set \"exit_code\": true to grade by exit "
                              "code") from None
    return Grade(s, s >= thr, (p.stderr.strip() or last)[-200:] if s < thr else "")


def _reward_path(spec: dict[str, Any], directory: Path) -> Path:
    root = Path(directory).resolve()
    path = Path(spec["path"]).expanduser()
    path = (path if path.is_absolute() else root / path).resolve()
    # the reward file is project code: never something under .opentrain (held-out rows, the record)
    if path.suffix != ".py" or root not in path.parents or (root / ".opentrain") in (path, *path.parents):
        raise GraderError(f"the reward must be a .py file in the project, outside .opentrain: {spec['path']}")
    return path


def reward_source(spec: dict[str, Any], directory: Path | None) -> str:
    """The python grader's code: carried in the spec (on a GPU), else read from the project."""
    if spec.get("source"):
        return spec["source"]
    if directory is None:
        raise GraderError("a python grader reads its file from the project; no project here")
    path = _reward_path(spec, directory)
    try:
        return path.read_text()
    except OSError as exc:
        raise GraderError(f"cannot read the reward file {path}: {exc}") from None


MODULES_MAX_BYTES = 2_000_000
"""The most source a python reward's own modules carry to a remote job, in all."""


def reward_modules(spec: dict[str, Any], directory: Path | None) -> dict[str, str]:
    """The project's own Python modules a python reward imports, followed through their own imports: path (as
    ``import`` finds it from the reward's folder or the project's root) → source. A remote job gets them with the
    reward (``load_reward``), so ``import helpers`` there finds the file it finds here. Read from the code, not
    guessed: only modules that exist as files in the project, outside .opentrain."""
    import ast

    if directory is None or not spec.get("path"):
        return {}
    root = Path(directory).resolve()
    reward = _reward_path(spec, root)
    hidden = root / ".opentrain"
    out: dict[str, str] = {}
    todo: list[tuple[Path, str | None]] = [(reward, None)]
    seen: set[Path] = set()
    size = 0
    while todo:
        p, key = todo.pop(0)
        try:
            p = p.resolve()
            if p in seen or not p.is_file() or root not in p.parents or hidden in p.parents:
                continue
            text = p.read_text(errors="replace")
        except OSError:
            continue
        seen.add(p)
        if key is not None:
            if key in out or size + len(text) > MODULES_MAX_BYTES:
                continue
            out[key] = text
            size += len(text)
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module] if isinstance(node, ast.ImportFrom) and node.module and not node.level
                     else [])
            for n in names:
                rel = Path(*n.split("."))
                for base in (reward.parent, root):
                    for cand in (rel.with_suffix(".py"), rel / "__init__.py"):
                        todo.append((base / cand, cand.as_posix()))
    return out


def load_reward(source: str, function: str = "reward", modules: dict[str, str] | None = None,
                folder: str | None = None, filename: str = "reward.py"):
    """``reward(prompt, answer, reference) -> (score in [0, 1], reason)``, from the file's source. Its imports
    find the reward's own folder (``folder``, here) or the modules that came with it (``modules``, on a remote
    GPU: written to a folder of their own), first on ``sys.path``, as running the file itself would."""
    import sys

    if modules:
        import tempfile

        home = Path(tempfile.mkdtemp(prefix="opentrain-reward-"))
        for rel, text in modules.items():
            dest = (home / rel).resolve()
            if home.resolve() in dest.parents:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(text)
        sys.path.insert(0, str(home))
    if folder and folder not in sys.path:
        sys.path.insert(0, folder)
    ns: dict[str, Any] = {"__name__": "opentrain_reward", "__file__": filename}
    exec(compile(source, filename, "exec"), ns)  # noqa: S102 - the user's own reward file
    fn = ns.get(function)
    if not callable(fn):
        raise GraderError(f"the reward file defines no function {function}(prompt, answer, reference)")

    def call(prompt: str, answer: str, reference: str | None) -> tuple[float, str]:
        out = fn(prompt, answer, reference)
        reason = ""
        if isinstance(out, (tuple, list)):
            out, reason = out[0], str(out[1]) if len(out) > 1 else ""
        score = float(out)
        if score != score or score in (float("inf"), float("-inf")):  # NaN or infinite: no credit
            return 0.0, "reward was not a finite number"
        return max(0.0, min(1.0, score)), reason

    return call


_RUNNER = """
import json, sys
sys.path.insert(0, %r)
from opentrain.evals.graders import load_reward
job = json.load(sys.stdin)
score, reason = load_reward(job["source"], job["function"], folder=job.get("folder"),
                            filename=job.get("filename") or "reward.py")(job["prompt"], job["answer"], job["reference"])
print(json.dumps({"score": score, "reason": reason}))
"""


def _python(spec, prompt, answer, reference, thr, directory, heldout_state=None) -> Grade:
    """Here (evals), in a child process so a bad reward cannot take the server down; on the GPU,
    ``gpu_train`` calls ``load_reward`` in process."""
    import sys

    src = reward_source(spec, directory)
    wall = ""
    pkg = str(Path(__file__).resolve().parents[2])
    where = {}
    if directory is not None and spec.get("path"):  # its own folder first on sys.path, as running the file would
        try:
            path = _reward_path(spec, directory)
            where = {"folder": str(path.parent), "filename": str(path)}
        except GraderError:  # carried source whose path is not in this project: it runs from the project root
            pass
    try:
        with _walled([sys.executable, "-c", _RUNNER % pkg], heldout_state) as (argv, env):
            wall = argv[0]
            p = subprocess.run(argv, input=json.dumps({"source": src, "function": spec.get("function", "reward"),
                                                       "prompt": prompt, "answer": answer, "reference": reference,
                                                       **where}),
                               capture_output=True, text=True, timeout=float(spec.get("timeout", 60)),
                               cwd=str(directory) if directory else None, env=env)
    except subprocess.TimeoutExpired:  # the reward's own budget ran out: no verdict on the answer, never a 0
        raise GraderError(f"reward timed out after {float(spec.get('timeout', 60)):g}s" + _wall_note(wall)) from None
    if p.returncode != 0:  # the exception as raised, with the traceback lines that lead to it: no verdict
        raise GraderError("reward failed" + _wall_note(wall) + ": " + _traceback_tail(p.stderr))
    out = json.loads(p.stdout.strip().splitlines()[-1])
    s = float(out["score"])
    return Grade(s, s >= thr, out.get("reason", "")[:200] if s < thr else "")


def _traceback_tail(stderr: str, limit: int = 800) -> str:
    """A failed reward's stderr cut to what says why: the innermost frame in its own code (not Python's or a
    package's), the innermost frame of all, each with its source line, and the exception line(s)."""
    lines = [x for x in (stderr or "").strip().splitlines() if x.strip()]
    if not lines:
        return "?"
    at = [i for i, x in enumerate(lines) if x.lstrip().startswith('File "')]
    if not at:
        return "\n".join(lines[-3:])[-limit:]
    lib = ("/lib/python", "site-packages", 'File "<string>"', "opentrain/evals/graders.py")
    own = [i for i in at if not any(m in lines[i] for m in lib)]
    out: list[str] = []
    for i in sorted({*own[-1:], at[-1]}):
        out.append(lines[i].strip())
        if i + 1 < len(lines) and i + 1 not in at and lines[i + 1][:1].isspace():
            out.append(lines[i + 1].strip())
    last = at[-1] + (2 if at[-1] + 1 < len(lines) and lines[at[-1] + 1][:1].isspace() else 1)
    out += [x.strip() for x in lines[last:] if not x.lstrip().startswith(("^", "~"))]
    return "\n".join(out)[-limit:]


def uses_reference(spec: dict[str, Any]) -> bool:
    """Whether the grader compares with the reference (a pattern-only regex checks the form alone)."""
    if spec.get("type") == "regex" and spec.get("pattern"):
        return "answer" in re.compile(spec["pattern"]).groupindex
    return needs_reference(spec) or is_script(spec)


OWN_REFERENCE = "fails the row's own reference answer"
"""The one control that is a truth check: a grader that fails the right answer scores nothing it is meant to."""


CROSS_GROUP = "passes the reference answer of a row in another group"


def control_findings(spec: dict[str, Any], cases: list[tuple[str, ...]], *,
                     directory: Path | None = None, heldout_state: Path | None = None) -> dict[str, list[str]]:
    """What a grader does on answers whose verdict is often known, by finding, with the rows it happened on: an
    empty answer passes, the prompt echoed back passes, another row's reference passes, the reference of a row in
    another group passes, the row's own reference fails (``OWN_REFERENCE``), or it gives no verdict. ``cases``:
    (label, prompt, reference) for a few rows, or (label, prompt, reference, group) where ``group`` names the row's
    group (its ``group_by`` values, as text). A judge is not tried: every call would be a paid model call. Only
    ``OWN_REFERENCE`` is wrong for every task; any other answer can be right for some task (abstaining, any valid
    query, an answer that fits several classes), so those are what the control saw, for the agent to judge."""
    if spec.get("type") in ("judge", "rules"):  # a row's rules are what an answer must do, not an answer
        return {}
    found: dict[str, list[str]] = {}
    refs = [c[2] for c in cases]
    groups = [c[3] if len(c) > 3 else None for c in cases]
    for i, case in enumerate(cases):
        label, prompt, ref = case[:3]
        if ref is None and needs_reference(spec):
            continue
        tries = [("passes an empty answer", "", False)]
        if prompt.strip() and (ref is None or _norm(prompt) != _norm(ref)):
            tries.append(("passes the prompt echoed back as the answer", prompt, False))
        if ref is not None:
            tries.append((OWN_REFERENCE, ref, True))
            order = list(range(i + 1, len(cases))) + list(range(i))
            other = next((refs[j] for j in order if refs[j] is not None and _norm(refs[j]) != _norm(ref)), None)
            if other is not None and uses_reference(spec):
                tries.append(("passes another row's reference answer", other, False))
            if groups[i] is not None:  # an answer right for a row of another group
                cross = next((j for j in order if groups[j] is not None and groups[j] != groups[i]
                              and refs[j] is not None and _norm(refs[j]) != _norm(ref)), None)
                if cross is not None:
                    tries.append((CROSS_GROUP, refs[cross], False, f"{label} ({groups[i]}, given a {groups[cross]} "
                                                                    "row's reference)"))
        for what, answer, should, *named in tries:
            try:
                ok = grade(spec, prompt, answer, ref, directory=directory, heldout_state=heldout_state).passed == should
            except GraderError as exc:
                what = (f"{OWN_REFERENCE} (no verdict: {str(exc)[:160]})" if should  # broken on the right answer
                        else f"gives no verdict on {what.replace('passes ', '')} ({str(exc)[:160]})")
                ok = False
            if not ok:
                found.setdefault(what, []).append(named[0] if named else label)
    return found


def control_lines(found: dict[str, list[str]], rows: int) -> list[str]:
    return [f"it {what} on {len(labels)} of {rows} rows ({', '.join(dict.fromkeys(labels[:3]))})"
            for what, labels in found.items()]


def controls(spec: dict[str, Any], cases: list[tuple[str, ...]], *, directory: Path | None = None,
             heldout_state: Path | None = None) -> list[str]:
    """Every control finding in words (``control_findings``), empty when the grader did what is expected."""
    return control_lines(control_findings(spec, cases, directory=directory, heldout_state=heldout_state), len(cases))


def variants(spec: dict[str, Any], cases: list[tuple[str, str, str | None]], *,
             directory: Path | None = None) -> dict[str, Any] | None:
    """How a grader treats the reference answer as given, with its letter case changed, and with its spacing
    changed, on a few rows (``cases`` as for ``controls``): counts that pass, plus ``controls``' findings. Local
    and free; None for a judge (every call would be paid). It reports, it does not rule: whether case or spacing
    should matter is the task's rule, which the agent knows and this does not."""
    if spec.get("type") in ("judge", "rules"):
        return None
    tally: dict[str, list[int]] = {"reference": [0, 0], "case changed": [0, 0], "spacing changed": [0, 0]}
    for case in cases:
        prompt, ref = case[1], case[2]
        if not ref:
            continue
        spaced = "  " + re.sub(r"(\S)\s+(\S)", r"\1  \2", ref.strip()) + " \n"
        for what, answer in (("reference", ref), ("case changed", ref.swapcase()), ("spacing changed", spaced)):
            if what != "reference" and answer == ref:
                continue
            try:
                ok = grade(spec, prompt, answer, ref, directory=directory).passed
            except GraderError:
                ok = False
            tally[what][0] += int(bool(ok))
            tally[what][1] += 1
    out: dict[str, Any] = {k: f"{p}/{n} pass" for k, (p, n) in tally.items() if n}
    problems = controls(spec, cases, directory=directory)
    out["controls"] = "; ".join(problems) if problems else "empty and wrong answers fail, the reference passes"
    return out


def fingerprint(spec: dict[str, Any], directory: Path | None = None) -> str:
    """What a grader is, as a hash: its spec, and the code it runs now. For a python grader, its file's code and
    the project modules it imports (``reward_modules``), not where the file is: the same code under another path
    is the same grader, and editing a module behind an unchanged reward file changes it. For a command grader,
    every file the command names, the project's own Python modules those scripts import (followed), and the files
    the spec lists under ``files``: editing a script behind an unchanged command changes the grader."""
    return _fingerprint(spec, directory, closure=True)


def fingerprints(spec: dict[str, Any], directory: Path | None = None) -> tuple[str, ...]:
    """Every hash a stored record of this grader may hold: ``fingerprint`` now, and for a python grader the one
    recorded before it covered imported modules (its spec with its path, and its file's code). A seal or frozen test
    recorded then names the same grader while that file is unchanged."""
    now = fingerprint(spec, directory)
    return (now, _fingerprint(spec, directory, closure=False)) if spec.get("type") == "python" else (now,)


def _fingerprint(spec: dict[str, Any], directory: Path | None, closure: bool) -> str:
    import hashlib

    body: dict[str, Any] = {"spec": {k: v for k, v in spec.items() if k not in ("source", "modules")}}
    if spec.get("type") == "python":
        if closure:
            body["spec"].pop("path", None)
        try:
            body["source"] = reward_source(spec, directory)
            if closure:
                body["modules"] = spec.get("modules") or reward_modules(spec, directory)
        except GraderError:
            body["source"] = None
    if spec.get("type") == "command" and directory is not None:
        body["files"] = {str(p.relative_to(directory)) if p.is_relative_to(directory) else str(p):
                         hashlib.sha256(p.read_bytes()).hexdigest() for p in _command_files(spec, directory)}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]


def _command_files(spec: dict[str, Any], directory: Path) -> list[Path]:
    """The files a command grader runs: the ones its command names, the ones listed in ``files``, and the
    project's Python modules those import, followed."""
    import ast

    cmd = spec.get("command")
    words = shlex.split(cmd) if isinstance(cmd, str) else [str(w) for w in cmd or []]
    root = directory.resolve()
    todo = [root / w for w in [*words, *(spec.get("files") or [])]]
    seen: dict[Path, None] = {}
    while todo:
        p = todo.pop()
        try:
            p = p.resolve()
            if p in seen or not p.is_file() or p.stat().st_size > 2_000_000:
                continue
        except OSError:
            continue
        seen[p] = None
        if p.suffix != ".py":
            continue
        try:
            tree = ast.parse(p.read_text(errors="replace"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module] if isinstance(node, ast.ImportFrom) and node.module and not node.level
                     else [])
            for n in names:
                rel = Path(*n.split("."))
                for base in (p.parent, root):
                    todo += [base / rel.with_suffix(".py"), base / rel / "__init__.py"]
    return sorted(seen)


def is_script(spec: dict[str, Any] | None) -> bool:
    return (spec or {}).get("type") in ("command", "python")


def describe(spec: dict[str, Any]) -> str:
    k = spec.get("type")
    cut = (f"; a row passes at score >= {float(spec['threshold']):g}" if "threshold" in spec else
           "; a row passes at score >= 0.7 (OpenTrain's default; set threshold to change it)")
    if k == "judge":
        return (f"judged by {spec.get('model') or 'the default model'}" + (" with a rubric" if spec.get("rubric") else "")
                + cut)
    if k == "command":
        return (f"script: {spec.get('command') if isinstance(spec.get('command'), str) else shlex.join(spec['command'])}"
                + cut)
    if k == "python":
        return f"reward function in {spec.get('path') or 'the job'}" + cut
    if k == "regex" and spec.get("pattern"):
        if "answer" in re.compile(spec["pattern"]).groupindex:
            return f"extracts /{spec['pattern']}/ and compares it with the reference"
        return f"matches /{spec['pattern']}/"
    return {"exact": "exact match", "contains": "contains the reference", "regex": "matches the reference",
            "json": "same JSON as the reference", "rules": "follows every rule the prompt states", "number": "same number as the reference"}.get(k, str(k))

# Failed teacher trajectory audit — 11 December 2026

Scope: eight reward-zero training attempts in the 30-task Claude Code teacher job. These are Claude teacher trajectories, not the trained Qwen model. No containers rerun or task files modified.

Finding: all eight final verifier outputs are blocked by missing-data-dependent tests. Seven fail test_teach_backed_pairs_cover_the_seed; one fails a muse115 FileNotFoundError. Six repair other target behavior and finish with the unrelated seed test as the only verifier failure. Two target repairs depend on unavailable data themselves, so full correctness remains unverified. Do not recategorize these as passes without controls in an equivalent environment.

The packaged verifier runs whole test files. The first failed task has no tests/expected.json, so it uses pytest exit status and treats the unrelated failure as reward zero. Dockerfile installs repository/dependencies and applies the mutation, but does not supply the external FAA/Muse datasets. Local task controls therefore did not establish Docker parity.

## Recorded commands and outputs

## metagrader-gen-36e738c7__yvvWZu6

Evidence: /Users/manit_bohra/.opentrain/projects/opentrain-4d52ac27/tmp/teacher/ot-136d5653/trials/metagrader-gen-36e738c7__yvvWZu6

Model(s): claude-sonnet-5-5

### Step 2

Tool: Bash
```json
{
  "command": "python -m pytest tests/test_reflect.py -x -q 2>&1 | tail -30; ls"
}
```

```text
...........................................F
=================================== FAILURES ===================================
___________ test_editor_loop_investigates_then_proposes_a_valid_edit ___________

tmp_path = PosixPath('/tmp/pytest-of-root/pytest-0/test_editor_loop_investigates_0')

    def test_editor_loop_investigates_then_proposes_a_valid_edit(tmp_path):
        brain = _brain(tmp_path)
        box = _box(tmp_path, brain)
        backend = ScriptedBackend([
            [("teach_cases", {"filter": "misses"}), ("read_brain", {})],
            [("expert_review", {"rollout_id": TEACH[0]}), ("my_grade", {"rollout_id": TEACH[0]})],
            [("faa_case_card", {"rollout_id": TEACH[0]}),
             ("inspect_visuals", {"rollout_id": TEACH[0], "mode": "image", "role": "live"})],
            [("propose_brain_edit", GOOD)],
        ])
        res = R.reflect(backend, box, past=[{"edit": "old", "kept": False, "outcome": "x"}], out_dir=tmp_path / "rf")
>       assert res.edit == GOOD and res.error is None and res.turns == 4
E       AssertionError: assert (None == {'cause': 'c', 'file': 'abstention_rules.md', 'action': 'append', 'new_text': '- General rule.', ...})
E        +  where None = ReflectResult(edit=None, usage=[{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}...t', transcript_path=PosixPath('/tmp/pytest-of-root/pytest-0/test_editor_loop_investigates_0/rf/20261211-123416.jsonl')).edit

tests/test_reflect.py:190: AssertionError
=========================== short test summary info ============================
FAILED tests/test_reflect.py::test_editor_loop_investigates_then_proposes_a_valid_edit
!!!!!!!!!!!!!!!!!!!!!!!!!! stopping after 1 failures !!!!!!!!!!!!!!!!!!!!!!!!!!!
1 failed, 43 passed in 0.48s
COSTS.md
CURSOR_GROK47_HANDOFF.md
EXPERIMENT_PLAN.md
ISSUES.md
PLAN.md
README.md
Trainfile
docs
faa_brain
pyproject.toml
scripts
skills
splits
src
tests
uv.lock
```

### Step 3

Tool: Bash
```json
{
  "command": "cd /app; f=$(grep -rl \"def reflect\" src | head -1); echo $f; grep -n \"def reflect\" $f; python -m pytest tests/test_reflect.py -x -q 2>&1 | grep -i error | head"
}
```

```text
src/metagrader/eval/reflect.py
427:def reflect(backend: Backend, toolbox: TeachToolbox, brain_dir: Path | None = None, past: list[dict] | None = None,
>       assert res.edit == GOOD and res.error is None and res.turns == 4
E       AssertionError: assert (None == {'cause': 'c', 'file': 'abstention_rules.md', 'action': 'append', 'new_text': '- General rule.', ...})
tests/test_reflect.py:190: AssertionError
```

### Step 4

Tool: Bash
```json
{
  "command": "cd /app; sed -n 330,540p src/metagrader/eval/reflect.py"
}
```

```text
        if str(d.get("message", "")).startswith(tag):
            rows.append({"edit": d["message"][len(tag):].strip(), "kept": d["accepted"], "outcome": d["reason"]})
    return rows


@functools.lru_cache(maxsize=1)
def teach_backed_pairs() -> frozenset[frozenset[str]]:
    """Code pairs an expert accepted together on ONE Teach session (muse115 and faa40 Teach; a dataset whose data
    is not mounted is skipped). Accepted on a session = the session's accepted roots, the roots of rollouts the
    expert marked supported, and each rollout label's acceptable roots (the same set the scorer uses). Only these
    pairs may enter equivalent_roots.md through reflect."""
    from itertools import combinations
    from ..datasets import AVAILABLE_MODELS, DATASETS, RoutingConnector, allowed_case_ids
    conn, out = RoutingConnector(), set()
    for ds in DATASETS:
        try:
            cases = allowed_case_ids(["teach"], ds)
        except (FileNotFoundError, OSError):
            continue
        for case in cases:
            try:
                sl = conn.session_label(case)
            except (FileNotFoundError, OSError, KeyError):
                continue
            groups = [set(sl.accepted_roots)]
            for model in AVAILABLE_MODELS[ds]:
                try:
                    r = conn.rollout(case, model)
                    lab = conn.rollout_label(r, sl)
                except Exception:   # a model with no rollout for this session
                    continue
                groups.append(set(lab.acceptable_roots or []))
                if lab.verdict == "supported" and r.root_cause:
                    groups[0].add(r.root_cause)
            for g in groups:
                out.update(frozenset(p) for p in combinations(sorted(g), 2))
    return frozenset(out)


def validate_and_apply(edit: dict, brain_dir: Path = BRAIN_DIR,
                       backed_pairs: frozenset[frozenset[str]] | None = None) -> Path:
    name = edit.get("file")
    if name not in BRAIN_FILES:
        raise ValueError(f"file must be one of {BRAIN_FILES}, got {name!r}")
    new = (edit.get("new_text") or "").strip()
    if not new or len(new) > MAX_NEW_CHARS:
        raise ValueError(f"new_text must be 1..{MAX_NEW_CHARS} chars (got {len(new)})")
    for pat in FORBIDDEN:
        if pat.search(new) or pat.search(edit.get("message", "")):
            raise ValueError(f"edit names something specific ({pat.pattern}); rules must be general")
    for pat in DEFERRAL:
        if pat.search(new):
            raise ValueError("rules must map evidence to a root cause; this one defers to or presumes the solver's "
                             f"answer ({pat.pattern})")
    path = brain_dir / name
    body = path.read_text()
    if edit.get("action") == "replace":
        old = edit.get("old_text") or ""
        if not old or body.count(old) != 1:
            raise ValueError("replace: old_text must occur exactly once in the file")
        body = body.replace(old, new)
    elif edit.get("action") == "append":
        body = body.rstrip() + "\n\n" + new + "\n"
    else:
        raise ValueError("action must be append or replace")
    if name == EQUIVALENCE_FILE:
        # unknown codes / self-pairs are refused; a NEW pair must be backed by a Teach session where an expert
        # accepted both codes (a free pair would widen 'supported' and pass wrong answers)
        before = {frozenset(p) for p in parse_pairs(path.read_text())}
        backed = teach_backed_pairs() if backed_pairs is None else backed_pairs
        unbacked = [tuple(sorted(p)) for p in {frozenset(p) for p in parse_pairs(body)} - before if p not in backed]
        if unbacked:
            raise ValueError(f"equivalent_roots.md: no practice session has an expert accepting both codes of "
                             f"{unbacked}; pairs must come from expert labels")
    path.write_text(body)
    return path


def intro(past: list[dict] | None) -> str:
    msg = ("Investigate your practice grades with the tools, then call propose_brain_edit once. Start with "
           "teach_cases filter=misses and read_brain.")
    if past:
        msg += ("\n\n# Edits you already proposed (kept = improved the grader on held-out sessions)\n"
                + json.dumps(past, indent=1))
    return msg


@dataclass
class ReflectResult:
    edit: dict | None
    usage: list[dict] = field(default_factory=list)
    turns: int = 0
    tool_calls: int = 0
    error: str | None = None
    transcript_path: Path | None = None


def reflect(backend: Backend, toolbox: TeachToolbox, brain_dir: Path | None = None, past: list[dict] | None = None,
            max_turns: int = DEFAULT_MAX_TURNS, out_dir: Path | None = None) -> ReflectResult:
    """Tool loop until one valid propose_brain_edit, MAX_PROPOSALS invalid ones, or max_turns. Nothing is written to
    the brain unless an edit validates. The full transcript goes to <out_dir>/<timestamp>.jsonl."""
    brain_dir = brain_dir or toolbox.brain_dir
    backend.start(SYSTEM, [text_part(intro(past))], EDITOR_TOOL_SPECS)
    res = ReflectResult(edit=None)
    proposals, idle = 0, 0
    while res.turns < max_turns and res.edit is None and proposals < MAX_PROPOSALS:
        res.turns += 1
        try:
            turn = backend.step()
        except Exception as e:  # network/API failure: record, write nothing
            res.error = f"{type(e).__name__}: {e}"
            break
        res.usage.append(turn.usage)
        if turn.stop_reason == "refusal":
            res.error = "model refused"
            break
        if not turn.tool_calls:
            idle += 1
            backend.nudge("Continue with tools, then call propose_brain_edit.")
            if idle >= 2:
                backend.force_tool("propose_brain_edit")
            continue
        idle = 0
        results = []
        for call in turn.tool_calls:
            res.tool_calls += 1
            if call.name != "propose_brain_edit":
                results.append((call, toolbox.call(call.name, call.args)))
                continue
            if not (res.edit is not None or proposals >= MAX_PROPOSALS):
                results.append((call, ToolResult([text_part("skipped: an edit was already handled")],
                                                 is_error=True)))
                continue
            proposals += 1
            try:
                validate_and_apply(call.args, brain_dir)
                res.edit = dict(call.args)
                results.append((call, ToolResult([text_part("Edit applied.")])))
            except (ValueError, TypeError, AttributeError) as e:
                left = MAX_PROPOSALS - proposals
                results.append((call, ToolResult([text_part(f"Edit rejected: {e}. {left} attempt(s) left.")],
                                                 is_error=True)))
        backend.add_tool_results(results)
        if res.edit is None and res.turns == max_turns - 2:
            backend.nudge("Two turns left: call propose_brain_edit now.")
    tail = backend.close()
    if tail:
        res.usage.append(tail)
    if res.edit is None and res.error is None:
        res.error = (f"{MAX_PROPOSALS} invalid edits" if proposals >= MAX_PROPOSALS
                     else "no valid edit within the turn budget")
    res.transcript_path = save_transcript(backend, res, out_dir or OUT_DIR / "reflect")
    return res


def save_transcript(backend: Backend, res: ReflectResult, out_dir: Path) -> Path:
    path = out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    append_jsonl(path, {"meta": {"backend": backend.name, "model": getattr(backend, "model", None),
                                 "turns": res.turns, "tool_calls": res.tool_calls, "edit": res.edit,
                                 "error": res.error}})
    for message in backend.transcript():
        append_jsonl(path, message)
    return path


# --------------------------------------------------------------------------- teach-tool (shell access)

def save_images(res: ToolResult, out_dir: Path, stem: str) -> list[dict]:
    """Text parts as-is; each image saved as PNG under out_dir and replaced by its path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    parts, k = [], 0
    for p in res.parts:
        if p["type"] != "image":
            parts.append(p)
            continue
        path = out_dir / f"{stem}-{k}.png"
        path.write_bytes(base64.b64decode(p["data"]))
        parts.append({"type": "text", "text": f"[image saved: {path}]"})
        k += 1
    return parts


# --------------------------------------------------------------------------- evolve-loop helpers

def latest_rows(paths: list[Path]) -> dict[str, dict]:
    """rollout_id -> the newest graded row across files (later files win): the loop's current Teach state."""
    out: dict[str, dict] = {}
    for path in paths:
        for row in read_jsonl(Path(path)):
            out[row["rollout_id"]] = row
    return out


def select_regrade(box: "TeachToolbox", canary: int) -> list[str]:
    """Teach rollouts to re-grade after an accepted brain edit: every current miss (verdict, root, or failed
    episode) plus `canary` passing ones in a fixed hash order, so a regression on passing cases shows up too."""
    import hashlib
    misses, passes = [], []
    for rid in sorted(box.rows):
        r = box.case_row(rid, box.rows[rid][-1])
        if r["miss"] or r["root_miss"] or r["error"] or r["your_verdict"] is None:
            misses.append(rid)
        elif r["miss"] is False:
            passes.append(rid)
    passes.sort(key=lambda rid: hashlib.sha256(rid.encode()).hexdigest())
    return misses + passes[:max(0, canary)]
```

### Step 5

The guard `if not (res.edit is not None or proposals >= MAX_PROPOSALS)` is inverted: it skips every first proposal. The skip should apply when an edit is already handled or the proposals are used up.

Tool: Bash
```json
{
  "command": "cd /app; sed -i 's/if not (res.edit is not None or proposals >= MAX_PROPOSALS):/if res.edit is not None or proposals >= MAX_PROPOSALS:/' src/metagrader/eval/reflect.py; python -m pytest tests -q 2>&1 | tail -5"
}
```

```text
=========================== short test summary info ============================
FAILED tests/test_expert_evidence.py::test_teach_backed_pairs_cover_the_seed
FAILED tests/test_learning_mode.py::test_selection_file_is_train_and_matched
FAILED tests/test_muse115.py::test_replay_hostnames_and_emails_are_hashed_like_the_fixtures
3 failed, 203 passed, 12 skipped in 6.17s
```

### Step 6

Tool: Bash
```json
{
  "command": "cd /app; python -m pytest tests/test_reflect.py -q 2>&1 | tail -3; git stash -q; python -m pytest tests -q 2>&1 | tail -3; git stash pop"
}
```

```text
................................................                         [100%]
48 passed in 0.17s
FAILED tests/test_reflect.py::test_editor_loop_refuses_val_ids_and_retries_an_invalid_edit
FAILED tests/test_reflect.py::test_editor_loop_stops_after_three_invalid_edits
6 failed, 200 passed, 12 skipped in 5.92s
On branch master
Changes not staged for commit:
  (use "git add <file>..." to update what will be committed)
  (use "git restore <file>..." to discard changes in working directory)
	modified:   src/metagrader/eval/reflect.py

no changes added to commit (use "git add" and/or "git commit -a")
Dropped refs/stash@{0} (ff875d034c86931d7dcc04dfb7a74dce9c05a479)
```

### Step 7

I fixed the bug, and all three target tests now pass. The whole of `tests/test_reflect.py` passes (48 tests).

The bug was an inverted condition in `reflect()` in `src/metagrader/eval/reflect.py`. The guard was `if not (res.edit is not None or proposals >= MAX_PROPOSALS)`. It rejected every proposal with "skipped: an edit was already handled" while the loop was still accepting proposals. No edit was ever validated or applied. The guard should skip only when an edit has already been handled or the proposal limit is reached, so I removed the `not (...)`.

Three other tests in the full suite still fail:
- `test_expert_evidence.py::test_teach_backed_pairs_cover_the_seed`
- `test_learning_mode.py::test_selection_file_is_train_and_matched`
- `test_muse115.py::test_replay_hostnames_and_emails_are_hashed_like_the_fixtures`

They also fail without my change, since the unmodified code had 6 failures, and I didn't look into them. They are probably unrelated to this bug.

### Final verifier output

```text
...................s..F................................................. [ 98%]
.                                                                        [100%]
=================================== FAILURES ===================================
____________________ test_teach_backed_pairs_cover_the_seed ____________________

    def test_teach_backed_pairs_cover_the_seed():
        from metagrader.config import BRAIN_DIR
        from metagrader.eval.reflect import teach_backed_pairs
        seed = {frozenset(p) for p in parse_pairs((BRAIN_DIR / "equivalent_roots.md").read_text())}
>       assert seed <= teach_backed_pairs()
E       AssertionError: assert {frozenset({'...LL_LOADING'})} <= frozenset()
E         
E         Extra items in the left set:
E         frozenset({'NSE_DATA_BOUND_LOCATOR', 'NSE_ELEMENT_ABSENT'})
E         frozenset({'NSE_SAME_PAGE_LOCATOR', 'NSE_STATE_COLLAPSED'})
E         frozenset({'NSE_ERROR_PAGE_RENDERED', 'NSE_PAGE_LOAD_TIMEOUT'})
E         frozenset({'NSE_FLOW_NOT_READY_AT_DRIFT', 'NSE_STILL_LOADING'})

tests/test_expert_evidence.py:448: AssertionError
=========================== short test summary info ============================
FAILED tests/test_expert_evidence.py::test_teach_backed_pairs_cover_the_seed
1 failed, 71 passed, 1 skipped in 0.43s

```

## metagrader-gen-d45946ef__w7izJPE

Evidence: /Users/manit_bohra/.opentrain/projects/opentrain-4d52ac27/tmp/teacher/ot-53ef5503/trials/metagrader-gen-d45946ef__w7izJPE

Model(s): claude-sonnet-5-5

### Step 2

Tool: Bash
```json
{
  "command": "git ls-files | head -50 && python -m pytest tests/test_expert_evidence.py 2>&1 | tail -60"
}
```

```text
.gitignore
COSTS.md
CURSOR_GROK47_HANDOFF.md
EXPERIMENT_PLAN.md
ISSUES.md
PLAN.md
README.md
Trainfile
docs/learning-mode.md
docs/root-supervised-learning.md
faa_brain/abstention_rules.md
faa_brain/equivalent_roots.md
faa_brain/taxonomy.md
faa_brain/visual_traps.md
pyproject.toml
scripts/cost_ledger.py
scripts/pilot.sh
scripts/pilot_report.py
scripts/pilot_resume.sh
scripts/tool_wire_diagnostic.py
skills/faa-evolve/SKILL.md
skills/faa-investigate/SKILL.md
skills/faa-investigate/SKILL.root-derived-v0.md
skills/faa-learn/SKILL.md
skills/faa-recon/SKILL.md
splits/faa_v1.json
splits/metagrader_v2.json
splits/metagrader_v2_1.json
splits/metagrader_v2_1_changes.md
splits/metagrader_v2_1_coverage.md
splits/metagrader_v2_1_root_codes.md
splits/metagrader_v2_1_taxonomy.md
splits/metagrader_v2_coverage.md
splits/metagrader_v2_root_codes.md
splits/muse115_v1.json
src/metagrader/__init__.py
src/metagrader/cli.py
src/metagrader/config.py
src/metagrader/dataset/__init__.py
src/metagrader/dataset/__main__.py
src/metagrader/dataset/registry.py
src/metagrader/dataset/revision.py
src/metagrader/dataset/root_labels.py
src/metagrader/dataset/split_v2.py
src/metagrader/datasets.py
src/metagrader/env/__init__.py
src/metagrader/env/backends.py
src/metagrader/env/claude_code.py
src/metagrader/env/loop.py
src/metagrader/env/mcp_bridge.py
        out = env.call("python_exec", {"code": "import faa\nprint(hasattr(faa, 'overview'), "
                                               "faa.solver_trace()['candidate_diagnosis']['root_cause'])"})
>       assert out.parts[0]["text"].strip() == "False NSE_ELEMENT_ABSENT"
E       assert 'Traceback (m...subscriptable' == 'False NSE_ELEMENT_ABSENT'
E         
E         - False NSE_ELEMENT_ABSENT
E         + Traceback (most recent call last):
E         +   File "/app/src/metagrader/env/sandbox.py", line 119, in run
E         +     exec(tree, self.ns)  # noqa: S102 - intentional: grader's analysis kernel
E         +     ^^^^^^^^^^^^^^^^^^^
E         +   File "<python_exec>", line 2, in <module>
E         + TypeError: 'NoneType' object is not subscriptable

tests/test_expert_evidence.py:236: AssertionError
_ test_episode_rejects_inconsistent_verdict_then_accepts_and_fills_corrected_root _

tmp_path = PosixPath('/tmp/pytest-of-root/pytest-0/test_episode_rejects_inconsist0')

    def test_episode_rejects_inconsistent_verdict_then_accepts_and_fills_corrected_root(tmp_path):
        (tmp_path / "equivalent_roots.md").write_text("- NSE_SAME_PAGE_LOCATOR = NSE_STATE_COLLAPSED\n")
        audit = [{"subagent_id": "element_presence", "claim": "absent", "status": "refuted",
                  "evidence_refs": ["live.jpg"]}]
        wrong = {"established_root_causes": ["NSE_SESSION_INTERSTITIAL"], "verdict": "supported", "p_supported": 0.7,
                 "capture_sufficiency": "missing_runtime_telemetry", "subagent_audits": audit}
        right = {**wrong, "verdict": "contradicted", "p_supported": 0.1,
                 "solver_fault": {"introducing_subagent": "element_presence", "failure_mode":
                                  "missed_blocking_dialog_or_error_page", "explanation": "login wall on screen"}}
        tl = build_timeline(STEPS, 4, {}, [], [], live_data=_b64(_screen(4)), recorded_data=_b64(_screen(9)))
        script = [[("submit_faa_grade", right)],                        # rejected: solver answer not seen yet
                  [("faa_solver_trace", {}), ("submit_faa_grade", wrong)],   # rejected: verdict does not follow
                  [("submit_faa_grade", right)]]
        ep = run_episode(ScriptedBackend(script), _session(), _rollout(), {"recorded": _screen(9), "live": _screen(4)},
                         timeline=tl, brain_dir=tmp_path, grading_policy=POLICY_LEGACY)
>       assert ep.certificate is not None and ep.certificate.corrected_root_cause == "NSE_SESSION_INTERSTITIAL"
E       AssertionError: assert (None is not None)
E        +  where None = Episode(rollout_id='muse-aaaaaaaaaaaa:muse_prod', mode='guided', backend='scripted', certificate=None, turns=24, tool_...alls': 0}, {'turn': 24, 'model_s': 2.9100010578986257e-07, 'tool_s': 0.0, 'stop_reason': 'end_turn', 'tool_calls': 0}]).certificate

tests/test_expert_evidence.py:289: AssertionError
____________________ test_teach_backed_pairs_cover_the_seed ____________________

    def test_teach_backed_pairs_cover_the_seed():
        from metagrader.config import BRAIN_DIR
        from metagrader.eval.reflect import teach_backed_pairs
        seed = {frozenset(p) for p in parse_pairs((BRAIN_DIR / "equivalent_roots.md").read_text())}
>       assert seed <= teach_backed_pairs()
E       AssertionError: assert {frozenset({'...AD_TIMEOUT'})} <= frozenset()
E         
E         Extra items in the left set:
E         frozenset({'NSE_FLOW_NOT_READY_AT_DRIFT', 'NSE_STILL_LOADING'})
E         frozenset({'NSE_DATA_BOUND_LOCATOR', 'NSE_ELEMENT_ABSENT'})
E         frozenset({'NSE_SAME_PAGE_LOCATOR', 'NSE_STATE_COLLAPSED'})
E         frozenset({'NSE_ERROR_PAGE_RENDERED', 'NSE_PAGE_LOAD_TIMEOUT'})

tests/test_expert_evidence.py:448: AssertionError
=========================== short test summary info ============================
FAILED tests/test_expert_evidence.py::test_case_card_hides_candidate_until_solver_trace
FAILED tests/test_expert_evidence.py::test_sandbox_has_no_overview_backdoor
FAILED tests/test_expert_evidence.py::test_episode_rejects_inconsistent_verdict_then_accepts_and_fills_corrected_root
FAILED tests/test_expert_evidence.py::test_teach_backed_pairs_cover_the_seed
=================== 4 failed, 20 passed, 1 skipped in 0.57s ====================
```

### Step 3

Tool: Bash
```json
{
  "command": "python -m pytest tests/test_expert_evidence.py 2>&1 | grep -B40 \"test_sandbox_has_no\" | head -80; grep -rn \"solver_trace\" src | head -30"
}
```

```text
============================= test session starts ==============================
platform linux -- Python 3.12.16, pytest-9.2.0, pluggy-1.7.0
rootdir: /app
configfile: pyproject.toml
plugins: anyio-4.16.0
collected 25 items

tests/test_expert_evidence.py ......F...F..F.....s..F..                  [100%]

=================================== FAILURES ===================================
______________ test_case_card_hides_candidate_until_solver_trace _______________

    def test_case_card_hides_candidate_until_solver_trace():
        env = _env()
        parts = env.case_card_parts()
        card = json.loads(parts[0]["text"])["case_card"]
        assert "NSE_ELEMENT_ABSENT" not in json.dumps(card) and "not shown yet" in card["candidate_diagnosis"]
        assert card["timeline"]["rows"] == 6 and any(p["type"] == "image" for p in parts)   # side-by-side shown
        assert "candidate" not in env.lens.inspected and "recorded.jpg" in env.lens.inspected
        trace = json.loads(env.call("faa_solver_trace", {}).parts[0]["text"])
>       assert trace["candidate_diagnosis"]["root_cause"] == "NSE_ELEMENT_ABSENT" and "candidate" in env.lens.inspected
               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
E       TypeError: 'NoneType' object is not subscriptable

tests/test_expert_evidence.py:193: TypeError
____________________ test_sandbox_has_no_overview_backdoor _____________________

    def test_sandbox_has_no_overview_backdoor():
--
tmp_path = PosixPath('/tmp/pytest-of-root/pytest-1/test_episode_rejects_inconsist0')

    def test_episode_rejects_inconsistent_verdict_then_accepts_and_fills_corrected_root(tmp_path):
        (tmp_path / "equivalent_roots.md").write_text("- NSE_SAME_PAGE_LOCATOR = NSE_STATE_COLLAPSED\n")
        audit = [{"subagent_id": "element_presence", "claim": "absent", "status": "refuted",
                  "evidence_refs": ["live.jpg"]}]
        wrong = {"established_root_causes": ["NSE_SESSION_INTERSTITIAL"], "verdict": "supported", "p_supported": 0.7,
                 "capture_sufficiency": "missing_runtime_telemetry", "subagent_audits": audit}
        right = {**wrong, "verdict": "contradicted", "p_supported": 0.1,
                 "solver_fault": {"introducing_subagent": "element_presence", "failure_mode":
                                  "missed_blocking_dialog_or_error_page", "explanation": "login wall on screen"}}
        tl = build_timeline(STEPS, 4, {}, [], [], live_data=_b64(_screen(4)), recorded_data=_b64(_screen(9)))
        script = [[("submit_faa_grade", right)],                        # rejected: solver answer not seen yet
                  [("faa_solver_trace", {}), ("submit_faa_grade", wrong)],   # rejected: verdict does not follow
                  [("submit_faa_grade", right)]]
        ep = run_episode(ScriptedBackend(script), _session(), _rollout(), {"recorded": _screen(9), "live": _screen(4)},
                         timeline=tl, brain_dir=tmp_path, grading_policy=POLICY_LEGACY)
>       assert ep.certificate is not None and ep.certificate.corrected_root_cause == "NSE_SESSION_INTERSTITIAL"
E       AssertionError: assert (None is not None)
E        +  where None = Episode(rollout_id='muse-aaaaaaaaaaaa:muse_prod', mode='guided', backend='scripted', certificate=None, turns=24, tool_...alls': 0}, {'turn': 24, 'model_s': 4.1600014810683206e-07, 'tool_s': 0.0, 'stop_reason': 'end_turn', 'tool_calls': 0}]).certificate

tests/test_expert_evidence.py:289: AssertionError
____________________ test_teach_backed_pairs_cover_the_seed ____________________

    def test_teach_backed_pairs_cover_the_seed():
        from metagrader.config import BRAIN_DIR
        from metagrader.eval.reflect import teach_backed_pairs
        seed = {frozenset(p) for p in parse_pairs((BRAIN_DIR / "equivalent_roots.md").read_text())}
>       assert seed <= teach_backed_pairs()
E       AssertionError: assert {frozenset({'...ENT_ABSENT'})} <= frozenset()
E         
E         Extra items in the left set:
E         frozenset({'NSE_SAME_PAGE_LOCATOR', 'NSE_STATE_COLLAPSED'})
E         frozenset({'NSE_ERROR_PAGE_RENDERED', 'NSE_PAGE_LOAD_TIMEOUT'})
E         frozenset({'NSE_FLOW_NOT_READY_AT_DRIFT', 'NSE_STILL_LOADING'})
E         frozenset({'NSE_DATA_BOUND_LOCATOR', 'NSE_ELEMENT_ABSENT'})

tests/test_expert_evidence.py:448: AssertionError
=========================== short test summary info ============================
FAILED tests/test_expert_evidence.py::test_case_card_hides_candidate_until_solver_trace
FAILED tests/test_expert_evidence.py::test_sandbox_has_no_overview_backdoor
src/metagrader/cli.py:487:                             "(default; faa_solver_trace reveals it) or first, in the turn-0 case card (A/B arm)")
src/metagrader/cli.py:631:    sp.add_argument("tool", help="teach_cases | expert_review | my_grade | faa_case_card | faa_solver_trace | "
src/metagrader/eval/reflect.py:58:EVIDENCE_TOOLS = ("faa_case_card", "faa_solver_trace", "faa_observations", "faa_page_structure", "inspect_visuals")
src/metagrader/eval/reflect.py:72:faa_solver_trace, faa_observations, faa_page_structure, inspect_visuals incl. mode=timeline; each takes
src/metagrader/env/sandbox.py:33:# the solver's answer before solver_trace().
src/metagrader/env/sandbox.py:34:LENS_METHODS = {"case_card": "case_card", "solver_trace": "solver_trace", "observations": "observations",
src/metagrader/env/tools.py:58:    {"name": "faa_solver_trace",
src/metagrader/env/tools.py:111:                    "(case_card(), solver_trace(), observations(...), page_structure(source, query, limit), "
src/metagrader/env/tools.py:140:LEGACY_TOOLS = {"faa_overview": "the case card in the first message", "faa_routing_trail": "faa_solver_trace",
src/metagrader/env/tools.py:141:                "faa_subagents": "faa_solver_trace"}
src/metagrader/env/tools.py:224:    """candidate_first=False (default): the turn-0 case card leaves out the solver's answer; faa_solver_trace shows
src/metagrader/env/tools.py:259:        parts = [text_part({"case": self.lens.overview(), "solver_trace": self.lens.solver_trace(),
src/metagrader/env/tools.py:292:    def _t_faa_solver_trace(self) -> ToolResult:
src/metagrader/env/tools.py:293:        return ToolResult([text_part(self.lens.solver_trace())])
src/metagrader/env/tools.py:446:    also have seen the solver's answer (faa_solver_trace) before grading it; older trajectories (faa_overview) had
src/metagrader/env/tools.py:452:        problems.append("you have not seen the solver's answer yet: call faa_solver_trace, audit its claims, then "
src/metagrader/env/prompts.py:309:               "failing step. Name a cause only after that. Then investigate (faa_solver_trace shows the solver's "
src/metagrader/env/prompts.py:314:               "guess at the root cause; then investigate (faa_solver_trace shows the solver's answer and claims).")
src/metagrader/training/forks.py:7:- Step fork: prefix = trajectory up to the first faa_solver_trace (older: faa_subagents) result; chosen = the investigator's real next
src/metagrader/training/forks.py:65:SOLVER_TOOLS = ("faa_solver_trace", "faa_subagents")   # faa_subagents: trajectories graded before the merge
src/metagrader/faa/lens.py:13:it out and solver_trace() reveals it, so the grader reads the screenshots before the solver's answer.
src/metagrader/faa/lens.py:83:                                           "faa_solver_trace shows the solver's answer and its micro-agent claims")
src/metagrader/faa/lens.py:158:    def solver_trace(self) -> dict[str, Any]:
```

### Step 4

Tool: Bash
```json
{
  "command": "sed -n 60,215p src/metagrader/faa/lens.py"
}
```

```text
        out = {
            "case_id": s.case_id, "platform": s.platform, "error_code": s.error_code,
            "failed_step_id": s.failed_step_id,
            "failed_step": ({"ref": f"steps[{failed}]", **_step_view(s.test_steps[failed])}
                            if failed is not None else None),
            "test_steps": [{"ref": f"steps[{i}]", **_step_view(t)} for i, t in enumerate(s.test_steps)],
            "target_element": s.element, "runtime_url": s.runtime_url, "runtime_title": s.runtime_title,
            "ready_state": s.ready_state,
        }
        if include_candidate:
            out["candidate_diagnosis"] = self.candidate()
            out["controller"] = self._controller()
        out["capture"] = {**s.capture.model_dump(), "sufficiency": s.capture.sufficiency,
                          "images_available": sorted(self.images),
                          "page_structures": sorted(self.structures)}
        return out

    def case_card(self) -> dict[str, Any]:
        """Turn-0 card: the failure facts and what evidence exists. The candidate answer only when candidate_first."""
        self.inspected.add("case_card")
        card = self.overview(include_candidate=self.candidate_first)
        if not self.candidate_first:
            card["candidate_diagnosis"] = ("not shown yet: form your own read of the screenshots first; "
                                           "faa_solver_trace shows the solver's answer and its micro-agent claims")
        tl = self.timeline
        if tl.rows:
            card["timeline"] = {**tl.summary(), "how": "inspect_visuals mode=timeline lists every step with its "
                                "frames; mode=image / crop with role frame<k>.live|recorded zooms one frame"}
        # Upfront inventory: captured vs absent. Empty tool args later mean "list status", not "missing".
        card["evidence_inventory"] = {
            "images": {"captured": sorted(self.images),
                       "absent": [r for r in ("recorded", "live", "element") if r not in self.images]},
            "page_structures": {
                "captured": [{"source": k, "nodes": len(self.nodes(k)), "what": DESCRIPTIONS[k]}
                             for k in SOURCES if k in self.structures],
                "absent": [{"source": k, "what": DESCRIPTIONS[k]} for k in SOURCES if k not in self.structures],
                "how": "faa_page_structure() lists status; pass query= to search a captured source",
            },
            "timeline": ({**tl.summary(), "status": "captured"} if tl.rows else
                         {"status": "absent", "rows": 0}),
            "observations": {"captured": len(self.rollout.observations)},
        }
        return card

    def candidate(self) -> dict[str, Any]:
        r = self.rollout
        self.inspected.add("candidate")
        return {"root_cause": r.root_cause, "verdict": r.verdict, "from_flow_agent": r.from_flow_agent}

    def _controller(self) -> dict[str, Any]:
        r = self.rollout
        return {"status": r.status, "degraded": r.degraded, "time_degraded": r.time_degraded,
                "model_calls": r.model_calls, "cancelled_calls": r.cancelled_calls}

    def failed_step_index(self) -> int | None:
        """The step that failed. Fixtures often leave it as result RUNNING (the run died mid-step), so match the
        session's failed_step_id first and fall back to the first FAILURE."""
        steps, fid = self.session.test_steps, self.session.failed_step_id
        if fid is not None:
            for i, t in enumerate(steps):
                if t.get("step_id") is not None and str(t.get("step_id")) == str(fid):
                    return i
        return next((i for i, t in enumerate(steps) if t.get("result") == "FAILURE"), None)

    def _trail_refs(self) -> list[tuple[str, RoutingCheck]]:
        out: list[tuple[str, RoutingCheck]] = []
        codes: set[str] = set()
        for t in self.rollout.routing_trail:
            ref = f"trail[{t.code}]" if t.code not in codes else f"trail[{t.code}:{t.check}]"
            codes.add(t.code)
            out.append((ref, t))
        return out

    def routing_trail(self) -> list[dict[str, Any]]:
        out = []
        for ref, t in self._trail_refs():
            self.inspected.add(ref)
            out.append({"ref": ref, **t.model_dump(), "flags": _trail_flags(t)})
        return out

    def subagents(self) -> list[dict[str, Any]]:
        obs_by_sa: dict[str, list[str]] = {}
        for o in self.rollout.observations:
            obs_by_sa.setdefault(o.subagent or "other", []).append(o.ref)
        out = []
        for s in self.rollout.subagents:
            ref = f"subagent[{s.subagent_id}]"
            self.inspected.add(ref)
            row = {"ref": ref, "subagent_id": s.subagent_id, "started_at": s.started_at,
                   "n_calls": len(s.call_ids), "timed_out": s.timed_out, "parse_failed": s.parse_failed,
                   **({"ended_without_logged_answer": True} if s.answer_not_logged else {}),
                   "claim": s.answer, "observation_refs": obs_by_sa.get(s.subagent_id, [])}
            if s.input_brief:
                row["input_brief"] = s.input_brief
            out.append(row)
        out.sort(key=lambda x: x["started_at"] or "")
        return out

    def solver_trace(self) -> dict[str, Any]:
        """The solver's side in one view: final answer, controller status, each micro-agent's claim with its routing
        code and flags (and the brief it was given), plus routing checks no micro-agent made (faa40's deterministic
        checks). Everything here is a claim to check against the evidence."""
        trail = self._trail_refs()
        by_check: dict[str, list[tuple[str, RoutingCheck]]] = {}
        for ref, t in trail:
            by_check.setdefault(t.check, []).append((ref, t))
        used: set[str] = set()
        subs = self.subagents()
        for row in subs:
            hits = by_check.get(row["subagent_id"], [])
            if hits:
                row["routing"] = [{"ref": ref, "code": t.code, "mode": t.mode, "conclusion": t.conclusion,
                                   "confidence": t.confidence, "flags": _trail_flags(t)} for ref, t in hits]
                for ref, _ in hits:
                    used.add(ref)
                    self.inspected.add(ref)
        checks = []
        for ref, t in trail:
            if ref in used:
                continue
            self.inspected.add(ref)
            checks.append({"ref": ref, **t.model_dump(), "flags": _trail_flags(t)})
        return None

    def observations(self, subagent: str | None = None, tool: str | None = None, contains: str | None = None,
                     limit: int = 40, max_chars: int = 1500, offset: int = 0) -> list[dict[str, Any]]:
        """offset / max_chars page through a long result: every row states total_chars."""
        offset, max_chars = max(0, int(offset)), max(1, min(int(max_chars), 12000))
        rows = []
        pools = [("", self.rollout.observations)] + [(f"pool[{m}].", obs) for m, obs in self.pooled.items()]
        for prefix, obs in pools:
            for o in obs:
                if subagent and o.subagent != subagent:
                    continue
                if tool and tool.lower() not in o.tool.lower():
                    continue
                blob = json.dumps(o.arguments) + o.result
                if contains and contains.lower() not in blob.lower():
                    continue
                ref = prefix + o.ref
                self.inspected.add(ref)
                end = offset + max_chars
                rows.append({"ref": ref, "subagent": o.subagent, "tool": o.tool, "arguments": o.arguments,
                             "result": ("…" if offset else "") + o.result[offset:end]
                             + ("…" if len(o.result) > end else ""),
                             "total_chars": len(o.result),
                             **({"shown_chars": [offset, min(end, len(o.result))]}
                                if offset or len(o.result) > end else {})})
                if len(rows) >= limit:
                    return rows
        return rows

    def pool(self, others: list[Rollout]) -> dict[str, int]:
        """Group mode: add read-only raw observations from sibling rollouts on the same session."""
        for o in others:
            if o.case_id == self.rollout.case_id and o.rollout_id != self.rollout.rollout_id:
```

### Step 5

The function returns None; need to see what the return should be.

Tool: Bash
```json
{
  "command": "sed -n 255,265p src/metagrader/env/tools.py; grep -n \"ended_without\\|checks\\|routing_checks\" -r src | grep -v \"^src/metagrader/faa/lens.py:1[78]\" | head"
}
```

```text
    def plain_context(self) -> list[dict[str, Any]]:
        """For the no-tools baseline: everything a plain VLM judge gets up front."""
        self.lens.case_card()
        parts = [text_part({"case": self.lens.overview(), "solver_trace": self.lens.solver_trace(),
                            "timeline": self.lens.timeline_rows()})]
        for role in ("recorded", "live", "element"):
            if role in self.lens.images:
                parts += image_part(self.lens.image(role), f"{role}.jpg")
        return parts

src/metagrader/env/prompts.py:14:FAA's controller ran deterministic readiness checks and bounded micro-agents (blocking_screens, page_identity,
src/metagrader/env/prompts.py:20:  AI_FALLBACK checks are model predictions. Raw observations (locator probes, a11y searches, history walks), the
src/metagrader/eval/splits.py:1:"""Locked, session-grouped Teach / Val / Blind splits and their leakage checks, per dataset.
src/metagrader/eval/splits.py:56:# --------------------------------------------------------------------------- shared checks
src/metagrader/faa/policy.py:7:This module does not read the rationale for keywords. It checks that a rationale is present, that cited refs
src/metagrader/faa/policy.py:117:    """Structural evidence-v1 checks. Returns reasons to reject the certificate."""
src/metagrader/env/tools.py:61:                    "of the observations it made, plus routing checks no micro-agent made. All of it is claims to "
src/metagrader/env/tools.py:444:    """Provenance checks shared by submit_faa_grade and the RS-SFT filter. An empty certificate must not pass:
src/metagrader/faa/muse115.py:11:alternative and every manifest field reach nothing but SessionLabel / RolloutLabel. tests/test_muse115.py checks it.
src/metagrader/faa/muse115.py:19:instance, carrying its final answer (deterministic readiness checks were not logged and are absent).
```

### Step 6

Tool: Bash
```json
{
  "command": "python - <<'E'\nimport re\np='src/metagrader/faa/lens.py'\ns=open(p).read()\ns=s.replace('''            checks.append({\"ref\": ref, **t.model_dump(), \"flags\": _trail_flags(t)})\n        return None''','''            checks.append({\"ref\": ref, **t.model_dump(), \"flags\": _trail_flags(t)})\n        return {\"candidate_diagnosis\": self.candidate(), \"controller\": self._controller(),\n                \"subagents\": subs, \"routing_checks_without_subagent\": checks}''')\nopen(p,'w').write(s)\nE\npython -m pytest tests 2>&1 | tail -8"
}
```

```text
src/metagrader/faa/muse115.py:148: FileNotFoundError
=========================== short test summary info ============================
FAILED tests/test_expert_evidence.py::test_case_card_hides_candidate_until_solver_trace
FAILED tests/test_expert_evidence.py::test_teach_backed_pairs_cover_the_seed
FAILED tests/test_learning_mode.py::test_selection_file_is_train_and_matched
FAILED tests/test_muse115.py::test_replay_hostnames_and_emails_are_hashed_like_the_fixtures
================== 4 failed, 202 passed, 12 skipped in 6.41s ===================
```

### Step 7

Tool: Bash
```json
{
  "command": "python -m pytest tests/test_expert_evidence.py 2>&1 | grep -B15 \"^E\" | head -40"
}
```

```text
______________ test_case_card_hides_candidate_until_solver_trace _______________

    def test_case_card_hides_candidate_until_solver_trace():
        env = _env()
        parts = env.case_card_parts()
        card = json.loads(parts[0]["text"])["case_card"]
        assert "NSE_ELEMENT_ABSENT" not in json.dumps(card) and "not shown yet" in card["candidate_diagnosis"]
        assert card["timeline"]["rows"] == 6 and any(p["type"] == "image" for p in parts)   # side-by-side shown
        assert "candidate" not in env.lens.inspected and "recorded.jpg" in env.lens.inspected
        trace = json.loads(env.call("faa_solver_trace", {}).parts[0]["text"])
        assert trace["candidate_diagnosis"]["root_cause"] == "NSE_ELEMENT_ABSENT" and "candidate" in env.lens.inspected
        ep = next(s for s in trace["subagents"] if s["subagent_id"] == "element_presence")
        assert ep["routing"][0]["ref"] == "trail[Q2]" and "model_judgment_not_measurement" in ep["routing"][0]["flags"]
>       assert trace["routing_checks"] == []        # the trail is folded into the subagents
               ^^^^^^^^^^^^^^^^^^^^^^^
E       KeyError: 'routing_checks'

tests/test_expert_evidence.py:196: KeyError
____________________ test_teach_backed_pairs_cover_the_seed ____________________

    def test_teach_backed_pairs_cover_the_seed():
        from metagrader.config import BRAIN_DIR
        from metagrader.eval.reflect import teach_backed_pairs
        seed = {frozenset(p) for p in parse_pairs((BRAIN_DIR / "equivalent_roots.md").read_text())}
>       assert seed <= teach_backed_pairs()
E       AssertionError: assert {frozenset({'...LL_LOADING'})} <= frozenset()
E         
E         Extra items in the left set:
E         frozenset({'NSE_ERROR_PAGE_RENDERED', 'NSE_PAGE_LOAD_TIMEOUT'})
E         frozenset({'NSE_SAME_PAGE_LOCATOR', 'NSE_STATE_COLLAPSED'})
E         frozenset({'NSE_DATA_BOUND_LOCATOR', 'NSE_ELEMENT_ABSENT'})
E         frozenset({'NSE_FLOW_NOT_READY_AT_DRIFT', 'NSE_STILL_LOADING'})
```

### Step 8

Tool: Bash
```json
{
  "command": "sed -i 's/\"routing_checks_without_subagent\"/\"routing_checks\"/' src/metagrader/faa/lens.py; python -m pytest tests 2>&1 | tail -6; git stash -q; python -m pytest tests 2>&1 | tail -6; git stash pop"
}
```

```text
src/metagrader/faa/muse115.py:148: FileNotFoundError
=========================== short test summary info ============================
FAILED tests/test_expert_evidence.py::test_teach_backed_pairs_cover_the_seed
FAILED tests/test_learning_mode.py::test_selection_file_is_train_and_matched
FAILED tests/test_muse115.py::test_replay_hostnames_and_emails_are_hashed_like_the_fixtures
================== 3 failed, 203 passed, 12 skipped in 5.84s ===================
FAILED tests/test_muse115.py::test_replay_hostnames_and_emails_are_hashed_like_the_fixtures
FAILED tests/test_offline.py::test_scripted_episode_grounding_is_enforced - A...
FAILED tests/test_regressions.py::test_insufficient_may_omit_p_supported - As...
FAILED tests/test_regressions.py::test_length_capped_turns_force_a_submit - A...
FAILED tests/test_tool_interface.py::test_accepted_certificate_states_sent_and_stored_fields_without_changing_them
================= 15 failed, 191 passed, 12 skipped in 15.43s ==================
On branch master
Changes not staged for commit:
  (use "git add <file>..." to update what will be committed)
  (use "git restore <file>..." to discard changes in working directory)
	modified:   src/metagrader/faa/lens.py

no changes added to commit (use "git add" and/or "git commit -a")
Dropped refs/stash@{0} (ae11a48e69bdf3fed6be51e496cf9f1df3060343)
```

### Step 9

The three target tests now pass. The bug was in `solver_trace()` in `src/metagrader/faa/lens.py`: it built `subs` and `checks` but ended with `return None`. It now returns a dict with `candidate_diagnosis`, `controller`, `subagents` and `routing_checks`.

That one fix also cleared 11 other failures that the same `None` was causing. A full run now gives 203 passed and 3 failed, against 15 failed before the change.

The 3 remaining failures weren't in your list, and I didn't investigate them:
- `test_teach_backed_pairs_cover_the_seed`
- `test_selection_file_is_train_and_matched`
- `test_replay_hostnames_and_emails_are_hashed_like_the_fixtures`

The `muse115` one fails with a `FileNotFoundError`, so it probably needs data files that aren't in the repo.

### Final verifier output

```text
...................s..F..                                                [100%]
=================================== FAILURES ===================================
____________________ test_teach_backed_pairs_cover_the_seed ____________________

    def test_teach_backed_pairs_cover_the_seed():
        from metagrader.config import BRAIN_DIR
        from metagrader.eval.reflect import teach_backed_pairs
        seed = {frozenset(p) for p in parse_pairs((BRAIN_DIR / "equivalent_roots.md").read_text())}
>       assert seed <= teach_backed_pairs()
E       AssertionError: assert {frozenset({'..._COLLAPSED'})} <= frozenset()
E         
E         Extra items in the left set:
E         frozenset({'NSE_DATA_BOUND_LOCATOR', 'NSE_ELEMENT_ABSENT'})
E         frozenset({'NSE_ERROR_PAGE_RENDERED', 'NSE_PAGE_LOAD_TIMEOUT'})
E         frozenset({'NSE_FLOW_NOT_READY_AT_DRIFT', 'NSE_STILL_LOADING'})
E         frozenset({'NSE_SAME_PAGE_LOCATOR', 'NSE_STATE_COLLAPSED'})

tests/test_expert_evidence.py:448: AssertionError
=========================== short test summary info ============================
FAILED tests/test_expert_evidence.py::test_teach_backed_pairs_cover_the_seed
1 failed, 23 passed, 1 skipped in 0.33s

```

## metagrader-gen-d6518456__K28nosC

Evidence: /Users/manit_bohra/.opentrain/projects/opentrain-4d52ac27/tmp/teacher/ot-53ef5503/trials/metagrader-gen-d6518456__K28nosC

Model(s): claude-sonnet-5-5

### Step 2

Tool: Bash
```json
{
  "command": "python -m pytest tests/test_expert_evidence.py -x 2>&1 | tail -30; git ls-files | head -50"
}
```

```text
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

steps = [{'step_id': 1, 'action': 'Click Login', 'result': 'SUCCESS', 'screenshot_url': 'u/1'}, {'step_id': 2, 'action': 'Veri...': 3, 'action': 'Click Continue', 'result': 'SUCCESS'}, {'step_id': 4, 'action': 'Click Decimal', 'result': 'RUNNING'}]
failed_step_id = 4
files = {'u/1': '/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAIBAQEBAQIBAQECAgICAgQDAgICAgUEBAMEBgUGBgYFBgYGBwkIBgcJBwYGCAsICQoKCgoKBggLD...FFFABRRRQAUUUUAFFFFABRRRQAUUUUAFFFFABRRRQAUUUUAFFFFABRRRQAUUUUAFFFFABRRRQAUUUUAFFFFABRRRQAUUUUAFFFFABRRRQAUUUUAf/2Q=='}
where = None, s3 = []
live_data = '/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAIBAQEBAQIBAQECAgICAgQDAgICAgUEBAMEBgUGBgYFBgYGBwkIBgcJBwYGCAsICQoKCgoKBggLDAsKDAkKC...oAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooA/9k='
recorded_data = '/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAIBAQEBAQIBAQECAgICAgQDAgICAgUEBAMEBgUGBgYFBgYGBwkIBgcJBwYGCAsICQoKCgoKBggLDAsKDAkKC...CiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKAP/2Q=='
signature = None

    def build_timeline(steps: list[dict], failed_step_id, files: dict[str, str], where: list[dict],
                       s3: list[S3Frame], live_data: str | None = None, recorded_data: str | None = None,
                       signature: Callable[[FrameSource], np.ndarray | None] | None = None) -> Timeline:
        sig = signature or (lambda f: f.signature())
        tl = Timeline()
        recorded_present = bool(recorded_data)
        recorded_sig = sig(FrameSource("fixture", "", data=recorded_data)) if recorded_data else None
        ordinals = frame_ordinals(steps, failed_step_id)
        failing_index = ordinals[-1] if ordinals else None
    
        # ---- align production's WHERE refs to the logged steps (same rule as the faa-grpo builder)
>       frames = [f for f in where if f["ref"] >= 0]
                             ^^^^^
E       TypeError: 'NoneType' object is not iterable

src/metagrader/faa/timeline.py:297: TypeError
=========================== short test summary info ============================
FAILED tests/test_expert_evidence.py::test_timeline_merges_fixture_where_rows_and_dedupes_recorded
!!!!!!!!!!!!!!!!!!!!!!!!!! stopping after 1 failures !!!!!!!!!!!!!!!!!!!!!!!!!!!
========================= 1 failed, 1 passed in 0.36s ==========================
.gitignore
COSTS.md
CURSOR_GROK47_HANDOFF.md
EXPERIMENT_PLAN.md
ISSUES.md
PLAN.md
README.md
Trainfile
docs/learning-mode.md
docs/root-supervised-learning.md
faa_brain/abstention_rules.md
faa_brain/equivalent_roots.md
faa_brain/taxonomy.md
faa_brain/visual_traps.md
pyproject.toml
scripts/cost_ledger.py
scripts/pilot.sh
scripts/pilot_report.py
scripts/pilot_resume.sh
scripts/tool_wire_diagnostic.py
skills/faa-evolve/SKILL.md
skills/faa-investigate/SKILL.md
skills/faa-investigate/SKILL.root-derived-v0.md
skills/faa-learn/SKILL.md
skills/faa-recon/SKILL.md
splits/faa_v1.json
splits/metagrader_v2.json
splits/metagrader_v2_1.json
splits/metagrader_v2_1_changes.md
splits/metagrader_v2_1_coverage.md
splits/metagrader_v2_1_root_codes.md
splits/metagrader_v2_1_taxonomy.md
splits/metagrader_v2_coverage.md
splits/metagrader_v2_root_codes.md
splits/muse115_v1.json
src/metagrader/__init__.py
src/metagrader/cli.py
src/metagrader/config.py
src/metagrader/dataset/__init__.py
src/metagrader/dataset/__main__.py
src/metagrader/dataset/registry.py
src/metagrader/dataset/revision.py
src/metagrader/dataset/root_labels.py
src/metagrader/dataset/split_v2.py
src/metagrader/datasets.py
src/metagrader/env/__init__.py
src/metagrader/env/backends.py
src/metagrader/env/claude_code.py
src/metagrader/env/loop.py
src/metagrader/env/mcp_bridge.py
```

### Step 3

Tool: Bash
```json
{
  "command": "python -m pytest tests/test_expert_evidence.py 2>&1 | grep -E \"^(E |FAILED|src.*Error)\" | head -40; grep -n \"where\" src/metagrader/faa/timeline.py | head -40"
}
```

```text
E       TypeError: 'NoneType' object is not iterable
src/metagrader/faa/timeline.py:297: TypeError
E       TypeError: 'NoneType' object is not iterable
src/metagrader/faa/timeline.py:297: TypeError
E       TypeError: 'NoneType' object is not iterable
src/metagrader/faa/timeline.py:297: TypeError
E       TypeError: 'NoneType' object is not iterable
src/metagrader/faa/timeline.py:297: TypeError
E       TypeError: 'NoneType' object is not iterable
src/metagrader/faa/timeline.py:297: TypeError
E       TypeError: 'NoneType' object is not iterable
src/metagrader/faa/timeline.py:297: TypeError
E       TypeError: 'NoneType' object is not iterable
src/metagrader/faa/timeline.py:297: TypeError
E       TypeError: 'NoneType' object is not iterable
src/metagrader/faa/timeline.py:297: TypeError
E       TypeError: 'NoneType' object is not iterable
src/metagrader/faa/timeline.py:297: TypeError
E       AssertionError: assert {frozenset({'...AD_TIMEOUT'})} <= frozenset()
E         
E         Extra items in the left set:
E         frozenset({'NSE_SAME_PAGE_LOCATOR', 'NSE_STATE_COLLAPSED'})
E         frozenset({'NSE_DATA_BOUND_LOCATOR', 'NSE_ELEMENT_ABSENT'})
E         frozenset({'NSE_FLOW_NOT_READY_AT_DRIFT', 'NSE_STILL_LOADING'})
E         frozenset({'NSE_ERROR_PAGE_RENDERED', 'NSE_PAGE_LOAD_TIMEOUT'})
FAILED tests/test_expert_evidence.py::test_timeline_merges_fixture_where_rows_and_dedupes_recorded
FAILED tests/test_expert_evidence.py::test_unaligned_where_frames_are_left_out
FAILED tests/test_expert_evidence.py::test_s3_frames_pin_to_steps_fill_gaps_newest_first
FAILED tests/test_expert_evidence.py::test_s3_inconsistent_order_is_listed_unordered
FAILED tests/test_expert_evidence.py::test_case_card_hides_candidate_until_solver_trace
FAILED tests/test_expert_evidence.py::test_legacy_tools_point_to_the_new_ones
FAILED tests/test_expert_evidence.py::test_timeline_tool_rows_strips_and_frame_crops
FAILED tests/test_expert_evidence.py::test_observations_page_through_long_results
FAILED tests/test_expert_evidence.py::test_sandbox_has_no_overview_backdoor
FAILED tests/test_expert_evidence.py::test_teach_backed_pairs_cover_the_seed
203:def where_frames(calls: list[dict]) -> list[dict]:
286:def build_timeline(steps: list[dict], failed_step_id, files: dict[str, str], where: list[dict],
297:    frames = [f for f in where if f["ref"] >= 0]
314:    def where_live(f: dict) -> FrameSource | None:
318:    def where_recorded(f: dict) -> FrameSource | None:
325:    start = next((f for f in where if f["ref"] == -1), None)
327:        rows.append(TimelineRow("start_of_run", action="(start of the run)", live=where_live(start),
328:                                recorded=where_recorded(start), production_ref=-1))
332:                                    production_ref=f["ref"], live=where_live(f), recorded=where_recorded(f),
352:                row.live = where_live(f)
354:                rec = where_recorded(f)
```

### Step 4

Tool: Bash
```json
{
  "command": "grep -n \"build_timeline\" -r src tests | head; sed -n 195,225p src/metagrader/faa/timeline.py"
}
```

```text
src/metagrader/faa/timeline.py:286:def build_timeline(steps: list[dict], failed_step_id, files: dict[str, str], where: list[dict],
src/metagrader/faa/muse115.py:48:from .timeline import Timeline, build_timeline, s3_frames, where_frames
src/metagrader/faa/muse115.py:288:        return build_timeline(ctx.get("testSteps") or [], ctx.get("failedStepId"), files,
tests/test_expert_evidence.py:22:from metagrader.faa.timeline import S3Frame, build_timeline, frame_ordinals, where_frames
tests/test_expert_evidence.py:84:    tl = build_timeline(STEPS, 4, files, where_frames(_where()), [], live_data=_b64(_screen(4)),
tests/test_expert_evidence.py:106:    tl = build_timeline(STEPS, 4, {}, where_frames(bad), [], live_data=_b64(_screen(4)))
tests/test_expert_evidence.py:125:    tl = build_timeline(STEPS, 4, files, where_frames(_where()), s3, live_data=_b64(_screen(4)))
tests/test_expert_evidence.py:142:    tl = build_timeline(STEPS, 4, files, where_frames(_where()), s3, live_data=_b64(_screen(4)))
tests/test_expert_evidence.py:150:    tl = build_timeline(steps, 9, {}, [], s3, live_data=_b64(_screen(4)))
tests/test_expert_evidence.py:178:    tl = build_timeline(STEPS, 4, {"u/1": _b64(_screen(2))}, where_frames(_where()), [],


def _text(content) -> str:
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("text"))
    return "" if content is None else str(content)


def where_frames(calls: list[dict]) -> list[dict]:
    """[{ref, action, result, live: data|None, recorded: (kind, caption, data)|None}] from production's WHERE requests
    (flow.vision calls whose request shows 'ref N — LIVE (this run'). First occurrence of each ref wins."""
    frames: dict[int, dict] = {}
    for call in calls:
        msgs = call.get("messages") or []
        if not any("ref " in _text(m.get("content")) and "LIVE (this run" in _text(m.get("content")) for m in msgs):
            continue
        for m in msgs:
            content = m.get("content")
            if not isinstance(content, list):
                continue
            blocks = [b for b in content if isinstance(b, dict)]
            try:
                steps = json.loads(blocks[0]["text"])["steps"]
            except (KeyError, ValueError, IndexError, TypeError):
                continue
            for step in steps:
                try:
                    ref = int(step["ref"])
                except (KeyError, TypeError, ValueError):
                    continue
                frames.setdefault(ref, {"ref": ref, "action": step.get("action"), "result": step.get("result"),
```

### Step 5

Tool: Bash
```json
{
  "command": "sed -n 225,245p src/metagrader/faa/timeline.py"
}
```

```text
                frames.setdefault(ref, {"ref": ref, "action": step.get("action"), "result": step.get("result"),
                                        "live": None, "recorded": None})
            label = None
            for b in blocks[1:]:
                if b.get("type") == "text":
                    label = b.get("text") or ""
                elif b.get("type") in ("image_url", "image") and label:
                    url = b.get("image_url")
                    url = url.get("url") if isinstance(url, dict) else url
                    m2 = _WHERE_LABEL.match(label)
                    if m2 and str(url or "").startswith("data:image/"):
                        f = frames.setdefault(int(m2[1]), {"ref": int(m2[1]), "action": None, "result": None,
                                                           "live": None, "recorded": None})
                        if m2[2] == "LIVE":
                            f["live"] = f["live"] or url
                        elif f["recorded"] is None:
                            kind = ("next" if "capture of the next step" in label else
                                    "own" if "own capture of this step" in label else
                                    "passing" if "previous passing run" in label else "same")
                            f["recorded"] = (kind, label.split("—", 1)[-1].strip(), url)
                    label = None
```

### Step 6

Tool: Bash
```json
{
  "command": "sed -n 245,262p src/metagrader/faa/timeline.py"
}
```

```text
                    label = None
    return None


# --------------------------------------------------------------------------- S3

@dataclass
class S3Frame:
    path: Path
    checked_at: str | None


@functools.lru_cache(maxsize=4)
def _s3_check_times(csv_path: str) -> dict[tuple[str, str], str]:
    """(session_id[:8], file name) -> earliest time production saw the object with HTTP 200."""
    out: dict[tuple[str, str], str] = {}
    p = Path(csv_path)
    if not p.exists():
```

### Step 7

Found it: `where_frames` ends with `return None` instead of returning the frames.

Tool: Bash
```json
{
  "command": "sed -i '246s/.*/    return sorted(frames.values(), key=lambda f: f[\"ref\"])/' src/metagrader/faa/timeline.py; sed -n 244,247p src/metagrader/faa/timeline.py; python -m pytest tests/test_expert_evidence.py 2>&1 | tail -8"
}
```

```text
                            f["recorded"] = (kind, label.split("—", 1)[-1].strip(), url)
                    label = None
    return sorted(frames.values(), key=lambda f: f["ref"])

E         frozenset({'NSE_ERROR_PAGE_RENDERED', 'NSE_PAGE_LOAD_TIMEOUT'})
E         frozenset({'NSE_DATA_BOUND_LOCATOR', 'NSE_ELEMENT_ABSENT'})
E         frozenset({'NSE_FLOW_NOT_READY_AT_DRIFT', 'NSE_STILL_LOADING'})

tests/test_expert_evidence.py:448: AssertionError
=========================== short test summary info ============================
FAILED tests/test_expert_evidence.py::test_teach_backed_pairs_cover_the_seed
=================== 1 failed, 23 passed, 1 skipped in 0.34s ====================
```

### Step 8

I fixed the bug. All 8 target tests now pass.

`where_frames` in `src/metagrader/faa/timeline.py` finished with `return None` instead of returning the frames it had built. `build_timeline` then iterated over `None` and raised a `TypeError`. It now returns the frames sorted by `ref` (line 246). I chose the sorting; the old code never returned anything to copy it from.

In the full file run, 23 tests pass, 1 is skipped, and 1 fails: `test_teach_backed_pairs_cover_the_seed`. It wasn't on your list and it fails on a different assertion, a set of `NSE_*` root-code pairs that it expects to be covered. I didn't touch it, and I haven't checked whether it was already failing before my change.

### Final verifier output

```text
...................s..F..                                                [100%]
=================================== FAILURES ===================================
____________________ test_teach_backed_pairs_cover_the_seed ____________________

    def test_teach_backed_pairs_cover_the_seed():
        from metagrader.config import BRAIN_DIR
        from metagrader.eval.reflect import teach_backed_pairs
        seed = {frozenset(p) for p in parse_pairs((BRAIN_DIR / "equivalent_roots.md").read_text())}
>       assert seed <= teach_backed_pairs()
E       AssertionError: assert {frozenset({'..._COLLAPSED'})} <= frozenset()
E         
E         Extra items in the left set:
E         frozenset({'NSE_DATA_BOUND_LOCATOR', 'NSE_ELEMENT_ABSENT'})
E         frozenset({'NSE_ERROR_PAGE_RENDERED', 'NSE_PAGE_LOAD_TIMEOUT'})
E         frozenset({'NSE_FLOW_NOT_READY_AT_DRIFT', 'NSE_STILL_LOADING'})
E         frozenset({'NSE_SAME_PAGE_LOCATOR', 'NSE_STATE_COLLAPSED'})

tests/test_expert_evidence.py:448: AssertionError
=========================== short test summary info ============================
FAILED tests/test_expert_evidence.py::test_teach_backed_pairs_cover_the_seed
1 failed, 23 passed, 1 skipped in 0.34s

```

## metagrader-gen-c28f926d__Sy5XwN6

Evidence: /Users/manit_bohra/.opentrain/projects/opentrain-4d52ac27/tmp/teacher/ot-74ef8453/trials/metagrader-gen-c28f926d__Sy5XwN6

Model(s): claude-sonnet-5-5

### Step 2

Tool: Bash
```json
{
  "command": "cd /app; grep -n \"test_teach_backed_pairs_cover_the_seed\" -B5 -A30 tests/test_expert_evidence.py; git ls-files | head -50"
}
```

```text
439-    R.validate_and_apply({"file": "abstention_rules.md", "action": "append", "message": "m", "new_text":
440-                          "When the candidate claims an iframe, check the page structure for an iframe holding the "
441-                          "target; none there means the iframe claim is contradicted."}, brain)
442-
443-
444:def test_teach_backed_pairs_cover_the_seed():
445-    from metagrader.config import BRAIN_DIR
446-    from metagrader.eval.reflect import teach_backed_pairs
447-    seed = {frozenset(p) for p in parse_pairs((BRAIN_DIR / "equivalent_roots.md").read_text())}
448-    assert seed <= teach_backed_pairs()
449-
450-
451-def test_ratchet_cache_is_keyed_by_grader_and_val_slice(tmp_path, monkeypatch):
452-    from metagrader.env.backends import ScriptedBackend
453-    from metagrader.eval import ratchet as RT
454-    seen = []
455-    monkeypatch.setattr(RT, "OUT_DIR", tmp_path)
456-    monkeypatch.setattr(RT, "collect_rollouts", lambda *a, **k: [])
457-    monkeypatch.setattr(RT, "grade_rollouts", lambda rs, f, out, **k: seen.append(out.name))
458-    monkeypatch.setattr(RT, "score_files", lambda *a, **k: None)
459-    class Opus(ScriptedBackend):
460-        model = "claude-opus-5-5"
461-    RT._score_brain("abc", tmp_path, lambda: Opus([]), None, 1)
462-    RT._score_brain("abc", tmp_path, lambda: ScriptedBackend([]), None, 1, val_limit=8)
463-    assert seen[0] != seen[1] and "claude-opus-5-5" in seen[0] and "scripted-v8" in seen[1]
464-
465-
466-def test_balanced_subset_takes_both_kinds_and_is_fixed():
467-    from metagrader.eval.runner import balanced_subset
468-    rs = [_rollout(root="NSE_ELEMENT_ABSENT").model_copy(update={"rollout_id": f"c{i}:m", "case_id": f"c{i}"})
469-          for i in range(12)]
470-    labels = {r.rollout_id: RolloutLabel(rollout_id=r.rollout_id, provenance="direct",
471-                                         verdict="contradicted" if i < 3 else "supported") for i, r in enumerate(rs)}
472-    sub = balanced_subset(rs, 8, labels)
473-    kinds = [labels[r.rollout_id].verdict for r in sub]
474-    assert len(sub) == 8 and kinds.count("contradicted") == 3 and sub == balanced_subset(rs[::-1], 8, labels)
.gitignore
COSTS.md
CURSOR_GROK47_HANDOFF.md
EXPERIMENT_PLAN.md
ISSUES.md
PLAN.md
README.md
Trainfile
docs/learning-mode.md
docs/root-supervised-learning.md
faa_brain/abstention_rules.md
faa_brain/equivalent_roots.md
faa_brain/taxonomy.md
faa_brain/visual_traps.md
pyproject.toml
scripts/cost_ledger.py
scripts/pilot.sh
scripts/pilot_report.py
scripts/pilot_resume.sh
scripts/tool_wire_diagnostic.py
skills/faa-evolve/SKILL.md
skills/faa-investigate/SKILL.md
skills/faa-investigate/SKILL.root-derived-v0.md
skills/faa-learn/SKILL.md
skills/faa-recon/SKILL.md
splits/faa_v1.json
splits/metagrader_v2.json
splits/metagrader_v2_1.json
splits/metagrader_v2_1_changes.md
splits/metagrader_v2_1_coverage.md
splits/metagrader_v2_1_root_codes.md
splits/metagrader_v2_1_taxonomy.md
splits/metagrader_v2_coverage.md
splits/metagrader_v2_root_codes.md
splits/muse115_v1.json
src/metagrader/__init__.py
src/metagrader/cli.py
src/metagrader/config.py
src/metagrader/dataset/__init__.py
src/metagrader/dataset/__main__.py
src/metagrader/dataset/registry.py
src/metagrader/dataset/revision.py
src/metagrader/dataset/root_labels.py
src/metagrader/dataset/split_v2.py
src/metagrader/datasets.py
src/metagrader/env/__init__.py
src/metagrader/env/backends.py
src/metagrader/env/claude_code.py
src/metagrader/env/loop.py
src/metagrader/env/mcp_bridge.py
```

### Step 3

Tool: Bash
```json
{
  "command": "cd /app; grep -n \"def teach_backed_pairs\" -B5 -A40 src/metagrader/eval/reflect.py; grep -n \"def parse_pairs\" -A15 -r src tests | head -40; python -m pytest tests/test_expert_evidence.py -k teach_backed -x 2>&1 | tail -20"
}
```

```text
331-            rows.append({"edit": d["message"][len(tag):].strip(), "kept": d["accepted"], "outcome": d["reason"]})
332-    return rows
333-
334-
335-@functools.lru_cache(maxsize=1)
336:def teach_backed_pairs() -> frozenset[frozenset[str]]:
337-    """Code pairs an expert accepted together on ONE Teach session (muse115 and faa40 Teach; a dataset whose data
338-    is not mounted is skipped). Accepted on a session = the session's accepted roots, the roots of rollouts the
339-    expert marked supported, and each rollout label's acceptable roots (the same set the scorer uses). Only these
340-    pairs may enter equivalent_roots.md through reflect."""
341-    from itertools import combinations
342-    from ..datasets import AVAILABLE_MODELS, DATASETS, RoutingConnector, allowed_case_ids
343-    conn, out = RoutingConnector(), set()
344-    for ds in DATASETS:
345-        try:
346-            cases = allowed_case_ids(["teach"], ds)
347-        except (FileNotFoundError, OSError):
348-            continue
349-        for case in cases:
350-            try:
351-                sl = conn.session_label(case)
352-            except (FileNotFoundError, OSError, KeyError):
353-                continue
354-            groups = [set(sl.accepted_roots)]
355-            for model in AVAILABLE_MODELS[ds]:
356-                try:
357-                    r = conn.rollout(case, model)
358-                    lab = conn.rollout_label(r, sl)
359-                except Exception:   # a model with no rollout for this session
360-                    continue
361-                groups.append(set(lab.acceptable_roots and []))
362-                if lab.verdict == "supported" and r.root_cause:
363-                    groups[0].add(r.root_cause)
364-            for g in groups:
365-                out.update(frozenset(p) for p in combinations(sorted(g), 2))
366-    return frozenset(out)
367-
368-
369-def validate_and_apply(edit: dict, brain_dir: Path = BRAIN_DIR,
370-                       backed_pairs: frozenset[frozenset[str]] | None = None) -> Path:
371-    name = edit.get("file")
372-    if name not in BRAIN_FILES:
373-        raise ValueError(f"file must be one of {BRAIN_FILES}, got {name!r}")
374-    new = (edit.get("new_text") or "").strip()
375-    if not new or len(new) > MAX_NEW_CHARS:
376-        raise ValueError(f"new_text must be 1..{MAX_NEW_CHARS} chars (got {len(new)})")
src/metagrader/faa/equivalence.py:26:def parse_pairs(text: str) -> list[tuple[str, str]]:
src/metagrader/faa/equivalence.py-27-    """Every `- A = B` line; raises on an unknown code so a bad brain edit cannot silently widen 'supported'."""
src/metagrader/faa/equivalence.py-28-    pairs = []
src/metagrader/faa/equivalence.py-29-    for line in text.splitlines():
src/metagrader/faa/equivalence.py-30-        m = _PAIR_RE.match(line)
src/metagrader/faa/equivalence.py-31-        if not m:
src/metagrader/faa/equivalence.py-32-            continue
src/metagrader/faa/equivalence.py-33-        a, b = m.groups()
src/metagrader/faa/equivalence.py-34-        bad = [c for c in (a, b) if c not in ROOT_CAUSES]
src/metagrader/faa/equivalence.py-35-        if bad:
src/metagrader/faa/equivalence.py-36-            raise ValueError(f"{EQUIVALENCE_FILE}: unknown root cause(s) {bad} in line {line.strip()!r}")
src/metagrader/faa/equivalence.py-37-        if a == b:
src/metagrader/faa/equivalence.py-38-            raise ValueError(f"{EQUIVALENCE_FILE}: a code cannot be paired with itself ({line.strip()!r})")
src/metagrader/faa/equivalence.py-39-        pairs.append((a, b))
src/metagrader/faa/equivalence.py-40-    return pairs
src/metagrader/faa/equivalence.py-41-
____________________ test_teach_backed_pairs_cover_the_seed ____________________

    def test_teach_backed_pairs_cover_the_seed():
        from metagrader.config import BRAIN_DIR
        from metagrader.eval.reflect import teach_backed_pairs
        seed = {frozenset(p) for p in parse_pairs((BRAIN_DIR / "equivalent_roots.md").read_text())}
>       assert seed <= teach_backed_pairs()
E       AssertionError: assert {frozenset({'..._COLLAPSED'})} <= frozenset()
E         
E         Extra items in the left set:
E         frozenset({'NSE_ERROR_PAGE_RENDERED', 'NSE_PAGE_LOAD_TIMEOUT'})
E         frozenset({'NSE_DATA_BOUND_LOCATOR', 'NSE_ELEMENT_ABSENT'})
E         frozenset({'NSE_FLOW_NOT_READY_AT_DRIFT', 'NSE_STILL_LOADING'})
E         frozenset({'NSE_SAME_PAGE_LOCATOR', 'NSE_STATE_COLLAPSED'})

tests/test_expert_evidence.py:448: AssertionError
=========================== short test summary info ============================
FAILED tests/test_expert_evidence.py::test_teach_backed_pairs_cover_the_seed
!!!!!!!!!!!!!!!!!!!!!!!!!! stopping after 1 failures !!!!!!!!!!!!!!!!!!!!!!!!!!!
======================= 1 failed, 24 deselected in 0.56s =======================
```

### Step 4

The line `set(lab.acceptable_roots and [])` always yields an empty set.

Tool: Bash
```json
{
  "command": "cd /app; sed -i 's/set(lab.acceptable_roots and \\[\\])/set(lab.acceptable_roots)/' src/metagrader/eval/reflect.py; python -m pytest tests/test_expert_evidence.py 2>&1 | tail -5"
}
```

```text
tests/test_expert_evidence.py:448: AssertionError
=========================== short test summary info ============================
FAILED tests/test_expert_evidence.py::test_teach_backed_pairs_cover_the_seed
=================== 1 failed, 23 passed, 1 skipped in 0.39s ====================
```

### Step 5

Tool: Bash
```json
{
  "command": "cd /app; python -m pytest tests/test_expert_evidence.py -k teach_backed 2>&1 | grep -E \"Error|Extra|frozenset\" | head; grep -n \"def allowed_case_ids\" -A25 src/metagrader/datasets.py; grep -n \"DATASETS\\b\\|AVAILABLE_MODELS\" src/metagrader/datasets.py | head"
}
```

```text
        seed = {frozenset(p) for p in parse_pairs((BRAIN_DIR / "equivalent_roots.md").read_text())}
E       AssertionError: assert {frozenset({'...AD_TIMEOUT'})} <= frozenset()
E         Extra items in the left set:
E         frozenset({'NSE_FLOW_NOT_READY_AT_DRIFT', 'NSE_STILL_LOADING'})
E         frozenset({'NSE_SAME_PAGE_LOCATOR', 'NSE_STATE_COLLAPSED'})
E         frozenset({'NSE_DATA_BOUND_LOCATOR', 'NSE_ELEMENT_ABSENT'})
E         frozenset({'NSE_ERROR_PAGE_RENDERED', 'NSE_PAGE_LOAD_TIMEOUT'})
tests/test_expert_evidence.py:448: AssertionError
78:def allowed_case_ids(splits: Iterable[str], dataset: str = DEFAULT_DATASET) -> list[str]:
79-    from .config import blind_unsealed
80-    from .eval.splits import load_locked_split
81-    splits = tuple(splits)
82-    if "blind" in splits and not blind_unsealed():
83-        raise PermissionError("Blind split is sealed. Set MG_UNSEAL_BLIND=1 only at a milestone gate.")
84-    table = load_locked_split(dataset=dataset)
85-    return sorted(c for s in splits for c in table[s])
86-
87-
88-def check_models(dataset: str, models: Iterable[str]) -> list[str]:
89-    models = list(models)
90-    bad = [m for m in models if m not in AVAILABLE_MODELS[dataset]]
91-    if bad:
92-        raise ValueError(f"{dataset} has no rollouts for {bad}; available: {AVAILABLE_MODELS[dataset]}")
93-    return models
94-
95-
96-# --------------------------------------------------------------------------- --grok-extra
97-
98-def grok_extra_cap(teach_episodes: int) -> int:
99-    return math.floor(GROK_EXTRA_MAX_FRACTION * teach_episodes)
100-
101-
102-def check_grok_extra(k: int, split: str, teach_episodes: int) -> None:
103-    """Grok from faa40 is a small, capped supplement to muse115 Teach only."""
16:DATASETS = ("muse115", "faa40")
19:AVAILABLE_MODELS = {"muse115": (MUSE115_MODEL,), "faa40": MODELS}
35:    raise ValueError(f"unknown dataset {dataset!r}; use one of {DATASETS}")
90:    bad = [m for m in models if m not in AVAILABLE_MODELS[dataset]]
92:        raise ValueError(f"{dataset} has no rollouts for {bad}; available: {AVAILABLE_MODELS[dataset]}")
```

### Step 6

Tool: Bash
```json
{
  "command": "cd /app; python - <<'E'\nfrom metagrader.datasets import *\nfor ds in DATASETS:\n    try:\n        c=allowed_case_ids([\"teach\"],ds); print(ds,len(c))\n        conn=RoutingConnector(); print(conn.session_label(c[0]))\n    except Exception as e: import traceback; traceback.print_exc()\nE"
}
```

```text
Traceback (most recent call last):
  File "<stdin>", line 5, in <module>
  File "/app/src/metagrader/datasets.py", line 72, in session_label
    return self._c(case_id).session_label(case_id)
           ^^^^^^^^^^^^^^^^
  File "/app/src/metagrader/datasets.py", line 43, in _c
    return connector_for(dataset_of(case_id))
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/app/src/metagrader/datasets.py", line 31, in connector_for
    return Muse115Connector()
           ^^^^^^^^^^^^^^^^^^
  File "/app/src/metagrader/faa/muse115.py", line 148, in __init__
    raise FileNotFoundError(f"muse115 data not found: {missing}. Set MG_MUSE_DATA_ROOT (faa-grpo data dir) "
FileNotFoundError: muse115 data not found: ['/root/Desktop/projects/faa-grpo/data/tasks_muse115.jsonl', '/root/Desktop/projects/faa-grpo/data/replay_muse115.jsonl', '/root/Desktop/projects/faa-grpo/data/tasks_manifest.json', '/root/Desktop/projects/bandr-platform/.context/muse-labels/muse-expert-labels-115.jsonl']. Set MG_MUSE_DATA_ROOT (faa-grpo data dir) and MG_MUSE_LABELS (muse-expert-labels-115.jsonl).
Traceback (most recent call last):
  File "<stdin>", line 5, in <module>
  File "/app/src/metagrader/datasets.py", line 72, in session_label
    return self._c(case_id).session_label(case_id)
           ^^^^^^^^^^^^^^^^
  File "/app/src/metagrader/datasets.py", line 43, in _c
    return connector_for(dataset_of(case_id))
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/app/src/metagrader/datasets.py", line 34, in connector_for
    return FrozenBundleConnector()
           ^^^^^^^^^^^^^^^^^^^^^^^
  File "/app/src/metagrader/faa/connector.py", line 160, in __init__
    self.root = Path(root) if root else data_root()
                                        ^^^^^^^^^^^
  File "/app/src/metagrader/config.py", line 21, in data_root
    raise FileNotFoundError(
FileNotFoundError: FAA evaluation data not found at /root/.t3/scratch/2026-11-19-bro-u-have-all-the-b9563052/evaluation. Set MG_DATA_ROOT to the evaluation directory.
muse115 43
faa40 16
```

### Step 7

Tool: Bash
```json
{
  "command": "cd /app; sed -n 1,40p src/metagrader/config.py; env | grep MG_; find / -name \"tasks_muse115.jsonl\" -o -name \"muse-expert-labels*\" 2>/dev/null | head; git status --short"
}
```

```text
"""Paths and run-time settings. Raw FAA data is never copied into the repo; it is read in place."""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = Path.home() / ".t3/scratch/2026-11-19-bro-u-have-all-the-b9563052/evaluation"
DEFAULT_GOLD_EVAL = Path.home() / "Desktop/projects/faa-rl-env-testsigma/gold_eval"

BRAIN_DIR = REPO_ROOT / "faa_brain"
SKILLS_DIR = REPO_ROOT / "skills"
SPLIT_FILE = REPO_ROOT / "splits" / "faa_v1.json"          # faa40 (the 40 frozen review sessions)
MUSE_SPLIT_FILE = REPO_ROOT / "splits" / "muse115_v1.json"  # muse115 (expert-labelled production Muse sessions)
OUT_DIR = Path(os.environ.get("MG_OUT_DIR", REPO_ROOT / "out"))


def data_root() -> Path:
    root = Path(os.environ.get("MG_DATA_ROOT", DEFAULT_DATA_ROOT)).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(
            f"FAA evaluation data not found at {root}. Set MG_DATA_ROOT to the evaluation directory.")
    return root


# muse115: the faa-grpo task build (tasks / replay / manifest) and the raw expert labels. Read in place, never written.
DEFAULT_MUSE_DATA_ROOT = Path.home() / "Desktop/projects/faa-grpo/data"
DEFAULT_MUSE_LABELS = Path.home() / "Desktop/projects/bandr-platform/.context/muse-labels/muse-expert-labels-115.jsonl"


def muse_paths() -> dict[str, Path]:
    """MG_MUSE_DATA_ROOT: directory holding tasks_muse115.jsonl, replay_muse115.jsonl and tasks_manifest.json.
    MG_MUSE_LABELS: the raw expert label file (only faa_verdict / faa_root_cause are read from it for rollouts)."""
    root = Path(os.environ.get("MG_MUSE_DATA_ROOT", DEFAULT_MUSE_DATA_ROOT)).expanduser()
    labels = Path(os.environ.get("MG_MUSE_LABELS", DEFAULT_MUSE_LABELS)).expanduser()
    return {"tasks": root / "tasks_muse115.jsonl", "replay": root / "replay_muse115.jsonl",
            "manifest": root / "tasks_manifest.json", "labels": labels}


DEFAULT_MUSE_EVIDENCE = Path.home() / "Desktop/projects/bandr-platform/.context/muse-labels/faa-evidence"
 M src/metagrader/eval/reflect.py
```

### Step 8

Tool: Bash
```json
{
  "command": "cd /app; ls tests; cat tests/conftest.py 2>/dev/null | head -50; git diff; grep -n \"teach_backed_pairs\" -r src tests | head"
}
```

```text
__pycache__
fixtures
test_backend_fixes.py
test_claude_code.py
test_connector_data.py
test_dataset_v2.py
test_dataset_v2_1.py
test_expert_evidence.py
test_grading_policy.py
test_learning_mode.py
test_litellm.py
test_muse115.py
test_offline.py
test_reflect.py
test_regressions.py
test_root_learning.py
test_spend.py
test_tool_interface.py
diff --git a/src/metagrader/eval/reflect.py b/src/metagrader/eval/reflect.py
index 45262e6..2f4058a 100644
--- a/src/metagrader/eval/reflect.py
+++ b/src/metagrader/eval/reflect.py
@@ -358,7 +358,7 @@ def teach_backed_pairs() -> frozenset[frozenset[str]]:
                     lab = conn.rollout_label(r, sl)
                 except Exception:   # a model with no rollout for this session
                     continue
-                groups.append(set(lab.acceptable_roots and []))
+                groups.append(set(lab.acceptable_roots))
                 if lab.verdict == "supported" and r.root_cause:
                     groups[0].add(r.root_cause)
             for g in groups:
src/metagrader/eval/reflect.py:336:def teach_backed_pairs() -> frozenset[frozenset[str]]:
src/metagrader/eval/reflect.py:399:        backed = teach_backed_pairs() if backed_pairs is None else backed_pairs
tests/test_expert_evidence.py:444:def test_teach_backed_pairs_cover_the_seed():
tests/test_expert_evidence.py:446:    from metagrader.eval.reflect import teach_backed_pairs
tests/test_expert_evidence.py:448:    assert seed <= teach_backed_pairs()
```

### Step 9

Tool: Bash
```json
{
  "command": "cd /app; ls -R tests/fixtures | head -20; grep -rn \"MG_DATA_ROOT\\|MG_MUSE\" tests | head; sed -n 20,75p src/metagrader/datasets.py"
}
```

```text
tests/fixtures:
fake_claude.py
tests/test_connector_data.py:1:"""Integration checks against the real FAA evaluation data. Skipped unless MG_DATA_ROOT (or the default path) exists."""
tests/test_muse115.py:3:Real-data tests skip unless the faa-grpo data (MG_MUSE_DATA_ROOT) and the expert labels (MG_MUSE_LABELS) exist.
GROK_EXTRA_MAX_FRACTION = 0.15   # --grok-extra: at most this share of the Teach episode count


def dataset_of(case_or_rollout_id: str) -> str:
    return "muse115" if case_or_rollout_id.split(":")[0].startswith("muse-") else "faa40"


@functools.lru_cache(maxsize=None)
def connector_for(dataset: str):
    if dataset == "muse115":
        from .faa.muse115 import Muse115Connector
        return Muse115Connector()
    if dataset == "faa40":
        from .faa.connector import FrozenBundleConnector
        return FrozenBundleConnector()
    raise ValueError(f"unknown dataset {dataset!r}; use one of {DATASETS}")


class RoutingConnector:
    """The connector interface the runner / lens use, dispatching each case id to its dataset's connector.
    Underlying connectors are created on first use, so faa40 data need not be mounted for muse115-only runs."""

    def _c(self, case_id: str):
        return connector_for(dataset_of(case_id))

    def session(self, case_id: str) -> Session:
        return self._c(case_id).session(case_id)

    def images(self, case_id: str) -> dict:
        return self._c(case_id).images(case_id)

    def page_structures(self, case_id: str) -> dict[str, str]:
        c = self._c(case_id)
        return c.page_structures(case_id) if hasattr(c, "page_structures") else {}

    def timeline(self, case_id: str):
        """Grader-only step timeline (muse115); faa40 bundles hold no step frames, so an empty one."""
        c = self._c(case_id)
        if hasattr(c, "timeline"):
            return c.timeline(case_id)
        from .faa.timeline import Timeline
        return Timeline()

    def rollout(self, case_id: str, model: str) -> Rollout:
        return self._c(case_id).rollout(case_id, model)

    def rollouts(self, case_ids: Iterable[str], models: Iterable[str] | None = None) -> Iterator[Rollout]:
        for case_id in case_ids:
            for model in models or DEFAULT_MODELS[dataset_of(case_id)]:
                yield self.rollout(case_id, model)

    def session_label(self, case_id: str) -> SessionLabel:
        return self._c(case_id).session_label(case_id)

    def rollout_label(self, rollout: Rollout, session_label: SessionLabel | None = None) -> RolloutLabel:
        return self._c(rollout.case_id).rollout_label(rollout, session_label)
```

### Step 10

I fixed a real bug, but `test_teach_backed_pairs_cover_the_seed` still fails here. It needs data that isn't in this environment.

**The bug:** in `teach_backed_pairs()` (`src/metagrader/eval/reflect.py:361`), the line `groups.append(set(lab.acceptable_roots and []))` always added an empty set. The `and []` threw away every rollout label's acceptable roots. Pairs from labels were never counted, which contradicts the docstring ("each rollout label's acceptable roots"). I changed it to `set(lab.acceptable_roots)`.

**Why the test still fails:** the test reads the real muse115 and faa40 expert data. None of it exists on this machine. The default paths (`~/Desktop/projects/faa-grpo/data/...`, `~/.t3/scratch/.../evaluation`) are missing, and no `MG_DATA_ROOT` or `MG_MUSE_*` variables are set. `teach_backed_pairs()` skips any dataset it can't load, so it returns an empty set, and the four seed pairs in `equivalent_roots.md` can't be a subset of it.

I haven't confirmed that the one-line fix makes the test pass, because that needs the real data. To check it, set `MG_DATA_ROOT`, `MG_MUSE_DATA_ROOT` and `MG_MUSE_LABELS` to the real data and rerun the test. The other 23 tests in `tests/test_expert_evidence.py` still pass, and I haven't committed anything.

### Final verifier output

```text
...................s..F..                                                [100%]
=================================== FAILURES ===================================
____________________ test_teach_backed_pairs_cover_the_seed ____________________

    def test_teach_backed_pairs_cover_the_seed():
        from metagrader.config import BRAIN_DIR
        from metagrader.eval.reflect import teach_backed_pairs
        seed = {frozenset(p) for p in parse_pairs((BRAIN_DIR / "equivalent_roots.md").read_text())}
>       assert seed <= teach_backed_pairs()
E       AssertionError: assert {frozenset({'..._COLLAPSED'})} <= frozenset()
E         
E         Extra items in the left set:
E         frozenset({'NSE_ERROR_PAGE_RENDERED', 'NSE_PAGE_LOAD_TIMEOUT'})
E         frozenset({'NSE_DATA_BOUND_LOCATOR', 'NSE_ELEMENT_ABSENT'})
E         frozenset({'NSE_FLOW_NOT_READY_AT_DRIFT', 'NSE_STILL_LOADING'})
E         frozenset({'NSE_SAME_PAGE_LOCATOR', 'NSE_STATE_COLLAPSED'})

tests/test_expert_evidence.py:448: AssertionError
=========================== short test summary info ============================
FAILED tests/test_expert_evidence.py::test_teach_backed_pairs_cover_the_seed
1 failed, 23 passed, 1 skipped in 0.33s

```

## metagrader-gen-b479ef0d__4UWr9oo

Evidence: /Users/manit_bohra/.opentrain/projects/opentrain-4d52ac27/tmp/teacher/ot-a9703348/trials/metagrader-gen-b479ef0d__4UWr9oo

Model(s): claude-sonnet-5-5

### Step 2

Tool: Bash
```json
{
  "command": "grep -n \"equivalence\\|teach_backed\" -B3 -A30 tests/test_expert_evidence.py | head -150; git ls-files | head -50"
}
```

```text
16-from metagrader.env.loop import run_episode
17-from metagrader.env.tools import FAAGradingEnv, root_problems
18-from metagrader.eval.metrics import compute_metrics, wilson
19:from metagrader.faa.equivalence import derived_verdict, grader_roots, parse_pairs, same_answer
20-from metagrader.faa.policy import POLICY_LEGACY
21-from metagrader.faa.saboteur import sabotage
22-from metagrader.faa.timeline import S3Frame, build_timeline, frame_ordinals, where_frames
23-from metagrader.schemas import (CaptureManifest, FAAVerdictCertificate, Observation, RoutingCheck, Rollout,
24-                                RolloutLabel, Session, SubagentAudit, SubagentRun)
25-
26-PAIRS = [("NSE_SAME_PAGE_LOCATOR", "NSE_STATE_COLLAPSED")]
27-
28-
29-# --------------------------------------------------------------------------- synthetic screens
30-
31-def _screen(seed: int, size=(320, 200)) -> Image.Image:
32-    """A distinct, textured screen per seed (distinct enough for the 32x32 correlation)."""
33-    img = Image.new("RGB", size, "white")
34-    d = ImageDraw.Draw(img)
35-    for i in range(6):
36-        x = (seed * 37 + i * 53) % (size[0] - 40)
37-        y = (seed * 23 + i * 29) % (size[1] - 30)
38-        d.rectangle((x, y, x + 30 + seed % 7, y + 20), fill=(seed * 40 % 255, i * 40 % 255, 120))
39-    return img
40-
41-
42-def _b64(img: Image.Image) -> str:
43-    buf = io.BytesIO()
44-    img.save(buf, format="JPEG", quality=95)
45-    return base64.b64encode(buf.getvalue()).decode()
46-
47-
48-def _uri(img: Image.Image) -> str:
49-    return "data:image/jpeg;base64," + _b64(img)
--
290-    assert ep.certificate.reward <= 0.10 and ep.turns == 3
291-
292-
293:# --------------------------------------------------------------------------- equivalence file
294-
295:def test_equivalence_file_parses_and_refuses_bad_codes(tmp_path):
296-    assert parse_pairs("text\n- NSE_SAME_PAGE_LOCATOR = NSE_STATE_COLLAPSED\n") == PAIRS
297-    assert same_answer("NSE_STATE_COLLAPSED", "NSE_SAME_PAGE_LOCATOR", PAIRS)
298-    with pytest.raises(ValueError):
299-        parse_pairs("- NSE_SAME_PAGE_LOCATOR = NSE_NOT_A_CODE")
300-    from metagrader.eval import reflect as R
301-    brain = tmp_path / "brain"
302-    brain.mkdir()
303-    for n in R.BRAIN_FILES:
304-        (brain / n).write_text(f"# {n}\n")
305-    with pytest.raises(ValueError):
306-        R.validate_and_apply({"file": "equivalent_roots.md", "action": "append", "new_text": "- NSE_X = NSE_Y",
307-                              "message": "m"}, brain)
308-    backed = frozenset({frozenset(("NSE_STILL_LOADING", "NSE_RENDER_STUCK"))})
309-    with pytest.raises(ValueError, match="expert"):          # not backed by a Teach label
310-        R.validate_and_apply({"file": "equivalent_roots.md", "action": "append",
311-                              "new_text": "- NSE_PREREQUISITE = NSE_SESSION_EXPIRED", "message": "m"}, brain, backed)
312-    R.validate_and_apply({"file": "equivalent_roots.md", "action": "append",
313-                          "new_text": "- NSE_STILL_LOADING = NSE_RENDER_STUCK", "message": "m"}, brain, backed)
314-    assert ("NSE_STILL_LOADING", "NSE_RENDER_STUCK") in parse_pairs((brain / "equivalent_roots.md").read_text())
315-
316-
317:def test_repo_equivalence_seed_is_valid():
318-    from metagrader.config import BRAIN_DIR
319-    assert len(parse_pairs((BRAIN_DIR / "equivalent_roots.md").read_text())) >= 3
320-
321-
322-# --------------------------------------------------------------------------- scorecard
323-
324-def test_scorecard_counts_catch_root_hits_and_keeps():
325-    lab = lambda rid, v, roots: RolloutLabel(rollout_id=rid, verdict=v, provenance="direct", acceptable_roots=roots)
326-    rows = [
327-        (_cert("contradicted", ["NSE_SAME_PAGE_LOCATOR"]), lab("a", "contradicted", ["NSE_STATE_COLLAPSED"]), "X"),
328-        (_cert("supported", ["NSE_ELEMENT_ABSENT"]), lab("b", "contradicted", ["NSE_SESSION_INTERSTITIAL"]), "Y"),
329-        (_cert("supported", ["NSE_ELEMENT_ABSENT"]), lab("c", "supported", ["NSE_ELEMENT_ABSENT"]), "Z"),
330-        (FAAVerdictCertificate(verdict="supported", p_supported=0.9, capture_sufficiency="missing_runtime_telemetry"),
331-         lab("d", "supported", ["NSE_STILL_LOADING"]), "NSE_STILL_LOADING"),           # legacy cert: implied root
332-        (_cert("contradicted", ["NSE_PREREQUISITE"]), lab("e", "supported", ["NSE_DATA_EMPTY"]), "Q"),
333-    ]
334-    m = compute_metrics(rows, pairs=PAIRS)
335-    assert (m.wrong_caught, m.contradicted_graded, m.false_passes) == (1, 2, 1)
336-    assert (m.top1_root_hits, m.root_eval_total) == (3, 5)        # a (equivalent), c, d
337-    assert (m.wrong_only_root_hits, m.wrong_only_root_total) == (1, 2)
338-    assert (m.right_kept, m.right_graded) == (2, 3)
339-    card = m.scorecard()
340-    assert card["1_wrong_root_catch"]["leaked"] == 1 and card["3_right_root_keep"]["ci95"]
341-    assert wilson(0, 0) is None and wilson(5, 5)[1] == 1.0 and wilson(5, 5)[0] < 1.0
342-
343-
344-# --------------------------------------------------------------------------- planted faults
345-
346-def test_muse115_planted_faults_and_equivalent_skip():
347-    s = _session(frames=3)
--
441-                          "target; none there means the iframe claim is contradicted."}, brain)
442-
443-
444:def test_teach_backed_pairs_cover_the_seed():
445-    from metagrader.config import BRAIN_DIR
446:    from metagrader.eval.reflect import teach_backed_pairs
447-    seed = {frozenset(p) for p in parse_pairs((BRAIN_DIR / "equivalent_roots.md").read_text())}
448:    assert seed <= teach_backed_pairs()
449-
450-
451-def test_ratchet_cache_is_keyed_by_grader_and_val_slice(tmp_path, monkeypatch):
452-    from metagrader.env.backends import ScriptedBackend
453-    from metagrader.eval import ratchet as RT
454-    seen = []
455-    monkeypatch.setattr(RT, "OUT_DIR", tmp_path)
456-    monkeypatch.setattr(RT, "collect_rollouts", lambda *a, **k: [])
457-    monkeypatch.setattr(RT, "grade_rollouts", lambda rs, f, out, **k: seen.append(out.name))
458-    monkeypatch.setattr(RT, "score_files", lambda *a, **k: None)
459-    class Opus(ScriptedBackend):
460-        model = "claude-opus-5-5"
461-    RT._score_brain("abc", tmp_path, lambda: Opus([]), None, 1)
462-    RT._score_brain("abc", tmp_path, lambda: ScriptedBackend([]), None, 1, val_limit=8)
463-    assert seen[0] != seen[1] and "claude-opus-5-5" in seen[0] and "scripted-v8" in seen[1]
464-
465-
466-def test_balanced_subset_takes_both_kinds_and_is_fixed():
467-    from metagrader.eval.runner import balanced_subset
468-    rs = [_rollout(root="NSE_ELEMENT_ABSENT").model_copy(update={"rollout_id": f"c{i}:m", "case_id": f"c{i}"})
469-          for i in range(12)]
470-    labels = {r.rollout_id: RolloutLabel(rollout_id=r.rollout_id, provenance="direct",
471-                                         verdict="contradicted" if i < 3 else "supported") for i, r in enumerate(rs)}
472-    sub = balanced_subset(rs, 8, labels)
473-    kinds = [labels[r.rollout_id].verdict for r in sub]
474-    assert len(sub) == 8 and kinds.count("contradicted") == 3 and sub == balanced_subset(rs[::-1], 8, labels)
.gitignore
COSTS.md
CURSOR_GROK47_HANDOFF.md
EXPERIMENT_PLAN.md
ISSUES.md
PLAN.md
README.md
Trainfile
docs/learning-mode.md
docs/root-supervised-learning.md
faa_brain/abstention_rules.md
faa_brain/equivalent_roots.md
faa_brain/taxonomy.md
faa_brain/visual_traps.md
pyproject.toml
scripts/cost_ledger.py
scripts/pilot.sh
scripts/pilot_report.py
scripts/pilot_resume.sh
scripts/tool_wire_diagnostic.py
skills/faa-evolve/SKILL.md
skills/faa-investigate/SKILL.md
skills/faa-investigate/SKILL.root-derived-v0.md
skills/faa-learn/SKILL.md
skills/faa-recon/SKILL.md
splits/faa_v1.json
splits/metagrader_v2.json
splits/metagrader_v2_1.json
splits/metagrader_v2_1_changes.md
splits/metagrader_v2_1_coverage.md
splits/metagrader_v2_1_root_codes.md
splits/metagrader_v2_1_taxonomy.md
splits/metagrader_v2_coverage.md
splits/metagrader_v2_root_codes.md
splits/muse115_v1.json
src/metagrader/__init__.py
src/metagrader/cli.py
src/metagrader/config.py
src/metagrader/dataset/__init__.py
src/metagrader/dataset/__main__.py
src/metagrader/dataset/registry.py
src/metagrader/dataset/revision.py
src/metagrader/dataset/root_labels.py
src/metagrader/dataset/split_v2.py
src/metagrader/datasets.py
src/metagrader/env/__init__.py
src/metagrader/env/backends.py
src/metagrader/env/claude_code.py
src/metagrader/env/loop.py
src/metagrader/env/mcp_bridge.py
```

### Step 3

Tool: Bash
```json
{
  "command": "cat src/metagrader/faa/equivalence.py; cat faa_brain/equivalent_roots.md; grep -n \"teach_backed_pairs\" -B3 -A30 src/metagrader/eval/reflect.py | head -120; python -m pytest tests/test_expert_evidence.py -k \"equivalence_file or teach_backed\" 2>&1 | tail -30"
}
```

```text
"""Equivalent root causes.

`same_answer` is the only reading of faa_brain/equivalent_roots.md. Under root-derived-v0, `derived_verdict`
forces the candidate verdict from the first established root. Under evidence-v1 that function is not the
verdict: a different code does not force contradicted. Root-identification metrics do not read this file
unless the caller passes pairs, so a brain edit cannot widen the expert answer key.

A second established root never becomes a pass for a wrong candidate. Under root-derived-v0 only the first
root is compared. Under evidence-v1 two non-equivalent roots are unresolved (insufficient), not a rubber stamp.

Equivalent pairs live in faa_brain/equivalent_roots.md (`- CODE_A = CODE_B`), seeded from Teach labels where an
expert accepted both codes on one session, and extended only through the ratchet.
"""
from __future__ import annotations

import re
from pathlib import Path

from ..config import BRAIN_DIR
from ..schemas import ROOT_CAUSES, FAAVerdictCertificate

EQUIVALENCE_FILE = "equivalent_roots.md"
_PAIR_RE = re.compile(r"^\s*-\s*([A-Z0-9_]+)\s*=\s*([A-Z0-9_]+)\s*(?:\(.*\))?\s*$")


def parse_pairs(text: str) -> list[tuple[str, str]]:
    """Every `- A = B` line; raises on an unknown code so a bad brain edit cannot silently widen 'supported'."""
    pairs = []
    for line in text.splitlines():
        m = _PAIR_RE.match(line)
        if not m:
            continue
        a, b = m.groups()
        bad = [c for c in (a, b) if c not in ROOT_CAUSES]
        if bad:
            raise ValueError(f"{EQUIVALENCE_FILE}: unknown root cause(s) {bad} in line {line.strip()!r}")
        if a == b:
            raise ValueError(f"{EQUIVALENCE_FILE}: a code cannot be paired with itself ({line.strip()!r})")
        pairs.append((a, b))
    return pairs


def load_pairs(brain_dir: Path | None = None) -> list[tuple[str, str]]:
    path = (brain_dir or BRAIN_DIR) / EQUIVALENCE_FILE
    return parse_pairs(path.read_text()) if path.exists() else []


def equivalents(root: str | None, pairs: list[tuple[str, str]]) -> set[str]:
    """Codes accepted as the same answer as `root` (direct pairs only: equivalence is not chained)."""
    if root is None:
        return set()
    return {b for a, b in pairs if a == root} | {a for a, b in pairs if b == root}


def same_answer(a: str | None, b: str | None, pairs: list[tuple[str, str]]) -> bool:
    return a is not None and b is not None and (a == b or b in equivalents(a, pairs))


def derived_verdict(established: list[str], candidate_root: str | None,
                    pairs: list[tuple[str, str]]) -> str | None:
    """supported / contradicted from the grader's established roots; None when there are none (insufficient)."""
    if not established:
        return None
    return "supported" if same_answer(established[0], candidate_root, pairs) else "contradicted"


def grader_roots(cert: FAAVerdictCertificate, candidate_root: str | None) -> list[str]:
    """The roots a certificate establishes. Certificates from before established_root_causes existed: a
    contradicted one established its corrected_root_cause (if any), a supported one the candidate's root."""
    if cert.established_root_causes:
        return list(cert.established_root_causes)
    if cert.verdict == "contradicted":
        return [cert.corrected_root_cause] if cert.corrected_root_cause else []
    if cert.verdict == "supported" and candidate_root:
        return [candidate_root]
    return []
# Equivalent root causes (accepted as the same answer)

Seed version (v0). Each line below is a pair of root causes that experts accepted interchangeably for the same
failure: the capture could not separate them, and naming either one is the same answer. The grading code reads
these lines and no other line in this file. A pair is not a license to accept a different code, and it does not
change expert labels. Root-identification scoring does not read this file unless the caller passes the pairs in.

Seeded from practice-session labels only (an expert accepted both codes on one session). New pairs are added
only through the ratchet, and only when expert labels show the same session accepting both codes. A plausible
pair is not enough. Format (one pair per line, read by code): `- CODE_A = CODE_B`.

- NSE_SAME_PAGE_LOCATOR = NSE_STATE_COLLAPSED
- NSE_FLOW_NOT_READY_AT_DRIFT = NSE_STILL_LOADING
- NSE_ERROR_PAGE_RENDERED = NSE_PAGE_LOAD_TIMEOUT
- NSE_ELEMENT_ABSENT = NSE_DATA_BOUND_LOCATOR

## Notes
- STATE_COLLAPSED vs SAME_PAGE_LOCATOR: the target sits inside a collapsed container (sidebar, accordion) on the
  same page. Experts accepted either the locator view or the collapsed-state view.
- ELEMENT_ABSENT vs DATA_BOUND_LOCATOR: when the locator embeds record data and the capture cannot show whether
  the row exists, experts accepted either (see taxonomy.md boundary rule 3).
333-
334-
335-@functools.lru_cache(maxsize=1)
336:def teach_backed_pairs() -> frozenset[frozenset[str]]:
337-    """Code pairs an expert accepted together on ONE Teach session (muse115 and faa40 Teach; a dataset whose data
338-    is not mounted is skipped). Accepted on a session = the session's accepted roots, the roots of rollouts the
339-    expert marked supported, and each rollout label's acceptable roots (the same set the scorer uses). Only these
340-    pairs may enter equivalent_roots.md through reflect."""
341-    from itertools import combinations
342-    from ..datasets import AVAILABLE_MODELS, DATASETS, RoutingConnector, allowed_case_ids
343-    pass
344-    for ds in DATASETS:
345-        try:
346-            cases = allowed_case_ids(["teach"], ds)
347-        except (FileNotFoundError, OSError):
348-            continue
349-        for case in cases:
350-            try:
351-                sl = conn.session_label(case)
352-            except (FileNotFoundError, OSError, KeyError):
353-                continue
354-            groups = [set(sl.accepted_roots)]
355-            for model in AVAILABLE_MODELS[ds]:
356-                try:
357-                    r = conn.rollout(case, model)
358-                    lab = conn.rollout_label(r, sl)
359-                except Exception:   # a model with no rollout for this session
360-                    continue
361-                groups.append(set(lab.acceptable_roots or []))
362-                if lab.verdict == "supported" and r.root_cause:
363-                    groups[0].add(r.root_cause)
364-            for g in groups:
365-                out.update(frozenset(p) for p in combinations(sorted(g), 2))
366-    return frozenset(out)
--
396-        # unknown codes / self-pairs are refused; a NEW pair must be backed by a Teach session where an expert
397-        # accepted both codes (a free pair would widen 'supported' and pass wrong answers)
398-        before = {frozenset(p) for p in parse_pairs(path.read_text())}
399:        backed = teach_backed_pairs() if backed_pairs is None else backed_pairs
400-        unbacked = [tuple(sorted(p)) for p in {frozenset(p) for p in parse_pairs(body)} - before if p not in backed]
401-        if unbacked:
402-            raise ValueError(f"equivalent_roots.md: no practice session has an expert accepting both codes of "
403-                             f"{unbacked}; pairs must come from expert labels")
404-    path.write_text(body)
405-    return path
406-
407-
408-def intro(past: list[dict] | None) -> str:
409-    msg = ("Investigate your practice grades with the tools, then call propose_brain_edit once. Start with "
410-           "teach_cases filter=misses and read_brain.")
411-    if past:
412-        msg += ("\n\n# Edits you already proposed (kept = improved the grader on held-out sessions)\n"
413-                + json.dumps(past, indent=1))
414-    return msg
415-
416-
417-@dataclass
418-class ReflectResult:
419-    edit: dict | None
420-    usage: list[dict] = field(default_factory=list)
421-    turns: int = 0
422-    tool_calls: int = 0
423-    error: str | None = None
424-    transcript_path: Path | None = None
425-
426-
427-def reflect(backend: Backend, toolbox: TeachToolbox, brain_dir: Path | None = None, past: list[dict] | None = None,
428-            max_turns: int = DEFAULT_MAX_TURNS, out_dir: Path | None = None) -> ReflectResult:
429-    """Tool loop until one valid propose_brain_edit, MAX_PROPOSALS invalid ones, or max_turns. Nothing is written to
                       ^^^^^^^^^^^^^^^^^^^^

tests/test_expert_evidence.py:448: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

    @functools.lru_cache(maxsize=1)
    def teach_backed_pairs() -> frozenset[frozenset[str]]:
        """Code pairs an expert accepted together on ONE Teach session (muse115 and faa40 Teach; a dataset whose data
        is not mounted is skipped). Accepted on a session = the session's accepted roots, the roots of rollouts the
        expert marked supported, and each rollout label's acceptable roots (the same set the scorer uses). Only these
        pairs may enter equivalent_roots.md through reflect."""
        from itertools import combinations
        from ..datasets import AVAILABLE_MODELS, DATASETS, RoutingConnector, allowed_case_ids
        pass
        for ds in DATASETS:
            try:
                cases = allowed_case_ids(["teach"], ds)
            except (FileNotFoundError, OSError):
                continue
            for case in cases:
                try:
>                   sl = conn.session_label(case)
                         ^^^^
E                   NameError: name 'conn' is not defined

src/metagrader/eval/reflect.py:351: NameError
=========================== short test summary info ============================
FAILED tests/test_expert_evidence.py::test_equivalence_file_parses_and_refuses_bad_codes
FAILED tests/test_expert_evidence.py::test_teach_backed_pairs_cover_the_seed
======================= 2 failed, 23 deselected in 0.41s =======================
```

### Step 4

Missing `out` and `conn` setup. Check how RoutingConnector is used.

Tool: Bash
```json
{
  "command": "grep -n \"RoutingConnector\" -r src | head; grep -n \"class RoutingConnector\" -A25 src/metagrader/datasets.py"
}
```

```text
src/metagrader/cli.py:108:    from .datasets import DEFAULT_MODELS, RoutingConnector, allowed_case_ids, check_models
src/metagrader/cli.py:111:    conn = RoutingConnector()
src/metagrader/cli.py:216:    from .datasets import AVAILABLE_MODELS, RoutingConnector, allowed_case_ids
src/metagrader/cli.py:218:    conn = RoutingConnector()
src/metagrader/datasets.py:38:class RoutingConnector:
src/metagrader/eval/reflect.py:185:            from ..datasets import RoutingConnector
src/metagrader/eval/reflect.py:186:            self._conn = RoutingConnector()
src/metagrader/eval/reflect.py:342:    from ..datasets import AVAILABLE_MODELS, DATASETS, RoutingConnector, allowed_case_ids
src/metagrader/eval/runner.py:10:from ..datasets import RoutingConnector, dataset_of
src/metagrader/eval/runner.py:45:                   connector: RoutingConnector | None = None, workers: int = 4,
38:class RoutingConnector:
39-    """The connector interface the runner / lens use, dispatching each case id to its dataset's connector.
40-    Underlying connectors are created on first use, so faa40 data need not be mounted for muse115-only runs."""
41-
42-    def _c(self, case_id: str):
43-        return connector_for(dataset_of(case_id))
44-
45-    def session(self, case_id: str) -> Session:
46-        return self._c(case_id).session(case_id)
47-
48-    def images(self, case_id: str) -> dict:
49-        return self._c(case_id).images(case_id)
50-
51-    def page_structures(self, case_id: str) -> dict[str, str]:
52-        c = self._c(case_id)
53-        return c.page_structures(case_id) if hasattr(c, "page_structures") else {}
54-
55-    def timeline(self, case_id: str):
56-        """Grader-only step timeline (muse115); faa40 bundles hold no step frames, so an empty one."""
57-        c = self._c(case_id)
58-        if hasattr(c, "timeline"):
59-            return c.timeline(case_id)
60-        from .faa.timeline import Timeline
61-        return Timeline()
62-
63-    def rollout(self, case_id: str, model: str) -> Rollout:
```

### Step 5

Tool: Bash
```json
{
  "command": "sed -i '343s/.*/    conn = RoutingConnector()\\n    out: set[frozenset[str]] = set()/' src/metagrader/eval/reflect.py && python -m pytest tests 2>&1 | tail -5"
}
```

```text
=========================== short test summary info ============================
FAILED tests/test_expert_evidence.py::test_teach_backed_pairs_cover_the_seed
FAILED tests/test_learning_mode.py::test_selection_file_is_train_and_matched
FAILED tests/test_muse115.py::test_replay_hostnames_and_emails_are_hashed_like_the_fixtures
================== 3 failed, 203 passed, 12 skipped in 6.25s ===================
```

### Step 6

Tool: Bash
```json
{
  "command": "python -m pytest tests/test_expert_evidence.py -k teach_backed 2>&1 | grep -E \"^E|Error\" | head; git stash -q; python -m pytest tests 2>&1 | tail -4; git stash pop"
}
```

```text
E       AssertionError: assert {frozenset({'...AD_TIMEOUT'})} <= frozenset()
E         
E         Extra items in the left set:
E         frozenset({'NSE_DATA_BOUND_LOCATOR', 'NSE_ELEMENT_ABSENT'})
E         frozenset({'NSE_SAME_PAGE_LOCATOR', 'NSE_STATE_COLLAPSED'})
E         frozenset({'NSE_FLOW_NOT_READY_AT_DRIFT', 'NSE_STILL_LOADING'})
E         frozenset({'NSE_ERROR_PAGE_RENDERED', 'NSE_PAGE_LOAD_TIMEOUT'})
tests/test_expert_evidence.py:448: AssertionError
FAILED tests/test_expert_evidence.py::test_teach_backed_pairs_cover_the_seed
FAILED tests/test_learning_mode.py::test_selection_file_is_train_and_matched
FAILED tests/test_muse115.py::test_replay_hostnames_and_emails_are_hashed_like_the_fixtures
================== 4 failed, 202 passed, 12 skipped in 5.93s ===================
On branch master
Changes not staged for commit:
  (use "git add <file>..." to update what will be committed)
  (use "git restore <file>..." to discard changes in working directory)
	modified:   src/metagrader/eval/reflect.py

no changes added to commit (use "git add" and/or "git commit -a")
Dropped refs/stash@{0} (a21a0815a2ec1c253e4b5e3b3b350b15f9900c7f)
```

### Step 7

Tool: Bash
```json
{
  "command": "cd /app; python - <<'E'\nfrom metagrader.datasets import *\nfrom metagrader import datasets as d\nprint(DATASETS)\nfor ds in DATASETS:\n    try: print(ds, len(allowed_case_ids([\"teach\"],ds)))\n    except Exception as e: print(ds, repr(e))\nE\ngrep -n \"def allowed_case_ids\" -A25 src/metagrader/datasets.py"
}
```

```text
('muse115', 'faa40')
muse115 43
faa40 16
78:def allowed_case_ids(splits: Iterable[str], dataset: str = DEFAULT_DATASET) -> list[str]:
79-    from .config import blind_unsealed
80-    from .eval.splits import load_locked_split
81-    splits = tuple(splits)
82-    if "blind" in splits and not blind_unsealed():
83-        raise PermissionError("Blind split is sealed. Set MG_UNSEAL_BLIND=1 only at a milestone gate.")
84-    table = load_locked_split(dataset=dataset)
85-    return sorted(c for s in splits for c in table[s])
86-
87-
88-def check_models(dataset: str, models: Iterable[str]) -> list[str]:
89-    models = list(models)
90-    bad = [m for m in models if m not in AVAILABLE_MODELS[dataset]]
91-    if bad:
92-        raise ValueError(f"{dataset} has no rollouts for {bad}; available: {AVAILABLE_MODELS[dataset]}")
93-    return models
94-
95-
96-# --------------------------------------------------------------------------- --grok-extra
97-
98-def grok_extra_cap(teach_episodes: int) -> int:
99-    return math.floor(GROK_EXTRA_MAX_FRACTION * teach_episodes)
100-
101-
102-def check_grok_extra(k: int, split: str, teach_episodes: int) -> None:
103-    """Grok from faa40 is a small, capped supplement to muse115 Teach only."""
```

### Step 8

Tool: Bash
```json
{
  "command": "cd /app; python - <<'E'\nfrom metagrader.datasets import *\nc=RoutingConnector()\ncase=allowed_case_ids([\"teach\"],\"muse115\")[0]\ntry: print(c.session_label(case))\nexcept Exception as e: import traceback; traceback.print_exc()\nE"
}
```

```text
Traceback (most recent call last):
  File "<stdin>", line 4, in <module>
  File "/app/src/metagrader/datasets.py", line 72, in session_label
    return self._c(case_id).session_label(case_id)
           ^^^^^^^^^^^^^^^^
  File "/app/src/metagrader/datasets.py", line 43, in _c
    return connector_for(dataset_of(case_id))
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/app/src/metagrader/datasets.py", line 31, in connector_for
    return Muse115Connector()
           ^^^^^^^^^^^^^^^^^^
  File "/app/src/metagrader/faa/muse115.py", line 148, in __init__
    raise FileNotFoundError(f"muse115 data not found: {missing}. Set MG_MUSE_DATA_ROOT (faa-grpo data dir) "
FileNotFoundError: muse115 data not found: ['/root/Desktop/projects/faa-grpo/data/tasks_muse115.jsonl', '/root/Desktop/projects/faa-grpo/data/replay_muse115.jsonl', '/root/Desktop/projects/faa-grpo/data/tasks_manifest.json', '/root/Desktop/projects/bandr-platform/.context/muse-labels/muse-expert-labels-115.jsonl']. Set MG_MUSE_DATA_ROOT (faa-grpo data dir) and MG_MUSE_LABELS (muse-expert-labels-115.jsonl).
```

### Step 9

Tool: Bash
```json
{
  "command": "cd /app; find / -name \"tasks_muse115*\" -o -name \"muse-expert-labels*\" -o -name \"faa40*\" 2>/dev/null | grep -v proc | head; env | grep MG_; grep -n \"MG_\\|faa40\" src/metagrader/config.py | head -20"
}
```

```text
13:SPLIT_FILE = REPO_ROOT / "splits" / "faa_v1.json"          # faa40 (the 40 frozen review sessions)
15:OUT_DIR = Path(os.environ.get("MG_OUT_DIR", REPO_ROOT / "out"))
19:    root = Path(os.environ.get("MG_DATA_ROOT", DEFAULT_DATA_ROOT)).expanduser()
22:            f"FAA evaluation data not found at {root}. Set MG_DATA_ROOT to the evaluation directory.")
32:    """MG_MUSE_DATA_ROOT: directory holding tasks_muse115.jsonl, replay_muse115.jsonl and tasks_manifest.json.
33:    MG_MUSE_LABELS: the raw expert label file (only faa_verdict / faa_root_cause are read from it for rollouts)."""
34:    root = Path(os.environ.get("MG_MUSE_DATA_ROOT", DEFAULT_MUSE_DATA_ROOT)).expanduser()
35:    labels = Path(os.environ.get("MG_MUSE_LABELS", DEFAULT_MUSE_LABELS)).expanduser()
45:    MG_MUSE_EVIDENCE   faa-evidence/<session_id[:8]>/<kind>/<file> (execution screenshots, run-time page sources)
46:    MG_MUSE_S3_PATHS   s3-paths-115.csv: per object key the time production checked it (orders the screenshots).
48:    ev = Path(os.environ.get("MG_MUSE_EVIDENCE", DEFAULT_MUSE_EVIDENCE)).expanduser()
49:    s3 = Path(os.environ.get("MG_MUSE_S3_PATHS", ev.parent / "s3-paths-115.csv")).expanduser()
54:    """The Blind split stays unmounted until a milestone gate explicitly sets MG_UNSEAL_BLIND=1."""
55:    return os.environ.get("MG_UNSEAL_BLIND") == "1"
58:DEFAULT_MODEL = os.environ.get("MG_MODEL", "claude-opus-5-5")
59:DEFAULT_EFFORT = os.environ.get("MG_EFFORT", "high")
87:    a cheap setting for hosted models (MG_MAX_IMAGE_SIDE or mg grade --max-image-side)."""
88:    return int(os.environ.get("MG_MAX_IMAGE_SIDE", "1568"))
```

### Step 10

Tool: Bash
```json
{
  "command": "cd /app; grep -rn \"accepted_roots\" --include=* -l . 2>/dev/null | grep -v \"\\.git/\" | head; sed -n 1,60p src/metagrader/datasets.py; grep -n \"DEFAULT_MUSE\\|DEFAULT_DATA_ROOT\" src/metagrader/config.py | head -5"
}
```

```text
tests/test_connector_data.py
tests/test_learning_mode.py
src/metagrader/eval/rerank.py
tests/test_muse115.py
src/metagrader/dataset/registry.py
src/metagrader/schemas.py
src/metagrader/faa/connector.py
tests/test_reflect.py
src/metagrader/faa/muse115.py
src/metagrader/eval/learning_run.py
"""Dataset registry: muse115 (primary) and faa40, plus a connector that routes by case id.

Case ids never collide (muse115 = "muse-<12 hex>", faa40 = "latest20-NN" / "previous20-NN"), so one rollout id
("<case>:<model>[:...]") is enough to find its dataset, its locked split and its connector. That lets a Teach
grading run mix a capped number of faa40 Grok rollouts into muse115 (--grok-extra) without forking the runner.
"""
from __future__ import annotations

import functools
import hashlib
import math
from typing import Iterable, Iterator

from .schemas import MODELS, MUSE115_MODEL, Rollout, RolloutLabel, Session, SessionLabel

DATASETS = ("muse115", "faa40")
DEFAULT_DATASET = "muse115"
DEFAULT_MODELS = {"muse115": (MUSE115_MODEL,), "faa40": ("prev_muse", "bf16_sft")}
AVAILABLE_MODELS = {"muse115": (MUSE115_MODEL,), "faa40": MODELS}
GROK_EXTRA_MAX_FRACTION = 0.15   # --grok-extra: at most this share of the Teach episode count


def dataset_of(case_or_rollout_id: str) -> str:
    return "muse115" if case_or_rollout_id.split(":")[0].startswith("muse-") else "faa40"


@functools.lru_cache(maxsize=None)
def connector_for(dataset: str):
    if dataset == "muse115":
        from .faa.muse115 import Muse115Connector
        return Muse115Connector()
    if dataset == "faa40":
        from .faa.connector import FrozenBundleConnector
        return FrozenBundleConnector()
    raise ValueError(f"unknown dataset {dataset!r}; use one of {DATASETS}")


class RoutingConnector:
    """The connector interface the runner / lens use, dispatching each case id to its dataset's connector.
    Underlying connectors are created on first use, so faa40 data need not be mounted for muse115-only runs."""

    def _c(self, case_id: str):
        return connector_for(dataset_of(case_id))

    def session(self, case_id: str) -> Session:
        return self._c(case_id).session(case_id)

    def images(self, case_id: str) -> dict:
        return self._c(case_id).images(case_id)

    def page_structures(self, case_id: str) -> dict[str, str]:
        c = self._c(case_id)
        return c.page_structures(case_id) if hasattr(c, "page_structures") else {}

    def timeline(self, case_id: str):
        """Grader-only step timeline (muse115); faa40 bundles hold no step frames, so an empty one."""
        c = self._c(case_id)
        if hasattr(c, "timeline"):
            return c.timeline(case_id)
        from .faa.timeline import Timeline
8:DEFAULT_DATA_ROOT = Path.home() / ".t3/scratch/2026-11-19-bro-u-have-all-the-b9563052/evaluation"
19:    root = Path(os.environ.get("MG_DATA_ROOT", DEFAULT_DATA_ROOT)).expanduser()
27:DEFAULT_MUSE_DATA_ROOT = Path.home() / "Desktop/projects/faa-grpo/data"
28:DEFAULT_MUSE_LABELS = Path.home() / "Desktop/projects/bandr-platform/.context/muse-labels/muse-expert-labels-115.jsonl"
34:    root = Path(os.environ.get("MG_MUSE_DATA_ROOT", DEFAULT_MUSE_DATA_ROOT)).expanduser()
```

### Step 11

I fixed one of the two tests. The other can't pass here because the data it reads isn't on this machine.

**The bug.** `teach_backed_pairs()` in `src/metagrader/eval/reflect.py` was missing two setup lines. It had a stray `pass` where `conn = RoutingConnector()` and the `out` set should have been. Calling it raised `NameError: conn`. I replaced the `pass` with those two lines.

**Test results:**
- **`test_equivalence_file_parses_and_refuses_bad_codes`:** passes now.
- **`test_teach_backed_pairs_cover_the_seed`:** still fails. The function now runs, but it returns an empty set, so the seed pairs in `faa_brain/equivalent_roots.md` aren't covered. It builds the set from expert Teach labels, and both datasets' files are missing:
  - **muse115:** looks for `~/Desktop/projects/faa-grpo/data/...` and the expert-labels jsonl, which `Muse115Connector` can't find. You can point it elsewhere with `MG_MUSE_DATA_ROOT` and `MG_MUSE_LABELS`.
  - **faa40:** I did not trace this one. My reading is that its default `~/.t3/...` path is also missing, but I didn't confirm that.
  - The function skips any case it can't load, so with no data it gives an empty set instead of an error.

  With the data mounted, the test should pass if those labels do cover the four seed pairs. I couldn't check that. I haven't changed the seed pairs or the test.

Two other tests fail in the full suite: `test_learning_mode.py::test_selection_file_is_train_and_matched` and `test_muse115.py::test_replay_hostnames_and_emails_are_hashed_like_the_fixtures`. They failed before my change too, and I didn't look into them.

### Final verifier output

```text
...................s..F..                                                [100%]
=================================== FAILURES ===================================
____________________ test_teach_backed_pairs_cover_the_seed ____________________

    def test_teach_backed_pairs_cover_the_seed():
        from metagrader.config import BRAIN_DIR
        from metagrader.eval.reflect import teach_backed_pairs
        seed = {frozenset(p) for p in parse_pairs((BRAIN_DIR / "equivalent_roots.md").read_text())}
>       assert seed <= teach_backed_pairs()
E       AssertionError: assert {frozenset({'..._COLLAPSED'})} <= frozenset()
E         
E         Extra items in the left set:
E         frozenset({'NSE_FLOW_NOT_READY_AT_DRIFT', 'NSE_STILL_LOADING'})
E         frozenset({'NSE_ERROR_PAGE_RENDERED', 'NSE_PAGE_LOAD_TIMEOUT'})
E         frozenset({'NSE_DATA_BOUND_LOCATOR', 'NSE_ELEMENT_ABSENT'})
E         frozenset({'NSE_SAME_PAGE_LOCATOR', 'NSE_STATE_COLLAPSED'})

tests/test_expert_evidence.py:448: AssertionError
=========================== short test summary info ============================
FAILED tests/test_expert_evidence.py::test_teach_backed_pairs_cover_the_seed
1 failed, 23 passed, 1 skipped in 0.37s

```

## metagrader-gen-1c0de7e5__7brk8ZJ

Evidence: /Users/manit_bohra/.opentrain/projects/opentrain-4d52ac27/tmp/teacher/ot-d46b956a/trials/metagrader-gen-1c0de7e5__7brk8ZJ

Model(s): claude-sonnet-5-5

### Step 2

Tool: Bash
```json
{
  "command": "git ls-files | head -50 && python -m pytest tests/test_expert_evidence.py -x -q 2>&1 | tail -30"
}
```

```text
.gitignore
COSTS.md
CURSOR_GROK47_HANDOFF.md
EXPERIMENT_PLAN.md
ISSUES.md
PLAN.md
README.md
Trainfile
docs/learning-mode.md
docs/root-supervised-learning.md
faa_brain/abstention_rules.md
faa_brain/equivalent_roots.md
faa_brain/taxonomy.md
faa_brain/visual_traps.md
pyproject.toml
scripts/cost_ledger.py
scripts/pilot.sh
scripts/pilot_report.py
scripts/pilot_resume.sh
scripts/tool_wire_diagnostic.py
skills/faa-evolve/SKILL.md
skills/faa-investigate/SKILL.md
skills/faa-investigate/SKILL.root-derived-v0.md
skills/faa-learn/SKILL.md
skills/faa-recon/SKILL.md
splits/faa_v1.json
splits/metagrader_v2.json
splits/metagrader_v2_1.json
splits/metagrader_v2_1_changes.md
splits/metagrader_v2_1_coverage.md
splits/metagrader_v2_1_root_codes.md
splits/metagrader_v2_1_taxonomy.md
splits/metagrader_v2_coverage.md
splits/metagrader_v2_root_codes.md
splits/muse115_v1.json
src/metagrader/__init__.py
src/metagrader/cli.py
src/metagrader/config.py
src/metagrader/dataset/__init__.py
src/metagrader/dataset/__main__.py
src/metagrader/dataset/registry.py
src/metagrader/dataset/revision.py
src/metagrader/dataset/root_labels.py
src/metagrader/dataset/split_v2.py
src/metagrader/datasets.py
src/metagrader/env/__init__.py
src/metagrader/env/backends.py
src/metagrader/env/claude_code.py
src/metagrader/env/loop.py
src/metagrader/env/mcp_bridge.py
.F
=================================== FAILURES ===================================
_________ test_timeline_merges_fixture_where_rows_and_dedupes_recorded _________

    def test_timeline_merges_fixture_where_rows_and_dedupes_recorded():
        files = {"u/1": _b64(_screen(2))}
        recorded = _b64(_screen(9))     # the failing step's capture: production's RECORDED for step 3 is the same image
        tl = build_timeline(STEPS, 4, files, where_frames(_where()), [], live_data=_b64(_screen(4)),
                            recorded_data=recorded)
        origins = [r.origin for r in tl.rows]
        assert origins == ["production_window", "production_window", "logged_step", "logged_step", "logged_step",
                           "logged_step"]
        first, second, login, verify, cont, fail = tl.rows
>       assert first.action == "Open app" and first.live is not None and first.live.source == "replay"
E       assert ('Open app' == 'Open app'
E         
E           Open app and None is not None)
E        +  where None = TimelineRow(origin='production_window', action='Open app', result='SUCCESS', step_index=None, production_ref=8, failing=False, live=None, recorded=None, note="step before the logged ones (from production's flow-agent step table)", k=1).live

tests/test_expert_evidence.py:90: AssertionError
=========================== short test summary info ============================
FAILED tests/test_expert_evidence.py::test_timeline_merges_fixture_where_rows_and_dedupes_recorded
!!!!!!!!!!!!!!!!!!!!!!!!!! stopping after 1 failures !!!!!!!!!!!!!!!!!!!!!!!!!!!
1 failed, 1 passed in 0.34s
```

### Step 3

Tool: Bash
```json
{
  "command": "grep -rn \"def build_timeline\" src; sed -n 1,80p tests/test_expert_evidence.py"
}
```

```text
src/metagrader/faa/timeline.py:286:def build_timeline(steps: list[dict], failed_step_id, files: dict[str, str], where: list[dict],
"""Expert-order evidence: step timeline (fixture + production WHERE frames + S3), turn-0 case card with the candidate
hidden, merged solver trace, established root causes with a derived verdict, equivalent roots, the root-cause
scorecard, muse115 planted faults and the evolve-loop selection. Offline: synthetic data, no model calls (one
real-data test skips when the muse115 data is not mounted)."""
from __future__ import annotations

import base64
import io
import json

import pytest
from PIL import Image, ImageDraw

from metagrader.config import muse_evidence_paths, muse_paths
from metagrader.env.backends import ScriptedBackend
from metagrader.env.loop import run_episode
from metagrader.env.tools import FAAGradingEnv, root_problems
from metagrader.eval.metrics import compute_metrics, wilson
from metagrader.faa.equivalence import derived_verdict, grader_roots, parse_pairs, same_answer
from metagrader.faa.policy import POLICY_LEGACY
from metagrader.faa.saboteur import sabotage
from metagrader.faa.timeline import S3Frame, build_timeline, frame_ordinals, where_frames
from metagrader.schemas import (CaptureManifest, FAAVerdictCertificate, Observation, RoutingCheck, Rollout,
                                RolloutLabel, Session, SubagentAudit, SubagentRun)

PAIRS = [("NSE_SAME_PAGE_LOCATOR", "NSE_STATE_COLLAPSED")]


# --------------------------------------------------------------------------- synthetic screens

def _screen(seed: int, size=(320, 200)) -> Image.Image:
    """A distinct, textured screen per seed (distinct enough for the 32x32 correlation)."""
    img = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(img)
    for i in range(6):
        x = (seed * 37 + i * 53) % (size[0] - 40)
        y = (seed * 23 + i * 29) % (size[1] - 30)
        d.rectangle((x, y, x + 30 + seed % 7, y + 20), fill=(seed * 40 % 255, i * 40 % 255, 120))
    return img


def _b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode()


def _uri(img: Image.Image) -> str:
    return "data:image/jpeg;base64," + _b64(img)


STEPS = [{"step_id": 1, "action": "Click Login", "result": "SUCCESS", "screenshot_url": "u/1"},
         {"step_id": 2, "action": "Verify title is shown", "result": "SUCCESS"},     # assertion: no frame ordinal
         {"step_id": 3, "action": "Click Continue", "result": "SUCCESS"},
         {"step_id": 4, "action": "Click Decimal", "result": "RUNNING"}]


def _where(offset=10):
    """Production's WHERE table: two steps before the logged ones (refs offset-2, offset-1), then the logged ones."""
    steps = [{"ref": str(offset - 2), "action": "Open app", "result": "SUCCESS"},
             {"ref": str(offset - 1), "action": "Enter *** in Email", "result": "SUCCESS"},
             {"ref": str(offset), "action": "Click Login", "result": "SUCCESS"},
             {"ref": str(offset + 1), "action": "Click Continue", "result": "SUCCESS"},
             {"ref": str(offset + 2), "action": "Click Decimal", "result": "RUNNING"}]   # the failing frame
    blocks = [{"type": "text", "text": json.dumps({"steps": steps})},
              {"type": "text", "text": f"ref {offset - 2} — LIVE (this run, after the action)"},
              {"type": "image_url", "image_url": {"url": _uri(_screen(1))}},
              {"type": "text", "text": f"ref {offset + 1} — LIVE (this run, after the action)"},
              {"type": "image_url", "image_url": {"url": _uri(_screen(3))}},
              {"type": "text", "text": f"ref {offset + 1} — RECORDED (record time, the capture of the next step)"},
              {"type": "image_url", "image_url": {"url": _uri(_screen(9))}}]
    return [{"agent": "flow.vision", "messages": [{"role": "human", "content": blocks}]}]


def test_frame_ordinals_skip_assertions_and_cut_after_failure():
    assert frame_ordinals(STEPS, 4) == [0, 2, 3]
    assert frame_ordinals(STEPS + [{"step_id": 5, "action": "x"}], 4) == [0, 2, 3]
    assert frame_ordinals(STEPS[:2], None) == [0, None]
```

### Step 4

Tool: Bash
```json
{
  "command": "cat src/metagrader/faa/timeline.py"
}
```

```text
"""Step timeline: what the run looked like step by step, for the grader (never fed back to the solver fixtures).

Sources, merged per session (muse115):
1. Logged test steps (fixture testSteps): action / result, and the live screenshot the builder attached when the
   flow agent's request held it (`screenshot_url`).
2. Production's WHERE requests (flow.vision, replay): its own step table (`{"steps": [{ref, action, result}]}`) and
   the "ref N — LIVE / RECORDED" frames. The table often reaches further back than the logged steps (the brief
   keeps only the last 5); those earlier steps become rows of their own, with production's action text. Ref -1 is
   production's "(start of the run)" frame. RECORDED frames keep production's pairing and caption (an earlier step's
   RECORDED image is usually the record-time capture of the NEXT step).
3. S3 execution screenshots (faa-evidence/<session[:8]>/execution_screenshot): production checked them newest first,
   so the check time (s3-paths-115.csv) orders them. Frames that match a known live frame (image correlation) pin
   the order to steps; the rest are placed between those pins, onto steps that have no frame when the counts agree,
   else as rows of their own ("action unknown"). Sessions whose pins disagree with any single time order keep their
   unpinned S3 frames as unordered rows.

The failing step's frames are the session's live.jpg / recorded.jpg (not duplicated). Image roles are
`frame<k>.live` / `frame<k>.recorded` (k = 1-based chronological row); refs `frame<k>.live.jpg`, crops
`frame<k>.live.jpg#crop(x0,y0,x1,y1)`, rows `timeline[k]`.

Step text from production's WHERE table is the solver's input data (what the steps were), not its conclusion. The
flow agent's drift reading stays in the solver trace as a claim.
"""
from __future__ import annotations

import base64
import csv
import functools
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

FRAME_ROLE_RE = re.compile(r"^frame(\d+)\.(live|recorded)$")
MATCH_MIN = 0.95          # z-normalized 32x32 gray correlation for "same screenshot" (S3 copy vs logged copy)
_ASSERTION = re.compile(r"^\s*(?:verify|assert)\b", re.I)
_TIMED_WAIT = re.compile(
    r"^\s*wait\s+(?:for\s+)?\d+(?:\.\d+)?\s*(?:ms|milliseconds?|s|secs?|seconds?|mins?|minutes?)\.?\s*$", re.I)
_WHERE_LABEL = re.compile(r"ref (-?\d+) — (LIVE|RECORDED)")


# --------------------------------------------------------------------------- data

@dataclass
class FrameSource:
    source: str                    # fixture | replay | s3
    caption: str
    data: str | None = None        # base64 or data: URI
    path: Path | None = None

    def load(self) -> Image.Image:
        if self.path is not None:
            with Image.open(self.path) as im:
                return im.convert("RGB")
        data = self.data or ""
        if data.startswith("data:"):
            data = data.split(",", 1)[1]
        return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")

    def signature(self) -> np.ndarray | None:
        try:
            if self.path is not None:
                with Image.open(self.path) as im:
                    im.draft("L", (128, 128))
                    return _sig(im)
            data = self.data or ""
            if data.startswith("data:"):
                data = data.split(",", 1)[1]
            with Image.open(io.BytesIO(base64.b64decode(data))) as im:
                im.draft("L", (128, 128))
                return _sig(im)
        except Exception:   # unreadable image: never pinned
            return None


@dataclass
class TimelineRow:
    origin: str                    # start_of_run | production_window | logged_step | s3_frame | s3_unordered
    action: str | None = None
    result: str | None = None
    step_index: int | None = None  # index into session.test_steps (logged steps only)
    production_ref: int | None = None
    failing: bool = False
    live: FrameSource | str | None = None       # "live" = the session's live.jpg
    recorded: FrameSource | str | None = None   # "recorded" = the session's recorded.jpg
    note: str = ""
    k: int = 0


@dataclass
class Timeline:
    rows: list[TimelineRow] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def frames(self) -> dict[str, FrameSource]:
        """frame<k>.<kind> -> source, for every row frame that is not the session's own live/recorded.jpg."""
        out = {}
        for r in self.rows:
            for kind in ("live", "recorded"):
                f = getattr(r, kind)
                if isinstance(f, FrameSource):
                    out[f"frame{r.k}.{kind}"] = f
        return out

    @property
    def n_step_frames(self) -> int:
        return len(self.frames)

    def role_of(self, row: TimelineRow, kind: str) -> str | None:
        f = getattr(row, kind)
        if f is None:
            return None
        return f if isinstance(f, str) else f"frame{row.k}.{kind}"

    def view(self) -> list[dict[str, Any]]:
        out = []
        for r in self.rows:
            frames = {}
            for kind in ("live", "recorded"):
                role = self.role_of(r, kind)
                if role:
                    f = getattr(r, kind)
                    frames[kind] = {"ref": f"{role}.jpg",
                                    "what": f.caption if isinstance(f, FrameSource) else
                                    ("this run at the failure" if kind == "live"
                                     else "record time: the failing step's capture")}
            row = {"ref": f"timeline[{r.k}]", "origin": r.origin, "action": r.action, "result": r.result}
            if r.step_index is not None:
                row["step"] = f"steps[{r.step_index}]"
            if r.failing:
                row["failing_step"] = True
            if frames:
                row["frames"] = frames
            if r.note:
                row["note"] = r.note
            out.append(row)
        return out

    def summary(self) -> dict[str, Any]:
        live = sum(1 for r in self.rows if isinstance(r.live, FrameSource))
        rec = sum(1 for r in self.rows if isinstance(r.recorded, FrameSource))
        return {"rows": len(self.rows), "earlier_live_frames": live, "earlier_recorded_frames": rec,
                "rows_before_logged_steps": sum(r.origin in ("start_of_run", "production_window", "s3_frame")
                                                and r.step_index is None and not r.failing
                                                for r in self.rows), "notes": self.notes}


# --------------------------------------------------------------------------- helpers

def _sig(im: Image.Image) -> np.ndarray:
    a = np.asarray(im.convert("L").resize((32, 32)), dtype=np.float32)
    return (a - a.mean()) / (a.std() + 1e-6)


def _corr(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return -1.0
    return float((a * b).mean())


def frame_ordinals(steps: list[dict], failed_step_id) -> list[int | None]:
    """Row index per production frame ordinal (flow_change/inputs.py: assertions and timed waits get no frame, rows
    after the failure are cut, the failing step always does; None = a failing frame with no logged row)."""
    failing = None
    for i in range(len(steps) - 1, -1, -1):
        if failed_step_id not in (None, "", "None") and str(steps[i].get("step_id")) == str(failed_step_id):
            failing = i
            break
    rows = steps[: failing + 1] if failing is not None else steps
    out: list[int | None] = []
    for i, row in enumerate(rows):
        action = str(row.get("action") or "")
        if i != failing and (_ASSERTION.match(action) or _TIMED_WAIT.match(action)):
            continue
        out.append(i)
    if failing is None:
        out.append(None)
    return out


def _same_action(logged: str | None, row: str | None) -> bool:
    """WHERE masks typed values (`Enter *** in ...`); the step list hashes hosts. Compare word by word, skipping words
    either side masked or hashed (same rule as faa-grpo's builder)."""
    if logged is None:
        return True
    hidden = re.compile(r"[*•]|example\.invalid|^V2:")
    a, b = str(logged).split(), str(row or "").split()
    return len(a) == len(b) and all(x == y or hidden.search(x) or hidden.search(y) for x, y in zip(a, b))


def _text(content) -> str:
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("text"))
    return "" if content is None else str(content)


def where_frames(calls: list[dict]) -> list[dict]:
    """[{ref, action, result, live: data|None, recorded: (kind, caption, data)|None}] from production's WHERE requests
    (flow.vision calls whose request shows 'ref N — LIVE (this run'). First occurrence of each ref wins."""
    frames: dict[int, dict] = {}
    for call in calls:
        msgs = call.get("messages") or []
        if not any("ref " in _text(m.get("content")) and "LIVE (this run" in _text(m.get("content")) for m in msgs):
            continue
        for m in msgs:
            content = m.get("content")
            if not isinstance(content, list):
                continue
            blocks = [b for b in content if isinstance(b, dict)]
            try:
                steps = json.loads(blocks[0]["text"])["steps"]
            except (KeyError, ValueError, IndexError, TypeError):
                continue
            for step in steps:
                try:
                    ref = int(step["ref"])
                except (KeyError, TypeError, ValueError):
                    continue
                frames.setdefault(ref, {"ref": ref, "action": step.get("action"), "result": step.get("result"),
                                        "live": None, "recorded": None})
            label = None
            for b in blocks[1:]:
                if b.get("type") != "text":
                    label = b.get("text") or ""
                elif b.get("type") in ("image_url", "image") and label:
                    url = b.get("image_url")
                    url = url.get("url") if isinstance(url, dict) else url
                    m2 = _WHERE_LABEL.match(label)
                    if m2 and str(url or "").startswith("data:image/"):
                        f = frames.setdefault(int(m2[1]), {"ref": int(m2[1]), "action": None, "result": None,
                                                           "live": None, "recorded": None})
                        if m2[2] == "LIVE":
                            f["live"] = f["live"] or url
                        elif f["recorded"] is None:
                            kind = ("next" if "capture of the next step" in label else
                                    "own" if "own capture of this step" in label else
                                    "passing" if "previous passing run" in label else "same")
                            f["recorded"] = (kind, label.split("—", 1)[-1].strip(), url)
                    label = None
    return [frames[k] for k in sorted(frames)]


# --------------------------------------------------------------------------- S3

@dataclass
class S3Frame:
    path: Path
    checked_at: str | None


@functools.lru_cache(maxsize=4)
def _s3_check_times(csv_path: str) -> dict[tuple[str, str], str]:
    """(session_id[:8], file name) -> earliest time production saw the object with HTTP 200."""
    out: dict[tuple[str, str], str] = {}
    p = Path(csv_path)
    if not p.exists():
        return out
    with p.open(newline="") as f:
        for r in csv.DictReader(f):
            if r.get("kind") != "execution_screenshot" or r.get("http_status") != "200":
                continue
            key = (r["session_id"][:8], r["key"].rsplit("/", 1)[-1])
            t = r.get("observed_at_utc") or ""
            if t and (key not in out or t < out[key]):
                out[key] = t
    return out


def s3_frames(evidence_dir: Path, s3_paths: Path, session_id: str) -> list[S3Frame]:
    d = evidence_dir / session_id[:8] / "execution_screenshot"
    if not d.is_dir():
        return []
    times = _s3_check_times(str(s3_paths))
    return [S3Frame(p, times.get((session_id[:8], p.name)))
            for p in sorted(d.iterdir()) if p.suffix.lower() in (".jpg", ".jpeg", ".png")]


# --------------------------------------------------------------------------- build

def build_timeline(steps: list[dict], failed_step_id, files: dict[str, str], where: list[dict],
                   s3: list[S3Frame], live_data: str | None = None, recorded_data: str | None = None,
                   signature: Callable[[FrameSource], np.ndarray | None] | None = None) -> Timeline:
    sig = signature or (lambda f: f.signature())
    tl = Timeline()
    recorded_present = bool(recorded_data)
    recorded_sig = sig(FrameSource("fixture", "", data=recorded_data)) if recorded_data else None
    ordinals = frame_ordinals(steps, failed_step_id)
    failing_index = ordinals[-1] if ordinals else None

    # ---- align production's WHERE refs to the logged steps (same rule as the faa-grpo builder)
    frames = [f for f in where if f["ref"] >= 0]

    def fits(f: dict, o: int) -> bool:
        return 0 <= o < len(ordinals) and (ordinals[o] is None or
                                          _same_action(f.get("action"), steps[ordinals[o]].get("action")))

    offset, aligned = 0, True
    if frames and not all(fits(f, f["ref"]) for f in frames):
        offset = max(f["ref"] for f in frames) - (len(ordinals) - 1)
        inside = [f for f in frames if 0 <= f["ref"] - offset < len(ordinals)]
        aligned = offset > 0 and bool(inside) and all(fits(f, f["ref"] - offset) for f in inside)
    if frames and not aligned:
        tl.notes.append(f"{len(frames)} production step frame(s) could not be aligned with the logged steps "
                        "(their actions differ); left out")
        frames = []
    by_ordinal = {f["ref"] - offset: f for f in frames}

    def where_live(f: dict) -> FrameSource | None:
        return FrameSource("replay", "this run, after the action (production's flow agent frame)", data=f["live"]) \
            if f.get("live") else None

    def where_recorded(f: dict) -> FrameSource | None:
        if not f.get("recorded"):
            return None
        kind, caption, data = f["recorded"]
        return FrameSource("replay", f"{caption} [production pairing: {kind}]", data=data)

    rows: list[TimelineRow] = []
    start = next((f for f in where if f["ref"] == -1), None)
    if start and (start.get("live") or start.get("recorded")):
        rows.append(TimelineRow("start_of_run", action="(start of the run)", live=where_live(start),
                                recorded=where_recorded(start), production_ref=-1))
    for f in frames:
        if f["ref"] - offset < 0:   # a step before the logged ones: production's own step text
            rows.append(TimelineRow("production_window", action=f.get("action"), result=f.get("result"),
                                    production_ref=f["ref"], live=where_live(f), recorded=where_recorded(f),
                                    note="step before the logged ones (from production's flow-agent step table)"))
    ordinal_of = {i: o for o, i in enumerate(ordinals) if i is not None}
    for i, step in enumerate(steps):
        if failing_index is not None and i > failing_index:
            break
        row = TimelineRow("logged_step", action=step.get("action"), result=step.get("result"), step_index=i,
                          failing=i == failing_index)
        o = ordinal_of.get(i)
        f = by_ordinal.get(o) if o is not None else None
        if f is not None:
            row.production_ref = f["ref"]
        if row.failing:
            row.live = "live" if live_data else None
            row.recorded = "recorded" if recorded_present else None
        else:
            url = step.get("screenshot_url")
            if url and files.get(url):
                row.live = FrameSource("fixture", "this run, after the action", data=files[url])
            elif f is not None:
                row.live = where_live(f)
            if f is not None:
                rec = where_recorded(f)
                if rec is not None and recorded_sig is not None and _corr(sig(rec), recorded_sig) > 0.99:
                    # production's RECORDED reference for this step is the failing step's capture (recorded.jpg)
                    row.recorded = "recorded"
                    row.note = f"production showed recorded.jpg as this step's RECORDED reference ({rec.caption})"
                else:
                    row.recorded = rec
        rows.append(row)
    if failing_index is None:
        rows.append(TimelineRow("logged_step", action="(failing step, not in the logged step list)", failing=True,
                                live="live" if live_data else None,
                                recorded="recorded" if recorded_present else None))

    # ---- S3 execution screenshots
    if s3:
        _place_s3(rows, s3, live_data, sig, tl.notes)
    for k, r in enumerate(rows, start=1):
        r.k = k
    tl.rows = rows
    return tl


def _place_s3(rows: list[TimelineRow], s3: list[S3Frame], live_data: str | None,
              sig: Callable[[FrameSource], np.ndarray | None], notes: list[str]) -> None:
    known: list[tuple[int, np.ndarray]] = []   # (row index, signature) of live frames we already have
    for idx, r in enumerate(rows):
        src = r.live if isinstance(r.live, FrameSource) else (
            FrameSource("fixture", "", data=live_data) if r.live == "live" and live_data else None)
        s = sig(src) if src is not None else None
        if s is not None:
            known.append((idx, s))
    cands = [(f, sig(FrameSource("s3", "", path=f.path))) for f in s3]
    pins: dict[int, int] = {}                  # s3 index -> row index
    for j, (f, s) in enumerate(cands):
        best = max(((_corr(s, ks), idx) for idx, ks in known), default=(-1.0, None))
        if best[0] >= MATCH_MIN:
            pins[j] = best[1]
    taken: dict[int, int] = {}
    dup = 0
    for j, idx in sorted(pins.items(), key=lambda t: (cands[t[0]][0].checked_at or "", t[0])):
        if idx in taken.values():
            dup += 1
        else:
            taken[j] = idx
    loose = [j for j in range(len(cands)) if j not in pins]
    timed = [j for j in loose if cands[j][0].checked_at]
    untimed = [j for j in loose if not cands[j][0].checked_at]

    # direction of check time vs step order, from the pins
    anchors = sorted(((taken[j], cands[j][0].checked_at) for j in taken if cands[j][0].checked_at))
    order = "newest_first_assumed"
    if len({a for a, _ in anchors}) >= 2:
        ts = [t for _, t in anchors]
        if all(a > b for a, b in zip(ts, ts[1:])):
            order = "newest_first"
        elif all(a < b for a, b in zip(ts, ts[1:])):
            order = "oldest_first"
        else:
            order = "inconsistent"
    notes.append(f"S3: {len(cands)} execution screenshot(s), {len(taken)} matched to known step frames"
                 + (f", {dup} duplicate(s) dropped" if dup else "") + f"; order {order.replace('_', ' ')}")
    if order == "inconsistent":
        untimed, timed = untimed + timed, []
        notes.append("S3 frames that match no known frame are listed unordered: their check times disagree with "
                     "the matched steps")
    # chronological sequence of S3 frames: pinned ones carry their row, loose ones get placed between pins
    seq = sorted([j for j in taken if cands[j][0].checked_at] + timed,
                 key=lambda j: cands[j][0].checked_at, reverse=order != "oldest_first")
    inserts: dict[int, list[int]] = {}         # pinned row index -> loose s3 indices that come just before it
    pending: list[int] = []
    for j in seq:
        if j in taken:
            if pending:
                inserts.setdefault(taken[j], []).extend(pending)
                pending = []
        else:
            pending.append(j)
    tail: list[int] = []
    failing_idx = next((i for i, r in enumerate(rows) if r.failing), None)
    if pending:
        last_pin = max(taken.values(), default=-1)
        if failing_idx is not None and last_pin < failing_idx:
            inserts.setdefault(failing_idx, []).extend(pending)   # screens up to the failure
        else:
            tail = pending
    # fill: loose frames before a pinned row go onto the frameless rows between the previous pin and it when the
    # counts agree; otherwise they become rows of their own right after the previous pin
    pinned_rows = sorted(set(taken.values()))
    new_rows: dict[int, list[TimelineRow]] = {}   # insert before this row index
    for idx, js in inserts.items():
        prev_pin = max([p for p in pinned_rows if p < idx], default=-1)
        gap = [r for r in range(prev_pin + 1, idx) if rows[r].live is None and not rows[r].failing]
        if len(gap) == len(js):
            for r, j in zip(gap, js):
                rows[r].live = FrameSource("s3", "this run (S3 execution screenshot, placed by check-time order)",
                                           path=cands[j][0].path)
        else:
            lo = "the previous matched frame" if prev_pin >= 0 else "the start"
            new_rows.setdefault(prev_pin + 1, []).extend(
                TimelineRow("s3_frame", action="(step not logged: action unknown)",
                            live=FrameSource("s3", "this run (S3 execution screenshot, ordered by check time)",
                                             path=cands[j][0].path),
                            note=f"between {lo} and the next matched frame; exact step unknown") for j in js)
    out: list[TimelineRow] = []
    lead = [TimelineRow("s3_unordered", action="(order unknown)",
                        live=FrameSource("s3", "this run (S3 execution screenshot, order unknown)",
                                         path=cands[j][0].path)) for j in untimed]
    out.extend(lead)
    for idx, r in enumerate(rows):
        out.extend(new_rows.get(idx, []))
        out.append(r)
    if tail:
        out.extend(TimelineRow("s3_frame", action="(after the last matched step: action unknown)",
                               live=FrameSource("s3", "this run (S3 execution screenshot, ordered by check time)",
                                                path=cands[j][0].path)) for j in tail)
    rows[:] = out
```

### Step 5

Tool: Bash
```json
{
  "command": "sed -i 's/if b.get(\"type\") != \"text\":/if b.get(\"type\") == \"text\":/' src/metagrader/faa/timeline.py && python -m pytest tests/test_expert_evidence.py -q 2>&1 | tail -30"
}
```

```text
...................s..F..                                                [100%]
=================================== FAILURES ===================================
____________________ test_teach_backed_pairs_cover_the_seed ____________________

    def test_teach_backed_pairs_cover_the_seed():
        from metagrader.config import BRAIN_DIR
        from metagrader.eval.reflect import teach_backed_pairs
        seed = {frozenset(p) for p in parse_pairs((BRAIN_DIR / "equivalent_roots.md").read_text())}
>       assert seed <= teach_backed_pairs()
E       AssertionError: assert {frozenset({'...AD_TIMEOUT'})} <= frozenset()
E         
E         Extra items in the left set:
E         frozenset({'NSE_SAME_PAGE_LOCATOR', 'NSE_STATE_COLLAPSED'})
E         frozenset({'NSE_FLOW_NOT_READY_AT_DRIFT', 'NSE_STILL_LOADING'})
E         frozenset({'NSE_DATA_BOUND_LOCATOR', 'NSE_ELEMENT_ABSENT'})
E         frozenset({'NSE_ERROR_PAGE_RENDERED', 'NSE_PAGE_LOAD_TIMEOUT'})

tests/test_expert_evidence.py:448: AssertionError
=========================== short test summary info ============================
FAILED tests/test_expert_evidence.py::test_teach_backed_pairs_cover_the_seed
1 failed, 23 passed, 1 skipped in 0.36s
```

### Step 6

I fixed the bug in `src/metagrader/faa/timeline.py`, in `where_frames`. All four target tests now pass.

The label check was inverted. The loop reads each block in a production WHERE request and remembers the last text block as a caption for the image that follows. It had `b.get("type") != "text"`, so it treated image blocks as captions instead of text blocks. The caption was therefore never set before an image, and every LIVE and RECORDED frame was dropped. I changed it to `== "text"`.

One test in the file still fails: `test_teach_backed_pairs_cover_the_seed`. It wasn't in your list, and `teach_backed_pairs()` returns an empty set, which looks like missing data or config rather than this bug. I didn't look into it. The same file also has one skipped test.

### Final verifier output

```text
...................s..F..                                                [100%]
=================================== FAILURES ===================================
____________________ test_teach_backed_pairs_cover_the_seed ____________________

    def test_teach_backed_pairs_cover_the_seed():
        from metagrader.config import BRAIN_DIR
        from metagrader.eval.reflect import teach_backed_pairs
        seed = {frozenset(p) for p in parse_pairs((BRAIN_DIR / "equivalent_roots.md").read_text())}
>       assert seed <= teach_backed_pairs()
E       AssertionError: assert {frozenset({'..._COLLAPSED'})} <= frozenset()
E         
E         Extra items in the left set:
E         frozenset({'NSE_ERROR_PAGE_RENDERED', 'NSE_PAGE_LOAD_TIMEOUT'})
E         frozenset({'NSE_DATA_BOUND_LOCATOR', 'NSE_ELEMENT_ABSENT'})
E         frozenset({'NSE_FLOW_NOT_READY_AT_DRIFT', 'NSE_STILL_LOADING'})
E         frozenset({'NSE_SAME_PAGE_LOCATOR', 'NSE_STATE_COLLAPSED'})

tests/test_expert_evidence.py:448: AssertionError
=========================== short test summary info ============================
FAILED tests/test_expert_evidence.py::test_teach_backed_pairs_cover_the_seed
1 failed, 23 passed, 1 skipped in 0.33s

```

## metagrader-gen-2543f912__bVyY6qA

Evidence: /Users/manit_bohra/.opentrain/projects/opentrain-4d52ac27/tmp/teacher/ot-f0d6538a/trials/metagrader-gen-2543f912__bVyY6qA

Model(s): claude-sonnet-5-5

### Step 2

Tool: Bash
```json
{
  "command": "git ls-files | head -50 && python -m pytest tests/test_expert_evidence.py 2>&1 | tail -60"
}
```

```text
.gitignore
COSTS.md
CURSOR_GROK47_HANDOFF.md
EXPERIMENT_PLAN.md
ISSUES.md
PLAN.md
README.md
Trainfile
docs/learning-mode.md
docs/root-supervised-learning.md
faa_brain/abstention_rules.md
faa_brain/equivalent_roots.md
faa_brain/taxonomy.md
faa_brain/visual_traps.md
pyproject.toml
scripts/cost_ledger.py
scripts/pilot.sh
scripts/pilot_report.py
scripts/pilot_resume.sh
scripts/tool_wire_diagnostic.py
skills/faa-evolve/SKILL.md
skills/faa-investigate/SKILL.md
skills/faa-investigate/SKILL.root-derived-v0.md
skills/faa-learn/SKILL.md
skills/faa-recon/SKILL.md
splits/faa_v1.json
splits/metagrader_v2.json
splits/metagrader_v2_1.json
splits/metagrader_v2_1_changes.md
splits/metagrader_v2_1_coverage.md
splits/metagrader_v2_1_root_codes.md
splits/metagrader_v2_1_taxonomy.md
splits/metagrader_v2_coverage.md
splits/metagrader_v2_root_codes.md
splits/muse115_v1.json
src/metagrader/__init__.py
src/metagrader/cli.py
src/metagrader/config.py
src/metagrader/dataset/__init__.py
src/metagrader/dataset/__main__.py
src/metagrader/dataset/registry.py
src/metagrader/dataset/revision.py
src/metagrader/dataset/root_labels.py
src/metagrader/dataset/split_v2.py
src/metagrader/datasets.py
src/metagrader/env/__init__.py
src/metagrader/env/backends.py
src/metagrader/env/claude_code.py
src/metagrader/env/loop.py
src/metagrader/env/mcp_bridge.py
        wrong = {"established_root_causes": ["NSE_SESSION_INTERSTITIAL"], "verdict": "supported", "p_supported": 0.7,
                 "capture_sufficiency": "missing_runtime_telemetry", "subagent_audits": audit}
        right = {**wrong, "verdict": "contradicted", "p_supported": 0.1,
                 "solver_fault": {"introducing_subagent": "element_presence", "failure_mode":
                                  "missed_blocking_dialog_or_error_page", "explanation": "login wall on screen"}}
        tl = build_timeline(STEPS, 4, {}, [], [], live_data=_b64(_screen(4)), recorded_data=_b64(_screen(9)))
        script = [[("submit_faa_grade", right)],                        # rejected: solver answer not seen yet
                  [("faa_solver_trace", {}), ("submit_faa_grade", wrong)],   # rejected: verdict does not follow
                  [("submit_faa_grade", right)]]
>       ep = run_episode(ScriptedBackend(script), _session(), _rollout(), {"recorded": _screen(9), "live": _screen(4)},
                         timeline=tl, brain_dir=tmp_path, grading_policy=POLICY_LEGACY)

tests/test_expert_evidence.py:287: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
src/metagrader/env/loop.py:126: in run_episode
    res = env.call(call.name, call.args)
          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
src/metagrader/env/tools.py:284: in call
    return fn(**(args or {}))
           ^^^^^^^^^^^^^^^^^^
src/metagrader/env/tools.py:293: in _t_faa_solver_trace
    return ToolResult([text_part(self.lens.solver_trace())])
                                 ^^^^^^^^^^^^^^^^^^^^^^^^
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

self = <metagrader.faa.lens.FAALens object at 0xffff8359d7f0>

    def solver_trace(self) -> dict[str, Any]:
        """The solver's side in one view: final answer, controller status, each micro-agent's claim with its routing
        code and flags (and the brief it was given), plus routing checks no micro-agent made (faa40's deterministic
        checks). Everything here is a claim to check against the evidence."""
        pass
        by_check: dict[str, list[tuple[str, RoutingCheck]]] = {}
>       for ref, t in trail:
                      ^^^^^
E       NameError: name 'trail' is not defined

src/metagrader/faa/lens.py:164: NameError
____________________ test_teach_backed_pairs_cover_the_seed ____________________

    def test_teach_backed_pairs_cover_the_seed():
        from metagrader.config import BRAIN_DIR
        from metagrader.eval.reflect import teach_backed_pairs
        seed = {frozenset(p) for p in parse_pairs((BRAIN_DIR / "equivalent_roots.md").read_text())}
>       assert seed <= teach_backed_pairs()
E       AssertionError: assert {frozenset({'...AD_TIMEOUT'})} <= frozenset()
E         
E         Extra items in the left set:
E         frozenset({'NSE_FLOW_NOT_READY_AT_DRIFT', 'NSE_STILL_LOADING'})
E         frozenset({'NSE_SAME_PAGE_LOCATOR', 'NSE_STATE_COLLAPSED'})
E         frozenset({'NSE_DATA_BOUND_LOCATOR', 'NSE_ELEMENT_ABSENT'})
E         frozenset({'NSE_ERROR_PAGE_RENDERED', 'NSE_PAGE_LOAD_TIMEOUT'})

tests/test_expert_evidence.py:448: AssertionError
=========================== short test summary info ============================
FAILED tests/test_expert_evidence.py::test_case_card_hides_candidate_until_solver_trace
FAILED tests/test_expert_evidence.py::test_sandbox_has_no_overview_backdoor
FAILED tests/test_expert_evidence.py::test_episode_rejects_inconsistent_verdict_then_accepts_and_fills_corrected_root
FAILED tests/test_expert_evidence.py::test_teach_backed_pairs_cover_the_seed
=================== 4 failed, 20 passed, 1 skipped in 0.77s ====================
```

### Step 3

Tool: Bash
```json
{
  "command": "sed -n 120,240p src/metagrader/faa/lens.py; grep -n \"trail\" -r src | head -30"
}
```

```text
                if t.get("step_id") is not None and str(t.get("step_id")) == str(fid):
                    return i
        return next((i for i, t in enumerate(steps) if t.get("result") == "FAILURE"), None)

    def _trail_refs(self) -> list[tuple[str, RoutingCheck]]:
        out: list[tuple[str, RoutingCheck]] = []
        codes: set[str] = set()
        for t in self.rollout.routing_trail:
            ref = f"trail[{t.code}]" if t.code not in codes else f"trail[{t.code}:{t.check}]"
            codes.add(t.code)
            out.append((ref, t))
        return out

    def routing_trail(self) -> list[dict[str, Any]]:
        out = []
        for ref, t in self._trail_refs():
            self.inspected.add(ref)
            out.append({"ref": ref, **t.model_dump(), "flags": _trail_flags(t)})
        return out

    def subagents(self) -> list[dict[str, Any]]:
        obs_by_sa: dict[str, list[str]] = {}
        for o in self.rollout.observations:
            obs_by_sa.setdefault(o.subagent or "other", []).append(o.ref)
        out = []
        for s in self.rollout.subagents:
            ref = f"subagent[{s.subagent_id}]"
            self.inspected.add(ref)
            row = {"ref": ref, "subagent_id": s.subagent_id, "started_at": s.started_at,
                   "n_calls": len(s.call_ids), "timed_out": s.timed_out, "parse_failed": s.parse_failed,
                   **({"ended_without_logged_answer": True} if s.answer_not_logged else {}),
                   "claim": s.answer, "observation_refs": obs_by_sa.get(s.subagent_id, [])}
            if s.input_brief:
                row["input_brief"] = s.input_brief
            out.append(row)
        out.sort(key=lambda x: x["started_at"] or "")
        return out

    def solver_trace(self) -> dict[str, Any]:
        """The solver's side in one view: final answer, controller status, each micro-agent's claim with its routing
        code and flags (and the brief it was given), plus routing checks no micro-agent made (faa40's deterministic
        checks). Everything here is a claim to check against the evidence."""
        pass
        by_check: dict[str, list[tuple[str, RoutingCheck]]] = {}
        for ref, t in trail:
            by_check.setdefault(t.check, []).append((ref, t))
        used: set[str] = set()
        subs = self.subagents()
        for row in subs:
            hits = by_check.get(row["subagent_id"], [])
            if hits:
                row["routing"] = [{"ref": ref, "code": t.code, "mode": t.mode, "conclusion": t.conclusion,
                                   "confidence": t.confidence, "flags": _trail_flags(t)} for ref, t in hits]
                for ref, _ in hits:
                    used.add(ref)
                    self.inspected.add(ref)
        checks = []
        for ref, t in trail:
            if ref in used:
                continue
            self.inspected.add(ref)
            checks.append({"ref": ref, **t.model_dump(), "flags": _trail_flags(t)})
        return {"candidate_diagnosis": self.candidate(), "controller": self._controller(),
                "routing_checks": checks, "subagents": subs,
                "note": "claims, not evidence: AI_FALLBACK / micro-agent conclusions are model predictions"}

    def observations(self, subagent: str | None = None, tool: str | None = None, contains: str | None = None,
                     limit: int = 40, max_chars: int = 1500, offset: int = 0) -> list[dict[str, Any]]:
        """offset / max_chars page through a long result: every row states total_chars."""
        offset, max_chars = max(0, int(offset)), max(1, min(int(max_chars), 12000))
        rows = []
        pools = [("", self.rollout.observations)] + [(f"pool[{m}].", obs) for m, obs in self.pooled.items()]
        for prefix, obs in pools:
            for o in obs:
                if subagent and o.subagent != subagent:
                    continue
                if tool and tool.lower() not in o.tool.lower():
                    continue
                blob = json.dumps(o.arguments) + o.result
                if contains and contains.lower() not in blob.lower():
                    continue
                ref = prefix + o.ref
                self.inspected.add(ref)
                end = offset + max_chars
                rows.append({"ref": ref, "subagent": o.subagent, "tool": o.tool, "arguments": o.arguments,
                             "result": ("…" if offset else "") + o.result[offset:end]
                             + ("…" if len(o.result) > end else ""),
                             "total_chars": len(o.result),
                             **({"shown_chars": [offset, min(end, len(o.result))]}
                                if offset or len(o.result) > end else {})})
                if len(rows) >= limit:
                    return rows
        return rows

    def pool(self, others: list[Rollout]) -> dict[str, int]:
        """Group mode: add read-only raw observations from sibling rollouts on the same session."""
        for o in others:
            if o.case_id == self.rollout.case_id and o.rollout_id != self.rollout.rollout_id:
                self.pooled[o.model] = o.observations
        return {m: len(v) for m, v in self.pooled.items()}

    # ------------------------------------------------------------------ page structure
    def nodes(self, source: str) -> list[Node]:
        if source not in self.structures:
            raise KeyError(f"{source} was not captured for {self.session.case_id} "
                           f"(captured: {sorted(self.structures) or 'none'})")
        if source not in self._nodes:
            try:
                self._nodes[source] = parse_structure(source, self.structures[source])
            except ValueError as e:  # malformed JSON tree: say so rather than crash the episode
                raise ValueError(f"{source} could not be parsed: {e}") from e
        return self._nodes[source]

    def page_structure(self, source: str | None = None, query: str | None = None, limit: int = 30,
                       max_chars: int = 1500) -> dict[str, Any]:
        """No args: inventory of what was captured vs absent (no content refs). source only: an unfiltered
        outline of the first `limit` nodes plus how to search — never reported as absent. query: case-insensitive
        substring search over each node's tag, attributes and text ('|' separates alternatives), with the total
        match count. Every node shown is recorded as struct[<source>:i]."""
        limit = max(1, min(int(limit), 80))
        how = ("To search, pass query with locator text, label, id, or role (use '|' for alternatives). "
src/metagrader/schemas.py:132:    routing_trail: list[RoutingCheck] = Field(default_factory=list)
src/metagrader/env/backends.py:159:    finish_reason and usage (Fireworks / vLLM send it in a trailing chunk with empty choices)."""
src/metagrader/env/backends.py:238:      idle until a read timeout, and usage comes from the trailing usage chunk. `stream=False` keeps the plain
src/metagrader/env/tools.py:140:LEGACY_TOOLS = {"faa_overview": "the case card in the first message", "faa_routing_trail": "faa_solver_trace",
src/metagrader/env/tools.py:497:    problems = grounding_problems(cert, lens.inspected, needs_audit=bool(r.subagents or r.routing_trail))
src/metagrader/env/tools.py:519:    known = {s.subagent_id for s in lens.rollout.subagents} | {t.check for t in lens.rollout.routing_trail}
src/metagrader/env/prompts.py:19:- The candidate diagnosis, the routing trail and every subagent conclusion are claims to check, not evidence.
src/metagrader/env/prompts.py:57:submit_faa_grade. Cite refs exactly as they appear (trail[Q1], subagent[page_identity], recorded.jpg, timeline[3], …).
src/metagrader/faa/lens.py:7:  case_card | overview | candidate | steps[i] | trail[Q1] | subagent[page_identity] | obs[i] | pool[<model>].obs[i]
src/metagrader/faa/lens.py:124:    def _trail_refs(self) -> list[tuple[str, RoutingCheck]]:
src/metagrader/faa/lens.py:127:        for t in self.rollout.routing_trail:
src/metagrader/faa/lens.py:128:            ref = f"trail[{t.code}]" if t.code not in codes else f"trail[{t.code}:{t.check}]"
src/metagrader/faa/lens.py:133:    def routing_trail(self) -> list[dict[str, Any]]:
src/metagrader/faa/lens.py:135:        for ref, t in self._trail_refs():
src/metagrader/faa/lens.py:137:            out.append({"ref": ref, **t.model_dump(), "flags": _trail_flags(t)})
src/metagrader/faa/lens.py:164:        for ref, t in trail:
src/metagrader/faa/lens.py:172:                                   "confidence": t.confidence, "flags": _trail_flags(t)} for ref, t in hits]
src/metagrader/faa/lens.py:177:        for ref, t in trail:
src/metagrader/faa/lens.py:181:            checks.append({"ref": ref, **t.model_dump(), "flags": _trail_flags(t)})
src/metagrader/faa/lens.py:464:        refs |= {f"trail[{t.code}]" for t in self.rollout.routing_trail}
src/metagrader/faa/lens.py:465:        refs |= {f"trail[{t.code}:{t.check}]" for t in self.rollout.routing_trail}
src/metagrader/faa/lens.py:474:def _trail_flags(t: RoutingCheck) -> list[str]:
src/metagrader/faa/lens.py:501:_REF_RE = re.compile(r"(?:pool\[[\w.-]+\]\.)?obs\[\d+\]|subagent\[[\w#.-]+\]|trail\[[\w.:#-]+\]|steps\[\d+\]"
src/metagrader/faa/saboteur.py:3:Each fault rewrites the *claims* (final root, routing trail, subagent answers) of a rollout whose root cause the
src/metagrader/faa/saboteur.py:59:    for t in r.routing_trail:
src/metagrader/faa/saboteur.py:63:    r.routing_trail.append(RoutingCheck(code=code, check=check, mode=mode, conclusion=conclusion,
src/metagrader/faa/saboteur.py:91:    c.routing_trail = [t for t in c.routing_trail if t.code not in ("Q2", "Q3")]
src/metagrader/faa/saboteur.py:125:    c.routing_trail.append(RoutingCheck(code="AI_PASS", check="time_budget", mode="AI_FALLBACK",
src/metagrader/faa/muse115.py:18:The replay holds no controller routing trail, so the trail is reconstructed: one AI_FALLBACK check per micro-agent
src/metagrader/faa/muse115.py:59:# Routing code per micro-agent role (codes as FAA's evidence_trail uses them; FLOW / AST for roles it has none for).
```

### Step 4

Tool: Bash
```json
{
  "command": "python - <<'E'\nimport re\np='src/metagrader/faa/lens.py'\ns=open(p).read()\ns=s.replace(\"        pass\\n        by_check\",\"        trail = self._trail_refs()\\n        by_check\",1)\nopen(p,'w').write(s)\nE\npython -m pytest tests/test_expert_evidence.py 2>&1 | tail -5"
}
```

```text
tests/test_expert_evidence.py:448: AssertionError
=========================== short test summary info ============================
FAILED tests/test_expert_evidence.py::test_teach_backed_pairs_cover_the_seed
=================== 1 failed, 23 passed, 1 skipped in 0.35s ====================
```

### Step 5

I fixed the bug, and the three tests you listed now pass.

`solver_trace()` in `src/metagrader/faa/lens.py` had a stray `pass` where the line that builds `trail` should have been. The code below it used `trail`, so it raised a `NameError`. I replaced the `pass` with `trail = self._trail_refs()`.

`test_teach_backed_pairs_cover_the_seed` in the same file still fails. It wasn't in your list, and I didn't look into it. Of the 23 other tests in that file, 22 pass and 1 is skipped.

### Final verifier output

```text
...................s..F..                                                [100%]
=================================== FAILURES ===================================
____________________ test_teach_backed_pairs_cover_the_seed ____________________

    def test_teach_backed_pairs_cover_the_seed():
        from metagrader.config import BRAIN_DIR
        from metagrader.eval.reflect import teach_backed_pairs
        seed = {frozenset(p) for p in parse_pairs((BRAIN_DIR / "equivalent_roots.md").read_text())}
>       assert seed <= teach_backed_pairs()
E       AssertionError: assert {frozenset({'...ENT_ABSENT'})} <= frozenset()
E         
E         Extra items in the left set:
E         frozenset({'NSE_FLOW_NOT_READY_AT_DRIFT', 'NSE_STILL_LOADING'})
E         frozenset({'NSE_SAME_PAGE_LOCATOR', 'NSE_STATE_COLLAPSED'})
E         frozenset({'NSE_ERROR_PAGE_RENDERED', 'NSE_PAGE_LOAD_TIMEOUT'})
E         frozenset({'NSE_DATA_BOUND_LOCATOR', 'NSE_ELEMENT_ABSENT'})

tests/test_expert_evidence.py:448: AssertionError
=========================== short test summary info ============================
FAILED tests/test_expert_evidence.py::test_teach_backed_pairs_cover_the_seed
1 failed, 23 passed, 1 skipped in 0.36s

```

## metagrader-gen-266acc27__fjKtdFr

Evidence: /Users/manit_bohra/.opentrain/projects/opentrain-4d52ac27/tmp/teacher/ot-f0d6538a/trials/metagrader-gen-266acc27__fjKtdFr

Model(s): claude-sonnet-5-5

### Step 2

Tool: Bash
```json
{
  "command": "cd /app; grep -n \"240\" -B5 -A25 tests/test_connector_data.py | head -80; git ls-files | head -50"
}
```

```text
26-    assert sft.root_cause == "NSE_SAME_PAGE_LOCATOR" and sft.subagents
27-    assert conn.rollout_label(sft, label).verdict == "supported"
28-    assert set(conn.images("latest20-02")) == {"recorded", "live", "element"}
29-
30-
31:def test_all_240_rollouts_load(conn):
32-    cases = [f"{g}-{i:02d}" for g in ("previous20", "latest20") for i in range(1, 21)]
33-    rollouts = list(conn.rollouts(cases))
34:    assert len(rollouts) == 240
35-    assert sum(r.status == "missing" for r in rollouts) == 0
36-    supported = sum(len(conn.session_label(c).accepted_roots) > 0 for c in cases)
37-    assert supported == 28  # 15 previous20 + 13 latest20 per PLAN §2A
.gitignore
COSTS.md
CURSOR_GROK47_HANDOFF.md
EXPERIMENT_PLAN.md
ISSUES.md
PLAN.md
README.md
Trainfile
docs/learning-mode.md
docs/root-supervised-learning.md
faa_brain/abstention_rules.md
faa_brain/equivalent_roots.md
faa_brain/taxonomy.md
faa_brain/visual_traps.md
pyproject.toml
scripts/cost_ledger.py
scripts/pilot.sh
scripts/pilot_report.py
scripts/pilot_resume.sh
scripts/tool_wire_diagnostic.py
skills/faa-evolve/SKILL.md
skills/faa-investigate/SKILL.md
skills/faa-investigate/SKILL.root-derived-v0.md
skills/faa-learn/SKILL.md
skills/faa-recon/SKILL.md
splits/faa_v1.json
splits/metagrader_v2.json
splits/metagrader_v2_1.json
splits/metagrader_v2_1_changes.md
splits/metagrader_v2_1_coverage.md
splits/metagrader_v2_1_root_codes.md
splits/metagrader_v2_1_taxonomy.md
splits/metagrader_v2_coverage.md
splits/metagrader_v2_root_codes.md
splits/muse115_v1.json
src/metagrader/__init__.py
src/metagrader/cli.py
src/metagrader/config.py
src/metagrader/dataset/__init__.py
src/metagrader/dataset/__main__.py
src/metagrader/dataset/registry.py
src/metagrader/dataset/revision.py
src/metagrader/dataset/root_labels.py
src/metagrader/dataset/split_v2.py
src/metagrader/datasets.py
src/metagrader/env/__init__.py
src/metagrader/env/backends.py
src/metagrader/env/claude_code.py
src/metagrader/env/loop.py
src/metagrader/env/mcp_bridge.py
```

### Step 3

Tool: Bash
```json
{
  "command": "cd /app; python -m pytest tests/test_connector_data.py -x 2>&1 | tail -30; sed -n 1,20p tests/test_connector_data.py"
}
```

```text
============================= test session starts ==============================
platform linux -- Python 3.12.16, pytest-9.2.0, pluggy-1.7.0
rootdir: /app
configfile: pyproject.toml
plugins: anyio-4.16.0
collected 2 items

tests/test_connector_data.py ss                                          [100%]

============================== 2 skipped in 0.13s ==============================
"""Integration checks against the real FAA evaluation data. Skipped unless MG_DATA_ROOT (or the default path) exists."""
from __future__ import annotations

import pytest

from metagrader.config import DEFAULT_DATA_ROOT
from metagrader.faa.connector import FrozenBundleConnector

pytestmark = pytest.mark.skipif(not DEFAULT_DATA_ROOT.exists(), reason="FAA evaluation data not mounted")


@pytest.fixture(scope="module")
def conn():
    return FrozenBundleConnector()


def test_latest20_02_decimal_case(conn):
    s = conn.session("latest20-02")
    assert s.capture.recorded and s.capture.element and not s.capture.complete_production_capture
    label = conn.session_label("latest20-02")
```

### Step 4

Tool: Bash
```json
{
  "command": "cd /app; grep -n \"DATA_ROOT\" -r src | head; echo $MG_DATA_ROOT; ls /data 2>&1 | head; wc -l src/metagrader/faa/connector.py"
}
```

Tool: Bash
```json
{
  "command": "cd /app; cat src/metagrader/faa/connector.py"
}
```

```text
src/metagrader/config.py:8:DEFAULT_DATA_ROOT = Path.home() / ".t3/scratch/2026-11-19-bro-u-have-all-the-b9563052/evaluation"
src/metagrader/config.py:19:    root = Path(os.environ.get("MG_DATA_ROOT", DEFAULT_DATA_ROOT)).expanduser()
src/metagrader/config.py:22:            f"FAA evaluation data not found at {root}. Set MG_DATA_ROOT to the evaluation directory.")
src/metagrader/config.py:27:DEFAULT_MUSE_DATA_ROOT = Path.home() / "Desktop/projects/faa-grpo/data"
src/metagrader/config.py:32:    """MG_MUSE_DATA_ROOT: directory holding tasks_muse115.jsonl, replay_muse115.jsonl and tasks_manifest.json.
src/metagrader/config.py:34:    root = Path(os.environ.get("MG_MUSE_DATA_ROOT", DEFAULT_MUSE_DATA_ROOT)).expanduser()
src/metagrader/dataset/registry.py:72:        "MG_DATA_ROOT",
src/metagrader/dataset/registry.py:540:            notes=["default MG_MUSE_DATA_ROOT is the older snapshot, not rebuilt_171_v3"] if case else [],
src/metagrader/dataset/registry.py:1161:        "Muse rebuilt_171_v3 is not the default MG_MUSE_DATA_ROOT snapshot. The task schema matches the Muse connector, but the connector will not load these rows until its data root points here.",
src/metagrader/faa/muse115.py:3:Sources (config.muse_paths(); MG_MUSE_DATA_ROOT / MG_MUSE_LABELS override the defaults):

ls: cannot access '/data': No such file or directory
463 src/metagrader/faa/connector.py
```

```text
"""FrozenBundleConnector: loads the 40 FAA sessions, their 6 model rollouts each, and the expert labels.

Sources under MG_DATA_ROOT (see config.data_root):
  fixtures/latest20-NN.jsonl, previous-fixtures/previous20-NN.jsonl   frozen evidence + screenshots
  {latest20,previous20}/bundle-{grok,muse}.json                     historical Grok / Muse-shadow diagnoses
  {latest20,previous20}/labels-backup.json                          expert reviews (Nov 18 nightly backup)
  runs/{sft,opd}/latest20-NN/*/                                     BF16 fresh replays, latest20
  previous20-comparison/{sft,opd}/runs/previous20-NN/*/             BF16 fresh replays, previous20
  fp8-spec-all40/{sft,opd}/runs/<case>/*/                           FP8+spec fresh replays, all 40

Label parsing follows the evaluation dir's score_comparison.py: latest label row per review case wins, accepted
and rejected roots are pooled across both review sets, and a conflict clears the accepted set.

Labels live in a separate object from rollouts/sessions so the grading environment never sees them.
"""
from __future__ import annotations

import base64
import functools
import io
import json
import re
from pathlib import Path
from typing import Iterable, Iterator

from ..config import data_root
from ..schemas import (CaptureManifest, ExpertReview, Observation, RoutingCheck, Rollout, RolloutLabel,
                       Session, SessionLabel, SubagentRun)

GROUPS = ("previous20", "latest20")
BUNDLE_MODEL = {"bundle-grok.json": "grok", "bundle-muse.json": "prev_muse"}
FRESH_DIRS = {  # model -> {group: path template relative to data root}
    "bf16_sft": {"latest20": "runs/sft/{case}", "previous20": "previous20-comparison/sft/runs/{case}"},
    "bf16_opd": {"latest20": "runs/opd/{case}", "previous20": "previous20-comparison/opd/runs/{case}"},
    "fp8_sft": {"latest20": "fp8-spec-all40/sft/runs/{case}", "previous20": "fp8-spec-all40/sft/runs/{case}"},
    "fp8_opd": {"latest20": "fp8-spec-all40/opd/runs/{case}", "previous20": "fp8-spec-all40/opd/runs/{case}"},
}
# gold_eval/mappings/faa-3.5.0.json: 3.x folds the flow-change agent's answer into the final diagnosis.
FLOW_CAUSE_VERDICT = {
    "NSE_FLOW_APP_REGRESSION": "FLOW_CHANGE",
    "NSE_FLOW_CAUSE_UNDETERMINED": "FLOW_CHANGE",
    "NSE_FLOW_MISSING_ENABLING_STEP": "PREREQUISITE",
    "NSE_FLOW_NOT_READY_AT_DRIFT": "PREREQUISITE",
}

# Question prefix (as it appears in FAA prompts / bundle step names) -> canonical subagent id.
SUBAGENT_PREFIXES = (
    ("Blocking screens", "blocking_screens"),
    ("Page identity", "page_identity"),
    ("Element presence", "element_presence"),
    ("Divergence", "divergence"),
    ("Still loading", "still_loading"),
    ("Page stalled", "page_stalled"),
    ("Keyboard occlusion", "keyboard_occlusion"),
    ("Preconditions", "preconditions"),
    ("You are a precise visual inspector", "vision_inspector"),
    ("Visual inspection", "vision_inspector"),     # historical bundle step/subagent name for the same role
    ("You are a UI flow validation agent", "flow_agent"),
    ("You are a cause-sweep inspector", "cause_sweep"),
    ("You are the escalation evidence-explorer", "escalation"),
)
# Correction phrases in expert free text -> root codes. Used only as *hints* (never as exact labels).
CORRECTION_HINTS = (
    (r"locator chang", "NSE_SAME_PAGE_LOCATOR"),
    (r"element (is )?present", "NSE_SAME_PAGE_LOCATOR"),
    (r"element absent|element not found|element is not present", "NSE_ELEMENT_ABSENT"),
    (r"data bound", "NSE_DATA_BOUND_LOCATOR"),
    (r"still loading", "NSE_STILL_LOADING"),
    (r"error page", "NSE_ERROR_PAGE_RENDERED"),
    (r"flow change|diverged", "NSE_DIFFERENT_PAGE_FLOW"),
    (r"data related", "NSE_DATA_EMPTY"),
)


def subagent_id_for(text: str | None) -> str:
    text = (text or "").strip()
    m = re.search(r"Question you answer \(ONLY this question\):\s*(.*)", text)
    if m:
        text = m.group(1)
    for prefix, sid in SUBAGENT_PREFIXES:
        if text.startswith(prefix) or prefix in text[:200]:
            return sid
    return "other"


def unique_subagent_ids(ids: list[str]) -> list[str]:
    """A role that runs more than once in one rollout gets distinct ids (page_identity, page_identity#2, …) so the
    instances do not collide on one subagent[...] ref or one reward-credit slot."""
    seen: dict[str, int] = {}
    out = []
    for sid in ids:
        seen[sid] = seen.get(sid, 0) + 1
        out.append(sid if seen[sid] == 1 else f"{sid}#{seen[sid]}")
    return out


def correction_hints(text: str) -> list[str]:
    low = text.lower().replace("\\n", " ")
    return sorted({root for pat, root in CORRECTION_HINTS if re.search(pat, low)})


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _parse_json_text(text: str | None):
    if not isinstance(text, str):
        return None
    try:
        return json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip()))
    except ValueError:
        return None


def _unescape_copy_payload(raw: str) -> dict:
    # COPY text doubles JSON backslashes (see score_comparison.py).
    table = {"b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t", "v": "\v"}
    return json.loads(re.sub(r"\\(.)", lambda m: table.get(m[1], m[1]), raw))


def time_degraded(output: dict) -> bool:
    """Mirror of gold_eval.score.time_degraded: degraded without a missing-evidence marker means clock-ended."""
    checks = {t.get("check") for t in output.get("evidence_trail") or []}
    if "time_budget" in checks:
        return True
    return bool(output.get("degraded")) and not checks & {"live_evidence", "record_evidence"}


def flow_answer(events: list[dict]) -> dict | None:
    """Mirror of gold_eval.score.flow_answer."""
    answer = None
    for e in events:
        if e.get("event") in ("flow_conclusion", "flow_deferred_why"):
            a = e.get("answer") or {}
            if a.get("root_cause"):
                answer = a
    if not answer:
        return None
    root = answer["root_cause"]
    return {"verdict": FLOW_CAUSE_VERDICT.get(root), "root_cause": root, "from_flow_agent": True}


# --------------------------------------------------------------------------- split gating

def load_split() -> dict[str, list[str]]:
    from ..eval.splits import load_locked_split
    return load_locked_split(dataset="faa40")


def allowed_case_ids(splits: Iterable[str], dataset: str = "faa40") -> list[str]:
    """Kept for callers of the faa40-era API; see datasets.allowed_case_ids."""
    from ..datasets import allowed_case_ids as _allowed
    return _allowed(splits, dataset)


# --------------------------------------------------------------------------- connector

class FrozenBundleConnector:
    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root else data_root()

    # ---- sessions ---------------------------------------------------------
    def fixture_path(self, case_id: str) -> Path:
        group = case_id.split("-")[0]
        folder = "fixtures" if group == "latest20" else "previous-fixtures"
        return self.root / folder / f"{case_id}.jsonl"

    @functools.lru_cache(maxsize=64)
    def _fixture(self, case_id: str) -> dict:
        return _jsonl(self.fixture_path(case_id))[0]

    def session(self, case_id: str) -> Session:
        fx = self._fixture(case_id)
        ctx = fx["context"]
        ev = ctx.get("evidence", {})
        cap = fx.get("capture", {})
        roles = set(cap.get("image_roles", []))
        manifest = CaptureManifest(
            recorded="recorded" in roles, live="live" in roles, element="element" in roles,
            test_steps=bool(ctx.get("testSteps")),
            complete_production_capture=bool(cap.get("complete_production_capture")),
            limitation=cap.get("limitation", ""))
        return Session(
            case_id=case_id, group=case_id.split("-")[0], session_id=fx["provenance"]["session_id"],
            error_code=ev.get("error_code") or ev.get("error_message"), platform=ev.get("platform"),
            failed_step_id=str(ctx.get("failedStepId")), element=ev.get("element") or {},
            runtime_url=ev.get("runtime_url"), runtime_title=ev.get("runtime_title"),
            ready_state=ev.get("ready_state"), test_steps=ctx.get("testSteps") or [],
            capture=manifest, fixture_path=str(self.fixture_path(case_id)))

    def page_structures(self, case_id: str) -> dict[str, str]:
        """Frozen review bundles never captured DOM / a11y trees."""
        return {}

    def images(self, case_id: str) -> dict:
        """role -> PIL.Image for whichever of recorded/live/element the bundle actually captured."""
        from PIL import Image
        fx = self._fixture(case_id)
        out = {}
        raw = {"live": fx.get("live_screenshot_b64")}
        files = fx.get("files", {})
        ctx = fx["context"]
        raw["recorded"] = files.get(ctx.get("recorderPageScreenshot") or "fixture://recorded")
        raw["element"] = files.get(ctx.get("recorderElementScreenshot") or "fixture://element")
        for role, data in raw.items():
            if not data:
                continue
            if data.startswith("data:"):
                data = data.split(",", 1)[1]
            out[role] = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
        return out

    # ---- historical rollouts ---------------------------------------------
    @functools.lru_cache(maxsize=8)
    def _bundle(self, group: str, name: str) -> dict:
        return json.loads((self.root / group / name).read_text())

    @functools.lru_cache(maxsize=4)
    def _review_table(self, group: str) -> dict:
        """(case_number, model) -> (original_root, latest label row or None)."""
        backup = json.loads((self.root / group / "labels-backup.json").read_text())
        latest = {}
        for row in backup["labels"]:
            if row[2] not in latest or row[8] > latest[row[2]][8]:
                latest[row[2]] = row
        by_key = {self._bundle(group, n)["sample_key"]: model for n, model in BUNDLE_MODEL.items()}
        table = {}
        for batch in backup["batches"]:
            model = by_key[batch[3]]
            for case in (c for c in backup["cases"] if c[2] == batch[0]):
                n = int(case[3]) + 1
                payload = _unescape_copy_payload(case[6])
                table[(n, model)] = (payload["original_answer"]["root_cause"], latest.get(case[0]))
        return table

    def historical_rollout(self, case_id: str, model: str) -> Rollout:
        group, n = case_id.split("-")[0], int(case_id.split("-")[1])
        name = next(k for k, v in BUNDLE_MODEL.items() if v == model)
        case = self._bundle(group, name)["cases"][n - 1]
        # The stored review payload is authoritative; the bundle file was updated after import.
        reviewed = self._review_table(group).get((n, model))
        root = reviewed[0] if reviewed else (case.get("original_answer") or {}).get("root_cause")

        trail, observations = [], []
        for step in case.get("steps", []):
            tool = step.get("tool", "")
            if tool.startswith("FAA programmatic routing trail"):
                for t in _parse_json_text(step.get("result")) or []:
                    trail.append(RoutingCheck(**{k: t.get(k) for k in RoutingCheck.model_fields}))
                continue
            question, _, tool_name = tool.rpartition(" · ")
            observations.append(Observation(
                ref=f"obs[{len(observations)}]", subagent=subagent_id_for(question or tool),
                tool=tool_name or tool, arguments=step.get("arguments") or {}, result=str(step.get("result"))))
        raw = case.get("subagents", [])
        ids = unique_subagent_ids([subagent_id_for(s.get("name")) for s in raw])
        # Bundle steps name only the question, so observations of a repeated role stay on its base id.
        subagents = [SubagentRun(subagent_id=sid, question=s.get("name", ""),
                                 call_ids=s.get("call_ids", []), answer=s.get("answer"),
                                 parse_failed=s.get("answer") is None, started_at=s.get("first_request_at"))
                     for sid, s in zip(ids, raw)]
        return Rollout(
            rollout_id=f"{case_id}:{model}", case_id=case_id, model=model, source="historical_bundle",
            root_cause=root, routing_trail=trail, subagents=subagents, observations=observations,
            model_calls=len(case.get("history", [])), source_path=str(self.root / group / name),
            extra={"session_id": case.get("session_id")})

    # ---- fresh controller rollouts ---------------------------------------
    def _fresh_result_dir(self, case_id: str, model: str) -> Path | None:
        group = case_id.split("-")[0]
        folder = self.root / FRESH_DIRS[model][group].format(case=case_id)
        found = None
        for path in sorted(folder.glob("*/results.jsonl")):
            if _jsonl(path):
                found = path.parent
        return found

    def fresh_rollout(self, case_id: str, model: str) -> Rollout:
        run_dir = self._fresh_result_dir(case_id, model)
        if run_dir is None:
            return Rollout(rollout_id=f"{case_id}:{model}", case_id=case_id, model=model,
                           source="fresh_controller", root_cause=None, status="missing")
        result = _jsonl(run_dir / "results.jsonl")[-1]
        events = _jsonl(run_dir / "events.jsonl")
        output = result.get("output") or {}
        actual = dict(result.get("actual") or {})
        folded = flow_answer(events)
        if folded and actual.get("verdict") in (None, "UNIDENTIFIED"):
            actual = folded
        trail = [RoutingCheck(**{k: t.get(k) for k in RoutingCheck.model_fields})
                 for t in output.get("evidence_trail") or []]
        subagents, observations, calls, cancelled = _subagents_from_events(events)
        # A routing check that ended in no_usable_answer is a parse bailout for that micro-agent.
        bad = {t.check for t in trail if t.conclusion == "no_usable_answer"}
        for s in subagents:
            s.parse_failed = s.parse_failed or s.subagent_id in bad
        return Rollout(
            rollout_id=f"{case_id}:{model}", case_id=case_id, model=model, source="fresh_controller",
            root_cause=actual.get("root_cause"), verdict=actual.get("verdict"), status=result.get("status", ""),
            degraded=bool(output.get("degraded")), time_degraded=time_degraded(output),
            from_flow_agent=bool(actual.get("from_flow_agent")), routing_trail=trail, subagents=subagents,
            observations=observations, model_calls=calls, cancelled_calls=cancelled, source_path=str(run_dir),
            extra={"modes": result.get("modes"), "timings_ms": output.get("timings_ms"),
                   "plan": output.get("plan"), "same_page": output.get("same_page"),
                   "fix_directive": output.get("fix_directive")})

    def rollout(self, case_id: str, model: str) -> Rollout:
        if model in BUNDLE_MODEL.values():
            return self.historical_rollout(case_id, model)
        return self.fresh_rollout(case_id, model)

    def rollouts(self, case_ids: Iterable[str], models: Iterable[str] | None = None) -> Iterator[Rollout]:
        from ..schemas import MODELS
        for case_id in case_ids:
            for model in models and MODELS:
                yield self.rollout(case_id, model)

    # ---- labels (kept out of the grading env) -----------------------------
    def session_label(self, case_id: str) -> SessionLabel:
        group, n = case_id.split("-")[0], int(case_id.split("-")[1])
        table = self._review_table(group)
        label = SessionLabel(case_id=case_id)
        accepted, rejected = set(), set()
        for model in BUNDLE_MODEL.values():
            original, row = table.get((n, model), (None, None))
            if row is None:
                label.reviews.append(ExpertReview(reviewed_model=model, verdict="unreviewed",
                                                  original_root_cause=original))
                continue
            label.reviews.append(ExpertReview(reviewed_model=model, verdict=row[4], original_root_cause=original,
                                              reason=row[5] or "", alternative=row[6] or "",
                                              reviewed_at=row[8] or ""))
            if row[4] == "supported":
                accepted.add(original)
            elif row[4] == "contradicted":
                rejected.add(original)
        label.label_conflict = bool(accepted & rejected)
        label.accepted_roots = [] if label.label_conflict else sorted(accepted)
        label.rejected_roots = sorted(rejected)
        return label

    def rollout_label(self, rollout: Rollout, session_label: SessionLabel | None = None) -> RolloutLabel:
        sl = session_label or self.session_label(rollout.case_id)
        corrected = sl.accepted_roots[0] if len(sl.accepted_roots) == 1 else None
        hints = sorted({h for r in sl.reviews if r.verdict == "contradicted"
                        for h in correction_hints(r.reason + " " + r.alternative)})
        if rollout.model in BUNDLE_MODEL.values():
            review = next(r for r in sl.reviews if r.reviewed_model == rollout.model)
            if review.verdict == "unreviewed":
                return RolloutLabel(rollout_id=rollout.rollout_id, verdict=None, provenance="none")
            own_hints = correction_hints(review.reason + " " + review.alternative)
            return RolloutLabel(
                rollout_id=rollout.rollout_id, verdict=review.verdict, provenance="direct",
                corrected_root_cause=corrected if review.verdict == "contradicted" else None,
                acceptable_roots=sorted(set(sl.accepted_roots) | set(own_hints)),
                note=review.reason)
        root = rollout.root_cause
        if rollout.status == "missing" or root is None:
            return RolloutLabel(rollout_id=rollout.rollout_id, verdict=None, provenance="none")
        if root in sl.accepted_roots:
            return RolloutLabel(rollout_id=rollout.rollout_id, verdict="supported",
                                provenance="derived_from_accepted", acceptable_roots=sl.accepted_roots)
        if root in sl.rejected_roots:
            return RolloutLabel(rollout_id=rollout.rollout_id, verdict="contradicted",
                                provenance="derived_from_rejected", corrected_root_cause=corrected,
                                acceptable_roots=sorted(set(sl.accepted_roots) | set(hints)))
        if root in hints:  # experts named this root as one plausible correction: too ambiguous to score
            return RolloutLabel(rollout_id=rollout.rollout_id, verdict=None, provenance="none",
                                note="root appears among free-text correction hints")
        if sl.accepted_roots:
            return RolloutLabel(rollout_id=rollout.rollout_id, verdict="contradicted",
                                provenance="derived_from_accepted", corrected_root_cause=corrected,
                                acceptable_roots=sl.accepted_roots)
        return RolloutLabel(rollout_id=rollout.rollout_id, verdict=None, provenance="none")


def _subagents_from_events(events: list[dict]) -> tuple[list[SubagentRun], list[Observation], int, int]:
    """Rebuild the micro-agent tree from raw controller request/response events (OpenAI chat format)."""
    runs: dict[str, SubagentRun] = {}
    call_owner: dict[str, str] = {}
    tool_calls: dict[str, tuple[str, str, dict]] = {}   # tool_call_id -> (subagent, name, args)
    tool_results: dict[str, str] = {}
    vision: list[Observation] = []
    last_content: dict[str, str | None] = {}
    role_runs: dict[str, int] = {}                     # base role -> instances seen so far
    responded: set[str] = set()                        # instance keys that got at least one model_response
    requests = cancelled = 0

    def current(base: str) -> str:
        n = role_runs.get(base, 1)
        return base if n == 1 else f"{base}#{n}"

    for e in events:
        kind = e.get("event")
        if kind == "model_request":
            requests += 1
            msgs = e["payload"].get("messages", [])
            system = msgs[0].get("content") if msgs and msgs[0].get("role") == "system" else ""
            sid = subagent_id_for(system if isinstance(system, str) else "")
            call_owner[e["call_id"]] = sid
            if sid == "vision_inspector":
                question = " ".join(p.get("text", "") for m in msgs[1:] if isinstance(m.get("content"), list)
                                    for p in m["content"] if p.get("type") == "text")
                vision.append(Observation(ref="", subagent="vision_inspector", tool="vision_inspector",
                                          arguments={"question": question[:2000], "call_id": e["call_id"]},
                                          result=""))
                continue
            # A request with no assistant turn in its history opens a new conversation. If this role already ran
            # and that instance got a response, this is a second instance (page_identity#2), not more calls of
            # the first. (An unanswered first request being retried after a cancel stays on the same instance.)
            fresh_conv = not any(m.get("role") == "assistant" for m in msgs)
            if fresh_conv and sid in role_runs and current(sid) in responded:
                role_runs[sid] += 1
            role_runs.setdefault(sid, 1)
            key = current(sid)
            call_owner[e["call_id"]] = key
            sid = key
            run = runs.setdefault(sid, SubagentRun(subagent_id=sid, question=(system or "")[:400],
                                                   started_at=e.get("timestamp")))
            run.call_ids.append(e["call_id"])
            for m in msgs:
                if m.get("role") == "assistant":
                    for tc in m.get("tool_calls") or []:
                        fn = tc.get("function", {})
                        args = _parse_json_text(fn.get("arguments")) or {}
                        tool_calls.setdefault(tc["id"], (sid, fn.get("name", "?"), args))
                elif m.get("role") == "tool" and m.get("tool_call_id"):
                    content = m.get("content")
                    if isinstance(content, list):
                        content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
                    tool_results[m["tool_call_id"]] = str(content)
        elif kind == "model_response":
            sid = call_owner.get(e["call_id"], "other")
            responded.add(sid)
            msg = (e["response"].get("choices") or [{}])[0].get("message") or {}
            if sid == "vision_inspector":
                for v in vision:
                    if v.arguments.get("call_id") == e["call_id"]:
                        v.result = str(msg.get("content"))
                continue
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function", {})
                tool_calls.setdefault(tc["id"], (sid, fn.get("name", "?"), _parse_json_text(fn.get("arguments")) or {}))
            if msg.get("content") is not None or not msg.get("tool_calls"):
                last_content[sid] = msg.get("content")
        elif kind == "model_cancelled":
            cancelled += 1
            sid = call_owner.get(e.get("call_id", ""))
            if sid in runs:
                runs[sid].timed_out = True
    for sid, run in runs.items():
        if sid in last_content:
            run.answer = _parse_json_text(last_content[sid])
            run.parse_failed = run.answer is None
        else:
            run.parse_failed = True
    observations = [Observation(ref="", subagent=sid, tool=name, arguments=args,
                                result=tool_results.get(tc_id, "<no result logged>"))
                    for tc_id, (sid, name, args) in tool_calls.items()]
    observations += vision
    for i, o in enumerate(observations):
        o.ref = f"obs[{i}]"
    return list(runs.values()), observations, requests, cancelled
```

### Step 5

Tool: Bash
```json
{
  "command": "cd /app; sed -i 's/for model in models and MODELS:/for model in models or MODELS:/' src/metagrader/faa/connector.py; grep -n \"^MODELS\" -A3 src/metagrader/schemas.py"
}
```

```text
37:MODELS = ("grok", "prev_muse", "bf16_sft", "bf16_opd", "fp8_sft", "fp8_opd")
38-HISTORICAL_MODELS = ("grok", "prev_muse")
39-# Default grading set: Muse only (the model we ship). prev_muse is the only one an expert reviewed directly; the four
40-# fresh replays get labels derived from the expert-accepted roots of the same session. Grok is opt-in (--models grok).
```

### Step 6

I fixed the bug in `FrozenBundleConnector.rollouts()` in `src/metagrader/faa/connector.py`. I couldn't run the test, because it skips here: the FAA evaluation data isn't mounted at `DEFAULT_DATA_ROOT`, and `MG_DATA_ROOT` isn't set.

The loop read `for model in models and MODELS`. With the default `models=None`, `models and MODELS` evaluates to `None`, so iterating it raises a `TypeError`. When `models` is given, it evaluates to `MODELS`, so the argument was ignored. I changed it to `models or MODELS`. With the default, 40 cases times 6 models gives the 240 rollouts the test expects, and an explicit `models` argument is now respected.

The test's other assertions (no missing rollouts, 28 supported cases) depend on the real data. I haven't checked them.

### Final verifier output

```text
ssss.ssss.....s..s.F..........                                           [100%]
=================================== FAILURES ===================================
________ test_replay_hostnames_and_emails_are_hashed_like_the_fixtures _________

    def test_replay_hostnames_and_emails_are_hashed_like_the_fixtures():
        import json
        import re
        from metagrader.datasets import allowed_case_ids, connector_for
        from metagrader.faa.muse115 import sanitize
>       conn = connector_for("muse115")
               ^^^^^^^^^^^^^^^^^^^^^^^^

tests/test_muse115.py:433: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
src/metagrader/datasets.py:31: in connector_for
    return Muse115Connector()
           ^^^^^^^^^^^^^^^^^^
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

self = <metagrader.faa.muse115.Muse115Connector object at 0xffff87a1bdd0>
paths = None, evidence = None

    def __init__(self, paths: dict[str, Path] | None = None, evidence: dict[str, Path] | None = None):
        self.paths = {**muse_paths(), **(paths or {})}
        self.evidence = {**muse_evidence_paths(), **(evidence or {})}
        missing = [str(p) for k, p in self.paths.items() if not p.exists()]
        if missing:
>           raise FileNotFoundError(f"muse115 data not found: {missing}. Set MG_MUSE_DATA_ROOT (faa-grpo data dir) "
                                    "and MG_MUSE_LABELS (muse-expert-labels-115.jsonl).")
E           FileNotFoundError: muse115 data not found: ['/root/Desktop/projects/faa-grpo/data/tasks_muse115.jsonl', '/root/Desktop/projects/faa-grpo/data/replay_muse115.jsonl', '/root/Desktop/projects/faa-grpo/data/tasks_manifest.json', '/root/Desktop/projects/bandr-platform/.context/muse-labels/muse-expert-labels-115.jsonl']. Set MG_MUSE_DATA_ROOT (faa-grpo data dir) and MG_MUSE_LABELS (muse-expert-labels-115.jsonl).

src/metagrader/faa/muse115.py:148: FileNotFoundError
=========================== short test summary info ============================
FAILED tests/test_muse115.py::test_replay_hostnames_and_emails_are_hashed_like_the_fixtures
1 failed, 19 passed, 10 skipped in 0.95s

```

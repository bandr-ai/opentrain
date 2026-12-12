# Mining verifiable coding tasks: literature review

Research cutoff: 8 December 2026. Primary papers, project documentation and dataset cards; numbers are source-reported, not reproduced. **Unverified** means the specific claim/protocol could not be established. Proposed thresholds below are engineering choices, not published guarantees.

## Executive summary

1. SessionFarmer is the closest published match: conversations plus checkpoints become goal-centered, executable tasks; arbitrary turn slicing loses requirements.
2. SWE-chat and AgentLogs supply authentic human–agent traces, but do not themselves guarantee executable, test-verified tasks.
3. SWE-bench-style mining supplies a reliable template: pre-fix snapshot, standalone request, separate solution/test patches, fail-to-pass and pass-to-pass checks.
4. Missing issue text is tractable: R2E-Gym back-translates commits; SWE-smith uses diffs, failing tests and output; SessionFarmer reconstructs final obligations across dialogue.
5. Gold-patch success is necessary but insufficient: mutation testing and independent solutions detect weak and over-specific verifiers.
6. Static difficulty prediction has measured signal, especially edit fragmentation and repository structure; exact small-model pass bands still require calibration.
7. SWE-smith’s predicted easy/medium/hard sets achieved 58.6%/41.0%/17.0% expert solve rates, unusually close to the desired bands, but for a different model.
8. Qwen3.5-4B has reported 47.4–50.4% SWE-bench Verified baselines under richer scaffolds; these are not estimates for a 900-second minimal harness.
9. Feature-augmented IRT can transfer public response information to new tasks while separating model and scaffold effects.
10. Freeze deterministic mining features and tiers for evaluation; keep adaptive sampling and hints as separately versioned RL curriculum controls.

## 1. From developer activity to tasks

Here, **F2P** means a relevant test fails at the base and passes with the reference fix; **P2P** means regression tests pass both times. A passing gold patch proves consistency with one implementation, not complete specification coverage.

| Paper/source | Year/link | Start state, instruction and verifier | Key numbers / limitations |
|---|---|---|---|
| SWE-bench | 2023 [paper](https://arxiv.org/abs/2310.06770) | Mine issue-linked merged PRs; check out pre-fix commit; issue title/body is request; separate PR tests from production patch; require F2P and preserve P2P. | 2,294 tasks, 12 Python repositories. Existing repository tests are accessible; newly contributed evaluation tests are applied by evaluator. |
| SWE-bench Verified | 2024 [OpenAI](https://openai.com/index/introducing-swe-bench-verified/) | Human reviewers assess issue sufficiency and whether tests accept reasonable solutions; retain original task structure. | 500 tasks. Difficulty estimates concern an experienced engineer who can find the solution, not model pass probability. |
| SWE-bench-Live / RepoLaunch | 2025–26 [project](https://swe-bench-live.github.io/) | Fresh issue/PR tasks with automated environment construction; explicit test commands, parsers and F2P/P2P metadata. | Python Verified 500; rolling data and subsequent multilingual/Windows expansion. Submission audit allows only statement and image, withholding gold/evaluation fields. |
| SWE-rebench | 2025 [paper](https://arxiv.org/html/2505.20411v1) | Issue-linked PRs split into solution/test patches; automated install recipes, dependency freezing; ≥1 F2P, all F2P fixed, P2P retained. Quality model flags unclear requests and implementation-specific tests. | 21,336 tasks. Complexity classification 81% accuracy; test-correctness classification only 67%: flags are imperfect. |
| SWE-rebench V2 | 2026 [paper](https://arxiv.org/abs/2602.23866) | Language-agnostic expansion of executable commit/PR collection. | Exact release counts and repeated-flake protocol **unverified** here; pin dataset revision. |
| Multi-SWE-bench | 2025 [paper](https://openreview.net/pdf/40e737708e9efbb1fd2f1a121aea1d6340d5e1e5.pdf), [repo](https://github.com/multi-swe-bench/multi-swe-bench) | Issue resolution with containerized tests and human quality/difficulty review. Later `hints` describe newly defined symbols required by test/fix patches. | Original paper: 1,632 tasks. Cross-file tasks reduce performance; changing release counts should not be conflated. |
| SWE-bench-extra | 2024–25 [card](https://huggingface.co/datasets/nebius/SWE-bench-extra) | SWE-bench-style issue/PR filtering and execution validation; explicit base, production patch, test patch, F2P/P2P. | 6,376 rows currently; generated 80,036 training trajectories. Trajectories originate from mined tasks, not natural user chats. |
| SWE-Gym | 2024 [paper](https://arxiv.org/html/2412.21139v1) | SWE-bench extraction plus manually repaired executable environments; real issue descriptions and PR tests. | 2,438 tasks; Lite 230; 491 successful trajectories initially used for training. |
| R2E-Gym / SweGen | 2025 [paper](https://arxiv.org/html/2504.07164v1) | Mine commits without requiring linked issues/tests; synthesize descriptions by back-translation and generate executable tests around changes. | 8,135 tasks; repository-disjoint subset 4,578. 32B pass@1 34.4%; 51% includes inference scaling. |
| SWE-smith | 2025 [paper](https://arxiv.org/html/2504.21798v1) | Stable working checkout → LM/AST bugs, combined bugs or mirrored PR reversions; retain mutations breaking passing tests; synthesize issue from diff, F2P test and failure output. | 50K tasks, 128 repos; two-minute validation cap. PR mirroring uses current checkout, not historical base. |
| SWE-Dev: Building… | 2025 [paper](https://arxiv.org/abs/2506.07636) | Generate Gherkin-style scenarios then executable test patches; validate and collect/filter agent rollouts. | 7B/32B Verified: 23.4%/36.6%. This is not the identically named feature-development dataset. |
| SWE-Dev: Evaluating… | 2025 [paper](https://arxiv.org/abs/2505.16975) | Real feature-development tasks rather than only repairs. | 14K train/500 test; Claude 3.7 hard pass@3 22.45%. Detailed hidden-test protocol **unverified**. |
| SWE-Flow | 2025 [paper](https://arxiv.org/html/2506.09003v1) | Run tests to construct runtime function-dependency graph; topological development schedule; derive requirement document from target tests and construct incomplete development snapshots. | Controls dependency scope; synthetic development history, not observed chat history. Exact visible/hidden test split **unverified**. |
| SWE-Synth | 2025 [paper](https://arxiv.org/html/2504.14757v1) | Mask covered functions/classes and ask LM to reimplement; retain variants failing tests; original working implementation or successful repair rollout supplies target. | Reported +2.3 points over real-data training on SWE-bench Lite. |
| BugPilot | 2025 [paper](https://arxiv.org/html/2510.19898v1) | Agent intentionally injects bugs or adds features that accidentally break existing tests; generate bug reports from failures. | Feature-addition bugs outperform comparison data by ~2 points using 1.2K versus 3K examples. |
| Nemotron pipelines | 2025–26 [Cascade report](https://research.nvidia.com/labs/nemotron/files/Nemotron-Cascade.pdf), [SWE-v3 card](https://huggingface.co/datasets/nvidia/Nemotron-SFT-SWE-v3) | Combine mined/synthetic SWE sources; generate localization, repairs, tests and trajectories; filtering differs by subtask. | Cascade uses 8 responses/prompt for several SWE sources; patch-similarity filtering is not an execution-based correctness guarantee. No single universal “Nemotron SWE-synth” protocol. |
| SWE-chat; AgentLogs | 2026 [SWE-chat](https://arxiv.org/abs/2604.20779), [AgentLogs](https://huggingface.co/datasets/risenlab/agentlogs) | Authentic prompts, tool events, edits and outcomes/checkpoints: inputs for reconstruction, not ready verifiers. | SWE-chat initial abstract: 6K sessions; only 44% of agent-produced code survives commits. AgentLogs October release: 636K sessions/364K tasks. Version matters. |
| SessionFarmer / CropChat | 2026 [paper](https://arxiv.org/html/2611.02440v1) | Group dialogue/checkpoints into work episodes; rebuild offline container; derive final standalone obligations; author tests and quality rubrics; refine with requirement-breaking mutants and blind solver. | 242 tasks/61 repos/14 languages; refinement improves balanced accuracy 7–9 points. Tests, rubrics, gold and sessions hidden. Its LLM quality gate is less deterministic than tests alone. |

**Visibility and reliability:** distinguish tests public in a dataset download from tests exposed inside the solver container. In SWE-bench-style evaluation, base-repository tests remain usable; withheld PR tests measure generalization beyond visible feedback. For synthetic bugs, existing failing tests may already be visible, making localization easier. Do not assume all datasets hide all tests. Except where stated, per-source repeated-run flakiness screening was **not verified**; one successful before/after execution is not evidence of stability.

## 2. Difficulty assignment and control

| Source | Year/link | Key method | Measured evidence |
|---|---|---|---|
| Verified annotation | 2024 [source](https://openai.com/index/introducing-swe-bench-verified/) | Human time buckets: <15 min, 15–60 min, 1–4 h, >4 h. | 77.8% of original tasks estimated <1 h; fewer than 10% of Verified >1 h. |
| SWE-smith | 2025 [Appendix E](https://arxiv.org/html/2504.21798v1#A5) | Learned predictor of human-time labels; evaluate expert rollouts by predicted tier. | Easy/medium/hard solve rates 58.6/41.0/17.0%; difficulty did not predict training-data usefulness. |
| Static SWE difficulty study | 2026 [paper](https://arxiv.org/html/2608.18280v1) | 54 deterministic patch/repo/prompt features; 45,769 tasks, strong Qwen3-Coder agent. | AUC .863; pass-rate R² .409. Deleted lines, hunks, inter-hunk gaps dominate and predict lower success. Prompt-only AUC .599; R² .025. These are prediction metrics, not causal correlations or small-model calibration. |
| DARE | 2026 [paper](https://arxiv.org/html/2611.05797v1) | 151 static features; cross-benchmark prediction and two shared-agent scale anchors. | Held-out rank correlation .476–.621. Signed feature-group contribution correlations: transformation .412, validation .338, specification–solution gap .347, localization .255. These are grouped contributions, not raw LOC correlations. |
| DAPO | 2025 [paper](https://arxiv.org/html/2503.14476v1) | Resample away prompt groups with all-correct/all-wrong outcomes, retaining useful relative advantages. | Dynamic training selection, not static task labeling; requires current-model rollouts. |
| ProCuRL / ZPD | 2023 [paper](https://arxiv.org/abs/2304.12877) | Prioritize tasks near current competence boundary. | General RL curriculum evidence; no verified SWE-specific optimal pass band. |
| Hint scaffolding | 2025–26 [Multi-SWE](https://github.com/multi-swe-bench/multi-swe-bench), [OPRD](https://arxiv.org/html/2610.21496v1) | Symbol hints; global/local reminders about grounding, tool recovery and validation. | OPRD also trains models: gains cannot be attributed solely to test-time hints. |

No verified universal coefficient maps functions touched, test count, test-to-fix call distance, issue specificity or repository LOC to Qwen3.5-4B success. SWE-Flow supplies executable call graphs, but that does not establish a distance–solve-rate correlation. Treat these as candidate features; avoid interpreting test count as difficulty without accounting for coverage and parametrization.

## 3. Small-model capability and calibration

| Source | Year/link | Models / setting | Published numbers (%) |
|---|---|---|---|
| Qwen3 report | 2025 [Tables 16–20](https://arxiv.org/html/2505.09388v1) | 1.7B/4B/8B; LiveCodeBench v5, thinking | 33.2/54.2/57.5; 4B/8B non-thinking 21.3/22.8. Code generation, not repository-agent evaluation. |
| Qwen3.5 model card | 2026 [official card](https://huggingface.co/Qwen/Qwen3.5-4B) | 4B/9B; LiveCodeBench v6 | 55.8/65.6. Different split from v5. |
| Arctic-SWE | 2026 [Table 3](https://arxiv.org/html/2610.24914v1) | Mini-SWE-Agent-Plus; stock 4B/9B | Verified 47.4/56.2; trained Arctic 4B 62.0 on raw R2E-Gym, 65.0 with curated RL. |
| OPRD | 2026 [Table 2](https://arxiv.org/html/2610.21496v1) | Claude Code scaffold, ≤200 turns; stock 4B/9B | Verified 50.4/59.6; Pro 24.2/32.3; full training raises Verified to 61.2/70.0. |
| Agent Psychometrics | 2026 [paper](https://arxiv.org/html/2604.00594v1) | Feature-augmented Rasch IRT; separate model/scaffold ability; four agentic benchmarks | Predicts held-out tasks, benchmarks and combinations using statements, repository, tests and solutions. Direct precedent for calibrating new tasks from public response matrices. |
| tinyBenchmarks | 2024 [paper](https://arxiv.org/abs/2402.14992) | IRT and informative anchor selection | ~100 curated MMLU examples estimate a 14K-item benchmark; not evidence that 100 suffices for this SWE distribution. |

Do not transfer these aggregate percentages directly to private tasks. Timeout, token budget, inference speed, tool formatting, context and scaffold differ. Verified also risks contamination. No primary-source stock 4B Terminal-Bench/Aider result matching the proposed harness was verified here.

## 4. Concrete heuristics

| Rule | Source / evidential status |
|---|---|
| Require ≥1 reproducible F2P; gold passes all acceptance checks; preserve P2P. | [SWE-rebench](https://arxiv.org/html/2505.20411v1), established practice. |
| Mine one final engineering goal across turns; track superseded requirements and checkpoint provenance. | [SessionFarmer](https://arxiv.org/html/2611.02440v1). |
| Prefer compact edits for initial easy candidates; count hunks and gaps as well as LOC/files. | [Static study](https://arxiv.org/html/2608.18280v1); transfer needs calibration. |
| Record validation scope and specification–solution gap, not only patch size. | [DARE](https://arxiv.org/html/2611.05797v1). |
| Generate missing statements from behavior, failures and dialogue; audit every hidden assertion against visible requirements. | [R2E-Gym](https://arxiv.org/html/2504.07164v1), [Verified](https://openai.com/index/introducing-swe-bench-verified/). |

## Recommendations for our pipeline

1. **Quality before tiers.** Freeze base/head snapshots and dependencies; run base/gold checks three times in fresh offline containers; quarantine instability and infrastructure failures. Three repetitions is our proposed policy. Validate mutants and alternative solutions ([SWE-rebench](https://arxiv.org/html/2505.20411v1), [SessionFarmer](https://arxiv.org/html/2611.02440v1)).
2. **Deterministic provisional tiers.** Easy candidate: ≤1 production file, ≤2 hunks, ≤1 function; hard candidate: ≥4 files or ≥8 hunks or ≥3 interacting components; others medium. These numerical cutoffs are **unvalidated proposals**. Record churn, hunk gaps, functions, repo breadth, test runtime and call distance; exclude generated/vendor churn ([static study](https://arxiv.org/html/2608.18280v1), [DARE](https://arxiv.org/html/2611.05797v1)).
3. **Calibrate once, predict thereafter.** Run a stratified anchor sample with the exact 4B/900-second harness; fit a frozen calibrated predictor or feature-IRT model. Assign 60–80/30–50/0–20% bands only when supported; leave gaps/uncertain cases unassigned. Split by repository and time; bootstrap uncertainty ([Agent Psychometrics](https://arxiv.org/html/2604.00594v1)).
4. **Version a hint ladder.** Same verifier; variants add reproduction → failing test command → relevant module → function. Hide reference edits and acceptance tests. These ladder steps are proposed extrapolations, not a validated universal ordering ([SWE-smith](https://arxiv.org/html/2504.21798v1), [Multi-SWE](https://github.com/multi-swe-bench/multi-swe-bench)).
5. **Separate evaluation from RL.** Freeze held-out tier labels; use current-policy mixed-success sampling for RL and retain authentic failure cases for audits. Keep every variant/session family in one split ([DAPO](https://arxiv.org/html/2503.14476v1), [ProCuRL](https://arxiv.org/abs/2304.12877)).

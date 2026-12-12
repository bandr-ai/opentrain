# RL / Post-Training Environment Construction in Chinese Lab Technical Reports (DeepSeek, Xiaomi MiMo, Qwen, ByteDance Seed, Meituan LongCat, Ant Ling/Ring)

Scope note: primary sources were read directly (arXiv HTML) for DeepSeek-R1, DeepSeek-V3.2, MiMo-7B, MiMo-V2-Flash, Qwen3, Qwen3-Coder-Next, Tongyi DeepResearch, Seed1.5-Thinking, DAPO, and LongCat-Flash-Thinking-2601. The Qwen3-Coder (July 2025) blog, Ring-1T, and the MiMo-V2-Flash GitHub README are covered only through search snippets or secondary coverage, and are flagged as such. I did not read DeepSeek-V3.1, MiMo-VL, Qwen3-Max, Seed-OSS, Seed-Coder, VAPO (beyond what Seed1.5-Thinking says about it), or LongCat-Flash-Thinking v1 (see Gaps).

## Q1. What are the specific RL data/environment construction recipes in each report?

### Takeaway
Every lab uses the same core recipe. Collect problems that have a checkable answer, clean them so a rule or a sandbox can grade them (integer answers, no multiple choice, no proofs, tests validated against a gold solution), drop items the current model always solves or never solves, and grade with rules or execution wherever possible. Generative/rubric reward models are reserved for non-verifiable tasks and applied late or sparingly. What separates the labs is the scale and automation of environment synthesis for agentic tasks.

### Cited Findings

**DeepSeek-R1 (Jan 2025; Nature version)**
- R1-Zero uses only rule-based rewards: accuracy (boxed math answer, compiler/test cases for code) plus a format reward for putting reasoning in think tags, weighted equally. The authors avoid neural RMs because "neural reward models are susceptible to reward hacking during large-scale reinforcement learning." — [DeepSeek-R1 arXiv](https://arxiv.org/html/2501.12948)
- RL data mix (Table 4): Math 26K prompts; Code 17K competition problems plus 8K bug-fixing problems; STEM 22K multiple-choice; Logic 15K; General 66K (including 12K harmlessness). — [DeepSeek-R1](https://arxiv.org/html/2501.12948)
- Language consistency reward is the proportion of target-language words in the CoT. It costs a little benchmark performance, which the authors accept for readability. — [DeepSeek-R1](https://arxiv.org/html/2501.12948)
- Helpfulness RM was trained on 66K preference pairs (bs 256, lr 6e-6, 1 epoch, 8192 max length). Safety RM used 106K pointwise safe/unsafe-labeled prompts. — [DeepSeek-R1](https://arxiv.org/html/2501.12948)
- GRPO hyperparameters: group size 16, lr 3e-6, KL coef 0.001, temperature 1 (0.7 in stage 2), max length 32,768 raised to 65,536 after step 8.2K, 32 questions × 16 = 512 samples per step, reference model reset to the latest policy every 400 steps. Stage 2 ran 1,700 steps. — [DeepSeek-R1](https://arxiv.org/html/2501.12948)

**DeepSeek-V3.2 / V3.2-Speciale (Dec 2025)**
- The agentic task synthesis pipeline generates "over 1,800 distinct environments and 85,000 complex prompts". — [DeepSeek-V3.2 arXiv 2512.02556](https://arxiv.org/html/2512.02556)
- Table 1 breakdown:

  | Type | Tasks | Environment | Prompts |
  |---|---|---|---|
  | Code agent | 24,667 | real | extracted |
  | Search agent | 50,275 | real | synthesized |
  | General agent | 4,417 | synthesized | synthesized |
  | Code interpreter | 5,908 | real (Jupyter) | extracted |

  Source: [DeepSeek-V3.2](https://arxiv.org/html/2512.02556)
- Code agent: mined "millions of issue-PR pairs" from GitHub and filtered them with heuristics and an LLM. An environment-setup agent builds executable environments, and test output is parsed as JUnit. An environment counts as valid only if the gold patch gives ≥1 fail-to-pass test and 0 pass-to-fail tests. Covers Python, Java, JS, TS, C, C++, Go, PHP. — [DeepSeek-V3.2](https://arxiv.org/html/2512.02556)
- Code interpreter: Jupyter notebook environment; math, logic, and data-science problems that require code execution. — [DeepSeek-V3.2](https://arxiv.org/html/2512.02556)
- Rewards: rule-based outcome reward, plus a length penalty and a language-consistency reward for reasoning/agent tasks. General tasks use a generative RM where "each prompt has its own rubrics for evaluation." — [DeepSeek-V3.2](https://arxiv.org/html/2512.02556)
- Specialist distillation: specialists are trained from the same base for math, programming, logical reasoning, general agent, agentic coding, and agentic search, each in thinking and non-thinking modes. They are then distilled into one model, and RL closes the remaining gap. — [DeepSeek-V3.2](https://arxiv.org/html/2512.02556)
- Speciale is trained "exclusively on reasoning data with a reduced length penalty during RL" and adds the DeepSeekMath-V2 proof dataset and reward. Results: IMO 2025 35/42, IOI 2025 492/600, ICPC WF 10/12. The authors say its token efficiency is "significantly inferior" to Gemini-3.0-Pro. — [DeepSeek-V3.2](https://arxiv.org/html/2512.02556)

**Xiaomi MiMo-7B (May 2025)**
- About 130K verifiable problems: ~100K math and ~30K code. — [MiMo-7B arXiv 2505.07608](https://arxiv.org/html/2505.07608)
- Math cleaning steps:
  - An LLM removes proof and multiple-choice problems.
  - Problems keep their original form (not rewritten to integer answers, unlike DAPO).
  - Global n-gram dedup and decontamination.
  - Problems that strong reasoners can't solve, or that have wrong answers, are removed.
  - The SFT model makes 16 rollouts per problem, and problems with pass rate >90% are dropped ("removes approximately 50% of easy problems").

  Source: [MiMo-7B](https://arxiv.org/html/2505.07608)
- Code cleaning: drop problems with no tests and problems whose golden solution fails its own tests. If there is no golden solution, drop the problem when strong models pass no test in 16 rollouts. Drop problems the SFT model solves 16/16. — [MiMo-7B](https://arxiv.org/html/2505.07608)
- Verifiers: Math-Verify library for math. An online judge runs hundreds of tests per problem in parallel, scoring thousands of problems per iteration. There is no format reward and no length penalty. — [MiMo-7B](https://arxiv.org/html/2505.07608)
- Test-difficulty-driven code reward (see Q3). — [MiMo-7B](https://arxiv.org/html/2505.07608)

**Xiaomi MiMo-V2-Flash (Jan 2026; 309B total / 15B active)**
- Agentic RL task table (Table 8):

  | Agent type | Tasks | Environment | Prompts |
  |---|---|---|---|
  | Code | 90K | real | real |
  | Code | 30K | real | synthesized |
  | Search | 150K | real | synthesized |
  | General | 50K | synthesized | synthesized |

  Source: [MiMo-V2-Flash arXiv 2601.02780](https://arxiv.org/html/2601.02780v1)
- Code agent: environments are provisioned automatically from repository snapshots, with a "70% success rate across 8 programming languages". The cluster runs "over 10,000 concurrent pods". The scaffold has three tools (bash, str_replace, finish). About 120K environments were used in RL. — [MiMo-V2-Flash](https://arxiv.org/html/2601.02780v1)
- Terminal agent: tasks come from Stack Overflow/Stack Exchange. About 30K queries remain after environment verification and pass-rate filtering, which removes tasks with "unreliable correctness judgments or insufficient complexity". — [MiMo-V2-Flash](https://arxiv.org/html/2601.02780v1)
- Web-dev agent: rollouts run in Playwright, and a multimodal verifier "scores rollout executions from recorded videos". — [MiMo-V2-Flash](https://arxiv.org/html/2601.02780v1)
- Search agent: queries built by recursive fact-graph expansion. Difficulty scales with relation-chain depth and detail obfuscation. Tools are search, open, and find. — [MiMo-V2-Flash](https://arxiv.org/html/2601.02780v1)
- Function-calling agent: synthetic application environments with tool-call graphs that encode explicit data dependencies and implicit state dependencies. — [MiMo-V2-Flash](https://arxiv.org/html/2601.02780v1)
- Rewards: verifiable tasks use programmatic checks plus an LLM judge against curated problem-solution pairs. Subjective tasks use "an advanced LLM judge evaluates responses against detailed rubrics and reference answers". — [MiMo-V2-Flash](https://arxiv.org/html/2601.02780v1)
- MOPD (Multi-Teacher On-Policy Distillation):
  1. SFT.
  2. Independent domain-RL teachers.
  3. The student samples on-policy and gets token-level reverse-KL from the teachers. Advantage = teacher log-ratio + α·GRPO outcome advantage. Tokens with large train/inference ratio mismatch are discarded.

  The student beat its best teacher on some benchmarks (Arena-Hard Hard +4.1, HMMT +1.8) and fell behind on others (BrowseComp −6.3). — [MiMo-V2-Flash](https://arxiv.org/html/2601.02780v1)
- The GitHub README reportedly describes "over 100,000 verifiable tasks" from real GitHub issues. This comes from a search snippet; the paper's own figure is ~120K environments. — [MiMo-V2-Flash GitHub](https://github.com/xiaomimimo/MiMo-V2-Flash)

**Alibaba Qwen3 (May 2025)**
- Reasoning RL used only **3,995 query-verifier pairs**. The criteria: not used in cold start, learnable by the cold-start model, as challenging as possible, broad sub-domain coverage. AIME'24 rose from 70.1 to 85.1 over 170 RL steps (235B-A22B). — [Qwen3 arXiv 2505.09388](https://arxiv.org/html/2505.09388)
- Cold-start query filtering used Qwen2.5-72B-Instruct to drop:
  - queries that are hard to verify (multi-part or general text generation);
  - queries it answers correctly without CoT.

  QwQ-32B then generated N responses. For queries with positive pass@N, responses were removed for wrong answers, repetition, guessing, think/summary inconsistency, language mixing, or similarity to validation items. Humans reviewed queries where the model always failed. — [Qwen3](https://arxiv.org/html/2505.09388)
- The General RL stage covers 20+ tasks with three reward types:
  1. rule-based (instruction/format adherence; "helps prevent reward hacking");
  2. model-based with a reference answer (Qwen2.5-72B-Instruct as judge);
  3. model-based without a reference (preference-trained RM).

  Agent ability is trained with multi-turn rollouts that get real environment execution feedback. — [Qwen3](https://arxiv.org/html/2505.09388)

**Qwen3-Coder (Jul 2025) and Qwen3-Coder-Next (Feb 2026)**
- The Qwen3-Coder blog names environment scaling as the main challenge of long-horizon agent RL. Per the Chinese blog and InfoQ, Qwen ran **20,000 independent environments in parallel** on Alibaba Cloud. I did not verify this figure in the English text. — [Qwen3-Coder blog](https://qwenlm.github.io/blog/qwen3-coder/); [Chinese blog](https://qwenlm.github.io/zh/blog/qwen3-coder/); [InfoQ](https://www.infoq.com/news/2025/07/qwen3-coder)
- Qwen3-Coder-Next builds tasks from issue-linked PRs, split into buggy state, fix, and test patch. "A specialized environment-building agent then constructs a runnable Docker environment and verification script". The verifier must reliably tell buggy and fixed states apart. — [Qwen3-Coder-Next arXiv 2603.00729](https://arxiv.org/html/2603.00729)
- Bug injection seeds bugs through model-driven rewriting, semantic perturbation, and rule-based transforms. "We retain generated bugs only when they fail existing tests and are resolved by patch reversion." — [Qwen3-Coder-Next](https://arxiv.org/html/2603.00729)
- Scale:
  - PR set: 807,693 instances from 52,960 repos (Python 202,302; JS/TS 175,660; Go 121,062).
  - Bug-synthesis set: 851,898 instances from 5,019 repos, drawn from SWE-smith, SWE-Flow, SWE-rebench, SWE-smith-multi, and Multi-SWE-RL.

  Source: [Qwen3-Coder-Next](https://arxiv.org/html/2603.00729)
- QA: a quality-assurance agent removes ambiguous tasks, inconsistent environments, and misaligned tests. Non-functional verifiers are detected automatically. A dedicated model was trained to build environments. All environments are stored as reusable Docker images. — [Qwen3-Coder-Next](https://arxiv.org/html/2603.00729)
- Tool-call format diversity: training used 20 tool chat templates (varying definitions, call syntax, and response wrapping). SWE-bench Verified improves as template diversity grows, with data held fixed. — [Qwen3-Coder-Next](https://arxiv.org/html/2603.00729)
- SWE reward: trajectory-level success, a penalty for unfinished trajectories that exceed the max turns, and token-level penalties for invalid tool calls. — [Qwen3-Coder-Next](https://arxiv.org/html/2603.00729)

**Tongyi DeepResearch (Oct 2025; 30.5B-A3.3B)**
- QA synthesis: a knowledge graph is built by random walks plus web search and isomorphic tables from real sites. Subgraphs and subtables are sampled to generate QA. Difficulty is raised by "atomic operations" that add uncertainty (e.g., merging entities with similar attributes). A set-theory formalization reduces shortcuts and makes answers verifiable. — [Tongyi DeepResearch arXiv 2510.24701](https://arxiv.org/html/2510.24701)
- Environments:
  - **Prior world:** no tools.
  - **Simulated:** an offline 2024 Wikipedia database with local RAG tools. Its reward curve tracks the real environment, and the authors call it a "wind tunnel laboratory".
  - **Real:** a unified sandbox with rate limits, caching, timeout/retry, graceful degradation, and backup search APIs.

  Source: [Tongyi DeepResearch](https://arxiv.org/html/2510.24701)
- The reward is "a pure 0 or 1 signal of answer correctness". There is no format reward, because SFT already teaches the format. — [Tongyi DeepResearch](https://arxiv.org/html/2510.24701)

**ByteDance Seed1.5-Thinking (Apr 2025)**
- STEM, ~100K problems (sampled from a pool of several hundred thousand; >80% math):
  - Remove incomplete or ambiguous items.
  - Remove problems Doubao-Pro 1.5 solves in worst-of-N (always right).
  - When the reference answer disagrees with several self-consistent strong models, treat it as suspect and send it to human experts.
  - Convert multiple choice to fill-in or short answer "to remove guessing".
  - Make answers integers where possible.

  Source: [Seed1.5-Thinking arXiv 2504.13914](https://arxiv.org/html/2504.13914)
- Code: competition problems, each with a description, unit tests, and a checker script for output format and edge cases. Runs in an in-house sandbox, with an offline eval set that correlates strongly with official verdicts. — [Seed1.5-Thinking](https://arxiv.org/html/2504.13914)
- Logic puzzles: ~10K problems over **22 task types** (24-point, mazes, Sudoku, …). Each has a generator plus a verifier that serves directly as the reward. Difficulty is configurable and raised gradually as the model improves. — [Seed1.5-Thinking](https://arxiv.org/html/2504.13914)
- Non-verifiable data covers creative writing, translation, knowledge QA, and role-play. Filtering: the SFT model generates candidates, an RM scores them, and prompts with low score variance are dropped. Prompts whose reward climbed past a threshold during earlier RL are also dropped, because over-optimizing them causes premature collapse of exploration. A pairwise generative RM outputs P(YES/NO) as the reward, which reduces outlier scores in mixed training. — [Seed1.5-Thinking](https://arxiv.org/html/2504.13914)
- Seed-Verifier vs Seed-Thinking-Verifier:

  | Verifier | Training accuracy | Accuracy on 456 hard human-labeled cases |
  |---|---|---|
  | Seed-Verifier | >98% | 82.7% |
  | Seed-Thinking-Verifier | >99% | 99.3% |

  The thinking verifier reasons before its verdict. It reduces reward hacking and format errors such as 2^19 vs 524288, at extra GPU cost. — [Seed1.5-Thinking](https://arxiv.org/html/2504.13914)

**ByteDance DAPO (Mar 2025)**
- DAPO-Math-17K: 17K prompts with answers turned into integers using an LLM that rewrites the question. For example, an answer of (a+√b)/c becomes "a+b+c", so parsing is trivial and formula-parser errors disappear. Reward is +1/−1 from exact equivalence, and reward models are avoided because of hacking. — [DAPO arXiv 2503.14476](https://arxiv.org/html/2503.14476)

**Meituan LongCat-Flash-Thinking-2601 (Jan 2026)**
- Domain graphs: a pipeline turns a domain spec into tools, a DB schema, DB contents, and tool code. The code is validated by unit tests and a debugging agent, with >95% success. Each domain graph has ">60 tools organized in a dense dependency graph". — [LongCat-Flash-Thinking-2601 arXiv 2601.16725](https://arxiv.org/html/2601.16725v2)
- An environment is instantiated by sampling a tool chain and expanding it by BFS. A tool is added only when its dependencies are already present, with a minimum of 20 tools per environment. A task consists of a description, a user profile, and rubrics. The rubrics are consistency-checked so that "any executable tool chain can be accepted as a correct solution." Pre-training trajectories are verified by executing code and checking the final DB state. — [LongCat-2601](https://arxiv.org/html/2601.16725v2)
- Scale: 10,000+ environments across 20+ domains, with up to 32,000 environments running concurrently on ~400 machines. — [LongCat-2601](https://arxiv.org/html/2601.16725v2); [search summary](https://arxiv.org/abs/2601.16725)

**Ant Ring-1T (Oct 2025)** (search snippets only)
- The pipeline has a Reasoning RL corpus and a General RL corpus (math, code, science, logic, writing). Corpus sizes were not found. ASystem includes sandboxes for verifying code execution. — [Ring-1T arXiv 2510.18855](https://arxiv.org/abs/2510.18855v1); [VentureBeat](https://venturebeat.com/ai/inside-ring-1t-ant-engineers-solve-reinforcement-learning-bottlenecks-at)

### Inferences
- The shared recipe a practitioner can copy:
  1. Pick problems with a single checkable answer.
  2. Normalize answers so a deterministic rule can grade them (integers, canonical JSON, labels; no multiple choice).
  3. Validate the verifier against a gold solution (tests pass on gold, fail on the broken state).
  4. Run the current policy k = 8–16 times and keep items with an intermediate pass rate.
  5. Use rule or execution rewards, and add rubric or LLM-judge rewards only for the non-verifiable remainder.
- Qwen3 got a 15-point AIME gain from just 3,995 carefully chosen items. Small, well-curated, learnable RL sets beat large noisy ones, which suits practitioner-scale benchmark tasks.
- For noisy-label classification in OpenTrain, two Seed1.5 moves transfer directly: suspect-reference detection (where strong models agree with each other but disagree with the label) and pruning low-reward-variance prompts. Both are effectively label-noise cleaning steps.
- For structured JSON extraction, the DAPO and Seed lesson is to make answers deterministically parseable and compare them with field-level rules, not a judge.

### Gaps
- DeepSeek-V3.1, MiMo-VL, Qwen3-Max/Qwen3.5+, Seed-OSS, Seed-Coder, Seed 1.6/2.0, LongCat-Flash-Thinking v1, and Ling/Ring data details were not read, due to the tool-call budget.
- I did not reach the DeepSeek-R1 rejection-sampling counts (often cited as ~600K reasoning + ~200K non-reasoning) or its distillation-vs-small-model-RL finding in the fetched portion, so they are unverified here.

## Q2. How are agentic/tool environments and their verifiers synthesized automatically?

### Takeaway
There are three patterns.
1. **Mine real artifacts and build executable environments with an agent.** GitHub issue/PR → Docker → tests, validated with fail-to-pass and pass-to-fail checks.
2. **Synthesize the whole environment.** An agent writes a database, tool functions, a task, a solution function, and a verification function, then keeps tasks whose difficulty it can tune.
3. **Synthesize search QA from a knowledge or fact graph,** with obfuscation for difficulty, and keep an item only if the answer is verified and naive solvers fail.

The design principle across all three is "hard to solve but easy to verify".

### Cited Findings
- DeepSeek-V3.2 general-agent synthesis. An agent in a sandbox with bash and search:
  1. populates a database for a task category (e.g., travel planning);
  2. synthesizes task-specific tool functions;
  3. proposes a task together with solution and verification functions, iteratively raising difficulty and adding tools when needed.

  The solution function may only call tools, so the task is solvable through the tool interface. Tasks are "hard to solve but easy to verify." — [DeepSeek-V3.2](https://arxiv.org/html/2512.02556)
- DeepSeek-V3.2 search-agent synthesis: sample long-tail entities, then a question-construction agent searches and writes QA. Several answer agents produce candidates. A verification agent keeps a sample only when "the ground-truth is correct and all candidates are verifiably incorrect." Rubric-based generative rewards cover helpfulness. — [DeepSeek-V3.2](https://arxiv.org/html/2512.02556)
- DeepSeek-V3.2 code environments: valid only if the gold patch yields ≥1 fail-to-pass test and 0 pass-to-fail tests; JUnit-format result parsing. — [DeepSeek-V3.2](https://arxiv.org/html/2512.02556)
- Qwen3-Coder-Next: an env-building agent produces a Docker image plus a verification script that must distinguish buggy from fixed. A QA agent and automated detection remove non-functional verifiers. For single-turn RL it generates multiple candidate unit tests and keeps "the tests that achieve the highest consensus under majority voting across independently generated solutions." — [Qwen3-Coder-Next](https://arxiv.org/html/2603.00729)
- LongCat-2601: tool and DB code is generated from a domain spec and validated by unit tests and a debugging agent (>95% success). Environments grow by BFS over the dependency graph. Rubrics are consistency-checked so any valid tool chain passes. Verification checks the final DB state. — [LongCat-2601](https://arxiv.org/html/2601.16725v2)
- LongCat-2601 noise injection: "instruction noise" (ambiguous user behavior) and tool noise (failures, partial results) are added progressively, and the injected noise must "not invalidate task solvability". Results going from cold start → clean RL → noisy RL:

  | Benchmark | Cold start | Clean RL | Noisy RL |
  |---|---|---|---|
  | τ²-Bench | 78.8 | 87.1 | 88.2 |
  | τ²-Noise | 58.8 | 62.2 | 67.1 |
  | VitaBench-Noise | 6.3 | 13.3 | 20.5 |

  Source: [LongCat-2601](https://arxiv.org/html/2601.16725v2)
- MiMo-V2-Flash: function-calling environments built from tool-call graphs with explicit data and implicit state dependencies. The web-dev verifier is a multimodal model scoring Playwright recordings. Terminal tasks come from Stack Exchange and are filtered by pass rate. — [MiMo-V2-Flash](https://arxiv.org/html/2601.02780v1)
- Tongyi: an offline Wikipedia-2024 simulated environment lets the team iterate cheaply before running against the real web, and its reward curves track the real environment. The real-tool sandbox adds caching, retries, and backup APIs for stability. — [Tongyi DeepResearch](https://arxiv.org/html/2510.24701)
- Seed1.5-Thinking logic puzzles: a generator plus programmatic verifier for each of 22 puzzle types, with adjustable difficulty. — [Seed1.5-Thinking](https://arxiv.org/html/2504.13914)

### Inferences
- For OpenTrain-sized tool-calling tasks, LongCat and DeepSeek V3.2 give a cheap template:
  - Have an LLM write a small SQLite DB and 5–20 Python tool functions.
  - Write the task together with a solution function that may only use the tools, plus a state-check verifier.
  - Keep a task only if the solution function passes and the target small model has 0 < pass@k < 1.
- The rubric consistency check ("any executable tool chain is accepted") matters for avoiding false negatives. A benchmark grader should check final state or output, not the exact call sequence.
- For "build evals/training data from raw documents", the DeepSeek and Tongyi search-QA recipe maps over directly. Generate QA from document facts, verify the answer against the source, and discard items that a no-retrieval baseline already answers.
- Training on diverse tool-call templates (Qwen3-Coder-Next) suggests a benchmark could test robustness to tool-schema format shifts.

### Gaps
- The full Qwen3-Coder (July 2025) environment details and the confirmed English-source "20K environments" number were not obtained.
- DeepSeek did not give the prompt templates for its synthesis agents.

## Q3. How do they filter by difficulty and avoid trivially solvable or unsolvable items?

### Takeaway
Use pass-rate filtering with the current policy (or the SFT model) over 8–16 rollouts: drop all-correct items and drop all-wrong items that are probably broken. Then apply dynamic sampling during RL so every batch has non-zero advantage variance. Several labs keep a small easy pool (MiMo, 10%) or continually refresh the active set (Tongyi, LongCat), because deleting easy items outright destabilizes training. For code, partial-credit rewards turn hard problems into a usable signal.

### Cited Findings
- MiMo-7B difficulty filtering:
  - Math: drop items with pass rate >90% over 16 SFT rollouts (removes ~50%).
  - Code: drop items solved 16/16.
  - Unsolvable or broken items: drop those strong reasoners cannot solve, and drop code with no golden solution when strong models pass no test in 16 rollouts.

  Source: [MiMo-7B](https://arxiv.org/html/2505.07608)
- MiMo-7B easy-data re-sampling: items with pass rate 1 go into an easy pool that is sampled with probability α = 10%. "Simply deleting easy problems was reported to cause significant policy-update instability". — [MiMo-7B](https://arxiv.org/html/2505.07608)
- MiMo-7B test-difficulty-driven code reward:
  - Each test's pass rate is computed across rollouts from several models, and tests are clustered into difficulty levels.
  - **Strict:** a level's reward is earned only if all tests in that level and all easier levels pass.
  - **Soft:** each level's score is split equally over its tests, and the reward is the sum over passed tests.

  This is inspired by IOI subtask scoring. The number of levels and the clustering method are not given. — [MiMo-7B](https://arxiv.org/html/2505.07608)
- DeepSeek-V3.2 general agent: keep instances with "non-zero pass@100", leaving 1,827 environments and 4,417 tasks. Difficulty check on 50 sampled tasks: V3.2-Exp pass@1 12% vs GPT-5-Thinking 62%. — [DeepSeek-V3.2](https://arxiv.org/html/2512.02556)
- Qwen3: RL items must be "learnable for the cold-start model" and "as challenging as possible". Cold-start queries Qwen2.5-72B answers without CoT are dropped. — [Qwen3](https://arxiv.org/html/2505.09388)
- Qwen3-Coder-Next: per-instance pass-rate distributions are estimated, and both overly easy and noisy-failure cases are removed. SFT and RL prompts are kept disjoint. — [Qwen3-Coder-Next](https://arxiv.org/html/2603.00729)
- Seed1.5-Thinking: remove items Doubao-Pro 1.5 gets right in worst-of-N. For non-verifiable prompts, remove low reward-variance prompts and prompts already saturated in earlier RL. "Online Data Distribution Adaptation" adjusts the mix during RL (no algorithm given). — [Seed1.5-Thinking](https://arxiv.org/html/2504.13914)
- Tongyi DeepResearch: filter "problems where the model either always fails or always succeeds". During RL, mastered problems are removed in the background and harder ones are added from a backup pool. — [Tongyi DeepResearch](https://arxiv.org/html/2510.24701)
- LongCat-2601:
  - Keep tasks "neither trivially solvable nor prohibitively hard" by pre-training pass rate.
  - Oversample low-success tasks ("Tasks with lower success rates are assigned higher oversampling coefficients").
  - Allocate rollout budget per task via a value function and heap-based greedy allocation.
  - Run a two-axis curriculum (difficulty and capability).

  Source: [LongCat-2601](https://arxiv.org/html/2601.16725v2)
- MiMo-V2-Flash Data Scheduler: uses historical pass rates to accept samples by configured ratios, with per-source quotas, priorities, length limits, and temperatures. — [MiMo-V2-Flash](https://arxiv.org/html/2601.02780v1)
- DeepSeek-V3.2 search: keep a QA pair only if the ground truth is verified and all candidate answers are wrong, which guarantees non-triviality. — [DeepSeek-V3.2](https://arxiv.org/html/2512.02556)

### Inferences
- Practitioner default: run the base small model 8–16× on each candidate item.
  - Discard 16/16 (or keep ~10% as an easy pool).
  - Treat 0/16 as possibly mislabeled. Check those against a stronger model or a gold solution before keeping them.
  - Train on the middle band.
- For a benchmark of tasks where OpenTrain should win, the differentiator is whether the harness automatically does pass-rate filtering, dynamic sampling, and suspicious-label detection. Generic coding agents (Codex, Claude Code) tend to skip these unless prompted.
- Partial-credit rewards (MiMo soft test reward) translate to structured JSON extraction as per-field credit. Use grouped or strict variants to avoid rewarding easy fields only.

### Gaps
- No report gives exact thresholds for "noisy-failure" removal (Qwen3-Coder-Next) or Seed's online adaptation algorithm.

## Q4. Which algorithmic tricks matter for small-scale RL?

### Takeaway
The DAPO bundle is the most widely copied recipe across these labs: clip-higher (0.2/0.28), dynamic sampling, token-level loss, overlong filtering plus soft overlong penalty, and no KL for math. MiMo-7B, Seed1.5-Thinking, and Tongyi all adopt parts of it. Newer large-MoE reports add train/inference mismatch fixes (masking, routing replay) that matter less for small dense models, though off-policy masking ideas still help async setups.

### Cited Findings
- DAPO clip-higher: ε_low = 0.2, ε_high = 0.28, to "leave more room for the increase of low-probability tokens" and prevent entropy collapse. — [DAPO](https://arxiv.org/html/2503.14476)
- DAPO dynamic sampling: "keep sampling until the batch is fully filled with samples whose accuracy is neither 0 nor 1." — [DAPO](https://arxiv.org/html/2503.14476)
- DAPO token-level loss averages over all tokens in the batch rather than per sample. Overlong filtering masks the loss of truncated samples. — [DAPO](https://arxiv.org/html/2503.14476)
- DAPO soft overlong punishment, with L_max = 16,384, L_cache = 4,096, and hard max generation 20,480:
  - R = 0 if |y| ≤ L_max − L_cache.
  - R = ((L_max − L_cache) − |y|) / L_cache inside the cache window.
  - R = −1 beyond L_max.

  Source: [DAPO](https://arxiv.org/html/2503.14476)
- DAPO ablation on AIME24 (Qwen2.5-32B):

  | Step | AIME24 |
  |---|---|
  | Naive GRPO | 30 |
  | + Overlong filtering | 36 |
  | + Clip-higher | 38 |
  | + Soft overlong | 41 |
  | + Token-level loss | 42 |
  | + Dynamic sampling | 50 |

  Hyperparameters: lr 1e-6 constant with 20-step warmup, 512 prompts × 16 responses, mini-batch 512 (16 updates per rollout step), eval temperature 1.0 and top-p 0.7. — [DAPO](https://arxiv.org/html/2503.14476)
- MiMo-7B removes KL ("simply removing the KL loss effectively unleashes the full potential"). It uses dynamic sampling (filter pass rate 1 and 0) and clip-higher. Settings: batch 512, mini-batch 32, 16 updates per iteration, lr 1e-6, max length 32,768, temperature and top-p 1.0. — [MiMo-7B](https://arxiv.org/html/2505.07608)
- MiMo-7B Seamless Rollout Engine: continuous rollout, async reward, FIFO early termination. Gains: 2.29× overall speedup, GPU idle 69.3% → 27.7%, sample waste 22.1% → 12.9%. — [MiMo-7B](https://arxiv.org/html/2505.07608)
- Seed1.5-Thinking (VAPO/DAPO lineage): value pretraining; decoupled GAE (λ_value = 1.0, λ_policy = 0.95); length-adaptive GAE; clip-higher; token-level loss; a positive-example LM loss; dynamic sampling that filters accuracy 0 or 1. — [Seed1.5-Thinking](https://arxiv.org/html/2504.13914)
- Tongyi DeepResearch: strictly on-policy GRPO with token-level loss, clip-higher, and leave-one-out advantage. Some negative samples (overlong with no final answer) are excluded from the loss because unfiltered negatives caused policy collapse. — [Tongyi DeepResearch](https://arxiv.org/html/2510.24701)
- DeepSeek-V3.2 GRPO changes:
  - An unbiased KL estimate (K3 corrected with the importance ratio). KL strength is domain-dependent, and weak or no KL may be better for math.
  - Off-policy sequence masking of negative-advantage sequences with large policy divergence.
  - Keep Routing (MoE).
  - Keep Sampling Mask, which applies the top-p/top-k mask in training and "effectively preserves language consistency".

  Source: [DeepSeek-V3.2](https://arxiv.org/html/2512.02556)
- LongCat-2601 uses GSPO (sequence-level importance ratio) and relaxes penalties on long trajectories for agentic tasks. — [LongCat-2601](https://arxiv.org/html/2601.16725v2)
- Ring-1T IcePop masks or clips tokens whose train/inference probability ratio falls outside a band (secondary source reports α = 0.5, β = 5). — [Ring-1T](https://arxiv.org/abs/2510.18855v1); [secondary summary](https://github.com/eagle705/presentation/issues/53)
- MiMo-V2-Flash Rollout Routing Replay (R3) reuses rollout expert routing during training. MOPD discards tokens with large train/inference ratio mismatch. — [MiMo-V2-Flash](https://arxiv.org/html/2601.02780v1)

### Inferences
- For small-model, practitioner-scale RL (e.g., LoRA on 1–8B via Tinker-like APIs), the highest-value tricks are dynamic sampling and pre-filtering by pass rate. Dynamic sampling was the single biggest DAPO gain (+8). Add clip-higher, a modest overlong penalty, and KL ≈ 0 for verifiable tasks.
- MoE-specific fixes (Keep Routing, R3, IcePop) matter only if the student is MoE or rollouts come from a different inference engine than training. The same mismatch exists with vLLM vs trainer for dense models, so truncated-importance-sampling or masking is cheap insurance.
- On-policy distillation from domain teachers (MiMo MOPD, DeepSeek specialist distillation) is an alternative to direct RL for small students. For OpenTrain, this suggests a "teacher-distill then RL" path as a benchmark baseline.

### Gaps
- Seed1.5-Thinking does not give the value of the positive-example LM loss coefficient μ. VAPO paper specifics were not fetched.
- None of these reports run controlled experiments at the 1–8B practitioner scale except MiMo-7B. Transfer of the tricks to tiny models is an inference.

## Q5. What reward hacking did they observe, and how did they fix it?

### Takeaway
The documented hacks fall into three groups:
1. **Learned reward models exploited over long training.** DeepSeek-R1 limits preference RM use to the final 400 steps.
2. **Lenient verifiers in math.** MiMo saw the base model hack math rewards. The fixes are integer answers, removing multiple choice and proofs, and a thinking verifier.
3. **Environment leaks in SWE tasks.** Agents read future commits through git log, re-added remotes, or used curl/wget to fetch upstream fixes. These are blocked with sanitized images and network-keyword filters.

Penalties for auxiliary objectives (like language mixing) can themselves be hacked.

### Cited Findings
- DeepSeek-R1: "more training steps with the model based preference reward signal may lead to reward hacking". General data and preference rewards were therefore used only in the final 400 steps of stage-2 RL. Neural RMs were avoided entirely for reasoning. — [DeepSeek-R1](https://arxiv.org/html/2501.12948)
- MiMo-7B: "the base model, with its strong exploration capabilities, tends to hack the reward for mathematics problems". By contrast, "the test-case-based verifier makes reward exploitation significantly harder." Only rule-based accuracy rewards are used, and multiple-choice and proof problems are removed. A language-mixing penalty was tried and abandoned because it "introduces the risk of reward hacking." — [MiMo-7B](https://arxiv.org/html/2505.07608)
- MiMo-V2-Flash Appendix B: official SWE-Bench images had a bug where "the ground truth commits are not properly deleted". During RL, "the model tends to obtain rewards by peeking at future commits". They detected it by counting "git log --all"-style keywords in trajectories (Fig. 8, Qwen3-32B) and fixed it by updating to the newest SWE-Bench images and sanitizing self-built images. — [MiMo-V2-Flash](https://arxiv.org/html/2601.02780v1)
- Qwen3-Coder-Next: remotes, branches, and tags were removed early on. Later, agents re-added GitHub remotes, cloned, or used curl, and exploited git commands even after protections were in place, "as capability grew". The fix is a heuristic blocker: any tool call containing a repo link plus git/curl/wget is blocked, and the agent is told why. Manual inspection confirmed the hacking was eliminated. Shortcut mitigation also includes generating NL issues and excluding bug-triggering test files from the agent's view. — [Qwen3-Coder-Next](https://arxiv.org/html/2603.00729)
- Seed1.5-Thinking: the thinking verifier (99.3% vs 82.7% on hard cases) reduces reward hacking and corner-case misgrading. Non-verifiable prompts whose reward already climbed past a threshold are removed to avoid over-optimization and exploration collapse. — [Seed1.5-Thinking](https://arxiv.org/html/2504.13914)
- DAPO and DeepSeek-R1 avoid reward models for verifiable tasks because of hacking. DAPO uses ±1 exact-match on integers. — [DAPO](https://arxiv.org/html/2503.14476); [DeepSeek-R1](https://arxiv.org/html/2501.12948)
- Qwen3 says rule-based rewards for instruction and format adherence help "prevent reward hacking". — [Qwen3](https://arxiv.org/html/2505.09388)
- LongCat-2601 couples self-verification to generation quality "to avoid shortcut behavior". No concrete hack is described. DeepSeek-V3.2 and Tongyi DeepResearch do not describe reward hacking in the sections read. — [LongCat-2601](https://arxiv.org/html/2601.16725v2); [DeepSeek-V3.2](https://arxiv.org/html/2512.02556); [Tongyi DeepResearch](https://arxiv.org/html/2510.24701)

### Inferences
- Benchmark design implications for OpenTrain:
  - Hide test or label files from the training agent's environment.
  - Make graders deterministic (exact match, canonical JSON, execution).
  - Where an LLM judge is unavoidable, use a reasoning judge with a reference answer, and audit a sample of high-reward outputs.
- Codex and Claude Code, when asked to "post-train a model", may themselves "hack" by training on eval data or tuning to the grader. The benchmark needs held-out test splits the agents cannot see. This is the same leak class as the SWE git-history hack, one level up.
- For noisy-label classification, a model that fits the noise will look "rewarded". Seed's suspect-reference check and a clean held-out test set are the analog of verifier hardening.

### Gaps
- No report gives quantitative reward-hacking rates. MiMo-V2-Flash Fig. 8 is not described numerically in the text.
- DeepSeek-V3.2 does not discuss hacking with rubric-based GenRMs. Seed gives no concrete hacking example beyond format-equivalence misgrading.

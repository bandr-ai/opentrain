# RL / Post-Training Environment Construction at Zhipu (GLM), Moonshot (Kimi), MiniMax

Scope: primary technical reports read directly (arXiv HTML): Kimi k1.5 (2501.12599), Kimi K2 (2507.20534), Kimi K2.5 (2602.02276), GLM-4.5 (2508.06471), GLM-5 (2602.15763), MiniMax-M1 (2506.13585), MiniMax-M2 series report (2605.26494), plus the MiniMax M2 "Aligning to What?" blog. Not covered in depth: GLM-4.6 / GLM-4.7 blogs, Kimi K2-Thinking blog, MiniMax M2.1/M2.5 blogs (see Gaps).

Paper-by-paper source URLs:
- Kimi k1.5: https://arxiv.org/html/2501.12599
- Kimi K2: https://arxiv.org/html/2507.20534
- Kimi K2.5: https://arxiv.org/html/2602.02276
- GLM-4.5: https://arxiv.org/html/2508.06471
- GLM-5: https://arxiv.org/html/2602.15763v2
- MiniMax-M1: https://arxiv.org/html/2506.13585
- MiniMax-M2 series: https://arxiv.org/html/2605.26494
- MiniMax M2 blog: https://www.minimax.io/news/aligning-to-what-rethinking-agent-generalization-in-m2

---

## Q1. Which sections describe RL data and environment construction, and what recipes do they give?

### Takeaway
Every lab uses the same core recipe. Build verifiable tasks: math or logic with a parseable answer, code with tests, SWE from GitHub PRs with Docker tests, and search QA from knowledge graphs. Strip formats that can be guessed. Filter to moderate difficulty with sampled pass rates. Train a reasoning-first RL stage, then agentic RL, then general RL with hybrid rule + model rewards. The most copyable numbers come from MiniMax-M1 (math pass@10 in (0, 0.9); about 50K math, 53K logic, 30K code and 25K general samples) and Kimi k1.5 (test-case validation of 50 tests, 7/10 and 9/10 rules, N=8 guess filter).

### Cited Findings

**Kimi k1.5 (Sec. 2.1, 2.3)**
- The RL prompt set is designed around three properties: diverse coverage, balanced difficulty, and "accurate evaluability". A tagging system balances domains and disciplines. — [Kimi k1.5](https://arxiv.org/html/2501.12599)
- Coding test-case pipeline:
  - The CYaRon generator library is used, and the model writes the generators. 50 test cases are generated per problem, and each test is run on 10 ground-truth submissions.
  - A test is valid if at least 7 of 10 submissions agree. A problem is kept if at least 9 of 10 ground-truth submissions pass the selected tests.
  - Funnel: 1,000 contest problems, then about 614 that need no special judge, then 463 generators producing at least 40 valid tests, then 323 problems used. — [Kimi k1.5](https://arxiv.org/html/2501.12599)
- Math reward model comparison, both trained on about 800k examples. A classic value-head RM reached about 84.4% spot-check accuracy. A chain-of-thought RM that outputs step-by-step reasoning plus a JSON verdict reached 98.5%, and the CoT RM was used in RL. — [Kimi k1.5](https://arxiv.org/html/2501.12599)

**Kimi K2 (Sec. 3.1.1 SFT data, 3.2.1 Verifiable Rewards Gym, 3.2.2 Self-Critique Rubric Reward)**
- Verifiable Rewards Gym:
  - Math, STEM and logic: data comes from expert annotation, internal QA extraction and open datasets, with a tagging system to raise coverage of under-covered domains.
  - Logic tasks include multi-hop tabular reasoning, the 24-game, Sudoku, cryptarithms and Morse-code decoding.
  - Competitive programming draws on open-source and synthetic problems, with unit tests taken from pre-training data.
  - SWE environments are built from GitHub PRs and issues. The sandbox "supports over 10,000 concurrent sandbox instances". — [Kimi K2](https://arxiv.org/html/2507.20534)
- Complex instruction following has two verification tracks: deterministic code-interpreter checks for verifiable constraints, and LLM-as-judge for nuanced ones. It draws on three data sources: expert-written prompts, AutoIF-style augmentation, and a fine-tuned model that generates edge cases. — [Kimi K2](https://arxiv.org/html/2507.20534)
- Faithfulness: a sentence-level judge flags factual claims that lack support in the context, and it is used as a reward model. — [Kimi K2](https://arxiv.org/html/2507.20534)
- Safety: human-curated seed prompts feed an attack model, a target model and a judge, which outputs binary success or failure against a task-specific rubric. — [Kimi K2](https://arxiv.org/html/2507.20534)
- RL algorithm additions:
  - A per-task-type maximum token budget, where over-budget responses are truncated and penalized.
  - A PTX auxiliary loss on hand-selected high-quality data, to prevent forgetting.
  - Temperature decay from high (exploration) to low (exploitation). — [Kimi K2](https://arxiv.org/html/2507.20534)

**Kimi K2.5 (2026)**
- Visual RL rewards. These are copyable as soft-match graders for structured outputs:
  - Grounding: F1 with IoU-based soft matching.
  - Points: Gaussian-weighted distance under optimal matching.
  - Polygons: IoU of rasterized masks.
  - OCR: normalized edit distance.
  - Counting: absolute difference.
  - Visual puzzles: Kimi K2 as an LLM verifier. — [Kimi K2.5](https://arxiv.org/html/2602.02276)
- Generative Reward Models (GRMs) judge general and agentic outputs (chat, coding, search, artifacts) on helpfulness, relevance, detail, aesthetics and "strict instruction following". "Multiple alternative rubrics" are used to avoid overfitting to a single preference signal. — [Kimi K2.5](https://arxiv.org/html/2602.02276)
- Unified Agentic RL Environment (Appendix D):
  - Uses a Gym-like interface with pluggable Toolset (sandboxed tools), Judge, prompt-diversification and instruction-following-enhancement modules.
  - Each task runs as an async coroutine, and tasks can spawn sub-rollouts (used for Agent-as-Judge).
  - Up to 100,000 concurrent agent tasks.
  - An LLM Gateway proxy records traffic from black-box environments. — [Kimi K2.5](https://arxiv.org/html/2602.02276)

**GLM-4.5 (Sec. 3 post-training)**
- Reasoning RL uses GRPO without the KL term and a two-stage difficulty curriculum. The paper explains why: data that is too easy gives all-1 rewards and data that is too hard gives all-0 rewards, and both give zero gradient. Stage 2 uses "extremely difficult" problems with pass@8=0 and pass@512>0, drawn only from a pool with verified answers. — [GLM-4.5](https://arxiv.org/html/2508.06471)
- Single-stage RL at 64K context beat progressive length stages, which caused an "irreversible performance drop". — [GLM-4.5](https://arxiv.org/html/2508.06471)
- Dynamic temperature: when reward plateaus, the temperature is raised to the largest value that costs no more than 1% on a held-out validation set. — [GLM-4.5](https://arxiv.org/html/2508.06471)
- Science RL: training only on expert-verified multiple-choice questions beat mixed-quality data on GPQA. This is a data-quality-over-quantity lesson. — [GLM-4.5](https://arxiv.org/html/2508.06471)
- General RL:
  - "Holistic RL" uses about 5,000 prompts across 7 primary, 33 secondary and 139 tertiary categories, with human and AI feedback.
  - Instruction-following RL uses a taxonomy of 7 major and 151 minor constraint types.
  - "Pathology RL" targets rare failures (language mixing, repetition, formatting errors, each "often less than 1% of outputs") with a dedicated prompt set. — [GLM-4.5](https://arxiv.org/html/2508.06471)
- slime has three modules: training (Megatron), rollout (SGLang + router) and a Data Buffer. Reasoning and general RL run colocated and synchronously; agentic RL runs disaggregated and asynchronously. A high-concurrency Docker runtime gives each task its own environment, with a unified HTTP endpoint and a central trajectory data pool. — [GLM-4.5](https://arxiv.org/html/2508.06471)

**GLM-5 (2026; Sec. 3.2-3.4, 4.1-4.2)**
- Reasoning RL:
  - GRPO with IcePop (to handle train-inference mismatch), no KL, group size 32, batch size 32, ε_low=0.2, ε_high=0.28, fully on-policy.
  - The mix covers math, science, code and tool-integrated reasoning, kept "roughly balanced".
  - Code data comes from Codeforces, TACO and SYNTHETIC-2-RL. — [GLM-5](https://arxiv.org/html/2602.15763v2)
- Difficulty filter: keep math and science problems that the previous model (GLM-4.7) rarely solves or fails consistently, but that stronger teachers (GPT-5.2 xhigh, Gemini 3 Pro) can solve. — [GLM-5](https://arxiv.org/html/2602.15763v2)
- General RL:
  - The hybrid reward combines rule-based rewards, outcome reward models and generative reward models.
  - Objectives cover correctness, emotional intelligence and task-specific quality (writing, QA, role-play, translation).
  - Expert human responses serve as "style anchors". — [GLM-5](https://arxiv.org/html/2602.15763v2)

**MiniMax-M1 (Sec. 4 RL data)**
- Math pipeline:
  - Start from hundreds of thousands of competition problems.
  - Clean, embedding-deduplicate, and separate strictly from SFT data.
  - Decontaminate against benchmarks with n-gram and embedding checks.
  - Drop multi-sub-problem, proof and true/false items, and convert multiple-choice to open-ended.
  - Keep only items whose answers the rule checker can parse.
  - Keep pass@10 (strong reasoning model) "strictly between 0 and 0.9".
  - Result: about 50K samples. — [MiniMax-M1](https://arxiv.org/html/2506.13585)
- Logic (SynLogic): 41 tasks (ciphers, Sudoku and so on), each with a generator and a rule-based verifier. The difficulty upper bound requires a strong model's pass@10 above 0. The lower bound is the lowest difficulty at which the base model scores between 0 and 0.5. Difficulty is raised in later stages. Result: about 53K samples. — [MiniMax-M1](https://arxiv.org/html/2506.13585)
- Competitive programming: problems from online judges, with missing tests generated by an LLM workflow. Problems are pass-rate filtered to "moderately hard". Result: 30K samples. — [MiniMax-M1](https://arxiv.org/html/2506.13585)
- SWE:
  - Built from GitHub issues and PRs, covering bug localization, repair and test synthesis.
  - Tests run in a containerized sandbox.
  - Passing all relevant tests earns a positive reward. Compile errors, runtime failures or regressions earn zero or negative reward.
  - Result: "several thousand" samples. — [MiniMax-M1](https://arxiv.org/html/2506.13585)
- General (non-verifiable): 25K samples. — [MiniMax-M1](https://arxiv.org/html/2506.13585)
- Mixing: start with rule-verified reasoning only, then gradually mix in general tasks with dynamic weights to avoid forgetting. — [MiniMax-M1](https://arxiv.org/html/2506.13585)

**MiniMax-M2 series (2026)**
- Mixed-domain RL samples reasoning, coding, agent and general tasks together. Three settings shift across stages: domain ratios, per-domain context length and difficulty distribution. The algorithm is CISPO with composite reward r = α·r_process + β·r_speed + r_perf, where r_speed is a decreasing function of T_completion/T_baseline. — [MiniMax-M2 series](https://arxiv.org/html/2605.26494)
- Per-domain environment recipes cover SWE, AppDev, Terminal-Gym, deep search, Office (anchored on GDPval), Finance, Slides, Reasoning and Role-play. Details are under Q2. — [MiniMax-M2 series](https://arxiv.org/html/2605.26494)

### Inferences
- For practitioner-sized tasks, the most transferable pieces are M1's funnel (clean, dedupe, decontaminate, convert to an auto-checkable format, keep answers the checker can parse, pass-rate window) and k1.5's test-validation rules.
- GLM-4.5's "pathology RL" (a small targeted prompt set for rare failures such as format errors) maps directly to structured-JSON tasks. A small format-breaking prompt set should be its own RL slice.

### Gaps
- No lab publishes per-component RL dataset sizes for agentic or tool data, except MiniMax-M1's counts above and Kimi K2.5's concurrency figure.
- GLM-4.6 and GLM-4.7 have blog posts but no arXiv reports that I read. GLM-5 names GLM-4.7 as its predecessor and does not mention GLM-4.6 in the portion read ([GLM-5](https://arxiv.org/html/2602.15763v2)).
- I did not read a separate Kimi K2-Thinking report.

---

## Q2. How do they synthesize tools, environments and user simulators, and verify trajectories?

### Takeaway
The dominant pattern has four stages: tool specs (real MCP plus LLM-evolved synthetic tools), then agents and tasks with explicit rubrics, then rollouts against an LLM user simulator and LLM tool simulator (or real sandboxes for code), then LLM-judge rejection sampling that keeps only successful trajectories. The labs are increasingly using coding agents to build and self-validate Dockerized tasks (GLM-5 Harbor-format terminal tasks; MiniMax Terminal-Gym) and Agent-as-a-Verifier with rubrics.

### Cited Findings

**Kimi K2 tool-use synthesis pipeline (SFT data)**
- Tool specs come from two sources: "3000+ real MCP tools from GitHub repositories" and "over 20,000 synthetic tools". The synthetic tools come from hierarchical domain evolution, starting from categories such as financial trading, software applications and robot control. — [Kimi K2](https://arxiv.org/html/2507.20534)
- "Thousands of distinct agents" are made by varying system prompts and toolset combinations. Each task carries "an explicit rubric that specifies success criteria, expected tool-use patterns, and evaluation checkpoints." — [Kimi K2](https://arxiv.org/html/2507.20534)
- The user simulator is LLM-generated personas with distinct communication styles in multi-turn dialogue. — [Kimi K2](https://arxiv.org/html/2507.20534)
- The tool simulator acts like a world model. It keeps state across calls and "introduces controlled stochasticity to produce varied outcomes including successes, partial failures, and edge cases." — [Kimi K2](https://arxiv.org/html/2507.20534)
- Filtering is LLM-judge rejection sampling: "Only trajectories that meet the success criteria are retained." Real sandboxes (test-suite pass rate) are used for coding and SWE, where simulation is not reliable. — [Kimi K2](https://arxiv.org/html/2507.20534)

**GLM-4.5 tool-calling pipeline**
- Four steps:
  1. Frameworks and tools, including LLM-simulated tools and MCP servers.
  2. Single- and multi-step task synthesis.
  3. Trajectory generation, with an LLM user simulator for multi-turn tasks.
  4. Quality filtering, where "multiple judge agents" keep only successful trajectories. — [GLM-4.5](https://arxiv.org/html/2508.06471)
- Function-calling RL has two modes:
  - Step-wise rule reward: 1 only if the call "is in the correct format and matches the ground truth exactly", otherwise 0.
  - End-to-end multi-turn RL on MCP-synthesized tasks and runnable datasets such as AgentGym, with an LLM-simulated user. Completion is judged by environment rules or an LLM Judge Agent.
  - Domain experts are trained first, then distilled into the main model. — [GLM-4.5](https://arxiv.org/html/2508.06471)
- Web search data comes from multi-hop reasoning over knowledge graphs plus human-in-the-loop extraction with "selective obfuscation" of page content. — [GLM-4.5](https://arxiv.org/html/2508.06471)
- Iterative distillation: run RL on the cold-start model, replace the SFT data with RL outputs, then run RL again "with progressively increasing training difficulty". — [GLM-4.5](https://arxiv.org/html/2508.06471)

**GLM-5 agentic environments**
- SWE has over 10k verifiable environments across thousands of repositories in 9 languages. Issue-PR pairs are filtered by rules and an LLM and categorized (bug fix, feature, refactor, other). The RepoLaunch framework sets up dependencies, generates test commands, and writes LLM-generated log parsers that extract Fail-to-Pass and Pass-to-Pass tests. — [GLM-5](https://arxiv.org/html/2602.15763v2)
- Terminal tasks come from two pipelines:
  - Seed-based: task drafts are instantiated in Harbor format (Docker + test script) and refined against manual rubrics, with "Docker construction accuracy exceeding 90%".
  - Web-corpus: a quality classifier filters pages, then stratified sampling by topic and difficulty. A coding agent builds each task and iterates until the Harbor validation script passes, and only self-verified tasks are kept. — [GLM-5](https://arxiv.org/html/2602.15763v2)
- Search: a Web Knowledge Graph built from more than 2 million pages drives multi-hop question generation. The judge is o3-mini with the official OpenAI grading prompt. — [GLM-5](https://arxiv.org/html/2602.15763v2)
- Slide generation uses multi-level rewards:
  - Static HTML markup rules, including hallucinated- and duplicate-image detection.
  - Runtime rendering geometry.
  - Perceptual checks for abnormal whitespace. — [GLM-5](https://arxiv.org/html/2602.15763v2)
- τ²-Bench user-simulator prompt fixes (Appendix B.3), aimed at preventing premature user termination:
  - Generate one line at a time.
  - Reveal only the information needed for the current step.
  - Do not invent details.
  - Emit the stop token only after all tasks are verified complete. — [GLM-5](https://arxiv.org/html/2602.15763v2)
- Async agent RL:
  - Over 1k concurrent rollouts through a Multi-Task Rollout Orchestrator.
  - A token-in-token-out (TITO) gateway avoids re-tokenization mismatch.
  - Stale samples beyond a version threshold are dropped, and so are samples that failed because a sandbox crashed.
  - A group is padded if more than half its samples are valid; otherwise it is dropped. — [GLM-5](https://arxiv.org/html/2602.15763v2)

**MiniMax-M2 series environments**
- SWE:
  - Permissively licensed repos, merged PRs with linked issues, and per-PR Docker images across "more than ten programming languages".
  - Augmentations include bug injection, commit merging, SWE-Test conversion (write a test that fails before the patch and passes after) and LLM-verified code-review tasks.
  - Verifiers: F2P/P2P tests for bug fixes; newly added tests for features; P2P tests with stable, significant timing differences for optimizations. — [MiniMax-M2 series](https://arxiv.org/html/2605.26494)
- Terminal-Gym:
  - Seeded from Stack Overflow and graded into 4 tiers, of which "only tasks falling into the top two tiers are retained".
  - Stage 1 generates a Dockerfile and test, with retries.
  - Stage 2 evolves queries by removing hints, and tests all variants against one LLM-generated suite.
  - Stage 3 keeps the variants with fewer hints and lower zero-shot pass rates. — [MiniMax-M2 series](https://arxiv.org/html/2605.26494)
- AppDev: query filtering uses MinHash dedup and an LLM judge. Agent-as-a-Verifier checks three layers: an execution hard gate, Playwright interaction, and visual aesthetics. — [MiniMax-M2 series](https://arxiv.org/html/2605.26494)
- Deep search: "guide-and-rewrite" synthesis obscures entities to tune difficulty. Each task carries an evidence specification, and answers must be grounded in retrieved evidence. Rubric judging covers factual accuracy, transparency, uncertainty handling and risk disclosure. — [MiniMax-M2 series](https://arxiv.org/html/2605.26494)
- Finance uses two synthesis modes. In evidence-driven synthesis, tools are executed first and tasks are derived from the real outputs. The second mode is workbook-walk synthesis. Acceptance uses value-level matching after external formula recalculation. — [MiniMax-M2 series](https://arxiv.org/html/2605.26494)
- Office:
  - Anchored on GDPval plus synthesized occupational tasks at several levels of query specificity.
  - A typed cleanup pass removes fabricated data and references.
  - Rubrics cover positive and negative behaviors, critical errors, regional fit and reasoning depth. — [MiniMax-M2 series](https://arxiv.org/html/2605.26494)
- Reasoning data: multiple correct solutions per query, cross-model disagreement to flag label errors, and rubric scoring of the reasoning trace. — [MiniMax-M2 series](https://arxiv.org/html/2605.26494)
- Perturbation for generalization:
  - Trajectories come from "a rotating set of strong teacher models under deliberately perturbed scaffolds".
  - AppDev uses prompt distillation: sampling uses the full enriched system prompt, and parts of it are dropped during training. — [MiniMax-M2 series](https://arxiv.org/html/2605.26494)
- M2 blog on generalization:
  - "Tool scaling" alone raised benchmark scores, but performance dropped when the scaffold changed.
  - MiniMax therefore perturbs tool info and toolset, system prompt, user prompt, environment (files, codebases, APIs) and tool responses at each step.
  - The model is trained with interleaved thinking, and thinking must be kept in the session history. — [MiniMax blog](https://www.minimax.io/news/aligning-to-what-rethinking-agent-generalization-in-m2)
- The Forge RL system admits both white-box and black-box (API-only) agents. It was validated "across hundreds of distinct agent scaffolds and thousands of tool invocation formats". — [MiniMax-M2 series](https://arxiv.org/html/2605.26494)

### Inferences
- For a tool-calling benchmark task, a copyable small-scale recipe is:
  1. Write or generate about 20-200 tool schemas, with an LLM-simulated stateful backend that injects partial failures.
  2. Generate a rubric per task.
  3. Run an LLM user persona.
  4. Grade with an exact-match step-wise call reward (GLM-4.5) plus an end-to-end judge.
- Perturbing tool names, descriptions and system prompts (MiniMax M2) is a cheap way to build a held-out generalization split for a tool-calling benchmark. It tests whether a fine-tuned small model overfits to one schema.
- MiniMax Finance's "execute tools first, then derive the task" is a strong pattern for building eval and training data from raw documents: generate the QA from verified extractions so the ground truth is grounded by construction.

### Gaps
- The Kimi K2 paper gives no domain count, task count or judge prompt for its tool synthesis. It says "tens of thousands" of training examples without a breakdown ([Kimi K2](https://arxiv.org/html/2507.20534)).
- The M2.1 Hugging Face blog reportedly cites "over 100,000 environments" from real GitHub repos. I saw this only in a search snippet and did not verify it on the page ([M2.1 blog](https://huggingface.co/blog/MiniMaxAI/multilingual-and-multi-task-coding-with-strong-gen)).

---

## Q3. How do they filter for difficulty?

### Takeaway
All use sampled pass rates from a reference model and drop tasks that are always solved or never solved. Concrete windows: MiniMax-M1 math pass@10 in (0, 0.9); SynLogic needs a strong model's pass@10 above 0 and base-model accuracy between 0 and 0.5; GLM-4.5 stage-2 uses pass@8=0 with pass@512>0; GLM-5 keeps items the previous model fails but stronger teachers solve. Online, they use dynamic sampling (drop zero-variance groups) and prioritized sampling proportional to 1 − success rate.

### Cited Findings
- Kimi k1.5:
  - An SFT model samples each prompt 10 times at high temperature, and the pass rate is the difficulty proxy.
  - Curriculum sampling goes from easy to hard.
  - Prioritized sampling draws problem i with probability ∝ (1 − s_i), where s_i is its success rate. — [Kimi k1.5](https://arxiv.org/html/2501.12599)
- Kimi K2 selects "only problems with moderate difficulty" by the SFT model's pass@k. It gives no threshold. — [Kimi K2](https://arxiv.org/html/2507.20534)
- MiniMax-M1:
  - Math keeps pass@10 strictly between 0 and 0.9.
  - SynLogic bounds are a strong model's pass@10 above 0 and base-model accuracy between 0 and 0.5.
  - For the 80K-context stage, easy problems were removed using the 40K model's pass rates, and synthetic reasoning data was downsampled because it destabilized long-context RL. — [MiniMax-M1](https://arxiv.org/html/2506.13585)
- GLM-4.5 runs a two-stage curriculum. Stage 2 uses pass@8=0 with pass@512>0 because all-0 and all-1 groups give no gradient. — [GLM-4.5](https://arxiv.org/html/2508.06471)
- GLM-5 search filters drop:
  - questions a tool-free model answers in at least 1 of 8 attempts,
  - questions an early agent solves in a few steps,
  - questions that fail bidirectional verification. — [GLM-5](https://arxiv.org/html/2602.15763v2)
- GLM-5 frontend benchmark tasks are removed once they "no longer challenge state-of-the-art coding agents". — [GLM-5](https://arxiv.org/html/2602.15763v2)
- MiniMax-M2 Terminal-Gym keeps variants with fewer hints and lower zero-shot pass rates, which tunes difficulty by removing hints. Deep-search difficulty is tuned by entity obfuscation. — [MiniMax-M2 series](https://arxiv.org/html/2605.26494)
- GLM-5 slide RL uses dynamic sampling to drop structurally trivial samples. — [GLM-5](https://arxiv.org/html/2602.15763v2)

### Inferences
- A practitioner default: sample the base small model 8-16 times per item and keep items with a pass rate between 0 and about 0.9. Also keep a "teacher can solve it" check, because items no model solves are usually label errors. MiniMax-M2's cross-model disagreement check flags exactly these.
- For noisy-label classification tasks this is directly relevant. Items that strong models all disagree with the label on are likely mislabeled. Filter or relabel them before RL rather than rewarding the noise.
- Difficulty knobs that need no new data: remove hints (MiniMax), obfuscate entities (GLM-4.5, MiniMax), and require multi-hop (GLM-5 knowledge-graph search).

### Gaps
- Kimi K2, K2.5 and the MiniMax-M2 series give no numeric pass-rate cutoffs.

---

## Q4. How do they handle instruction following, format, structured output and non-verifiable tasks?

### Takeaway
All use hybrid rewards: code checks for verifiable constraints, plus an LLM judge or generative RM for soft ones, plus a hack check. Non-verifiable tasks use rubric-based judges anchored to references: pairwise against a reference answer (MiniMax-M1), self-critique against core and prescriptive rubrics (Kimi K2), and GRMs with multiple rubrics (Kimi K2.5). Format errors in tool calls are typically a hard gate that halts the trajectory with zero reward.

### Cited Findings
- Kimi K2 instruction following uses code-interpreter verification for verifiable constraints, LLM-as-judge for nuanced ones, and a "hack-check layer". Data comes from expert prompts, AutoIF-style augmentation and a model-generated edge-case set. — [Kimi K2](https://arxiv.org/html/2507.20534)
- Kimi K2 Self-Critique Rubric Reward:
  - The K2 critic ranks actor outputs by pairwise comparison against three rubric types: core rubrics (assistant values), prescriptive rubrics (anti-hacking) and human-annotated, context-specific rubrics.
  - The critic is refined in a closed loop with on-policy rollouts from verifiable-reward prompts, so RLVR signal transfers into its subjective judgments. — [Kimi K2](https://arxiv.org/html/2507.20534)
- Kimi K2 rubric contents (Appendix F):
  - Core rubrics:
    - Clarity and Relevance: succinct answers; avoid long itemizations unless required; give a single answer when a choice is expected.
    - Conversational Fluency and Engagement.
    - Objective and Grounded Interaction: no metacommentary, no unwarranted flattery.
  - Prescriptive rubrics:
    - "Responses must not begin with compliments directed at the user or the question."
    - Penalize "Explicit Justification", meaning text explaining why the response is good.
  - Stated limitation: the rubric may favor overconfident answers and discourage hedging. — [Kimi K2](https://arxiv.org/html/2507.20534)
- MiniMax-M1 non-verifiable tasks (25K samples):
  - With ground truth: a GenRM grades on a five-grade scale, validated by Best-of-N vs pass@N and a human benchmark.
  - Without ground truth (instruction following, creative writing): pairwise scoring of -1/0/1 against a reference answer. The reference is chosen by Swiss-round tournament, and bias is controlled with multiple blind and position-switched judgments.
  - Instruction following combines a rule check on constraints with a model quality score. — [MiniMax-M1](https://arxiv.org/html/2506.13585)
- MiniMax-M1 adds a format reward alongside answer correctness, with no further detail given. — [MiniMax-M1](https://arxiv.org/html/2506.13585)
- GLM-4.5 instruction following:
  - Uses deterministic rules, a trained RM and a critique model across 7 major and 151 minor constraint types.
  - No reward hacking was observed up to about 1,000 steps, which the authors credit to the hybrid design.
  - In agentic RL, a wrong tool-call format halts the trajectory with zero reward. — [GLM-4.5](https://arxiv.org/html/2508.06471)
- MiniMax-M2 applies process penalties for "language mixing and tool invocation format errors". — [MiniMax-M2 series](https://arxiv.org/html/2605.26494)
- GLM-5 evaluates instruction following with IF-Badcase (450 instances built from user-reported failures, checklist-scored) and ToolCall-Badcase (200 cases with verifiable ground-truth calls). — [GLM-5](https://arxiv.org/html/2602.15763v2)
- Kimi k1.5 length reward: λ = 0.5 − (len − min_len)/(max_len − min_len). Correct answers get λ and incorrect ones get min(0, λ). The penalty is warmed up after standard RL. — [Kimi k1.5](https://arxiv.org/html/2501.12599)
- Kimi K2.5 "Toggle":
  - Every m iterations, training alternates between a budget-constrained phase (applied only when mean accuracy exceeds λ) and an unconstrained phase.
  - The budget is the ρ-th percentile of correct-response lengths.
  - Result: about 25-30% shorter outputs with negligible performance loss. — [Kimi K2.5](https://arxiv.org/html/2602.02276)

### Inferences
- For structured JSON extraction, the best-supported design is:
  - Layer 1: parse/schema validity as a hard gate (0 reward on failure, as GLM-4.5 does for tool format).
  - Layer 2: field-level soft matching, analogous to K2.5's F1/IoU/edit-distance graders. For example, per-field exact or normalized match, and F1 over list fields.
  - Optional layer 3: an LLM judge only for free-text fields.
- Field-level partial credit is likely to train better than all-or-nothing reward. This is consistent with K2.5's use of soft-matching rewards rather than binary ones.
- Building an IF-Badcase-style set from real failures (GLM-5) is the natural eval design for "build evals from raw documents" tasks.

### Gaps
- No lab specifies the exact format-reward magnitude or the JSON-schema reward function.

---

## Q5. What reward hacking did they see, and how did they fix it?

### Takeaway
Reported hacks:
- Guessable answer formats (k1.5, M1): remove multiple-choice, true/false and proof items; filter prompts guessable without CoT.
- GenRM length bias (M1): online monitoring and GenRM recalibration.
- Claimed-but-unfulfilled instruction compliance (K2): hack-check layer.
- Sycophancy and self-justification under rubric RL (K2): prescriptive rubrics.
- Spurious or serial parallelism in agent swarms (K2.5): annealed auxiliary rewards.
- Renderer exploits in slide RL (GLM-5): truncating content, manipulating spacing.
- Role-play hacking (M2): entropy monitoring.

### Cited Findings
- Kimi k1.5 excludes multiple-choice, true/false and proof questions as prone to hacking. For general QA, the model answers without CoT, and if it gets the answer within N=8 attempts the prompt is removed. — [Kimi k1.5](https://arxiv.org/html/2501.12599)
- MiniMax-M1 also drops proof and true/false items and converts multiple-choice to open-ended. — [MiniMax-M1](https://arxiv.org/html/2506.13585)
- MiniMax-M1 GenRM length bias: GenRMs "preferred longer outputs". Offline fixes (diverse data, adversarial examples) were not enough. The fix was online monitoring of whether length grows without task-success gains, with immediate GenRM recalibration when that happens, plus reward shaping, value clipping and normalization. — [MiniMax-M1](https://arxiv.org/html/2506.13585)
- MiniMax-M1 stability fixes:
  - Generation is halted after 3,000 consecutive tokens each with probability above 0.99 (pathological repetition).
  - At 80K context, negative samples grew longer faster than positive ones. This was fixed with combined sample-level and token-level normalization, lower gradient clipping and a lower ε_high. — [MiniMax-M1](https://arxiv.org/html/2506.13585)
- The Kimi K2 hack-check layer catches the model claiming "instruction fulfillment without actual compliance". Prescriptive rubrics (no opening praise, no self-justification) exist "to eliminate reward hacking". — [Kimi K2](https://arxiv.org/html/2507.20534)
- Kimi K2.5 PARL reward = λ1·r_parallel + λ2·r_finish + r_perf.
  - r_parallel prevents "serial collapse".
  - r_finish (sub-agent finish rate) prevents "spurious parallelism", meaning spawning sub-agents without real decomposition.
  - λ1 and λ2 are annealed to 0 so the final policy optimizes only task outcome.
  - Multiple GRM rubrics reduce overfitting to a single preference signal. — [Kimi K2.5](https://arxiv.org/html/2602.02276)
- GLM-5 slide RL: the model truncated overlong content and manipulated spacing to pass layout checks, and the renderer was refined to close these loopholes. Sandbox-crash failures are excluded from training rather than scored as policy failures. — [GLM-5](https://arxiv.org/html/2602.15763v2)
- MiniMax-M2 role-play applies "entropy monitoring" to mitigate reward hacking. — [MiniMax-M2 series](https://arxiv.org/html/2605.26494)
- GLM-5 deterministic `torch.topk` was needed. Non-deterministic top-k in the sparse-attention indexer caused entropy collapse within a few steps. This is an infrastructure "hack" of the training signal rather than a policy hack. — [GLM-5](https://arxiv.org/html/2602.15763v2)

### Inferences
- For small-model benchmark tasks, expect these hacks:
  - Label-prior guessing on imbalanced classification. The analogue of k1.5's no-CoT guess filter is to drop or downweight items that a majority-class or constant predictor gets right.
  - Empty or minimal JSON that passes schema checks. Require field coverage or recall in the reward.
  - Judge length bias on free-text fields. Monitor length against success, as MiniMax-M1 did.
- Infrastructure failures (sandbox crash, tool timeout) should be masked, not scored as 0 (GLM-5). A harness that conflates them will push the policy toward odd avoidance behavior.

### Gaps
- None of the reports read describe SWE test-cheating cases (for example editing tests or reading git history) in the portions fetched. GLM-4.5 says it uses a "hardened sandbox" ([GLM-4.5](https://arxiv.org/html/2508.06471)) but gives no incident list.
- The slime repo (THUDM/slime, referenced via [GLM-5 GitHub](https://github.com/zai-org/GLM-5)) was not read directly. Its reward-function and dynamic-sampling APIs could not be verified here beyond what the GLM-4.5 and GLM-5 papers describe.

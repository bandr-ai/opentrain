# Practitioner gap-fill: building post-training tasks, graders and difficulty curation (SmolLM3, OpenEnv, Tinker/Thinking Machines, Atropos, verifiers, Lambert, Mechanize, Epoch, SemiAnalysis, OpenPipe ART, OpenAI RFT)

Scope note. These notes cover only sources that loaded on 2026-12-05. The following were attempted and could NOT be read, so nothing here is claimed from them:
- Smol Training Playbook HF Space (https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook): the client-rendered page returned only metadata. The SmolLM3 blog was used instead.
- OpenPipe ART-E primary blog posts (https://openpipe.ai/blog/art-e-mail-agent and the `-rl` variant): both returned an empty shell. The ART GitHub README was used instead. See `practitioner_blogs_hf_prime_openpipe.md` for ART-E figures from secondary sources.
- OpenAI RFT guide (https://developers.openai.com/api/docs/guides/reinforcement-fine-tuning): it redirects to an API reference with no best-practice prose. The model-optimization guide was used for workflow.
- No Interconnects post on "the RL environment market" turned up in search. The Mechanize "replication training" essay, Will Brown's talks, Predibase RFT posts, the TRL-OpenEnv docs and Tinker's prompt-distillation recipe were not reached within budget.

---

## Q1. What makes an environment or task "high quality" (verifiability, realism, difficulty, anti-hacking, diversity)?

### Takeaway
Across the industry pieces, the first criterion is soundness: high reward must mean the task was actually solved. Next comes calibrated difficulty: the policy should succeed at least now and then (roughly 2–3%, or 1 success in 64–128 rollouts) but not almost always (prompts near 70–80% get retired or filtered). Realism, expert-designed rubrics and many grader iterations against hacks are what make an environment worth paying for. Cheap procedural or "vibe-coded" environments are widely seen as low value.

### Cited Findings
**Soundness and anti-hacking**
- Epoch's interviews (18 people across environment startups, neolabs and frontier labs) rank reward-hacking robustness first. One researcher: "Soundness matters most: high reward must mean the task was actually solved, not hacked." — [Epoch, State of RL envs](https://epoch.ai/gradient-updates/state-of-rl-envs)
- Hacks Epoch names: looking up solutions online, and checking out future commits on SWE-bench Verified. Models have become better at avoiding hacks over the past year, but graders still need heavy iteration. — [Epoch](https://epoch.ai/gradient-updates/state-of-rl-envs)
- Validation practice: many grader iterations to catch hacks, blind solves by a second annotator to confirm the task is feasible, pass rates measured over many rollouts, and QC to make sure contractors aren't just using LLMs. — [Epoch](https://epoch.ai/gradient-updates/state-of-rl-envs)
- SWE-rebench-style validity rule: a task counts only if "at least one test fails before applying the solution patch" and tests that already passed keep passing. — [SemiAnalysis, RL environments and RL for science](https://newsletter.semianalysis.com/p/rl-environments-and-rl-for-science)
- Passing unit tests doesn't guarantee good engineering. Several solutions can pass the tests yet differ in quality, so many tasks lack clean criteria. — [Epoch](https://epoch.ai/gradient-updates/state-of-rl-envs)

**Verifiability and grader form**
- Graders are usually unit tests or LLM rubrics. — [Epoch](https://epoch.ai/gradient-updates/state-of-rl-envs)
- Rubrics are a key grading format. Most are human-written by domain experts (finance, medicine, law); some firms are testing LLM-written rubrics. — [SemiAnalysis](https://newsletter.semianalysis.com/p/rl-environments-and-rl-for-science)
- Each environment needs "a prompt, setup conditions, and success criteria that return a reward signal." — [SemiAnalysis](https://newsletter.semianalysis.com/p/rl-environments-and-rl-for-science)
- RLHF book (Lambert): RLVR rewards are binary or near-binary. Answers are extracted with `\boxed{}`, "The answer is:", `<answer>` tags or `####`, and "a simple regular expression can pull the final answer from the response." Code uses unit tests, either all-or-nothing or partial credit proportional to tests passed. A learned RM is usually unnecessary but can be combined linearly with the verifier. — [RLHF book ch. 14](https://rlhfbook.com/c/14-reasoning)
- Lambert: progress depends on "a variety and depth of these verifiable problems, even if the exact solution isn't known a priori." — [RLHF book ch. 14](https://rlhfbook.com/c/14-reasoning)
- Format rewards (e.g. requiring `<think>…</think>`) and language-consistency rewards keep outputs predictable. — [RLHF book ch. 14](https://rlhfbook.com/c/14-reasoning)
- OpenAI RFT grader types: `string_check`, `text_similarity` (cosine, BLEU, ROUGE, METEOR…), `python`, `score_model` (default range [0,1], so graded scores are possible), and `multi` (combines graders with a `calculate_output` formula). `/graders/validate` and `/graders/run` let you test a grader and see its reward before starting a job. — [OpenAI RFT API reference](https://developers.openai.com/api/docs/guides/reinforcement-fine-tuning)
- verifiers (Will Brown's library, now maintained by Prime Intellect): an environment bundles a dataset, a harness and a rubric. The minimal example is a reward function that returns 1.0 if the extracted answer equals the gold answer, wrapped in a `Rubric` and passed to `SingleTurnEnv`. The newer v1 Taskset/Harness API declares weighted rewards with `@vf.reward(weight=…)`. v0.1.9 added "monitor rubrics", which record metrics without affecting reward. — [verifiers on PyPI](https://pypi.org/project/verifiers/0.1.15.dev179/) (secondary to the repo; the rubric guide itself was not read)

**Difficulty calibration**
- Avoid 0% and 100% pass rates. Interviewees wanted at least ~2–3%, or one success in 64–128 rollouts. A good mix spans difficulties (some tasks at 0%, 5%, 30%), and tasks near a 70% pass rate may be retired. — [Epoch](https://epoch.ai/gradient-updates/state-of-rl-envs)
- Standard offline filter: sample N completions per prompt (e.g. 16) and keep prompts the starting model solves 20–80% of the time. Used by Seed-Thinking 1.5, Open Reasoner Zero, Phi-4, INTELLECT-2, MiMo, Skywork OR-1 and others. Prompts the model always or never solves give "no gradient between different completions." Kimi 1.5, Magistral and Llama-Nemotron use online per-batch filtering or curricula that save hard problems for later. — [RLHF book ch. 14](https://rlhfbook.com/c/14-reasoning)
- Harder tasks need more rollouts ("the more rollouts, the more 'shots on goal' the model has"). — [SemiAnalysis](https://newsletter.semianalysis.com/p/rl-environments-and-rl-for-science)

**Realism, diversity, scope**
- Cheap, vibe-coded website clones are often buggy and not useful. — [Epoch](https://epoch.ai/gradient-updates/state-of-rl-envs)
- Mechanize: the quality end is "a small number of hand-crafted tasks" with "highly informative reward signals," built by full-time domain experts over months with rigorous validation. Procedural generation trades this for "reduced task diversity and weaker reward signals." — [Mechanize, Cheap RL tasks will waste compute](https://www.mechanize.work/blog/cheap-rl-tasks-will-waste-compute/)
- Good environments include multi-turn interaction, e.g. "pinging the model halfway through its process via Slack." — [SemiAnalysis](https://newsletter.semianalysis.com/p/rl-environments-and-rl-for-science)
- Domain expertise and expert prompting matter more than ML skill for task creation (one founder). — [Epoch](https://epoch.ai/gradient-updates/state-of-rl-envs)
- OpenEnv design rationale: tools are scoped per task ("secure, semantically clear sandboxes" that define only what the task requires), because giving a model millions of tools is neither practical nor safe. Environments expose `step()`, `reset()`, `close()` and run as Docker containers. RFC 003 puts MCP tools inside the environment's isolation boundary. — [HF blog, OpenEnv](https://huggingface.co/blog/openenv)

### Inferences
- For OpenTrain's benchmark tiers, each task should ship with a soundness audit: a "trivial/degenerate output" check (empty JSON, copying the input, always predicting the majority label) that should score near 0, plus a gold-solution check that should score ~1. This mirrors Epoch's "blind solve" and SWE-rebench's fail-before/pass-after rule.
- Report the base model's pass rate per task (k=8–16 samples) and flag tasks outside roughly 5–80% as "SFT/distill tier" rather than "RL tier."
- Structured JSON extraction and tool-calling tiers fit verifiers-style weighted multi-component rubrics: a format/parse gate, then per-field exact match, recorded as "monitor" metrics. That shape is natively supported by the OpenAI `multi` grader and `@vf.reward(weight)`.

### Gaps
- No source gave a quantitative hack rate or a standard anti-hacking checklist beyond the items above.
- The verifiers rubric-design docs and Will Brown's talks on rubrics were not read directly.

---

## Q2. Recommended practitioner workflows (eval first, baseline, SFT warm start vs RL, on-policy distillation, prompt distillation)

### Takeaway
The documented workflow is: eval set and baseline first, then prompting, then SFT (or SFT plus preference tuning) as a warm start, then RL or, much more cheaply, on-policy distillation from a stronger teacher. Thinking Machines shows on-policy distillation reaching RL-level results at roughly 10x lower cost, and recovering chat ability after domain training. SmolLM3's whole post-training pipeline used no RL at all (mid-train → SFT → APO → merge).

### Cited Findings
**Eval first**
- OpenAI: choose examples that reflect your production workload, define what a good response looks like, run a baseline prompt, then compare changes on held-out examples. Build evals (e.g. Promptfoo assertions) before changing prompts. Try prompting (context, instructions, few-shot) before fine-tuning. — [OpenAI model optimization guide](https://developers.openai.com/api/docs/guides/model-optimization)
- OpenAI's method map: SFT for classification, nuanced translation, specific output formats and fixing instruction-following failures. DPO for summarization focus and tone/style. Fine-tuning pays off with more examples than fit in context, shorter prompts (lower cost and latency), proprietary data, or a smaller, cheaper model. — [OpenAI model optimization guide](https://developers.openai.com/api/docs/guides/model-optimization)
- Note: the same page says eligible customers can create new OpenAI fine-tuning jobs only until **December 15, 2026**. — [OpenAI model optimization guide](https://developers.openai.com/api/docs/guides/model-optimization)
- Atropos workflow: run `process` to generate rollouts locally and inspect JSONL/HTML scores and outputs before training, then `evaluate`. Develop with a small or cheap model, no GPU needed. — [Atropos README](https://github.com/NousResearch/atropos)
- OpenEnv: validate and iterate on an environment before full RL. The Hub lets a human act as the agent, or a model attempt the tasks, and shows the tools and observations. — [HF blog, OpenEnv](https://huggingface.co/blog/openenv)

**SFT → preference → merge (SmolLM3, 3B; no RL stage)**
- Mid-training (reasoning): 35B tokens (OpenThoughts3-1.2M plus a Llama-Nemotron post-training subset), 4 epochs (~140B tokens), ChatML, wrapped packing. — [HF blog, SmolLM3](https://huggingface.co/blog/smollm3)
- SFT: 1.8B tokens (1B non-reasoning, 0.8B reasoning) from 12 non-reasoning and 10 reasoning datasets. Synthetic reasoning traces came from Qwen3-32B. 4 epochs (~8B tokens), best-fit-decreasing packing, loss masked on user turns and tool results. — [HF blog, SmolLM3](https://huggingface.co/blog/smollm3)
- APO: Tulu3 preference mix for non-reasoning data. For reasoning, synthetic pairs with Qwen3-32B as "chosen" and Qwen3-0.6B as "rejected"; data capped at 24k tokens. — [HF blog, SmolLM3](https://huggingface.co/blog/smollm3)
- Merging: average the APO checkpoints into a "soup," then linear merge with a mid-training checkpoint at 0.9/0.1 (MergeKit). This recovered long-context RULER up to 128k. — [HF blog, SmolLM3](https://huggingface.co/blog/smollm3)
- Copyable pattern for preference data: a strong teacher's output as "chosen" and a weak model's output as "rejected," with no human labels. — [HF blog, SmolLM3](https://huggingface.co/blog/smollm3)

**On-policy distillation (Thinking Machines)**
- Recipe: start from a model that has already had SFT. Sample from the student, get per-token teacher logprobs (`compute_logprobs`), set each token's advantage to the negative reverse KL (student minus teacher logprob, discount 0), and train with the RL importance-sampling loss. — [Thinking Machines, On-policy distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)
- Default config: 64 prompts per batch, 4 samples per prompt. Reached 70% AIME'24 in ~150 steps (~77K prompts). — [On-policy distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)
- Teacher and student: Qwen3-8B-Base student, Qwen3-32B teacher. A June 2026 update says the cookbook now uses Qwen3.5-9B-Base as student and Qwen3.5-9B as teacher, since the older models were retired from Tinker. — [On-policy distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)
- Continual learning and personalization: alternate fine-tuning on new data with on-policy distillation from an earlier checkpoint, to restore behaviour (see the Q3 numbers). — [On-policy distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)
- Atropos supports on-policy distillation directly (`distill_token_ids`, `distill_logprobs` in `ScoredDataGroup`). Teacher and student must share a tokenizer vocabulary. — [Atropos README](https://github.com/NousResearch/atropos)
- Tinker cookbook recipes include chat SFT (`chat_sl`), `math_rl` (verifiable rewards), `search_tool` (Search-R1 replication, RL for RAG/tool use), multiplayer RL, preference (DPO and a 3-stage SFT→RM→RL pipeline), on- and off-policy distillation (single- and multi-teacher), Code RL, Harbor RL, rubric-based grading, VLM classification and SDFT. — [tinker-cookbook README](https://github.com/thinking-machines-lab/tinker-cookbook)

**LoRA settings for small task-specific runs ("LoRA Without Regret")**
- For policy-gradient RL, LoRA at rank 1 matches full fine-tuning: RL learns about 1 bit per episode, versus about 1 bit per token for SFT. — [Thinking Machines, LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)
- The optimal LoRA LR is about 10x the full-FT LR (fitted multiplier 9.8 across 14 models; ~15x for runs under ~100 steps). It changes by less than 2x between ranks 4 and 512. — [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)
- Apply LoRA to all layers, especially the MLP; attention-only LoRA underperforms. — [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)
- LoRA is less tolerant of large batches, and higher rank doesn't fix it; prefer smaller batches (e.g. 32). LoRA costs about 2/3 of full-FT FLOPs per pass. — [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)
- LoRA matches full FT on small-to-medium SFT sets (Tulu3, OpenThoughts3) and falls behind only once data exceeds its capacity. — [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)

**RL settings (Lambert)**
- RLVR can run "hundreds or thousands of epochs over the same few data points," versus 1–2 epochs for instruction tuning. Drop the KL penalty for longer runs, use relaxed (DAPO-style) clipping, async updates, and length penalties against overthinking. — [RLHF book ch. 14](https://rlhfbook.com/c/14-reasoning)

**Reward without labels**
- OpenPipe RULER is "Easy Mode for RL Rewards": an automatic LLM-judge reward, used with synthetic input generation (AutoRL) to train with no labeled data (e.g. AutoRL notebook on Qwen 2.5 7B; Serverless ART·E on Qwen 3.8 27B). — [OpenPipe ART README](https://github.com/OpenPipe/ART)

### Inferences
- A defensible default OpenTrain pipeline for each tier:
  1. Build a held-out eval and get a baseline (base model plus frontier teacher).
  2. Run SFT on teacher-generated or cleaned data with LoRA on all layers, LR about 10x full-FT, small batch.
  3. Optionally DPO with strong-vs-weak pairs.
  4. Finish with on-policy distillation from the teacher, or RL with a verifiable grader if the 20–80% filter leaves enough prompts.
- On-policy distillation suits OpenTrain's "raw documents → eval + training data" tier especially well: the Thinking Machines internal-docs experiment is exactly "learn documents, then recover chat behaviour."

### Gaps
- Tinker's prompt-distillation recipe and the TRL-OpenEnv integration details were not read; the OpenEnv blog only says TRL compatibility is being expanded.
- No source loaded here gives a quantitative rule for when SFT-only is enough versus when RL is worth adding.

---

## Q3. Cost and time numbers for small-model, task-specific post-training wins

### Takeaway
The strongest numbers come from Thinking Machines (on-policy distillation is 9–30x cheaper than SFT scaling and about 10x cheaper than RL for the same score) and from self-reported Atropos gains (tool calling 10%→46%). Industry per-task compute estimates, about $480 per run (Mechanize), are for frontier-scale tasks and much larger than what a small-model run needs.

### Cited Findings
- Qwen3 report as cited by Thinking Machines: off-policy distillation reaches 55.0% AIME'24. Adding RL gets 67.6% at 17,920 GPU-hours; adding on-policy distillation gets 74.4% at 1,800 GPU-hours ("one-tenth the cost of RL"). — [On-policy distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)
- Thinking Machines replication: SFT-400K gets 60% AIME'24. SFT-2M is extrapolated to ~70%. RL gets 68%. On-policy distillation gets 70% at 9–30x lower cost than SFT-2M (9x if an SFT dataset already exists; 30x counting teacher sampling for a new task; ~18x in GPU-hours). — [On-policy distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)
- Self-distillation versus RL: matched the RL teacher in 7–10x fewer gradient steps (50–100x less compute). Recovered AIME in under 10 steps versus 70 for RL. Training on a single prompt for 20 steps × 256 rollouts (5,120 graded sequences) roughly matched the teacher. — [On-policy distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)
- LoRA rank 32: 13% behind full FT after SFT, but only 6% behind after on-policy distillation. — [On-policy distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)
- Internal-assistant personalization (Qwen3-8B):
  | Model | Internal QA | IF-eval |
  |---|---|---|
  | Base | 18% | 85% |
  | Midtrain on 100% docs | 43% | 45% |
  | 70% docs / 30% chat | 36% | 79% |
  | 70/30 plus distillation | 41% | 83% |

  Distillation restored instruction-following while keeping most of the knowledge gain. — [On-policy distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)
- Atropos, self-reported with no eval method given:
  - BFCL parallel tool calls: 10% → 46%
  - BFCL simple tool calls: 21% → 51.75%
  - Financial-fundamentals directional prediction: 20% → 50%

  The repo is now archived and unmaintained. — [Atropos README](https://github.com/NousResearch/atropos)
- LoRA capacity math: MATH (~10k problems × 32 samples) is about 320k bits, while rank-1 LoRA on Llama-3.1-8B has about 3M parameters, so tiny adapters suffice for RL. — [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)
- SmolLM3 pretraining used 384 H100s for 24 days. Post-training GPU-hours are not stated. — [HF blog, SmolLM3](https://huggingface.co/blog/smollm3)
- Mechanize's frontier-scale cost model: Grok 4 output at $15 per 1M tokens, ~100k tokens per frontier task (projected ~500k), group size 64 → "$480 per RL task per run," about $2,400 over five reuses. Labs should not spend "significantly less than ~$500 per RL task." — [Mechanize](https://www.mechanize.work/blog/cheap-rl-tasks-will-waste-compute/)
- W&B Serverless RL (ART backend): 40% lower cost through multiplexing, 28% faster training, 2000+ concurrent requests. — [OpenPipe ART README](https://github.com/OpenPipe/ART)
- RL-as-a-service startups claim serving at "5x less" than OpenAI's platform. Qwen spends ~5% of pretraining compute on post-training; Gemini 2.5 Pro likely under 5%. — [SemiAnalysis](https://newsletter.semianalysis.com/p/rl-environments-and-rl-for-science)
- The ART README restates the claim that a Qwen 2.5 14B email agent beats o3 at email retrieval, but gives no cost or GPU figures. — [OpenPipe ART README](https://github.com/OpenPipe/ART)

### Inferences
- For a benchmark comparing agents on a fixed budget, a 1:10 ratio of on-policy-distillation to RL cost is the most-cited anchor. Tasks where a teacher API exposes logprobs (or an open teacher such as Qwen3.5-9B) make distillation available. Teacher and student must share a tokenizer (Atropos, Tinker).

### Gaps
- No primary dollar or wall-clock figures for ART-E were loaded here; see the earlier notes, which used secondary sources.
- No Predibase RFT cost numbers were loaded.

---

## Q4. Which environments do labs value, and where do frontier models still fail?

### Takeaway
Labs mainly buy RL environments (prompt plus grader), with benchmarking requests 10–20x rarer. Coding and computer-use (website replicas) are in highest demand. Enterprise-workflow and long-horizon, multi-turn tasks are rising, and math may be shrinking. Tasks mostly cost $200–$2,000 each, and soundness is the main quality gate.

### Cited Findings
- What gets bought: environments paired with tasks (prompt plus grader), mainly for RL. Benchmarking requests are ~10–20x less common. Successful trajectories are also used as SFT data, and trailing labs reportedly favour SFT over large-scale RL. — [Epoch](https://epoch.ai/gradient-updates/state-of-rl-envs)
- Growing demand: enterprise workflows (expense reports, pivot tables, CRM updates) and longer-horizon multi-turn tasks. Coding remains major; math "might be shrinking." — [Epoch](https://epoch.ai/gradient-updates/state-of-rl-envs)
- Coding environments are "in the most amount of demand." Computer-use website replicas are a major priority. UI gyms cost "about $20,000 per website," and OpenAI "has purchased hundreds of sites." — [SemiAnalysis](https://newsletter.semianalysis.com/p/rl-environments-and-rl-for-science)
- High-fidelity replicas of complex products such as Slack cost ~$300k. Tasks mostly run $200–$2,000, with ~$20k rare. Contracts run six to seven figures per quarter ($300k–$500k seen). Exclusive deals cost ~4–5x more. The Information reported that Anthropic discussed spending >$1B on RL environments over a year. — [Epoch](https://epoch.ai/gradient-updates/state-of-rl-envs)
- Market structure: 35+ vendors, mostly seed-stage with fewer than 20 employees and 1–3 customers. Anthropic is "often the first customer" and works with more than a dozen environment companies. Surge's revenue is near $1B ARR (SemiAnalysis estimate). — [SemiAnalysis](https://newsletter.semianalysis.com/p/rl-environments-and-rl-for-science)
- Builders: specialised startups, data vendors (Mercor, Surge, Handshake, Turing), in-house lab teams. — [Epoch](https://epoch.ai/gradient-updates/state-of-rl-envs)
- Sources disagree on build versus buy: a16z's Jennifer Li says "All the big AI labs are building RL environments in-house," while other reporting stresses outsourcing. This comes from search summaries of [TechCrunch](https://techcrunch.com/2025/09/16/silicon-valley-bets-big-on-environments-to-train-ai-agents/) and was not opened directly (unverified).
- Mechanize predicts labs will "spend a few thousand dollars per task" on flagship post-training within about a year, and compares cheap tasks on expensive compute to "cheap tires on a Ferrari." — [Mechanize](https://www.mechanize.work/blog/cheap-rl-tasks-will-waste-compute/)
- Where models still fail or limits appear:
  - Long-horizon, multi-step tasks are the stated frontier.
  - Passing tests doesn't mean good engineering trade-offs. — [Epoch](https://epoch.ai/gradient-updates/state-of-rl-envs)
  - GDPval's best model (GPT-5.2) scores "around 71%," but the benchmark is "skewed toward unusually specific digital work."
  - Science tasks have sparse, slow rewards, and conflicting literature makes data unreliable.
  - Websites block agents. — [SemiAnalysis](https://newsletter.semianalysis.com/p/rl-environments-and-rl-for-science)
- A search-result summary of an a16z podcast says Lambert's new nonprofit lab plans to give away RL environments that others sell and to show where models get stuck. This is unverified, from an aggregator ([Digg](https://digg.com/ai/3dq9nw39)).

### Inferences
- OpenTrain's tiers (noisy labels, docs → eval data, JSON extraction, small tool-calling set) line up with the "enterprise workflow" demand Epoch describes. They are cheaper and more verifiable than the coding and computer-use environments labs pay most for, which suits a reproducible benchmark.
- Borrowing the industry QC bar (blind solve, grader red-teaming, difficulty spread of 0/5/30%, retire tasks above 70%) would make OpenTrain tasks credible as "environment-grade," not just a dataset.

### Gaps
- No primary Interconnects post on the RL environment market was found.
- SemiAnalysis's multi-agent section is paywalled.
- No source gives a per-domain failure taxonomy with numbers for frontier models on enterprise tasks.

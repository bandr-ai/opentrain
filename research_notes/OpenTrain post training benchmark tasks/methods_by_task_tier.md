# Methods literature for post-training small models on enterprise-style tasks, by task tier

Scope: (A) noisy labelled classification, (B) raw documents only, (C) structured extraction to JSON, (D) small tool-calling sets, plus cross-cutting issues. Research date 2026-12-05. Many sources are arXiv preprints. Several numbers came from search-engine summaries of papers rather than full-text reads; those are flagged "(via summary)". Treat them as needing a check against the paper before they go into a published benchmark write-up.

## (A) Noisy labelled data: classification and triage with label noise

### Takeaway
Label noise is the most damaging kind of noise for SFT, and SFT copies label errors almost one-for-one. On-policy RL (GRPO) with a verifiable label reward tolerates about 15% flipped rewards with little loss, but whether that holds on real (not synthetic) noise is disputed. RL improves accuracy but not calibration, so abstention or calibration needs its own reward or an SFT stage. Classical small-loss filtering does not carry over to RLVR. For a benchmark, a ticket-triage task with about 10-30% realistic label noise and a clean held-out set separates harnesses that clean or relabel the data and use the right objective from agents that run plain SFT on the noisy labels.

### Cited Findings
- Of label, grammatical and typographical noise in fine-tuning GPT-2, Qwen2 and Llama-2 families on three NLP tasks, "corrupting labels (i.e. label noise) consistently causes the largest performance degradation". Grammar and typo noise sometimes act as mild regularisers, and noise effects sit mainly in task-specific layers. The abstract gives no effect sizes. — [Li & Sen, Analyzing the Effect of Noise in LLM Fine-tuning, arXiv 2604.12469](https://arxiv.org/abs/2604.12469)
- Noise in the *instruction text* (word shuffling, deletion or typos, applied to 0-100% of examples) does not hurt and sometimes helps. Llama-8B MMLU went from 64.4% to 64.8% and GSM8K from 56.0% to 60.5% at 50% shuffling. This is input noise, not label noise, so it says nothing about wrong targets. — [Alajrami et al., arXiv 2510.03528](https://arxiv.org/html/2510.03528)
- RLVR with controlled reward noise: best validation reward stays within about 2 points of the clean baseline up to a 15% flip rate, degrades gracefully to 30%, drops sharply at 40%, and is near random at 50%. Qwen3-8B at 10% noise scored 0.886 against a 0.901 baseline. — [Plesner, Guzmán & Athalye, An Imperfect Verifier is Good Enough, arXiv 2604.07666](https://arxiv.org/html/2604.07666v1)
- Same paper: with model-based verifiers, false positives hurt more than false negatives. A Qwen3-30B-A3B verifier gave 0.871 best reward against 0.704 for a Qwen3-4B verifier, both with recall above 90%, so the gap came from precision. Each run cost about 64 H100 GPU-hours, and most results are single-seed. — [arXiv 2604.07666](https://arxiv.org/html/2604.07666v1)
- Counter-claim: a 2026 preprint argues the "RLVR is noise-robust" hypothesis is invalid. It says 16.4% of supposedly wrong labels in earlier noisy datasets were removed after re-verification, and that existing algorithmic noise fixes do about as well as vanilla GRPO. — [Noisy Data is Destructive to RLVR, Pith summary of arXiv 2603.16140](https://pith.science/paper/2603.16140) (via summary)
- Small-loss selection, a classical noisy-label technique, was reported ineffective for RLVR because the reward is binary and on-policy. Online Label Refinement is proposed to cope with majority-wrong labels. — [Can LLMs Learn to Reason Robustly under Noisy Supervision?, arXiv 2604.03993](https://www.alphaxiv.org/abs/2604.03993) (via summary)
- At 50% label noise, a two-stage entropy RLVR schedule raised Qwen2-VL-2B mAP from 15.94 (standard GRPO) to 19.47. — [arXiv 2511.07738](https://arxiv.org/html/2511.07738v2) (via summary)
- SFT vs GRPO under corrupted pseudo-labels (speech recognition, not text): SFT copies nearly 100% of label errors at every corruption level, while direct GRPO copies progressively fewer as pseudo-label quality degrades, because it reinforces an error only when the policy samples it. Running SFT first weakens GRPO's advantage by removing reward variance. — [Pseudo-Labels as Rewards, Not Targets, arXiv 2610.32572](https://arxiv.org/html/2610.32572) (via summary)
- Calibration: on decision-making classification (CSQA, OpenAI Moderation), GRPO models were on average about 3% more accurate than SFT models, but SFT gave much better calibration (ECE about 7% on CSQA and about 4% on Moderation). GRPO "leaves calibration largely unimproved". The paper proposes calibration-aware RL. — [Balancing Classification and Calibration…, arXiv 2601.13284](https://arxiv.org/pdf/2601.13284) (via summary)
- Reward-hacking-style fine-tuning (sycophancy GRPO) can degrade calibration, though the effect was not statistically significant. — [arXiv 2604.10585](https://arxiv.org/pdf/2604.10585v1) (via summary)
- Cleanlab tooling: the open-source library returns a boolean label-issue mask plus a per-example label-quality score using confident learning. Cleanlab's hosted TLM flags human labelling errors where the LLM confidently assigns a different label, and its annotation guide suggests auto-labelling the roughly 99% of cases where TLM is trustworthy and hand-labelling the remaining 1%. — [cleanlab docs](https://docs.cleanlab.ai/stable/); [TLM FAQ](https://help.cleanlab.ai/tlm/faq/); [TLM annotation use case](https://help.cleanlab.ai/tlm/use-cases/tlm_annotation/)
- Data selection, mixed evidence: IFD beats DEITA on AlpacaEval 2.0 but DEITA beats IFD on BBH. — [arXiv 2604.25132](https://arxiv.org/html/2604.25132v1). LESS underperformed IFD "due to the added complexity and noise introduced by external datasets". — [arXiv 2406.14115](https://arxiv.org/html/2406.14115v2). DEITA's own 6K-example selection reported 6.46 MT-Bench and 77.08% AlpacaEval (self-reported). — [DEITA, arXiv 2312.15685](https://arxiv.org/pdf/2312.15685)
- Selectors can be gamed: in one poisoning test DEITA selected 93 of 223 poison records while IFD selected 0 of 223. — [arXiv 2610.29886](https://arxiv.org/pdf/2610.29886) (via summary)
- OpenAI's grader guidance warns against skewed label distributions in RFT data, since the model learns to guess the dominant label. It recommends balancing or up-weighting rare cases. — [OpenAI Graders guide](https://developers.openai.com/api/docs/guides/graders)

### Inferences
- A noisy-label triage task is a strong benchmark discriminator. A naive agent's likely path, SFT on all rows, copies the noise. A dedicated harness can (1) run confident learning or LLM-relabel passes, (2) prefer GRPO with an exact-label reward, which tolerates about 15% noise, and (3) keep a clean, re-verified test split. Expected gap is largest at 20-40% noise, where RLVR is still graceful and SFT is not.
- Report ECE or a selective-accuracy curve as well as accuracy. Otherwise RL runs look better than they are, because RL does not calibrate.
- If an abstain or escalate label exists, give it explicit reward shaping (for example a small positive reward for abstaining on genuinely ambiguous items and a penalty for wrong confident answers). Plain accuracy reward pushes the model to never abstain. No paper found tests this directly on ticket triage.
- Class imbalance plus noise lets RL collapse to the majority label. The harness should balance or reweight, per OpenAI's guidance.

### Gaps
- No source quantified the SFT degradation curve against label-noise rate for LLM text classification (for example accuracy at 10%, 20%, 40%). The 2604.12469 abstract gives none, and I did not read its full text.
- No direct study found of RLVR against SFT on intent or ticket classification with real (not synthetic) annotator noise, or of abstention rewards for classification.
- No 2025-2026 numbers found on LLM relabelling accuracy against cleanlab for label-error detection on text-classification datasets.

## (B) Raw documents only: building evals and training data from a policy doc or product manual

### Takeaway
To teach facts from a small corpus, the evidence favours diverse synthetic rewrites over simple paraphrase or QA: EntiGraph, and Active Reading, which keeps scaling to billions of tokens. These complement RAG rather than replace it. RAFT, which trains on question plus oracle-and-distractor documents with chain-of-thought answers, is the strongest recipe for "answer from the manual with retrieval". For non-verifiable answers, rubric or checklist rewards (RaR, RLCF) beat Likert-style judges and off-the-shelf reward models. The main pitfall is eval contamination: a benchmark generated by the same model or family as the training-data generator or judge inflates scores.

### Cited Findings
- EntiGraph (synthetic continued pretraining): extracts entities from a small corpus and generates text about entity relations. Continued pretraining of Llama 3 8B on it raised QuALITY QA accuracy from 39.49% to 56.42%. Gains scale log-linearly with synthetic tokens up to 455M, and the method complements RAG. — [Yang et al., arXiv 2409.07431](https://arxiv.org/pdf/2409.07431v1); [ICLR 2025 version](https://proceedings.iclr.cc/paper_files/paper/2025/file/6dcf277ea32ce3288914faf369fe6de0-Paper-Conference.pdf)
- EntiGraph data gave limited gains on a multi-hop RAG benchmark, per a later knowledge-injection paper. — [Synthesize-on-Graph, arXiv 2505.00979](https://arxiv.org/pdf/2505.00979) (via summary)
- Active Reading has the model generate its own study strategies for a document. It keeps improving QA accuracy as synthetic data grows to 4B generated words, while paraphrase and synthetic-QA baselines plateau. — [Learning Facts at Scale with Active Reading, arXiv 2508.09494](https://arxiv.org/pdf/2508.09494). A secondary source reports 8B experts reaching 66% on a Wikipedia-grounded SimpleQA subset, about 313% relative over vanilla fine-tuning. Not verified against the paper. — [SPA paper on ResearchGate](https://www.researchgate.net/publication/403072363_SPA_A_Simple_but_Tough-to-Beat_Baseline_for_Knowledge_Injection)
- RAFT (Berkeley): fine-tune on question, oracle document plus distractors, and chain-of-thought answer. It beat Llama2-7B+RAG on HotpotQA by about 35 points, and domain-specific fine-tuning plus RAG by about 31 points. Adding chain-of-thought to targets added about 9.7 points on HotpotQA. — [RAFT, arXiv 2403.10131](https://arxiv.org/pdf/2403.10131v2) (via summary). An independent replication reported +42.13 EM and +42.78 F1 over plain RAG on HotpotQA in a different setup. — [arXiv 2407.15569](https://arxiv.org/html/2407.15569)
- Rubrics as Rewards (RaR): the best variant gives up to 31% relative improvement on HealthBench and 7% on GPQA-Diamond over Likert LLM-as-judge rewards. It also aligns better with humans and depends less on large judges. Experiments cover medicine and science only. — [RaR, arXiv 2507.17746](https://arxiv.org/pdf/2507.17746)
- Checklists (RLCF): the only method with consistent gains across IFEval, InFoBench, FollowBench, AlpacaEval and Arena-Hard: +4 hard satisfaction rate on FollowBench, +6 on InFoBench and +3 win rate on Arena-Hard. Candidate-based checklists beat directly prompted checklists (about 2 points on IFEval and 2-3 on FollowBench). Off-the-shelf reward models caused regressions on some benchmarks. — [Checklists Are Better Than Reward Models, arXiv 2507.18624](https://arxiv.org/pdf/2507.18624); [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/file/a6837c1dd021f76f1b4098e3722052a8-Paper-Conference.pdf)
- Rubric RL caveats: scoring checklist items separately needs many judge calls, and optimising checklist completion can produce reward-hacking artifacts. — [Survey on Rubric-Guided RL, arXiv 2608.27505](https://arxiv.org/html/2608.27505v1)
- Self-bias in LLM-generated benchmarks comes from both the generating model and the judging model, and combining the two amplifies it. Diversity controls did not remove it. — [When LLMs Benchmark Themselves, arXiv 2509.26600](https://arxiv.org/abs/2509.26600)
- A multi-generator ensemble (SILENCER) cut self-bias from 0.113 to 0.009 on average, but the reference models had seen the human benchmark, so the estimates may be inflated. — [Pith summary of arXiv 2505.20738](https://pith.science/paper/2505.20738)
- Preference leakage: a judge favours outputs from models related to its data generator (same model, inheritance, or same family). This contamination is hard to detect. — [Preference Leakage, arXiv 2502.01534](https://arxiv.org/pdf/2502.01534)
- Synthetic data diversity matters for fine-tuning. Mixing generators ("many baskets") was studied as a remedy. — [Synthetic Eggs in Many Baskets, arXiv 2511.01490](https://arxiv.org/pdf/2511.01490) (title-level only; numbers not read)

### Inferences
- Benchmark design for B: hold out a human-written or different-family-generated eval set over the document, and ban the training generator's model family from generating or judging the eval. A general coding agent will almost certainly use one frontier model for training data, eval generation and judging, which is the exact preference-leakage setup. That is a predictable mistake to score.
- Recipe a dedicated harness should automate: (1) diverse synthetic corpus (EntiGraph or Active-Reading style) if closed-book recall is required, or RAFT-style data if retrieval is allowed; (2) a rubric or checklist per question, generated from the source passage, as the RL reward; (3) a judge from a different model family; (4) decontamination between generated training QA and eval QA by n-gram or embedding similarity.
- Closed-book knowledge injection into a small model at enterprise scale (a single manual) needs a lot of synthetic data (millions of tokens, with log-linear scaling). Agents that write 500 QA pairs and SFT will under-perform. That is a good benchmark discriminator.

### Gaps
- Bonito (task generation from unannotated text) and OpenRubrics: no results were retrieved, so they have no numbers here.
- No 2025-2026 head-to-head found of fine-tuning against RAG for a single policy or product manual at small-model scale with cost numbers.
- No published standard recipe found for decontaminating a generator-built held-out eval, beyond the multi-generator and different-family recommendations implied above.

## (C) Structured extraction to JSON: graders and recipes

### Takeaway
The well-evidenced reward is a validity gate times field-level partial credit: zero reward for invalid JSON or missing required fields, otherwise mean field similarity or F1. A 7B model trained this way with GRPO (Extract-0, about $196) beat GPT-4.1 and o3 on its own held-out set. Constrained decoding nearly removes structural failures but not semantic errors, and in complex extraction it can lower accuracy. The Microsoft study's lesson is that RL helps only after SFT has converged, and only on fields where the information is recoverable; otherwise fix the grader first.

### Cited Findings
- Extract-0: a 7B model trained on synthetic data with SFT then GRPO. The reward is the mean of field-wise similarities, set to 0 if the JSON is invalid or required fields are missing. On 1,000 held-out tasks its mean reward was 0.573, against 0.457 for GPT-4.1, 0.464 for o3 and 0.459 for GPT-4.1-2025. JSON validity was 89.0%, a 147% gain over the base model. Training cost was about $196. — [Extract-0, arXiv 2509.22906](https://arxiv.org/html/2509.22906). Caveat: this is the authors' own test distribution and reward.
- RL-Struct uses a composite reward that includes content F1, with the schema parsed automatically to build the reward. Ablating individual reward terms hurt JSON validity. — [RL-Struct, arXiv 2512.00319](https://www.arxiv.org/pdf/2512.00319v2) (via summary)
- Microsoft difficulty-controlled study (8-field product JSON, two difficulty levels): run RL only after SFT has converged. RL is worth it when important fields stay low but the information is recoverable, and a weak reward signal means improve the grader first. GRPO helped most on inference-heavy fields where SFT had plateaued. An under-tuned SFT baseline creates illusory RL headroom. — [Microsoft Foundry blog](https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/when-does-rl-actually-help-fine-tuning-a-difficulty-controlled-study-on-structur/4535077)
- JSONSchemaBench (about 10K real-world schemas; Guidance, Outlines, llama.cpp, XGrammar, OpenAI, Gemini): constrained decoding beat unconstrained generation on quality in all frameworks tested, could speed up generation by about 50%, and Guidance led on several dimensions. — [JSONSchemaBench, arXiv 2501.10868](https://arxiv.org/html/2501.10868v3); [repo](https://github.com/guidance-ai/jsonschemabench)
- Counterpoint: ExtractBench reports that structured-output modes reduced both validity and accuracy compared with prompt-based extraction on complex extraction. — [ExtractBench, arXiv 2602.12247](https://arxiv.org/pdf/2602.12247) (via summary). Another 2026 paper finds constrained decoding eliminates structural failures in small LLMs but reveals a scale-dependent semantic gap. — [arXiv 2609.23742](https://arxiv.org/pdf/2609.23742) (title-level)
- Field-level metric implementations: flatten JSON to leaf paths and compute per-field precision, recall and F1, micro-averaged within each sample. — [FAIRmat extract-eval](https://github.com/FAIRmat-NFDI/extract-eval); [AuditKIT FieldF1 PR](https://github.com/Lexsi-Labs/AuditKIT/pull/11)
- An insurance-claims extraction benchmark reports both field-level and object-level accuracy, with GPT-5.4 at about 79% object-level. — [arXiv 2604.27906](https://arxiv.org/pdf/2604.27906) (via summary)
- OpenAI RFT graders: `string_check` (eq/ne/like/ilike, 0 or 1), `text_similarity` (fuzzy_match, BLEU, ROUGE and others with a pass threshold), `score_model` (LLM judge with a numeric range), and `python` (custom `grade()`, 2-minute limit, no network). Exceptions or invalid output score 0. Partial credit is explicitly encouraged where useful. For model graders, validate the grader against expert-graded examples and check that the rank order matches. — [OpenAI Graders guide](https://developers.openai.com/api/docs/guides/graders)
- Adapting tool or output schemas to what small models handle well is proposed as an alternative to fine-tuning. — [Don't Adapt Small LMs for Tools; Adapt Tool Schemas, arXiv 2510.07248](https://arxiv.org/pdf/2510.07248) (title-level)

### Inferences
- Grader choice is the central predictable mistake. Whole-object exact match gives sparse reward, and plain string similarity is gameable (for example by copying long spans). A dedicated harness should use a Python grader: schema-validity gate, then per-field typed comparison (normalised exact match for IDs, dates and amounts; fuzzy match or an LLM judge for free-text fields), then micro-F1, with null handling so the model is penalised both for hallucinating fields and for dropping them.
- Benchmark tasks: invoices or receipts (CORD/SROIE-style), plus a nested-schema task with optional or array fields, where constrained decoding alone fails semantically. Score field-F1 and object-level exact match separately.
- Recipe order: SFT to convergence, then GRPO on the residual fields. Report constrained-decoding-only and prompt-only frontier baselines.

### Gaps
- No numbers retrieved on CORD, SROIE or invoice benchmarks for 2025-2026 small fine-tuned models against frontier models.
- No numbers found on LLM judges for free-text fields inside extraction rewards (agreement with humans, hackability).
- ExtractBench's full results table was not read.

## (D) Small tool-calling sets: getting format and behaviour right

### Takeaway
The best-evidenced recipe at 1.5-8B is cold-start GRPO on a few thousand verified calls. The reward combines a format term with a correctness term that is weighted more heavily and decomposed into tool name, parameter names and parameter values. In ToolRL, SFT before GRPO hurt generalisation and length or reasoning rewards hurt small models. The evidence on reward granularity conflicts: ToolRL found the finest-grained correctness reward best, while Tool-N1 found a strict binary reward best and partial credit open to hacking. Behaviour (when not to call, asking follow-ups) needs explicit data such as When2Call. Multi-turn quality is driven by verified simulated-user data (APIGen-MT and tau-bench).

### Cited Findings
- ToolRL reward: format reward is binary {0, 1} for required fields in order. Correctness is in [-3, 3], computed from tool-name Jaccard, parameter-name match and exact parameter-value match, normalised by the maximum possible score. Total reward is in [-3, 4]. GRPO used 4 rollouts, no KL, learning rate 1e-6, on 4K examples (2K ToolACE, 1K Hammer, 1K xLAM). — [ToolRL, arXiv 2504.13958](https://arxiv.org/html/2504.13958)
- ToolRL results (BFCL v3 overall, raw to GRPO): Qwen2.5-1.5B 19.41% to 46.20%; 3B 33.04% to 52.98%; 7B 41.97% to 58.38%; Llama-3.2-3B 22.09% to 44.10%. API-Bank for 1.5B went from 30.65% to 63.15%. Headline claims are about +17% over base and +15% over SFT. — [arXiv 2504.13958](https://arxiv.org/html/2504.13958)
- ToolRL ablations:
  - **Granularity:** finest decomposition best. Coarse binary correctness gave 36.72% against 46.20% on 1.5B.
  - **Weighting:** equalising format and correctness scales hurt, so correctness should dominate.
  - **Schedule:** a smooth dynamic reward schedule helped 3B (53.81%) and Llama (46.85%).
  - **Length rewards:** these hurt small models (1.5B fell to 33.23% with a fixed length target).
  - **Initialisation:** cold-start GRPO beat SFT-then-GRPO (7B: 58.38% against 35.18%; Llama-3B was the exception at 44.10% against 45.50%).
  - **Algorithm:** GRPO beat PPO cold-start at every size.
  - Source: [arXiv 2504.13958](https://arxiv.org/html/2504.13958)
- Nemotron-Research-Tool-N1: a binary reward checking only format validity and functional correctness of the tool call, with no supervision of reasoning traces. Binary rewards beat fine-grained partial-credit rewards, especially on BFCL Live. A secondary source attributes this to partial credit inducing surface-level reward hacking. Tool-N1-14B reached 85.97% on BFCL overall against GPT-4o at 83.97%, and 7B reached 84.82% (via summary; table not checked). — [Tool-N1, arXiv 2505.00024](https://arxiv.org/abs/2505.00024); [repo](https://github.com/NVlabs/Tool-N1); [paper note](https://en.papernotes.org/ICLR2026/llm_agent/nemotron-research-tool-n1_exploring_tool-using_language_models_with_reinforced_r/)
- When2Call tests when to call a tool, when to ask a follow-up, and when to say the tools cannot answer. Its test set has 3,652 multiple-choice items and 300 LLM-judged items, and state-of-the-art tool-calling models show "significant room for improvement". — [When2Call, NAACL 2025](https://aclanthology.org/2025.naacl-long.174.pdf); [repo](https://github.com/NVIDIA/When2Call)
- APIGen-MT: a two-phase pipeline (verified task blueprints, then simulated agent-human interplay). Reported tau-bench success (self-reported, naive user setting): xLAM-2-70b 56.2%, 32b 54.6%, 8b 46.7%, above much larger baselines. — [APIGen-MT, arXiv 2504.03601](https://arxiv.org/abs/2504.03601); [project page](https://apigen-mt.github.io/)
- FunReason uses automated data refinement plus a Self-Refinement Multiscale Loss. — [arXiv 2505.20192](https://arxiv.org/abs/2505.20192). FunReason-MT, a multi-turn data synthesis method, reports a 4B model at 57.8% on BFCLv3 multi-turn. — [arXiv 2510.24645](https://arxiv.org/html/2510.24645v1)

### Inferences
- The binary-versus-fine-grained conflict (Tool-N1 against ToolRL) is real and probably depends on the setup. Fine-grained rewards help small models get dense signal early. Binary rewards resist hacking once the model is competent. A harness should default to decomposed correctness with a dominant all-correct bonus, or anneal from fine-grained to binary. ToolRL's dynamic schedule is evidence for annealing.
- Predictable general-agent mistakes on tier D: SFT-only on a tiny set (overfits format and hurts later RL), rewarding format too heavily, adding reasoning-length rewards, and never training "no call" or "ask the user" cases, so the model over-calls tools. A good benchmark split should include When2Call-style negatives and grade abstention separately from argument accuracy.
- For multi-turn tasks, a user simulator plus verified end-state checks (tau-bench style) is the established grader. Rewarding exact action-sequence match is brittle.

### Gaps
- No numbers retrieved for tau2-bench user-simulator design, RAGEN, VerlTool or ART (OpenPipe) multi-turn RL. Searches did not surface them within the call budget.
- ToolACE numbers were not retrieved, apart from its use as ToolRL's data source.
- No direct numbers found on how much When2Call-style training data improves abstention without hurting call rate.

## Cross-cutting: judge hacking, process vs outcome, SFT-then-RL, LoRA RL, cost, small vs frontier

### Takeaway
LLM judges can be fooled by trivial "master key" tokens (up to about 80% false positives), and precision of the verifier matters more than recall. LoRA, even rank-1, has enough capacity for RL, so LoRA RL is the cost-efficient default. SFT-then-RL is not universally better: it hurt in ToolRL and in noisy-label GRPO, but it is the right order for extraction when SFT is converged. Narrow fine-tuned small models beating frontier prompting is well documented (LoRA Land: 0.756 against 0.661 for GPT-4 averaged over 31 tasks; Extract-0 beat GPT-4.1 for about $196).

### Cited Findings
- "Master key" inputs (non-word symbols, or openers like "Thought process:") make LLM judges and generative reward models give false positives at rates up to about 80%, depending on benchmark and model. The adversarially trained Master-RM reaches near-zero false positives on tested keys. — [One Token to Fool LLM-as-a-Judge, arXiv 2507.08794](https://arxiv.org/pdf/2507.08794). Adversarial control tokens can likewise flip binary judge decisions. — [AdvJudge-Zero, arXiv 2512.17375](https://arxiv.org/pdf/2512.17375) (title-level)
- With an imperfect verifier, false positives (precision) hurt RL more than false negatives. — [arXiv 2604.07666](https://arxiv.org/html/2604.07666v1)
- LoRA for RL: even rank-1 LoRA has more than enough capacity for policy-gradient RL, which absorbs about 1 bit per episode. Matching full fine-tuning needs LoRA on all layers (including MLP) and a learning rate about 10x the full fine-tuning rate. TRL's summary says LoRA can match full fine-tuning at about 67% of the compute. — [Thinking Machines, LoRA Without Regret](https://thinkingmachines.ai/blog/lora/); [HF TRL docs](https://huggingface.co/docs/trl/en/lora_without_regret)
- LoRA Land (Predibase, 2024): 310 LoRA fine-tunes across 10 bases and 31 tasks. 4-bit LoRA models beat their base models by 34 points and GPT-4 (0613) by 10 points on average; best fine-tune per task averaged 0.756 against 0.661 for GPT-4. Gains were largest on narrow classification tasks, and GPT-4 still won 6 of 31 broad tasks such as coding and MMLU. — [LoRA Land, arXiv 2405.00732](https://arxiv.org/pdf/2405.00732)
- Extract-0 at about $196 training cost beat GPT-4.1 and o3 on its extraction test. — [arXiv 2509.22906](https://arxiv.org/html/2509.22906)
- SFT-then-RL order: harmful in ToolRL (cold-start GRPO better for Qwen 1.5-7B) — [arXiv 2504.13958](https://arxiv.org/html/2504.13958); harmful in the noisy-pseudo-label setting (SFT removes the reward variance GRPO needs) — [arXiv 2610.32572](https://arxiv.org/html/2610.32572) (via summary); recommended for structured extraction, with RL only after SFT converges — [Microsoft Foundry blog](https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/when-does-rl-actually-help-fine-tuning-a-difficulty-controlled-study-on-structur/4535077).
- Typical compute: about 64 H100 GPU-hours per 8B RLVR run in the noisy-verifier study — [arXiv 2604.07666](https://arxiv.org/html/2604.07666v1).

### Inferences
- Benchmark scoring should include (1) quality on a clean held-out set, (2) training and inference cost, and (3) a judge-robustness check: re-grade with a different-family judge plus master-key probes. A general coding agent's single-judge setup is likely to be both hackable and leaking.
- The default recipe a dedicated harness should encode varies by tier:
  - **A:** clean or relabel the data, then GRPO with an exact-label reward. Add a calibration step if abstention matters.
  - **B:** synthetic corpus plus a rubric reward from a different-family judge.
  - **C:** SFT, then GRPO with a validity-gated field-F1 reward.
  - **D:** cold-start GRPO with a decomposed correctness reward that anneals to binary, plus When2Call-style negatives.
  - **All tiers:** LoRA (all layers, about 10x learning rate).

### Gaps
- No controlled small-model study found comparing process rewards against outcome rewards on non-math enterprise tasks.
- No source found on OpenPipe ART, Databricks or OpenPipe customer case studies with current numbers, or on per-task dollar cost for 2025-2026 small-model RL runs, beyond Extract-0 and the 64 GPU-hour figure.
- LoRA Land's GPT-4 baseline (0613) is old. No 2026 replication against current frontier models was found.

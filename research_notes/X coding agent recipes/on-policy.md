# On-policy and expert-correction data recipes on X

Scope: X posts only, fetched 12 December 2026. Claims below are what the post text or an image attached to that post says. Papers, blogs, GitHub, and Hugging Face cards were used only to find candidate posts and are not sources for procedure or numbers. Where a thread reply’s own status id was not returned, the x.com URL is the thread root and that limit is stated.

Posts from 2025–2026 are unmarked. The SWE-Gym thread is December 2024 and is marked older.

## Which X posts describe collecting coding-agent data from the student's own failures rather than from clean expert demos?

### Takeaway
Several 2025–2026 posts describe coding-agent supervision on states the student actually visits: a student/teacher mixture labeled by the teacher (DAgger / AggreVaTe), an expert that finishes a student rollout (on-policy expert corrections), distillation on the student’s own mistake states (PivotOPD), RL on the student’s rollouts including failures (DeepSWE, SkyRL-Agent, rLLM real-time RL), and a loop that rebuilds the harness from tasks the policy never solves (Self-HPO). Clean-expert rejection sampling is also posted (CoderForge; the expert half of SWE-Gym), and those posts are not student-failure recipes.

### Cited Findings

#### 1. DAgger-style and AggreVaTe-style mixture, teacher labels — Changhao Li, 14 May 2026
- The recipe is on-policy rollouts times dense teacher supervision, with no cold start, and it is compatible with a black-box teacher. SFT is described as off-policy / covariate shift, RL as sparse rewards, and on-policy distillation as cold-start fragile and dependent on white-box teacher logits. — [Changhao Li](https://x.com/changhaoli020/status/2054745965429502330)
- The attached abstract says the algorithm collects trajectories by a turn-level interpolation of the student and teacher policies, then trains the student on those trajectories with supervised labels from the teacher, so the model sees states it is likely to hit at deployment. — [same post, attached abstract image](https://x.com/changhaoli020/status/2054745965429502330)
- An attached table names two variants, both with teacher label distribution and uniform sample weight: “Ours (DAgger-style)” with a turn-level context distribution, and “Ours (AggreVaTe-style)” with a trajectory-level context distribution. SFT/BC is expert context plus teacher labels; RL is student context, student labels, advantage weights; OPD is student context and student labels with a reverse-KL score. The thread text calls the DAgger point “mixed-policy context × teacher labels × uniform weighting.” — [2/n](https://x.com/changhaoli020/status/2054749066060345662)
- The post does not say, in words, that the trajectory-level variant is a student prefix followed by a forced expert tail. That reading is the classical AggreVaTe name, not a sentence in the post.
- Measured on SWE-bench Verified: 4B agent 27.3%, 8B agent 29.8%, beating SWE-Gym-32B at 20.6% and within 5 points of strong 32B agents; +3.9 points (4B) and +3.6 points (8B) over the strongest matched post-training baseline, which the thread identifies as OPD. — [root](https://x.com/changhaoli020/status/2054745965429502330), [3/n](https://x.com/changhaoli020/status/2054749947543560447)
- On student-visited contexts, token-level reverse KL to the expert falls and stays low for their method; SFT drops then climbs (called a covariate-shift signature); OPD decreases but plateaus high. — [5/n](https://x.com/changhaoli020/status/2054751464937914690)
- On unresolved SWE-bench Verified trajectories, an LLM-as-a-judge comparison of base versus +DAgger: tool-use errors 3.8% → 0.0%, no-submission failures 47.9% → 2.1%, budget-exhaustion drop-outs 49.2% → 19.3%. Failures move from giving up and broken tool calls toward localization, context overflow, and repetition. — [6/n](https://x.com/changhaoli020/status/2054752577875562518)
- 4B resolution versus effective training samples is described as smooth and monotonic on SWE-Gym Holdout and SWE-Bench Verified-100, while SFT and OPD are non-monotonic and regress as data grows. — [4/n](https://x.com/changhaoli020/status/2054750749209268359)

#### 2. On-policy expert corrections: student starts, expert finishes — Bing Liu, 1 May 2026
- Status id was not recovered. Two X mirrors of @vbingliu (xitter.gq and teapawt.org) show the same 1 May post. Quote from those mirrors: OEC “starts rollouts with the student model and switches to the expert mid-trajectory, exposing the model to its own error states,” instead of fine-tuning purely on offline expert trajectories. “On SWE-bench, OEC yields a 13-14% relative improvement over standard imitation learning across 7B and 32B model sizes.” — [@vbingliu, 1 May 2026, status id missing](https://x.com/vbingliu)
- The post does not say which turn the switch happens on, whether student tokens are masked, whether failed trajectories are dropped, or how OEC rows are mixed with offline demos.

#### 3. PivotOPD: distill on the student’s own pivotal mistakes — Ali Hatamizadeh and Yinghui He, 1 October 2026
- Student rollouts fail at one early mistake that standard OPD cannot fix because the student never samples the repair. — [Ali Hatamizadeh](https://x.com/ahatamiz1/status/2105504469668782579)
- Procedure in the thread on that status: a teacher reads each student rollout in hindsight, names a gold action at candidate turns, and marks a turn pivotal when the student’s action disagrees. It then names a recovery action for each of the next K turns. Preventive term: re-score the student’s own response against a self-teacher (the frozen student hinted with the gold action) under reverse KL. Recovery term: train on the self-teacher’s recovery responses under forward KL, which reaches actions the student never samples. Both terms go into one PPO update. — [same thread](https://x.com/ahatamiz1/status/2105504469668782579)
- The attached diagram shows the student trajectory kept as context, the pivotal action replaced in the loss by a hinted self-teacher target, and recovery targets sampled from the hinted self-teacher at the following turns. Objective drawn on the figure: standard RL plus weighted preventive and recovery distillation sums over pivotal turns and over k = 1…K. — [same post, attached figure](https://x.com/ahatamiz1/status/2105504469668782579)
- A reply on that thread, status id not separately recovered, says: “SFT fits teacher text at the states the teacher visits. PivotOPD trains at the states the student's own mistakes create, on the student's own hinted responses, in the same PPO update.” — [@ahatamiz1 reply on the 1 Oct 2026 thread; reply status id not recovered](https://x.com/ahatamiz1/status/2105504469668782579)
- ALFWorld diagnostic in the thread (not the SWE run): replaying failed Qwen3 rollouts, 59% have one early pivotal mistake; fixing that turn moves success from 8% to 59%; keeping the mistake and guiding the next 2 turns still hits 58%. OPD cuts overall failures from 79% to 56%, but failures after a pivotal mistake only move from 51% to 49%, because the recovery action stays below 1% probability, so 8 rollouts never sample it. Replay of 72 failed rollouts: base recovers 8.3% of the time, standard OPD 20.3%, PivotOPD 72.7%, improving 60 of 72 mistakes and worsening none. With Qwen3-8B as its own teacher, still best on ALFWorld, WebShop, and search QA, +3.9% on average over the strongest baseline given the same self-teacher. — [same thread](https://x.com/ahatamiz1/status/2105504469668782579)
- SWE outcome in that thread: Nemotron-3.5 student, Nemotron-3-Super teacher, SWE-bench Verified: standard OPD +0.2%, PivotOPD +3.2% (62.8 → 66.0), “a third of the gap to the teacher.” The attached bar chart labels student 62.8, OPD 63.0, PivotOPD 66.0, teacher 73.0. — [same thread and image](https://x.com/ahatamiz1/status/2105504469668782579)
- Yinghui He’s announcement states the same two jobs (prevent the pivotal mistake, and recover from the state it creates), “<1% prob on the right action,” recovery “>3× more often than with OPD,” “+6% gains over 13 baselines on Qwen3-1.7B/8B, and +3% gains on Nemotron-3.5.” — [Yinghui He](https://x.com/yinghui_he_/status/2105679722201895330)
- The SWE sentence does not say which K was used, whether recovery distillation was on for the SWE run, or what token mask was applied to tool observations.

#### 4. Pure RL on the student’s own SWE rollouts — Agentica DeepSWE, 2 July 2025
- DeepSWE is “trained purely with RL” on Qwen3-32B, “trained directly with pure reinforcement learning—without distillation.” Pass@1 on SWE-bench Verified rises from 23 to 42.2% in 200 steps. With test-time scaling the announcement claims 59%. The attached chart labels DeepSWE-Preview 42.2% and DeepSWE-Preview + TTS 59.0%. — [1/n](https://x.com/Agentica_/status/1940478919532335538), [3/n](https://x.com/Agentica_/status/1940486020107206751)
- The agent is trained on R2E-Gym environments: given a GitHub issue, the repo is the RL environment, and the agent can explore, view files, and use a bash terminal. That sentence is truncated in the fetch after the tool list. — [thread under the 2 July 2025 root; 4/n status id not recovered](https://x.com/Agentica_/status/1940478919532335538)
- Test-time, not training, selection: context scaled from 16K to 128K, with about 2% gains beyond 32K, reaching 42.2% Pass@1. “Scaling Agent Rollouts: We generated multiple agent rollouts per problem using best-of-n scaling. We use hybrid verifiers that combine execution-based and execution-free approaches to select the best agent trajectories.” — [6/n text from the nitter mirror of that thread; 6/n status id not recovered](https://x.com/Agentica_/status/1940478919532335538)
- The recovered posts do not state the training reward, the number of rollouts per training prompt, or which tokens are masked. Those details appear in the linked blog and were not used here.

#### 5. Pure RL from Qwen3-32B on R2E-Gym — Shiyi Cao, SkyRL-Agent, 27 November 2025
- SA-SWE-32B is trained with SkyRL-Agent and improves Qwen3-32B from 24.4% to 39.4% Pass@1 on SWE-bench Verified, at “>2× lower cost,” with async rollout dispatch 1.55× faster than naive async batching. — [Shiyi Cao](https://x.com/shiyi_c98/status/1993855680986665280)
- “Using SkyRL-Agent, we trained SA-SWE-32B purely with RL from Qwen3-32B.” Highlights that were fully visible: an AST-based search tool during training for higher Pass@K and sample efficiency, and training on 4.5K R2E-Gym instances. The tweet is truncated in the fetch immediately after “4.5K R2E-Gym instances,”. — [4/n on that thread; 4/n status id not recovered](https://x.com/shiyi_c98/status/1993855680986665280)
- The post does not, in the recovered text, say how many attempts are kept, what the reward is, or what is masked.

#### 6. One live trajectory per task, including failures — rLLM, 5 August 2026
- Production continual learning: each interaction yields one trajectory, so GRPO’s group-relative advantage does not apply. Claimed result: +16.2 points on real SWE tasks. The attached figure contrasts build-time GRPO (several sandboxed replays per task, some checked and some crossed) with real-time RL (one trajectory per production task). — [rLLM](https://x.com/rllm_project/status/2085093133273182579)
- Thread: center each reward on the mean reward across different tasks in the batch. “Even a zero-reward rollout becomes useful.” With the same budget of 32 rollouts per training step, single-rollout training tracked GRPO and finished slightly ahead, because the budget is spread across prompts rather than repeated attempts. Trained Qwen3-Coder-30B on MigrationBench (repo-level Java 8→17) with rLLM and a Strands agent; success rose from 43% to 59.2%. — [replies on that thread; reply status ids not recovered](https://x.com/rllm_project/status/2085093133273182579)

#### 7. Harness search on tasks the policy never solves, then RL — Zhepei Wei, Self-HPO, 19 October 2026
- “Let the coding agent improve its own harness, then train a stronger policy model with the optimized harness, and repeat.” No external model required. Harness search targets the policy’s evolving failure modes. Average over SWE-bench Verified, Multilingual, and Pro: 57.8% → 64.8%. — [Zhepei Wei](https://x.com/weizhepei/status/2112260175000461453)
- One loop: H-step, the policy rewrites its harness from its own failures; P-step, RL trains the policy inside the new harness; tasks it never solves become the next search set. A second setup lets Opus 4.8 write the harness and “pushes results even further.” Alternating H and P “keeps climbing”; optimizing only one side falls behind. — [2/n–4/n on that thread; status ids not recovered](https://x.com/weizhepei/status/2112260175000461453)
- SWE-bench Verified decomposition: seed harness + base policy 61.0; optimized harness + base policy 64.5 (+3.5); seed harness + optimized policy 64.4 (+3.4); both optimized 69.5 (+8.5). Higher pass@k than the base for every k from 1 to 8. Fewer all-fail groups during GRPO, called a denser learning signal. Harness edits named in the thread: a budget warning to submit the best fix before steps or time run out, an empty-patch guard, and an interface check for made-up function names. — [5/n–7/n on that thread](https://x.com/weizhepei/status/2112260175000461453)
- The post does not say how many harness candidates, how many RL updates, or which tokens are masked.

#### 8. New RL environments from the current policy’s rollouts, no teacher SFT — Alessandro Sordoni, 8 September 2026
- “On-policy” data here means synthetic RL environments targeted at the learnability zone of the current policy, from feedback on its rollouts. Continuously adapting that generation “while training” produced “quite a strong coding model for a 4B dense backbone, without SFT from any teacher trajectories.” They stopped after 1,500 tasks. Generalization to TB2, SwePro, and PatchEval is called surprising. No resolve rates, masks, or attempt counts are in the post. — [Alessandro Sordoni](https://x.com/murefil/status/2097432939524923745)

#### 9. Advisor intervenes; the solver still writes the actions — Varad Pimpalkhute, 23 October 2026
- Post text: if the teacher cannot solve a task there is no training data; handing the model the answer trains on trajectories from a model that had the answer. The sentence is cut off by the image link. — [Varad Pimpalkhute](https://x.com/varad0309/status/2113690902350987635)
- The attached diagram is a collection loop. Public path: solver drafts from task and history; review happens at finish or every k turns; if no review, the draft is committed. Private path: an advisor with a reference solution and hidden tests, which “never enters the solver sandbox,” chooses CONTINUE (keep the draft) or INTERVENE (a “safe cue”; the solver derives the fix; finish is withheld when more work is needed). Caption: “Privileged evidence guides where to investigate; the solver still derives and executes the solution.” — [same post, attached diagram](https://x.com/varad0309/status/2113690902350987635)
- The post states no benchmark number, no numeric k, and no mask.

#### 10. Student self-improvement by rejection sampling — Jiayi Pan, SWE-Gym, 23 December 2024 (older)
- fxtwitter returned HTTP 404 for the root status on 12 December 2026. Text below is from the Thread Reader archive of that thread.
- Expert-demo half, not student failures: fine-tuning on fewer than 500 agent–environment trajectories sampled from GPT-4o and Claude gives +14% absolute on SWE-bench Verified for a 32B OpenHands agent. SWE-Gym is 2.4K real tasks from 11 Python repos, with a Lite split of 234. — [Jiayi Pan, 23 Dec 2024](https://x.com/jiayi_pirate/status/1871249410128322856), [trajectories tweet](https://x.com/jiayi_pirate/status/1871249414926508059)
- Student half: “SWE-Gym also enables self-improvement. With rejection sampling fine-tuning and MoatlessTools scaffold, our 32B and 7B models achieve 20% and 10% respectively on SWE-Bench Lite by learning through its interactions on SWE-Gym.” — [self-improvement tweet](https://x.com/jiayi_pirate/status/1871249417254343149)
- Verifiers trained on agent trajectories do best-of-n selection; together with the learned agents, 32% / 26% on SWE-bench Verified / Lite. — [verifier tweet](https://x.com/jiayi_pirate/status/1871249419137589362)
- The thread does not state attempts per task, a per-instance cap, or a token mask.

#### 11. Teacher rejection sampling, not the student’s failures — Together AI, CoderForge, 25 February 2026
- Included because it is a posted coding-agent data recipe that is easy to confuse with student rejection sampling. The generator is the teacher, Qwen3-Coder-480B, on OpenHands v0.52.1 (bash, file edit, reasoning, completion). The models being fine-tuned are Qwen3-32B and a 4B. Sampling: temperature 0.7, top_p 0.8, max tokens 32,768. Attempts: 8 trajectories per task for R2E-Gym and SWE-Rebench, 4 for SWE-Smith. Keep a row only if the final patch passes repo tests. 51K tasks across 1,655 repos (R2E-Gym 4,216 / 9 repos, SWE-Smith 37,221 / 124, SWE-Rebench 9,764 / 1,577). 258,134 trajectories total, 155,144 test-passing used for SFT (the announcement also says 258K with 155K pass and 103K fail). Tasks overlapping SWE-bench Verified by (repo, commit) or issue text are excluded. Result: Qwen3-32B 23.0% → 59.4% pass@1 and 78.56% pass@16 on SWE-bench Verified (500 issues); 4B 43.0% pass@1. The post says all trajectories come from one scaffold and are mostly bug-fix, with no mid-trajectory user collaboration. — [Together AI thread](https://x.com/togethercompute/status/2026738061376368879)

### Inferences
- The posts that actually train on student-visited coding states split into four mechanisms: mixture roll-in with teacher action labels (Li), one mid-trajectory handoff to an expert (Liu / OEC), token-level distillation on the student’s recorded mistake and the following recovery turns (PivotOPD), and outcome RL or harness search on the student’s own attempts (DeepSWE, SkyRL, rLLM, Self-HPO, Sordoni, SWE-Gym self-improvement).
- CoderForge and the SWE-Gym GPT-4o/Claude trajectories are filtered expert demos. They do not answer the “student’s own failures” question, even though both use a pass/fail test as the keep rule.
- Varad’s diagram is the closest posted recipe to “expert correction without the expert taking the action”: the solver’s text is what gets saved, and the expert only injects a cue from hidden tests.

### Gaps
- No X post was found for John Yang’s SWE-smith expert-trajectory filter (the “cap at three trajectories” account lives on the paper, the project site, and the dataset card, not in a recovered @jyangballin post).
- No X post was found for the Nebius / @ibragim_bad OpenHands RFT release. The X post that was found, [21,272 SWE-rebench tasks](https://x.com/ibragim_bad/status/2122731621413429638) (17 November 2026), is an environment release, not a trajectory filter.
- No X post was found whose text is the “keep the shortest passing trajectory” rule (shortest-above-floor / SWE-TRACE). Search hits were papers.
- No X post was found for JetBrains step-rejection fine-tuning (mask harmful steps, keep them in context). Search hits were the blog, the paper, and a LinkedIn post.
- The Scale Labs write-up of OEC (switch distribution, train only on the expert span, mix with offline imitation, drop repetitive file reads) was not used. The only X wording recovered is the @vbingliu paragraph above, and it has no status id.
- DeepSWE and SkyRL training-time masks, group size, and reward definitions are in the linked blog and paper. They are not in the recovered post text, so they are omitted above. SkyRL tweet 4/n and DeepSWE tweets 4/n and 6/n are truncated or lack their own status ids.

## What do they mask (student prefix, tool observations, failed actions) and what do they supervise?

### Takeaway
Only a few posts say what is in the loss. PivotOPD supervises a hinted self-teacher target at the pivotal turn (reverse KL on the student’s own tokens) and the self-teacher’s recovery responses afterward (forward KL), and it does not say it masks tool observations. Li’s DAgger post supervises teacher actions with uniform weight and does not mention a token mask. rLLM keeps failed (zero-reward) rollouts in the update. A separate post about tool-integrated math RL, not a SWE agent, says execution output is masked and failed tool calls are not penalized if the final answer is correct. No recovered coding-agent post says it masks the student prefix, or that it masks failed actions while leaving them in context.

### Cited Findings
- Li: the thing supervised is the teacher action. Scoring function in the attached table is uniform, w(s, a) ≡ 1, for both the turn-level and trajectory-level variants. Context still comes from the mixture, so student-produced history is the state, but the label is the teacher’s. The post never says student tokens, tool observations, or failed actions are masked. — [2/n and table](https://x.com/changhaoli020/status/2054749066060345662)
- Liu / OEC: the post says the expert takes over mid-trajectory and the student is exposed to its own error states. It does not say whether the loss is on the expert span only, the whole trajectory, or tool outputs. — [@vbingliu, 1 May 2026, status id missing](https://x.com/vbingliu)
- PivotOPD: preventive loss is on the student’s own recorded response, rescored against the hinted frozen student (reverse KL). Recovery loss is on recovery responses sampled from the hinted self-teacher (forward KL). The figure adds those terms to an RL loss. Tool observations are not mentioned as masked or supervised. K is a sum limit on the figure and in the thread, not a SWE-specific number. — [Hatamizadeh thread and figure](https://x.com/ahatamiz1/status/2105504469668782579)
- rLLM: zero-reward rollouts are kept and used as “worse than average” against the batch mean. That is the opposite of dropping failures. No token mask is stated. — [rLLM thread](https://x.com/rllm_project/status/2085093133273182579)
- CoderForge: the keep rule is trajectory-level (patch passes tests), then SFT on the passing teacher trajectories. No token mask is stated. Failures (103K) are released but “for our SFT experiments, we keep only trajectories that pass tests.” — [Together AI](https://x.com/togethercompute/status/2026738061376368879)
- SWE-Gym self-improvement is named “rejection sampling fine-tuning,” which in context means learning from the model’s own interactions that are kept, but the thread does not say failed actions inside a kept trajectory are masked. — [Pan, 23 Dec 2024](https://x.com/jiayi_pirate/status/1871249417254343149)
- Adjacent, not a repository coding agent: Cameron Wolfe on tool-integrated RL for math. Execution output is masked out of the RL loss because the environment produced it; the loss is only on LLM-generated tokens. When code fails, the last line of the error is appended so the agent can revise. An ablation on ToRL 1.5B compared final-answer rewards (+1 / −1) with the same rewards plus a −0.5 penalty for non-executable code; the penalty did not improve math accuracy. The post’s conclusion is that a failed tool call is acceptable if the final answer is correct. — [Cameron Wolfe, 3 Dec 2026](https://x.com/cwolferesearch/status/2128546566302531897)

### Inferences
- Where these posts are explicit, supervision is either “teacher action at a mixed or student state” (Li, PivotOPD’s gold action) or “the student’s own tokens, scored by a test or a batch baseline” (rLLM, and the rejection-sampling posts). Masking tool observations is a common implementation claim in blogs and papers, but the only post here that states it is Wolfe’s math ToRL note.
- Nobody in the recovered coding-agent posts says they mask the student prefix and supervise only the expert continuation. That design is the one the OEC paper and Scale blog describe. It is not what @vbingliu’s post says.

### Gaps
- Step-rejection (mask the loss on harmful assistant steps, leave those steps in the context, supervise the productive steps, including on trajectories whose patch failed) was not found on X.
- DeepSWE’s blog claim that multi-turn GRPO masks environment observations, and that compact filtering drops max-context, timeout, and max-step trajectories from the loss, is not in the recovered tweets.
- SkyRL’s paper claim that overlong trajectories are masked from the gradient is not in the recovered tweets.
- Whether PivotOPD’s SWE run used K = 0 (preventive only) is not stated in the posts. The SWE line only reports the +3.2 point outcome.

## Do any posts give a schedule (switch turn, number of attempts, fraction of expert vs student tokens, rounds)?

### Takeaway
Schedules that do appear are attempt counts, a training-step budget, a review cadence of “every k turns” without a number, and a two-step outer loop. No recovered post gives a numeric switch turn, a beta decay, or a fraction of expert versus student tokens.

### Cited Findings
- Attempts per task, teacher rejection sampling: 8 trajectories for R2E-Gym and SWE-Rebench, 4 for SWE-Smith, then keep passes. — [Together AI, 25 Feb 2026](https://x.com/togethercompute/status/2026738061376368879)
- Training steps: DeepSWE, 200 steps, Pass@1 from 23 to 42.2%. Context schedule at test time: 16K → 128K, about 2 points beyond 32K. Rollouts at test time: “multiple” and best-of-n; the recovered tweet does not give N. — [DeepSWE 3/n](https://x.com/Agentica_/status/1940486020107206751), [6/n on the thread](https://x.com/Agentica_/status/1940478919532335538)
- Budget, not attempts per prompt: rLLM uses 32 rollouts per training step, one rollout per prompt, and says that matched GRPO’s group training under the same budget. — [rLLM thread](https://x.com/rllm_project/status/2085093133273182579)
- PivotOPD: “the next K turns” and, in the ALFWorld diagnostic, guiding the next 2 turns. Eight rollouts are the sample count that never hits a <1% recovery action. No SWE switch turn and no expert/student token fraction. — [Hatamizadeh thread](https://x.com/ahatamiz1/status/2105504469668782579)
- Self-HPO outer loop: repeat H-step (rewrite harness from failures) then P-step (RL). No round count in the post. Pass@k is reported for k = 1 through 8, which is an evaluation curve, not a training attempt cap. — [Wei thread](https://x.com/weizhepei/status/2112260175000461453)
- Advisor diagram: review at finish or every k turns. k is not a number. — [Pimpalkhute](https://x.com/varad0309/status/2113690902350987635)
- OEC: “mid-trajectory” only. No turn index, no mixture weight. — [@vbingliu, status id missing](https://x.com/vbingliu)
- Li: turn-level versus trajectory-level mixture, no beta schedule and no token fraction in the post or the attached table. — [2/n](https://x.com/changhaoli020/status/2054749066060345662)
- Sordoni: stopped environment generation after 1,500 tasks. Not a trajectory mixture schedule. — [Sordoni](https://x.com/murefil/status/2097432939524923745)
- SkyRL: 4.5K R2E-Gym instances. The rest of the recipe line was truncated, so any attempt count after that comma is unknown. — [Cao thread](https://x.com/shiyi_c98/status/1993855680986665280)
- Will Brown, 3 October 2026, does not give a schedule. He flags an open question for agentic midtraining: whether turn-level resampling is enough or whether environment replay is required. — [Will Brown](https://x.com/willcb/status/2106263168150618277)

### Inferences
- When posters quantify a schedule, they quantify attempts or steps (4 or 8 trajectories, 200 RL steps, 32 rollouts per step, K recovery turns, every k review turns), not an expert-token fraction.
- The expert-versus-student token mix that would tell you how to weight a DAgger buffer is not on X in these posts.

### Gaps
- No post states a switch turn such as “uniform over the first 30 turns,” a decaying beta, or a mix such as “961 expert-correction trajectories plus 2,000 offline demos.” Those figures exist in the OEC paper, repo, and Hugging Face config and were excluded.
- SWE-Gym’s paper schedule (30 high-temperature rollouts, two iterations, cap of 2 trajectories per instance, rank by length) is not in the December 2024 thread.
- DeepSWE training group size (the blog’s 8 passes) is not in the recovered tweets. The “multiple” best-of-n line is test-time selection.

## What measured outcome does the post state?

### Takeaway
The posts attach SWE-bench numbers to student-visited recipes in a range from a few points over a strong baseline (DAgger +3.6 to +3.9 over OPD, PivotOPD +3.2 on a 62.8 Nemotron student) up to large jumps when the comparison is a weak base model trained with RL or rejection sampling (DeepSWE 23 → 42.2, SkyRL 24.4 → 39.4, CoderForge 23.0 → 59.4, rLLM 43 → 59.2 on a Java migration benchmark). Self-HPO’s own decomposition says harness-only and policy-only each add about 3.5 points on Verified and the combination adds 8.5.

### Cited Findings
- DAgger, SWE-bench Verified: 4B 27.3%, 8B 29.8%; SWE-Gym-32B cited as 20.6%; +3.9 / +3.6 over matched OPD. Failure mix on unresolved trajectories: tool-use errors 3.8% → 0.0%, no-submission 47.9% → 2.1%, budget exhaustion 49.2% → 19.3%. — [Li thread, 14 May 2026](https://x.com/changhaoli020/status/2054745965429502330)
- OEC: 13–14% relative improvement over standard imitation learning on SWE-bench at 7B and 32B. No absolute resolve rates in the post. — [@vbingliu, 1 May 2026, status id missing](https://x.com/vbingliu)
- PivotOPD, SWE-bench Verified: 62.8 → 66.0 (+3.2) versus standard OPD +0.2, about a third of the gap to the teacher; the chart labels the teacher at 73.0. Separate non-SWE claims: ALFWorld recovery 8.3% / 20.3% / 72.7% (base / OPD / PivotOPD) on 72 replays; self-teacher +3.9% average on three non-SWE benchmarks; Yinghui summarizes +6% over 13 baselines on Qwen3-1.7B/8B and +3% on Nemotron-3.5. — [Hatamizadeh](https://x.com/ahatamiz1/status/2105504469668782579), [He](https://x.com/yinghui_he_/status/2105679722201895330)
- DeepSWE: Pass@1 23 → 42.2% in 200 steps; 59% with test-time scaling; context scaling adds about 2 points past 32K and the thread still calls the 42.2% number at the end of that context sweep. Chart: 42.2% and 59.0%. — [Agentica, 2 July 2025](https://x.com/Agentica_/status/1940478919532335538)
- SkyRL SA-SWE-32B: 24.4% → 39.4% Pass@1 on SWE-bench Verified, >2× lower cost, 1.55× rollout throughput. — [Cao, 27 Nov 2025](https://x.com/shiyi_c98/status/1993855680986665280)
- rLLM: +16.2 points, specified in the thread as MigrationBench success 43% → 59.2% for Qwen3-Coder-30B. Single-rollout training finished slightly ahead of GRPO at a fixed 32 rollouts per step. — [rLLM, 5 Aug 2026](https://x.com/rllm_project/status/2085093133273182579)
- Self-HPO: three-benchmark average 57.8% → 64.8%. Verified: 61.0 → 69.5 when both harness and policy are optimized; harness alone +3.5 (to 64.5); policy alone +3.4 (to 64.4). — [Wei, 19 Oct 2026](https://x.com/weizhepei/status/2112260175000461453)
- CoderForge, teacher SFT not student RL: 32B 23.0% → 59.4% pass@1 and 78.56% pass@16; 4B 43.0% pass@1; 155,144 of 258,134 trajectories kept. — [Together AI, 25 Feb 2026](https://x.com/togethercompute/status/2026738061376368879)
- SWE-Gym, 23 December 2024 (older): +14% absolute on Verified from <500 GPT-4o/Claude trajectories with 32B OpenHands; self-improvement 20% (32B) and 10% (7B) on Lite; with verifiers, 32% / 26% Verified / Lite. — [Pan](https://x.com/jiayi_pirate/status/1871249410128322856)
- Sordoni: no resolve rate. Stopped after 1,500 tasks; qualitative claim of generalization to TB2, SwePro, and PatchEval for a 4B model with no teacher-trajectory SFT. — [Sordoni](https://x.com/murefil/status/2097432939524923745)
- Pimpalkhute: no measured outcome in the recovered post. — [Pimpalkhute](https://x.com/varad0309/status/2113690902350987635)
- Wolfe ToRL (math, not SWE): adding a −0.5 penalty for non-executable code did not improve accuracy over +1/−1 final-answer rewards, on the 1.5B ablation the post describes. — [Wolfe](https://x.com/cwolferesearch/status/2128546566302531897)

### Inferences
- Posts that compare against a same-scaffold OPD or imitation baseline report small absolute gains (about 3–4 points, or 13–14% relative for OEC). Posts that compare against the untuned base, or that filter a much stronger teacher, report much larger jumps. Those are different claims and should not be read as the same effect size.
- 59.2 − 43 = 16.2, so the rLLM headline and the MigrationBench sentence match each other. 66.0 − 62.8 = 3.2 and 63.0 − 62.8 = 0.2, so PivotOPD’s prose and bar chart match. CoderForge’s 155K pass and 103K fail sum to 258K, matching 258,134 in the thread.

### Gaps
- OEC absolute SWE-bench scores (the paper’s 20.8% at 7B and 40.0% at 32B) are not in the recovered X post.
- No X outcome was found for a “shortest successful trajectory” filter, for step-rejection fine-tuning, or for SWE-smith’s 40.2% SWE-agent-LM-32B result. Those numbers are on papers, blogs, and dataset cards.
- Varad’s advisor loop and Li’s AggreVaTe-style row have no separate measured outcome in the posts. Li’s SWE-bench numbers are for “DAgger,” and the thread does not split DAgger-style versus AggreVaTe-style scores.
- Several thread tails were truncated by the X page (“Show more”) or returned without reply status ids: DeepSWE 4/n and 6/n, SkyRL 4/n, and the OEC post’s status id. Anything past those cut points is not reported.

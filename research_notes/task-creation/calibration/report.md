# Predicting task difficulty from the reference patch: calibration on public SWE-bench data

Date: 2026-12-09. Everything here comes from public data. No paid APIs or GPUs were used.

## Bottom line

- Patch features predict a task's IRT difficulty moderately well: held-out r = 0.47 (Spearman 0.45, 5-fold by task). That is about as good as SWE-bench's own human "time to fix" labels (Spearman 0.45 with b), but far from deterministic. After the features are accounted for, the true difficulty still varies with an SD of 2.55 logits.
- One feature carries most of the signal: **lines added (`added`)**. It reaches r = 0.44 alone. Next come `files` and `spread`, then `named`, which only helps once the others are in the model. `hunks`, `functions` and `deleted` are each predictive alone but add nothing once `added` and `files` are in.
- Because of that residual spread, fixed pass-probability cut-offs like easy ≥ 0.7 / hard ≤ 0.3 put almost **no** tasks in "easy" for a model that solves 20–50% of Verified. **Rank-based tiers work.** Take the easiest 15% / middle 70% / hardest 15% by predicted difficulty b̂. For those models the actual pass rates are then **58% / 40% / 10%**. The current hand-set `tier.py` rules give 56% / 40% / 20%.

## Data

| Source | Use |
|---|---|
| `SWE-bench/SWE-bench_Verified` (HF parquet, 500 tasks) | gold `patch` → features; `test_patch` → `named`; `difficulty` (human time estimate) used only as a reference |
| `SWE-bench/experiments`, `evaluation/verified/*` | 174 submissions: 134 from `results/results.json` (`resolved` list) and 40 mini-swe-agent runs from `per_instance_details.json`. Resolve rates span 0.4%–79% and include RAG baselines, 7B/13B/32B open models, gpt-5-nano, Devstral Small and Llama-4. One empty upload was dropped (gemini-3-pro-high, 0 resolved). A task that wasn't generated or wasn't resolved counts as a fail. |
| `nebius/SWE-rebench` (split `filtered`, 6,542 tasks) | Second check. It has **no per-task agent results**, only an LLM-assigned `difficulty_score` (0–3), so it serves as a weak external label. |

## Features (`patch_features.py`)

These re-implement `tier.py::features` from the diff text alone:

- **files**: code files changed. Docs are dropped with tier.py's `DOCS` regex, and the gold patches already exclude tests.
- **hunks** and **spread**: **exact**. Each -U3 hunk is split back into the -U0 hunks git would emit, i.e. the maximal runs of `+`/`-` lines. The edit script is the same at any context width. Old-file start and count are tracked the way git writes a -U0 header, so a pure insertion gets `start = line before it, count = 0`.
- **functions**: an **approximation** of git's default funcname. That is the nearest old-side line above the hunk that starts with `[A-Za-z_$]`. For each -U0 sub-hunk, the script first scans the context and `-` lines that precede it inside the -U3 hunk, nearest first. If none qualifies, it uses the -U3 hunk's own header. Names are then extracted with tier.py's `_NAME` regex.
- **named**: tier.py greps the full test files at the reference commit. Here only `test_patch` is available, so the script greps the test-diff text instead. This undercounts tasks where the name appears only in an unchanged part of the test file.
- **added** / **deleted**: the number of `+` / `-` lines in code files.

**Validation against real git:** on 213 non-merge commits of this repo, the patch-text features were compared with `git diff -U0` run through tier.py's logic (`validate_vs_git.py <repo>`):

| files | hunks | spread | functions |
|---|---|---|---|
| 100% | 100% | 100% | 99.1% |

The two function misses were off by one name on commits with 11+ functions.

Verified feature medians: 1 file, 2 hunks, spread 2, 1 function, named 40%, 4 lines added, 2 deleted.

## IRT fit (`fit.py`)

- **Model:** Rasch/1PL with P(solve) = σ(θ_s − b_t). It is a penalized joint MLE with N(0, 3²) priors, which keeps tasks solved by everyone or no one finite.
- **Scale:** centered so the mean task b is 0.
- **Spread:** b has SD 2.94; θ runs from −7.5 to 2.8.
- **Fit:** in-sample cell AUC 0.94.

### Regression of b on features (shipped model)

OLS with HC1-robust standard errors. `named` is used raw (0/1); every other feature is `log1p`.

| term | coef | robust SE | t | standardized |
|---|---|---|---|---|
| intercept | −3.561 | 0.548 | −6.5 | |
| log1p(files) | **+2.292** | 0.837 | 2.7 | 0.18 |
| log1p(spread) | **+0.125** | 0.061 | 2.0 | 0.10 |
| named (0/1) | **−0.794** | 0.239 | −3.3 | −0.13 |
| log1p(added) | **+0.996** | 0.163 | 6.1 | 0.33 |

In-sample R² is 0.25 and the residual SD of b is 2.55.

The full 7-feature fit is in `coefficients_all7.csv`. In it, `hunks`, `functions` and `deleted` come out with near-zero or negative coefficients, which is a sign of collinearity with `added` and `files`. Its held-out accuracy is no better (r 0.468 vs 0.471), so I shipped the 4-feature model.

As a cross-check, a binomial GLM on pooled solve counts gives the same signs (`extra.json`).

### Held-out results (5-fold by task, `cv_results.csv`)

"within-sub AUC" asks how well b̂ ranks the tasks a given submission solves, averaged over the 174 submissions.

| predictor of b | Pearson | Spearman | cell AUC σ(θ−b̂) | within-sub AUC |
|---|---|---|---|---|
| θ only (constant b̂) | — | — | 0.713 | 0.50 |
| **shipped 4 features** | **0.471** | **0.452** | **0.782** | **0.690** |
| all 7 features | 0.468 | 0.444 | 0.781 | 0.686 |
| only added | 0.439 | 0.404 | 0.771 | 0.673 |
| only hunks | 0.369 | 0.338 | 0.759 | 0.641 |
| only spread / files / functions | 0.31 / 0.31 / 0.30 | | | 0.62 / 0.59 / 0.62 |
| scale only (added + deleted) | 0.435 | 0.401 | 0.771 | 0.672 |
| fragmentation only (files, hunks, spread, functions) | 0.381 | 0.359 | 0.767 | 0.653 |
| tier.py rules (−1/0/1) | 0.340 | 0.348 | 0.748 | 0.625 |
| human "time to fix" label (reference) | 0.457 | 0.447 | 0.762 | 0.667 |

Some ceiling checks, not shipped:
- Gradient boosting on all 7 features: r 0.50.
- Adding repo dummies: r 0.49.

The linear model is therefore near what these features can do.

### Comparison with arXiv 2608.18280

The claim, as quoted in tier.py, is that fragmentation and scale dominate, with patch features reaching AUC 0.86 against 0.60 for issue-text features. I did not re-read the paper.

- **Direction: confirmed.** The only features that matter are scale (`added`) and fragmentation (`files`, `spread`; `hunks` alone is also strong). Taken separately, scale beats fragmentation here: 0.435 vs 0.381.
- **AUC: not comparable.** Ours is lower. Their 0.86 is over 45,769 tasks with what is probably a different target or label construction. Our within-submission AUC of 0.69 on 500 Verified tasks measures something stricter, and Verified has a narrow range of patch sizes.

### Second checks

- **SWE-rebench (6,542 tasks):** b̂ from the Verified weights has Spearman 0.455 with Nebius's LLM difficulty score. Mean b̂ by score is 0.12 / 1.08 / 2.44 / 2.94 for scores 0 / 1 / 2 / 3, so it rises monotonically. The weights carry over to ~3k other Python repos in the same direction.
- **Verified human labels:** b correlates with the human "time to fix" label at Spearman 0.45. The static patch features match that human signal.

## Applying it (`weights.json`)

**Predicted difficulty:**

```
b̂ = −3.561 + 2.292·log1p(files) + 0.125·log1p(spread) − 0.794·named + 0.996·log1p(added)
```

**Predicted pass probability:**

```
p = σ(κ·(θ − b̂)),  κ = 0.530
```

κ = 1/√(1 + π·σ²/8) with σ = 2.55. It averages over the residual difficulty that the features miss. It is **needed**: with κ, the predicted pass is well calibrated (`calibration_mid_submissions.csv`; for example, predicted 0.25 → actual 0.27, predicted 0.45 → actual 0.50). Without it, the point estimate is badly overconfident (predicted 0.04 → actual 0.14, predicted 0.74 → actual 0.69).

**θ for our model.** Read θ off a submission with a similar Verified resolve rate, or better, fit θ from 30+ of our own pass/fail results with b̂ fixed. Example submissions:

| submission (model) | Verified resolve | θ |
|---|---|---|
| RAG SWE-Llama 7B | 1.4% | −6.45 |
| mini-swe-agent Qwen2.5-Coder-32B | 9.0% | −4.28 |
| Lingma SWE-GPT 7B (v0925) | 18.2% | −3.11 |
| mini-swe-agent Llama-4-Maverick | 21.0% | −2.83 |
| Agentless MCTS-Refine-7B | 23.2% | −2.62 |
| mini-swe-agent gpt-oss-120b | 26.0% | −2.36 |
| SWE-Fixer Qwen2.5 7B+72B | 30.2% | −1.99 |
| mini-swe-agent gpt-5-nano | 34.8% | −1.61 |
| SWE-agent Devstral Small 2507 | 38.0% | −1.35 |
| SWE-agent-LM-32B | 40.2% | −1.17 |
| Frogmini-14B | 45.0% | −0.78 |
| OpenHands Devstral Small 2505 | 46.8% | −0.64 |
| OpenHands Qwen3-Coder-30B-A3B | 51.6% | −0.24 |
| mini-swe-agent Claude 4.5 Opus (high) | 76.8% | +2.41 |

The full list is in `submission_abilities.csv`. θ quantiles across submissions: 10% −2.39, 25% −1.06, median 0.18, 75% 1.57, 90% 2.10.

## Tier cut-offs

**Fixed predicted-pass cut-offs** (`cutoff_tiers_20_50.csv`). Each cell gives the share of Verified tasks in the tier and, in parentheses, the actual pass rate on those tasks. Averages over submissions in each resolve band; easy / medium / hard:

| cut-offs | 20–30% resolvers (12) | 30–40% (14) | 40–50% (30) |
|---|---|---|---|
| easy ≥0.7, hard ≤0.3 | 0% / 32% (0.38) / 68% (0.19) | 0% / 60% (0.45) / 40% (0.20) | 0.6% / 75% (0.53) / 25% (0.18) |
| easy ≥0.6, hard ≤0.25 | 0% / 47% / 53% (0.16) | 1% / 69% / 29% (0.15) | 10% (0.70) / 73% (0.48) / 17% (0.14) |
| easy ≥0.5, hard ≤0.15 | 0% / 76% (0.30) / 24% (0.07) | 11% (0.61) / 77% (0.37) / 12% (0.07) | 33% (0.60) / 60% (0.40) / 7% (0.06) |

A model at 20–50% never gets a feature-predicted pass of ≥ 0.7. The features cannot confidently call a task easy for a weak model, because the residual SD is about as wide as the whole θ range of these models. Absolute cut-offs therefore either leave the easy tier empty or have to shift with θ.

**Recommended: rank tiers.** Within the mined pool, call the 15% of tasks with the lowest b̂ "easy" and the 15% with the highest "hard". On Verified those quantiles are b̂ ≤ −1.30 and b̂ ≥ +1.40; both are in `weights.json` under `rank_tier_bhat_cutoffs`. This matches tier.py's 15/70/15 `MIX`.

For the 56 submissions resolving 20–50% (`rank_tiers_mid_submissions.csv`), the mean actual pass rate per tier is:

| tier | mean actual pass | IQR |
|---|---|---|
| easy | 0.58 | 0.49–0.68 |
| medium | 0.40 | |
| hard | 0.10 | 0.07–0.13 |

The current tier.py rules put 88 / 303 / 109 tasks in easy / medium / hard and give 0.56 / 0.40 / 0.20. The rank tiers separate the hard tier more sharply: 0.10 vs 0.20.

## Caveats

- **Mostly Python, mostly Django.** Verified is 500 tasks from 12 Python repos, and 46% are Django. Repo identity shifts b noticeably (sklearn mean −1.7, pylint +2.5), but we can't use it for new repos. The SWE-rebench check suggests the direction holds more broadly; it does not check calibration.
- **Narrow patch-size range.** Verified was filtered toward small, well-specified fixes. Extrapolating to mined tasks with 100+ added lines relies on the log1p linearity.
- **Scaffolds are mixed in.** A submission's θ is model plus scaffold. Our 4B model on our own harness needs its own θ. Fitting it from a few dozen of our own runs with b̂ fixed is the reliable route; the resolve-rate lookup is only a first guess.
- **"named" is approximate** (test-diff text only, see Features). Its effect may be underestimated.
- **Joint-MLE IRT is a choice.** A marginal/Bayesian fit would shrink extreme b values somewhat. It would not change the feature ranking.
- **No per-task results on SWE-rebench.** Only the LLM difficulty label was available, so it is a directional check, not a validation of pass rates.
- **Not confirmed on our models.** All of this is on public SWE-bench submissions. Nothing here has been confirmed on Qwen3.5-4B or on our mined tasks.

## Files (all in this folder)

- **Scripts:**
  - `patch_features.py`: the features, computed from diff text
  - `fit.py`: IRT, regression and cross-validation; writes everything else
  - `cutoffs.py`: the tier-cut-off tables
  - `validate_vs_git.py`: checks the parser against real `git diff -U0`
- **`weights.json`:** coefficients, transforms, feature definitions, κ, held-out metrics, rank cut-offs, θ list, SWE-rebench check
- **Tables:** `coefficients.csv`, `coefficients_all7.csv`, `cv_results.csv`, `calibration_mid_submissions.csv`, `cutoff_tiers_20_50.csv`, `rank_tiers_mid_submissions.csv`, `tiers_mid_submissions.csv`, `submission_abilities.csv`, `task_features_difficulty.csv` (per-task features, b, held-out b̂, tier.py tier), `extra.json` (GLM cross-check and tier.py-rule pass rates)
- **To reproduce:**
  1. Download the Verified and SWE-rebench parquet files from the HF datasets-server.
  2. Fetch `evaluation/verified/<sub>/results/results.json`, or `per_instance_details.json`, plus `metadata.yaml` from raw.githubusercontent for every directory listed by the GitHub contents API. Save them as `<sub>.results.json` / `<sub>.pid.json` / `<sub>.metadata.yaml`.
  3. Run `python -I fit.py verified.parquet exp_dir out_dir rebench.parquet`.
  4. Run `python -I cutoffs.py out_dir verified.parquet exp_dir`.

  Dependencies: numpy, scipy, pandas, pyarrow, scikit-learn.

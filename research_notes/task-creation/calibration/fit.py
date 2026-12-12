"""Fit Rasch IRT on SWE-bench Verified submissions, regress task difficulty on patch features.

usage: python -I fit.py <verified.parquet> <experiments_dir> <out_dir> [rebench.parquet]
experiments_dir holds <submission>.results.json (resolved list) or <submission>.pid.json
(per_instance_details: {iid: {resolved: bool}}) and <submission>.metadata.yaml, fetched from
github.com/SWE-bench/experiments evaluation/verified/<submission>/.
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import patch_features as pf  # noqa: E402

VER, EXP, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
REB = sys.argv[4] if len(sys.argv) > 4 else None
rng = np.random.default_rng(0)

# ---------- tasks + features
d = pd.read_parquet(VER)
feat = pd.DataFrame([pf.features(r.patch, r.test_patch) for r in d.itertuples()], index=d.instance_id)
feat["repo"] = d.repo.values
feat["human_difficulty"] = d.difficulty.values
tasks = list(d.instance_id)
tix = {t: i for i, t in enumerate(tasks)}

# ---------- response matrix
subs, rows = [], []
for f in sorted(glob.glob(os.path.join(EXP, "*.results.json")) + glob.glob(os.path.join(EXP, "*.pid.json"))):
    name = re.sub(r"\.(results|pid)\.json$", "", os.path.basename(f))
    j = json.load(open(f))
    y = np.zeros(len(tasks))
    if f.endswith(".results.json"):
        for t in j.get("resolved", []):
            if t in tix:
                y[tix[t]] = 1
    else:
        for t, v in j.items():
            if t in tix and v.get("resolved"):
                y[tix[t]] = 1
    meta = {}
    mf = os.path.join(EXP, name + ".metadata.yaml")
    if os.path.exists(mf):
        txt = open(mf).read()
        for k in ("name", "model_display", "os_model"):
            m = re.search(rf"^\s*{k}:\s*(.+)$", txt, re.M)
            meta[k] = m.group(1).strip().strip("'\"") if m else None
    if y.sum() == 0:
        print("skip (no resolved instances, broken/incomplete upload):", name)
        continue
    subs.append({"submission": name, **meta, "resolve_rate": y.mean()})
    rows.append(y)
Y = np.array(rows)  # S x T, unresolved / not generated = 0
S, T = Y.shape
print(f"{S} submissions x {T} tasks; mean resolve {Y.mean():.3f}")


# ---------- Rasch (penalized joint MLE; N(0, 3^2) priors so all-solved / never-solved tasks stay finite)
def nll(p):
    th, b = p[:S], p[S:]
    z = th[:, None] - b[None, :]
    pr = expit(z)
    ll = (Y * np.log(pr + 1e-12) + (1 - Y) * np.log(1 - pr + 1e-12)).sum()
    reg = (th ** 2).sum() / 18 + (b ** 2).sum() / 18
    g = Y - pr
    return -ll + reg, -np.concatenate([g.sum(1) - th / 9, -g.sum(0) - b / 9])


res = minimize(nll, np.zeros(S + T), jac=True, method="L-BFGS-B")
theta, b = res.x[:S], res.x[S:]
shift = b.mean()  # report on a scale where mean task difficulty = 0
theta, b = theta - shift, b - shift
subs = pd.DataFrame(subs)
subs["theta"] = theta
feat["b"] = b
feat["solve_rate"] = Y.mean(0)
fitted = expit(theta[:, None] - b[None, :])
print("IRT fit AUC (in-sample, cells):", round(roc_auc_score(Y.ravel(), fitted.ravel()), 4))

# ---------- regression of b on features
FEATS = ["files", "hunks", "spread", "functions", "named", "added", "deleted"]
LOG = ["files", "hunks", "spread", "functions", "added", "deleted"]


def design(df, cols):
    X = np.column_stack([np.log1p(df[c].values) if c in LOG else df[c].values.astype(float) for c in cols])
    return X


def ols(X, y):
    Xc = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    r = y - Xc @ beta
    s2 = r @ r / (len(y) - Xc.shape[1])
    cov = s2 * np.linalg.inv(Xc.T @ Xc)
    # HC1 robust SE as well
    meat = (Xc * r[:, None] ** 2).T @ Xc
    bread = np.linalg.inv(Xc.T @ Xc)
    hc = bread @ meat @ bread * len(y) / (len(y) - Xc.shape[1])
    return beta, np.sqrt(np.diag(cov)), np.sqrt(np.diag(hc)), np.sqrt(s2)


folds = rng.permutation(T) % 5


def cv(cols, rule=None):
    """5-fold by task. Returns corr(b, b_hat), Spearman, and cell AUC of sigma(theta - b_hat)."""
    bh = np.zeros(T)
    for k in range(5):
        tr, te = folds != k, folds == k
        if rule is not None:
            bh[te] = rule[te]
            continue
        if not cols:
            bh[te] = b[tr].mean()
            continue
        beta, *_ = ols(design(feat[tr], cols), b[tr])
        bh[te] = np.column_stack([np.ones(te.sum()), design(feat[te], cols)]) @ beta
    pr = expit(theta[:, None] - bh[None, :])
    # within-submission AUC: does b_hat rank which tasks a given submission solves?
    per = [roc_auc_score(Y[s], -bh) for s in range(S) if 0 < Y[s].sum() < T]
    return {
        "pearson_b": float(np.corrcoef(b, bh)[0, 1]) if bh.std() > 0 else 0.0,
        "spearman_b": float(pd.Series(b).corr(pd.Series(bh), method="spearman")) if bh.std() > 0 else 0.0,
        "cell_auc": float(roc_auc_score(Y.ravel(), pr.ravel())),
        "within_sub_auc_mean": float(np.mean(per)),
        "rmse_b": float(np.sqrt(((b - bh) ** 2).mean())),
    }, bh


out = {}
beta, se, se_hc, sig = ols(design(feat, FEATS), b)
full_coef = pd.DataFrame({"coef": beta, "se": se, "se_robust": se_hc}, index=["intercept"] + FEATS)
MODEL = ["files", "spread", "named", "added"]  # shipped model: same held-out accuracy, no collinear sign flips
FEATS_ALL, FEATS = FEATS, MODEL
beta, se, se_hc, sig = ols(design(feat, FEATS), b)
coef = pd.DataFrame({"coef": beta, "se": se, "se_robust": se_hc}, index=["intercept"] + FEATS)
coef["t"] = coef.coef / coef.se_robust
Xs = design(feat, FEATS)
coef["std_coef"] = np.concatenate([[np.nan], beta[1:] * Xs.std(0) / b.std()])
r2 = 1 - sig ** 2 * (T - len(beta)) / ((b - b.mean()) ** 2).sum()
print(coef.round(3)); print("R2", round(r2, 3), "resid sd", round(sig, 3))

cvres = {}
cvres["theta_only (b_hat = mean)"], _ = cv([])
cvres["shipped 4 (files, spread, named, added)"], bh_all = cv(MODEL)
cvres["all 7 features"], _ = cv(FEATS_ALL)
for c in FEATS_ALL:
    cvres[f"only {c}"], _ = cv([c])
for c in FEATS_ALL:
    cvres[f"drop {c} (from 7)"], _ = cv([x for x in FEATS_ALL if x != c])
cvres["scale only (added, deleted)"], _ = cv(["added", "deleted"])
cvres["fragmentation only (files, hunks, spread, functions)"], _ = cv(["files", "hunks", "spread", "functions"])
tiers = feat.apply(lambda r: pf.tier(r), axis=1)
tier_b = tiers.map({"easy": -1.0, "medium": 0.0, "hard": 1.0}).values
cvres["tier.py rules (easy/medium/hard as -1/0/1)"], _ = cv(None, rule=tier_b)
hum = feat.human_difficulty.map({"<15 min fix": 0, "15 min - 1 hour": 1, "1-4 hours": 2, ">4 hours": 3}).values.astype(float)
cvres["human time estimate (reference, not available to miner)"], _ = cv(None, rule=hum)
cvres = pd.DataFrame(cvres).T
print(cvres.round(3))

# logistic on solve-rate (binomial GLM on pooled counts) as a check of the linear-on-b fit
X1 = np.column_stack([np.ones(T), design(feat, MODEL)])
k_s, n_s = Y.sum(0), S


def glm(w):
    z = X1 @ w
    p = expit(z)
    return -(k_s * np.log(p + 1e-12) + (n_s - k_s) * np.log(1 - p + 1e-12)).sum(), -(X1.T @ (k_s - n_s * p))


w = minimize(glm, np.zeros(X1.shape[1]), jac=True, method="BFGS").x
glm_tab = pd.Series(w, index=["intercept"] + MODEL)

# ---------- tiers under suggested cut-offs, for submissions in the 20-50% range
sig_r = sig  # residual sd of b around b_hat
kappa = 1 / np.sqrt(1 + np.pi * sig_r ** 2 / 8)  # probit-style correction: E[sigma(theta-b_hat-e)]
EASY, HARD = 0.7, 0.3
tierrows = []
mid = subs[(subs.resolve_rate >= 0.18) & (subs.resolve_rate <= 0.52)].sort_values("resolve_rate")
for s in mid.itertuples():
    p = expit((s.theta - bh_all) * kappa)  # held-out b_hat
    ty = np.where(p >= EASY, "easy", np.where(p <= HARD, "hard", "medium"))
    row = {"submission": s.submission, "model": s.model_display, "resolve_rate": round(s.resolve_rate, 3),
           "theta": round(s.theta, 2)}
    for t in ("easy", "medium", "hard"):
        m = ty == t
        row[f"{t}_frac"] = round(m.mean(), 3)
        row[f"{t}_actual_pass"] = round(Y[subs.index.get_loc(s.Index)][m].mean(), 3) if m.any() else None
    tierrows.append(row)
tierdf = pd.DataFrame(tierrows)

# calibration over mid submissions (held-out b_hat): predicted p decile vs actual
cal = []
for s_ in mid.itertuples():
    y = Y[subs.index.get_loc(s_.Index)]
    for k1, k in (("kappa", kappa), ("point", 1.0)):
        cal.append(pd.DataFrame({"which": k1, "p": expit((s_.theta - bh_all) * k), "y": y}))
cal = pd.concat(cal)
cal["bin"] = pd.cut(cal.p, [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0])
caltab = cal.groupby(["which", "bin"], observed=True).agg(n=("y", "size"), mean_pred=("p", "mean"), actual=("y", "mean")).round(3)
print(caltab)

# rank tiers: easiest 15% / middle 70% / hardest 15% by held-out b_hat
q15, q85 = np.quantile(bh_all, [0.15, 0.85])
rt = np.where(bh_all <= q15, "easy", np.where(bh_all >= q85, "hard", "medium"))
rank_rows = []
for s_ in mid.itertuples():
    y = Y[subs.index.get_loc(s_.Index)]
    rank_rows.append({"submission": s_.submission, "resolve_rate": round(s_.resolve_rate, 3),
                      **{f"{t}_actual_pass": round(y[rt == t].mean(), 3) for t in ("easy", "medium", "hard")}})
rankdf = pd.DataFrame(rank_rows)
print(rankdf.describe().round(3))
print(tierdf.to_string())

# tier.py rules vs actual pass for same submissions
tp = []
for s in mid.itertuples():
    y = Y[subs.index.get_loc(s.Index)]
    tp.append({"submission": s.submission, **{t: round(y[tiers.values == t].mean(), 3) for t in ("easy", "medium", "hard")}})
tier_rule_df = pd.DataFrame(tp)
tier_counts = tiers.value_counts().to_dict()

# ---------- SWE-rebench second check: does b_hat track the LLM difficulty label?
reb = None
if REB:
    r = pd.read_parquet(REB)
    rf = pd.DataFrame([pf.features(x.patch, x.test_patch) for x in r.itertuples()])
    rb = np.column_stack([np.ones(len(rf)), design(rf, FEATS)]) @ beta
    lab = r.meta.map(lambda m: (m.get("llm_score") or {}).get("difficulty_score") if isinstance(m, dict) else None)
    ok = lab.notna().values
    reb = {
        "n": int(ok.sum()),
        "spearman_bhat_vs_llm_difficulty": float(pd.Series(rb[ok]).corr(pd.Series(lab[ok].astype(float).values), method="spearman")),
        "mean_bhat_by_llm_difficulty": {str(int(k)): round(float(v), 3) for k, v in pd.Series(rb[ok]).groupby(lab[ok].astype(int).values).mean().items()},
        "count_by_llm_difficulty": {str(int(k)): int(v) for k, v in lab[ok].astype(int).value_counts().sort_index().items()},
        "verified_spearman_b_vs_human_time": float(pd.Series(b).corr(pd.Series(hum), method="spearman")),
    }
    print(reb)

# ---------- outputs
os.makedirs(OUT, exist_ok=True)
coef.to_csv(os.path.join(OUT, "coefficients.csv"))
full_coef.to_csv(os.path.join(OUT, "coefficients_all7.csv"))
caltab.to_csv(os.path.join(OUT, "calibration_mid_submissions.csv"))
rankdf.to_csv(os.path.join(OUT, "rank_tiers_mid_submissions.csv"), index=False)
cvres.to_csv(os.path.join(OUT, "cv_results.csv"))
tierdf.to_csv(os.path.join(OUT, "tiers_mid_submissions.csv"), index=False)
subs.sort_values("theta").to_csv(os.path.join(OUT, "submission_abilities.csv"), index=False)
feat.assign(b_hat_heldout=bh_all, tier_rule=tiers.values).to_csv(os.path.join(OUT, "task_features_difficulty.csv"))

small = subs.sort_values("theta")
weights = {
    "description": "Predicted Rasch difficulty of a task from its reference patch. b_hat = intercept + sum(coef[f] * x[f]); "
                   "x[f] = log1p(raw) for count features, raw 0/1 for named. Pass probability for a model with "
                   "ability theta: p = sigmoid(kappa * (theta - b_hat)); kappa folds in the residual spread of true "
                   "difficulty around b_hat (use kappa=1 to get the point estimate instead).",
    "fit_on": f"SWE-bench Verified, {T} tasks x {S} public submissions (SWE-bench/experiments), Rasch penalized JML, "
              "scale centered so mean task b = 0",
    "intercept": float(beta[0]),
    "coef": {f: float(c) for f, c in zip(FEATS, beta[1:])},
    "se_robust": {f: float(c) for f, c in zip(FEATS, se_hc[1:])},
    "transform": {f: ("log1p" if f in LOG else "identity") for f in FEATS},
    "residual_sd_b": float(sig_r),
    "kappa": float(kappa),
    "full_7_feature_model": {"intercept": float(full_coef.coef.iloc[0]), "coef": full_coef.coef.iloc[1:].to_dict()},
    "features": {
        "files": "code files changed (tests and docs excluded; docs = tier.py DOCS regex)",
        "hunks": "number of git diff -U0 hunks in those files (deleted files contribute none)",
        "spread": "max over files of (start of hunk - (start+count) of previous hunk) in old-file lines, -U0 header numbers; 0 if <2 hunks in every file",
        "functions": "distinct names extracted by tier.py _NAME from -U0 hunk headers (git default funcname); at least 1 if any hunk",
        "named": "1 if any of those names appears as a whole word in the tests (fit used test_patch text, tier.py uses full test files)",
        "added": "'+' lines in code files",
        "deleted": "'-' lines in code files",
    },
    "holdout_5fold": cvres.loc["shipped 4 (files, spread, named, added)"].to_dict(),
    "rank_tier_bhat_cutoffs": {"easy_if_bhat_le": float(q15), "hard_if_bhat_ge": float(q85),
                               "note": "15%/85% quantiles of held-out b_hat on Verified"},
    "holdout_baseline_theta_only": cvres.loc["theta_only (b_hat = mean)"].to_dict(),
    "tier_cutoffs": {"easy": f"p >= {EASY}", "hard": f"p <= {HARD}", "medium": "otherwise"},
    "theta_distribution": {
        "quantiles": {str(q): float(np.quantile(theta, q)) for q in (0, 0.1, 0.25, 0.5, 0.75, 0.9, 1)},
        "map_resolve_rate_to_theta_note": "theta of a model = theta of the submission with a similar Verified resolve rate; "
                                          "or fit theta from >=30 own pass/fail results with b fixed",
        "examples": [
            {"submission": r.submission, "model": r.model_display, "resolve_rate": round(r.resolve_rate, 3), "theta": round(r.theta, 3)}
            for r in small.itertuples()
        ],
    },
    "swe_rebench_check": reb,
}
json.dump(weights, open(os.path.join(OUT, "weights.json"), "w"), indent=1)
json.dump({"glm_logit_solve_rate_4feat": glm_tab.to_dict(), "r2_b": float(r2), "irt_converged": bool(res.success),
           "tier_rule_counts": {k: int(v) for k, v in tier_counts.items()},
           "tier_rule_actual_pass_mid_subs": tier_rule_df.to_dict("records")},
          open(os.path.join(OUT, "extra.json"), "w"), indent=1)

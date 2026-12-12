"""Tier shares and actual pass rates under several predicted-pass cut-offs, for submissions resolving 20-50%.
usage: python -I cutoffs.py <calibration_dir> <verified.parquet> <experiments_dir>"""
import json, os, sys, glob, re
import numpy as np, pandas as pd
from scipy.special import expit
C, VER, EXP = sys.argv[1:4]
w = json.load(open(os.path.join(C, "weights.json")))
f = pd.read_csv(os.path.join(C, "task_features_difficulty.csv"), index_col=0)
subs = pd.read_csv(os.path.join(C, "submission_abilities.csv"))
bh = f.b_hat_heldout.values
tasks = list(f.index)
def y_of(name):
    y = np.zeros(len(tasks)); ix = {t: i for i, t in enumerate(tasks)}
    p = os.path.join(EXP, name + ".results.json")
    if os.path.exists(p):
        for t in json.load(open(p)).get("resolved", []):
            if t in ix: y[ix[t]] = 1
    else:
        for t, v in json.load(open(os.path.join(EXP, name + ".pid.json"))).items():
            if t in ix and v.get("resolved"): y[ix[t]] = 1
    return y
mid = subs[(subs.resolve_rate >= 0.2) & (subs.resolve_rate <= 0.5)]
rows = []
for easy, hard in [(0.7, 0.3), (0.6, 0.25), (0.55, 0.2), (0.5, 0.15)]:
    for band, g in [("0.20-0.30", mid[mid.resolve_rate < .3]), ("0.30-0.40", mid[(mid.resolve_rate >= .3) & (mid.resolve_rate < .4)]), ("0.40-0.50", mid[mid.resolve_rate >= .4])]:
        acc = {k: [] for k in ["easy_frac", "medium_frac", "hard_frac", "easy_pass", "medium_pass", "hard_pass"]}
        for s in g.itertuples():
            p = expit(w["kappa"] * (s.theta - bh)); y = y_of(s.submission)
            t = np.where(p >= easy, "easy", np.where(p <= hard, "hard", "medium"))
            for k in ("easy", "medium", "hard"):
                acc[k + "_frac"].append((t == k).mean())
                if (t == k).any(): acc[k + "_pass"].append(y[t == k].mean())
        rows.append({"cutoffs(easy>=,hard<=)": f"{easy},{hard}", "resolve_band": band, "n_subs": len(g),
                     **{k: (round(float(np.mean(v)), 3) if v else None) for k, v in acc.items()}})
df = pd.DataFrame(rows); print(df.to_string(index=False)); df.to_csv(os.path.join(C, "cutoff_tiers_20_50.csv"), index=False)

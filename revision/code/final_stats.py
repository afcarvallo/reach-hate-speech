"""Final statistics of the revision on the revision-configuration predictions ($RX/preds_rev, 4,096 tokens, 3 epochs,
seeds 42/43/44). Replaces the November-prediction numbers of audit.py A7 in the paper.

  S1 paired bootstrap (10,000 resamples over test items) and exact McNemar, REACH (T+G+J) vs text-only and vs the
     logistic-regression verdict classifier; seed 42 as in audit.py, plus the per-seed range of the macro-F1 gain
  S2 per-class F1: mean and s.d. over the three seeds, bootstrap 95% CI on seed 42; same for the class-weighted model
  S3 masking (PLEAD and DH): share of abusive predictions that change when the selected / a random other rationale
     is masked
Writes $RX/audit/final_stats.json and prints a summary. Runs on CPU (slurm cpu-only or the login node is not allowed:
use sbatch).
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from reach_prompts import INTENTS, LABELS  # noqa: E402

RX = os.environ.get("RX", "${RX}")
G = os.path.join(RX, "data", "gpt4o")
P = os.path.join(RX, "preds_rev")
OUT = os.path.join(RX, "audit")
RNG = np.random.default_rng(0)
B = 10_000
SEEDS = (42, 43, 44)
TEST = {"dh": "DH_test_meta_cot_one_shot_full", "plead": "PLEAD_Test_meta_cot_one_shot_full"}
FILES = {("dh", "train"): "DH/DH_Train_meta_cot_one_shot_full.csv", ("dh", "test"): "DH/DH_test_meta_cot_one_shot_full.csv",
         ("plead", "train"): "PLEAD/PLEAD_Train_meta_cot_one_shot_full.csv",
         ("plead", "test"): "PLEAD/PLEAD_Test_meta_cot_one_shot_full.csv"}


def load(ds, split):
    d = pd.read_csv(os.path.join(G, FILES[(ds, split)]))
    d["type"] = d["type"].astype(str).str.strip().str.lower()
    d = d[d["type"].isin(LABELS)].reset_index(drop=True)
    for i in INTENTS:
        d[f"v_{i}"] = d[f"pred_{i}"].astype(str).str.lower().isin(["true", "yes", "1"]).astype(int)
        d[f"c_{i}"] = pd.to_numeric(d[f"confidence_{i}"], errors="coerce").fillna(0.5)
    return d


def pred(ds, name, seed, inp):
    f = os.path.join(P, ds, f"{name}_s{seed}__{inp}__{TEST[ds]}.csv")
    return pd.read_csv(f)


mf1 = lambda y, p: f1_score(y, p, average="macro", zero_division=0)  # noqa: E731


def boot(y, a, b, fn):
    idx = RNG.integers(0, len(y), size=(B, len(y)))
    d = np.array([fn(y[k], a[k]) - fn(y[k], b[k]) for k in idx])
    return round(fn(y, a) - fn(y, b), 3), round(np.percentile(d, 2.5), 3), round(np.percentile(d, 97.5), 3)


def mcnemar(y, a, b):
    w, l = int(((a == y) & (b != y)).sum()), int(((a != y) & (b == y)).sum())
    return w, l, float(binomtest(w, w + l, 0.5).pvalue)


R: dict = {}
FE = [f"v_{i}" for i in INTENTS] + [f"c_{i}" for i in INTENTS]
for ds in ("dh", "plead"):
    tr, te = load(ds, "train"), load(ds, "test")
    y = te["type"].values
    reach = {s: pred(ds, "abl_tgj", s, "tgj") for s in SEEDS}
    text = {s: pred(ds, "abl_t", s, "t") for s in SEEDS}
    for s in SEEDS:
        assert (reach[s]["text"].astype(str).values == te["text"].astype(str).values).all(), (ds, s)
        assert (reach[s]["type"].astype(str).str.lower().values == y).all()
    # S1
    sig = lambda d: np.hstack([d[FE].values, (2 * d[FE[:5]].values - 1) * d[FE[5:]].values])  # noqa: E731
    lr = LogisticRegression(max_iter=5000, C=1.0).fit(sig(tr), tr["type"]).predict(sig(te))
    a = reach[42]["pred"].values
    r = {}
    for name, b in (("text_only", text[42]["pred"].values), ("verdict_logreg", lr)):
        d, lo, hi = boot(y, a, b, mf1)
        w, l, p = mcnemar(y, a, b)
        r[name] = {"macro_f1_gain": d, "ci95": [lo, hi], "mcnemar_wins_losses": [w, l], "mcnemar_p": p}
    r["text_only"]["per_seed_gain"] = [round(mf1(y, reach[s]["pred"].values) - mf1(y, text[s]["pred"].values), 3)
                                       for s in SEEDS]
    R[f"{ds}_S1"] = r
    # S2
    pc = {}
    for model, inp in (("abl_tgj", "tgj"), ("cw_tgj", "tgj")):
        ps = {s: pred(ds, model, s, inp)["pred"].values for s in SEEDS}
        per = np.array([precision_recall_fscore_support(y, ps[s], labels=LABELS, zero_division=0)[2] for s in SEEDS])
        idx = RNG.integers(0, len(y), size=(2000, len(y)))
        bs = np.array([precision_recall_fscore_support(y[k], ps[42][k], labels=LABELS, zero_division=0)[2] for k in idx])
        pc[model] = {lab: {"n": int((y == lab).sum()), "mean": round(per[:, j].mean(), 3), "sd": round(per[:, j].std(ddof=1), 3),
                           "ci95_seed42": [round(np.percentile(bs[:, j], 2.5), 3), round(np.percentile(bs[:, j], 97.5), 3)]}
                     for j, lab in enumerate(LABELS)}
        pc[model]["macro_mean"] = round(per.mean(axis=1).mean(), 3)
    R[f"{ds}_S2"] = pc
    # S3
    m = []
    for s in SEEDS:
        d = reach[s]
        ab = d["pred"] != "none"
        m.append({"seed": s, "n_abusive": int(ab.sum()),
                  "flip_masksel": round(float((d.loc[ab, "pred_masksel"] != d.loc[ab, "pred"]).mean()), 3),
                  "flip_maskrand": round(float((d.loc[ab, "pred_maskrand"] != d.loc[ab, "pred"]).mean()), 3),
                  "acc": round(float((d["pred"] == y).mean()), 3),
                  "acc_masksel": round(float((d["pred_masksel"] == y).mean()), 3),
                  "acc_maskrand": round(float((d["pred_maskrand"] == y).mean()), 3)})
    R[f"{ds}_S3"] = m

json.dump(R, open(os.path.join(OUT, "final_stats.json"), "w"), indent=1)
print(json.dumps(R, indent=1))

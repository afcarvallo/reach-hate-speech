"""Revision analyses that need no GPU: answers the R1 and R3 points that do not require training.

  A1 DH <-> PLEAD overlap (exact normalized text and original-perturbation families), both directions,
     plus the exclusion lists for transfer on disjoint families                         -> R3.1
  A3 classifier learned on the 5 verdicts + 5 confidences (LR and GBM)                  -> R3.4
  A4 PLEAD with 5 labels (derogation+animosity merged): accuracy = micro-F1, M-F1, W-F1 -> R3.2
  A5 verdict of the selected specialist vs final label; accuracy by number of positive
     verdicts; disagreement between the extracted groups                                -> R3.5, R1.3
  A6 consistency across 5 GPT-4o runs on DH test (Fleiss' kappa, unanimity, TF-IDF similarity) -> R1.1
  A7 paired bootstrap (10,000) and McNemar for the main comparisons; per-class CIs      -> R1.6, R3.6
  A8 actual token counts of the specialist prompts with the GPT-4o tokenizer (o200k)    -> R1.2, R3.3

Reads $RX/data/gpt4o and $RX/preds; writes $RX/audit/. Runs on CPU.
"""

from __future__ import annotations

import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from reach_prompts import INTENTS, LABELS, SYSTEM_PROMPTS, build_user_prompt  # noqa: E402

RX = os.environ.get("RX", "${RX}")
G = os.path.join(RX, "data", "gpt4o")
OUT = os.path.join(RX, "audit")
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(0)
B = 10_000
SUMMARY: dict = {}

FILES = {
    ("dh", "train"): "DH/DH_Train_meta_cot_one_shot_full.csv",
    ("dh", "test"): "DH/DH_test_meta_cot_one_shot_full.csv",
    ("plead", "train"): "PLEAD/PLEAD_Train_meta_cot_one_shot_full.csv",
    ("plead", "test"): "PLEAD/PLEAD_Test_meta_cot_one_shot_full.csv",
}


def norm(s) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())


def load(ds, split) -> pd.DataFrame:
    d = pd.read_csv(os.path.join(G, FILES[(ds, split)]))
    d["type"] = d["type"].astype(str).str.strip().str.lower()
    d["k"] = d["text"].map(norm)
    d["id"] = d["acl.id"].astype(str) if ds == "dh" else d["qid"].astype(str)
    for i in INTENTS:
        d[f"v_{i}"] = d[f"pred_{i}"].astype(str).str.lower().isin(["true", "yes", "1"]).astype(int)
        d[f"c_{i}"] = pd.to_numeric(d[f"confidence_{i}"], errors="coerce").fillna(0.5)
    return d


def metrics(y, p) -> dict:
    return {"acc": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro", zero_division=0),
            "weighted_f1": f1_score(y, p, average="weighted", zero_division=0), "n": int(len(y))}


def save(df: pd.DataFrame, name: str):
    df.to_csv(os.path.join(OUT, name), index=False)
    print(f"\n== {name}\n{df.to_string(index=False)}", flush=True)


D = {k: load(*k) for k in FILES}

# ----------------------------------------------------------------------------- A1
# Families: DH links each perturbation to its original (acl.id.matched). Union-find over all edges;
# PLEAD qids are DH acl.ids. Posts with no edge form their own family.
parent: dict[str, str] = {}


def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[ra] = rb


for split in ("train", "test"):
    d = D[("dh", split)]
    for a, b in zip(d["acl.id"].astype(str), d["acl.id.matched"]):
        find(a)
        if isinstance(b, str) and b.strip():
            union(a, b.strip())
for k, d in D.items():
    d["fam"] = d["id"].map(find)
    # Identical text also joins families (the same post under two ids)
key2fam: dict[str, str] = {}
for d in D.values():
    for kk, f in zip(d["k"], d["fam"]):
        if kk in key2fam:
            union(f, key2fam[kk])
        else:
            key2fam[kk] = f
for d in D.values():
    d["fam"] = d["id"].map(find)

rows = []
pairs = [(("plead", "test"), ("dh", "train")), (("dh", "test"), ("plead", "train")),
         (("plead", "test"), ("dh", "test")), (("dh", "test"), ("dh", "train")), (("plead", "test"), ("plead", "train"))]
for tgt, src in pairs:
    a, b = D[tgt], D[src]
    ex = a["k"].isin(set(b["k"]))
    idm = a["id"].isin(set(b["id"]))
    fam = a["fam"].isin(set(b["fam"]))
    rows.append({"test_set": "_".join(tgt), "train_set": "_".join(src), "n_test": len(a),
                 "exact_text": int(ex.sum()), "exact_pct": round(100 * ex.mean(), 1),
                 "same_id": int(idm.sum()), "same_family": int(fam.sum()), "family_pct": round(100 * fam.mean(), 1)})
save(pd.DataFrame(rows), "A1_overlap.csv")
SUMMARY["A1"] = rows

# Exclusion lists for disjoint transfer: drop from the source train set every family present in the target test set.
for src, tgt in [(("dh", "train"), ("plead", "test")), (("plead", "train"), ("dh", "test"))]:
    a, b = D[src], D[tgt]
    drop = a["fam"].isin(set(b["fam"])) | a["k"].isin(set(b["k"]))
    keep = a.loc[~drop].drop(columns=["k", "id", "fam"] + [c for c in a.columns if c.startswith(("v_", "c_"))])
    path = os.path.join(OUT, f"{src[0]}_train_disjoint_from_{tgt[0]}_test.csv")
    keep.to_csv(path, index=False)
    # And the target test set restricted to families absent from the full source train set
    clean = b.loc[~(b["fam"].isin(set(a["fam"])) | b["k"].isin(set(a["k"])))]
    clean.drop(columns=["k", "id", "fam"] + [c for c in b.columns if c.startswith(("v_", "c_"))]).to_csv(
        os.path.join(OUT, f"{tgt[0]}_test_unseen_by_{src[0]}_train.csv"), index=False)
    SUMMARY[f"A1_disjoint_{src[0]}_to_{tgt[0]}"] = {
        "source_train_kept": int((~drop).sum()), "source_train_dropped": int(drop.sum()),
        "target_test_unseen": int(len(clean)), "target_test_unseen_classes": clean["type"].value_counts().to_dict()}
    print(SUMMARY[f"A1_disjoint_{src[0]}_to_{tgt[0]}"], flush=True)

# ----------------------------------------------------------------------------- A3
FEATS = [f"v_{i}" for i in INTENTS] + [f"c_{i}" for i in INTENTS]
rows = []
for ds in ("dh", "plead"):
    tr, te = D[(ds, "train")], D[(ds, "test")]
    Xtr, Xte = tr[FEATS].values, te[FEATS].values
    # Signed confidence: the confidence refers to the verdict given
    Xtr2 = np.hstack([Xtr, (2 * tr[FEATS[:5]].values - 1) * tr[FEATS[5:]].values])
    Xte2 = np.hstack([Xte, (2 * te[FEATS[:5]].values - 1) * te[FEATS[5:]].values])
    models = {
        "logreg": LogisticRegression(max_iter=5000, C=1.0),
        "logreg_balanced": LogisticRegression(max_iter=5000, C=1.0, class_weight="balanced"),
        "gbm": HistGradientBoostingClassifier(random_state=0),
    }
    for name, m in models.items():
        m.fit(Xtr2, tr["type"])
        p = m.predict(Xte2)
        rows.append({"dataset": ds, "verdict_classifier": name, **metrics(te["type"], p)})
        te[f"vc_{name}"] = p
save(pd.DataFrame(rows), "A3_verdict_classifier.csv")
SUMMARY["A3"] = rows

# ----------------------------------------------------------------------------- Longformer predictions
PRED = os.path.join(RX, "preds")


def load_pred(ds, name):
    p = pd.read_csv(os.path.join(PRED, ds, f"{name}.csv"))
    te = D[(ds, "test")]
    assert len(p) == len(te) and (p["text"].astype(str).values == te["text"].astype(str).values).all(), name
    return p


SEED_NAMES = {"reach": ["tgj_gpt4o__gpt4o__tgj", "tgj_gpt4o_s43__gpt4o__tgj", "tgj_gpt4o_s44__gpt4o__tgj"],
              "text": ["text_only__gpt4o__text", "text_only_s43__gpt4o__text", "text_only_s44__gpt4o__text"]}

# ----------------------------------------------------------------------------- A4
MERGE = {"animosity": "derogation"}
rows = []
for sys_name, names in SEED_NAMES.items():
    for n in names:
        p = load_pred("plead", n)
        y5 = p["type"].replace(MERGE)
        rows.append({"system": sys_name, "run": n, "labels": "6->5 merged", **metrics(y5, p["pred"].replace(MERGE))})
        rows.append({"system": sys_name, "run": n, "labels": "6 (paper)", **metrics(p["type"], p["pred"])})
a4 = pd.DataFrame(rows)
save(a4, "A4_plead_five_labels_runs.csv")
agg = a4.groupby(["system", "labels"])[["acc", "macro_f1", "weighted_f1"]].agg(["mean", "std"]).round(3)
print(agg, flush=True)
agg.to_csv(os.path.join(OUT, "A4_plead_five_labels_mean.csv"))
SUMMARY["A4"] = json.loads(agg.reset_index().to_json(orient="records"))

# ----------------------------------------------------------------------------- A5
rows, rows_n, rows_g = [], [], []
for ds in ("dh", "plead"):
    te = D[(ds, "test")]
    npos = te[[f"v_{i}" for i in INTENTS]].sum(1)
    # groups: distinct across specialists with a non-null group
    tg = te[[f"target_group_{i}" for i in INTENTS]].astype(str).map(norm)
    tg = tg.where(~tg.isin(["nan", "none", "null", "", "n/a"]))
    ndist = tg.apply(lambda r: len(set(r.dropna())), axis=1)
    for n in SEED_NAMES["reach"]:
        p = load_pred(ds, n)
        ab = p["pred"] != "none"
        sel_v = np.array([te.at[i, f"v_{lab}"] if lab != "none" else np.nan for i, lab in enumerate(p["pred"])])
        dis = ab & (sel_v == 0)
        rows.append({"dataset": ds, "run": n, "abusive_preds": int(ab.sum()),
                     "selected_verdict_no": int(dis.sum()), "pct": round(100 * dis.sum() / ab.sum(), 1),
                     "pct_when_pred_wrong": round(100 * (dis & (p["pred"] != p["type"])).sum()
                                                  / max(1, (ab & (p["pred"] != p["type"])).sum()), 1),
                     "pct_when_pred_right": round(100 * (dis & (p["pred"] == p["type"])).sum()
                                                  / max(1, (ab & (p["pred"] == p["type"])).sum()), 1)})
        corr = (p["pred"] == p["type"]).values
        for b_, mask in {"0": npos == 0, "1": npos == 1, ">=2": npos >= 2}.items():
            # with >=2 positives: is the final label one of the positives?
            among = np.nan
            if b_ == ">=2":
                m2 = mask.values & (p["pred"] != "none").values
                among = np.mean([te.at[i, f"v_{p['pred'].iat[i]}"] == 1 for i in np.where(m2)[0]])
            rows_n.append({"dataset": ds, "run": n, "n_positive_verdicts": b_, "n": int(mask.sum()),
                           "share": round(100 * mask.mean(), 1), "acc": round(corr[mask.values].mean(), 3),
                           "final_label_among_positive": round(among, 3) if among == among else ""})
        for b_, mask in {"<=1 distinct group": ndist <= 1, ">=2 distinct groups": ndist >= 2}.items():
            rows_g.append({"dataset": ds, "run": n, "groups": b_, "n": int(mask.sum()),
                           "share": round(100 * mask.mean(), 1), "acc": round(corr[mask.values].mean(), 3)})
save(pd.DataFrame(rows), "A5_selected_verdict_disagreement.csv")
a5n = pd.DataFrame(rows_n)
save(a5n, "A5_acc_by_positive_verdicts.csv")
save(pd.DataFrame(rows_g), "A5_acc_by_group_disagreement.csv")
SUMMARY["A5"] = rows
SUMMARY["A5_npos"] = rows_n
SUMMARY["A5_groups"] = rows_g

# ----------------------------------------------------------------------------- A6
CONS = os.path.join(G, "Consistencia_DH")
if os.path.isdir(CONS):
    runs = []
    for v in range(1, 6):
        f = [x for x in os.listdir(CONS) if re.search(rf"full_v{v}\.csv$", x)][0]
        r = pd.read_csv(os.path.join(CONS, f))
        runs.append(r)
    for r in runs[1:]:
        assert (r["text"].astype(str).values == runs[0]["text"].astype(str).values).all()

    def fleiss(mat):  # mat: n x k counts
        n = mat.sum(1)[0]
        p = mat.sum(0) / mat.sum()
        P = ((mat * (mat - 1)).sum(1)) / (n * (n - 1))
        Pb, Pe = P.mean(), (p ** 2).sum()
        return (Pb - Pe) / (1 - Pe)

    rows = []
    for i in INTENTS:
        V = np.stack([r[f"pred_{i}"].astype(str).str.lower().isin(["true", "yes", "1"]).astype(int).values
                      for r in runs], 1)
        yes = V.sum(1)
        mat = np.stack([5 - yes, yes], 1)
        just = [r[f"justification_{i}"].fillna("").astype(str).tolist() for r in runs]
        tf = TfidfVectorizer().fit(sum(just, []))
        M = [tf.transform(j) for j in just]
        sims = []
        for a in range(5):
            for b in range(a + 1, 5):
                sims.append(np.asarray(M[a].multiply(M[b]).sum(1)).ravel())
        sims = np.mean(sims, 0)
        rows.append({"specialist": i, "fleiss_kappa": round(fleiss(mat), 3),
                     "unanimous_pct": round(100 * np.mean((yes == 0) | (yes == 5)), 1),
                     "positive_rate_mean": round(V.mean(), 3),
                     "rationale_tfidf_cos_mean": round(float(sims.mean()), 3),
                     "rationale_tfidf_cos_median": round(float(np.median(sims)), 3)})
    save(pd.DataFrame(rows), "A6_consistency_5runs_dh_test.csv")
    SUMMARY["A6"] = rows
else:
    print("A6: falta Consistencia_DH en", CONS, flush=True)

# ----------------------------------------------------------------------------- A7


def boot_diff(y, pa, pb, fn):
    n = len(y)
    obs = fn(y, pa) - fn(y, pb)
    idx = RNG.integers(0, n, size=(B, n))
    d = np.array([fn(y[k], pa[k]) - fn(y[k], pb[k]) for k in idx])
    return obs, np.percentile(d, 2.5), np.percentile(d, 97.5), np.mean(d <= 0)


def mcnemar(y, pa, pb):
    from scipy.stats import binomtest
    a, b = (pa == y) & (pb != y), (pa != y) & (pb == y)
    return int(a.sum()), int(b.sum()), binomtest(int(a.sum()), int(a.sum() + b.sum()), 0.5).pvalue


mf1 = lambda y, p: f1_score(y, p, average="macro", zero_division=0)  # noqa: E731
wf1 = lambda y, p: f1_score(y, p, average="weighted", zero_division=0)  # noqa: E731
rows = []
for ds in ("dh", "plead"):
    te = D[(ds, "test")]
    y = te["type"].values
    reach = load_pred(ds, SEED_NAMES["reach"][0])["pred"].values
    comps = {"text_only": load_pred(ds, SEED_NAMES["text"][0])["pred"].values,
             "verdict_logreg": te["vc_logreg"].values, "verdict_gbm": te["vc_gbm"].values}
    for name, pb in comps.items():
        for mname, fn in (("macro_f1", mf1), ("weighted_f1", wf1), ("acc", accuracy_score)):
            obs, lo, hi, pval = boot_diff(y, reach, pb, fn)
            rows.append({"dataset": ds, "comparison": f"REACH(seed42) - {name}", "metric": mname,
                         "diff": round(obs, 3), "ci95_lo": round(lo, 3), "ci95_hi": round(hi, 3),
                         "boot_p_one_sided": round(pval, 4)})
        a, b, pv = mcnemar(y, reach, pb)
        rows.append({"dataset": ds, "comparison": f"REACH(seed42) - {name}", "metric": "mcnemar",
                     "diff": f"{a} vs {b}", "ci95_lo": "", "ci95_hi": "", "boot_p_one_sided": f"{pv:.2e}"})
save(pd.DataFrame(rows), "A7_paired_bootstrap.csv")
SUMMARY["A7"] = rows

# Per-class CI (bootstrap over items, seed 42) + per-class mean/s.d. over the 3 seeds
rows = []
for ds in ("dh", "plead"):
    y = D[(ds, "test")]["type"].values
    preds = [load_pred(ds, n)["pred"].values for n in SEED_NAMES["reach"]]
    per_seed = np.array([precision_recall_fscore_support(y, p, labels=LABELS, zero_division=0)[2] for p in preds])
    n = len(y)
    idx = RNG.integers(0, n, size=(2000, n))
    bs = np.array([precision_recall_fscore_support(y[k], preds[0][k], labels=LABELS, zero_division=0)[2]
                   for k in idx])
    for j, lab in enumerate(LABELS):
        rows.append({"dataset": ds, "class": lab, "support": int((y == lab).sum()),
                     "f1_seed_mean": round(per_seed[:, j].mean(), 3), "f1_seed_sd": round(per_seed[:, j].std(ddof=1), 3),
                     "f1_ci95_lo": round(np.percentile(bs[:, j], 2.5), 3),
                     "f1_ci95_hi": round(np.percentile(bs[:, j], 97.5), 3)})
save(pd.DataFrame(rows), "A7_per_class_ci.csv")
SUMMARY["A7_per_class"] = rows

# ----------------------------------------------------------------------------- A8
try:
    import tiktoken

    enc = tiktoken.get_encoding("o200k_base")
    rows = []
    for ds in ("dh", "plead"):
        for split in ("train", "test"):
            te = D[(ds, split)]
            user = te["text"].map(lambda t: len(enc.encode(build_user_prompt(t))))
            sys_tok = {i: len(enc.encode(SYSTEM_PROMPTS[i])) for i in INTENTS}
            # output: the stored JSON of each specialist
            out_tok = sum(te[f"{i}_output"].fillna("").astype(str).map(lambda s: len(enc.encode(s))) for i in INTENTS)
            rows.append({"dataset": ds, "split": split, "n_msgs": len(te),
                         "system_tokens_5_specialists": sum(sys_tok.values()),
                         "user_tokens_per_call_mean": round(user.mean(), 1),
                         "input_tokens_per_msg_mean": round(sum(sys_tok.values()) + 5 * user.mean(), 1),
                         "output_tokens_per_msg_mean": round(out_tok.mean(), 1),
                         "output_tokens_per_msg_p95": round(np.percentile(out_tok, 95), 1),
                         "input_tokens_total_M": round((sum(sys_tok.values()) + 5 * user.sum() / len(te)) * len(te) / 1e6, 2),
                         "output_tokens_total_M": round(out_tok.sum() / 1e6, 2)})
    save(pd.DataFrame(rows), "A8_gpt4o_tokens.csv")
    SUMMARY["A8"] = rows
except Exception as e:  # noqa: BLE001
    print("A8 failed:", repr(e), flush=True)
    SUMMARY["A8"] = f"failed: {e!r}"

json.dump(SUMMARY, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=str)
print("\nlisto ->", OUT)

"""Fig. 2 of the revision: row-normalized confusion matrices of the text-only (T) and rationale-only (J) encoders on the
DH test set, pooled over seeds 42/43/44 (preds_rev, revision configuration). Also T+G+J, and PLEAD for reference.
Writes $RX/audit/final_confusion.json (counts summed over seeds, percentages of row totals, accuracy mean)."""

import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

RX = os.environ.get("RX", "${RX}")
ORDER = ["none", "animosity", "derogation", "dehumanization", "threatening", "support"]
TEST = {"dh": "DH_test_meta_cot_one_shot_full", "plead": "PLEAD_Test_meta_cot_one_shot_full"}
R = {}
for ds, t in TEST.items():
    for name, inp in (("abl_t", "t"), ("abl_j", "j"), ("abl_tgj", "tgj")):
        cm, accs = np.zeros((6, 6), int), []
        for s in (42, 43, 44):
            d = pd.read_csv(os.path.join(RX, "preds_rev", ds, f"{name}_s{s}__{inp}__{t}.csv"))
            y = d["type"].astype(str).str.lower()
            cm += confusion_matrix(y, d["pred"], labels=ORDER)
            accs.append(float((y == d["pred"]).mean()))
        pct = (100 * cm / cm.sum(1, keepdims=True)).round(1)
        R[f"{ds}_{inp}"] = {"labels": ORDER, "counts_sum3": cm.tolist(), "pct": pct.tolist(),
                            "acc_mean": round(float(np.mean(accs)), 4), "acc_seeds": [round(a, 4) for a in accs]}
json.dump(R, open(os.path.join(RX, "audit", "final_confusion.json"), "w"), indent=1)
for k, v in R.items():
    print(k, "acc", v["acc_mean"])
    for lab, row in zip(ORDER, v["pct"]):
        print(f"  {lab:15s}", row)

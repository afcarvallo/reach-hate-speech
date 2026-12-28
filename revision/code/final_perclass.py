"""Table IV of the revision: per-class precision, recall and F1 of REACH (T+G+J), mean and s.d. over seeds 42/43/44
(preds_rev, revision configuration), plus accuracy and macro/weighted averages. Writes $RX/audit/final_perclass.json."""

import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reach_prompts import LABELS  # noqa: E402

RX = os.environ.get("RX", "${RX}")
TEST = {"dh": "DH_test_meta_cot_one_shot_full", "plead": "PLEAD_Test_meta_cot_one_shot_full"}
R = {}
for ds, t in TEST.items():
    rows = []
    for s in (42, 43, 44):
        d = pd.read_csv(os.path.join(RX, "preds_rev", ds, f"abl_tgj_s{s}__tgj__{t}.csv"))
        y, p = d["type"].astype(str).str.lower().values, d["pred"].values
        pr, rc, f1, n = precision_recall_fscore_support(y, p, labels=LABELS, zero_division=0)
        mp, mr, mf, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
        wp, wr, wf, _ = precision_recall_fscore_support(y, p, average="weighted", zero_division=0)
        rows.append(np.concatenate([pr, rc, f1, [mp, mr, mf, wp, wr, wf, (y == p).mean()]]))
        sup = n
    a = np.array(rows)
    m, sd = a.mean(0), a.std(0, ddof=1)
    k = len(LABELS)
    R[ds] = {lab: {"p": round(m[j], 2), "r": round(m[k + j], 2), "f1": round(m[2 * k + j], 2),
                   "f1_sd": round(sd[2 * k + j], 3), "n": int(sup[j])} for j, lab in enumerate(LABELS)}
    R[ds]["macro"] = [round(x, 2) for x in m[3 * k:3 * k + 3]]
    R[ds]["weighted"] = [round(x, 2) for x in m[3 * k + 3:3 * k + 6]]
    R[ds]["accuracy"] = round(m[-1], 3)
json.dump(R, open(os.path.join(RX, "audit", "final_perclass.json"), "w"), indent=1)
print(json.dumps(R, indent=1))

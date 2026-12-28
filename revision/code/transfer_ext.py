"""Transfer to independent corpora (R1.6.3, R3.1): aggregates $RX/preds_rev/{cad,edos}/*metrics.json over seeds
42/43/44 and prints mean +- s.d. of accuracy, weighted F1 (primary) and macro F1, plus LaTeX rows for Table VII.
Missing seeds are reported, never filled. Writes $RX/audit/transfer_ext.json.
"""

import json
import os

import numpy as np

RX = os.environ.get("RX", "${RX}")
SEEDS = (42, 43, 44)
RUNS = [  # (corpus dir, run name, input, row label, test-set label)
    ("cad", "cad_tgj", "tgj", r"In-domain, CAD", "CAD test (4{,}817)"),
    ("cad", "cad_t", "t", r"In-domain, CAD (text only)", "CAD test (4{,}817)"),
    ("cad", "dh2cad", "tgj", r"DH $\rightarrow$ CAD", "CAD test (4{,}817)"),
    ("cad", "dh2cad_t", "t", r"DH $\rightarrow$ CAD (text only)", "CAD test (4{,}817)"),
    ("cad", "plead2cad", "tgj", r"PLEAD $\rightarrow$ CAD", "CAD test (4{,}817)"),
    ("cad", "plead2cad_t", "t", r"PLEAD $\rightarrow$ CAD (text only)", "CAD test (4{,}817)"),
    ("edos", "dh2edos", "tgj", r"DH $\rightarrow$ EDOS", "EDOS test (3{,}906)"),
    ("edos", "dh2edos_t", "t", r"DH $\rightarrow$ EDOS (text only)", "EDOS test (3{,}906)"),
    ("edos", "plead2edos", "tgj", r"PLEAD $\rightarrow$ EDOS", "EDOS test (3{,}906)"),
    ("edos", "plead2edos_t", "t", r"PLEAD $\rightarrow$ EDOS (text only)", "EDOS test (3{,}906)"),
]
KEYS = ("accuracy", "macro_f1", "weighted_f1")
out = {}
for ds, name, inp, row, test in RUNS:
    vals, missing = [], []
    for s in SEEDS:
        f = os.path.join(RX, "preds_rev", ds, f"{name}_s{s}__{inp}__{ds.upper()}_test.metrics.json")
        if os.path.exists(f):
            vals.append([json.load(open(f))[k] for k in KEYS])
        else:
            missing.append(s)
    if not vals:
        print(f"{name:14s} no seeds yet")
        continue
    v = np.array(vals)
    m, sd = v.mean(0), (v.std(0, ddof=1) if len(v) > 1 else np.full(3, np.nan))
    out[name] = {"n_seeds": len(v), "missing": missing, **{k: [round(m[i], 3), round(sd[i], 3)] for i, k in enumerate(KEYS)}}
    cell = lambda i: f"{m[i]:.2f}$\\pm${sd[i]:.2f}"  # noqa: E731
    print(f"{name:14s} seeds={len(v)} acc {m[0]:.3f}  wF1 {m[2]:.3f}  mF1 {m[1]:.3f}" + (f"  MISSING {missing}" if missing else ""))
    print(f"   LaTeX: {row} & {test} & {cell(0)} & {cell(1)} & {cell(2)} \\\\")
os.makedirs(os.path.join(RX, "audit"), exist_ok=True)
json.dump(out, open(os.path.join(RX, "audit", "transfer_ext.json"), "w"), indent=1)

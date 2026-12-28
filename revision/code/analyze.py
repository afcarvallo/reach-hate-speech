"""Análisis local (Mac, sin GPU ni modelos) de los resultados traídos con a copy of the cluster results.

Lee results_revision/ y escribe results_revision/tables/ y results_revision/figures/:
  1. metrics.csv/.tex       Acc / Macro-F1 / Weighted-F1 (+ IC 95 % bootstrap) de cada predicción
  2. generators.csv         acuerdo de cada generador abierto con GPT-4o por especialista (acuerdo, kappa)
                            y F1 de su veredicto binario contra la etiqueta gold
  3. cascade.csv + figura   cascada por confianza: el % de mensajes con menor confianza de la etapa 1
                            (solo texto) pasa a la etapa 2 (con rationales); F1 vs llamadas al LLM
  4. cost.csv/.tex          llamadas, tokens por mensaje y throughput en 1 H100

  ~/anaconda3/bin/python analyze.py
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from reach_prompts import INTENTS, LABELS  # noqa: E402

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results_revision")
TAB = os.path.join(RES, "tables")
FIG = os.path.join(RES, "figures")
GPT4O_TEST = {"dh": os.path.join(ROOT, "data_paper/DATASETS/DH/DH_test_meta_cot_one_shot_full.csv"),
              "plead": os.path.join(ROOT, "data_paper/DATASETS/PLEAD/PLEAD_Test_meta_cot_one_shot_full.csv")}
CALLS_PER_MSG = {"gpt4o": 5, "qwen35_9b": 5, "qwen35_27b": 5, "llama31_8b": 5, "student_intent": 5,
                 "student_joint": 1, "soft_prompt": 5, "multi_g4o_q9b": 10, "multi_g4o_q27b": 10, "multi_open3": 15}
L = list(range(len(LABELS)))


def scores(y, p):
    return (accuracy_score(y, p), f1_score(y, p, average="macro", labels=LABELS, zero_division=0),
            f1_score(y, p, average="weighted", labels=LABELS, zero_division=0))


def bootstrap(y, p, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    out = np.array([scores(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))])
    return np.percentile(out, [2.5, 97.5], axis=0)  # 2 x 3


SEED_RE = re.compile(r"_s(\d+)$")


def load_pred(path):
    df = pd.read_csv(path)
    ds = os.path.basename(os.path.dirname(path))
    cls, ev, inp = os.path.basename(path)[:-4].split("__")
    return ds, cls, ev, inp, df


def split_seed(cls):
    """'tgj_gpt4o_s43' -> ('tgj_gpt4o', 43); sin sufijo = corrida principal, seed 42."""
    m = SEED_RE.search(cls)
    return (cls[:m.start()], int(m.group(1))) if m else (cls, 42)


def metrics_table():
    rows = []
    for path in sorted(glob.glob(os.path.join(RES, "preds", "*", "*__*__*.csv"))):
        ds, cls, ev, inp, df = load_pred(path)
        base, cls_seed = split_seed(cls)
        ev, gen_seed = split_seed(ev)  # seeds del generador entrenado (LoRA / soft prompt) van en la evidencia
        seed = 42 if cls_seed == gen_seed == 42 else None
        a, m, w = scores(df["type"], df["pred"])
        lo, hi = bootstrap(df["type"], df["pred"]) if seed == 42 else (np.full(3, np.nan), np.full(3, np.nan))
        rows.append(dict(dataset=ds, classifier=base, cls_seed=cls_seed, gen_seed=gen_seed, seed=seed,
                         evidence=ev, input=inp, n=len(df), acc=a,
                         macro_f1=m, macro_lo=lo[1], macro_hi=hi[1], weighted_f1=w, weighted_lo=lo[2],
                         weighted_hi=hi[2]))
    t = pd.DataFrame(rows)
    if t.empty:
        print("sin predicciones todavía")
        return t
    t.to_csv(os.path.join(TAB, "metrics_all_seeds.csv"), index=False)
    # Media ± desviación entre seeds. Dos fuentes de variación, por separado:
    #   variation=classifier  seeds del Longformer (42/43/44) con la evidencia de la seed 42
    #   variation=generator   seeds del LoRA / soft prompt (42/43/44) con el clasificador fijo seed 42
    # (las generaciones de los LLM son con temperatura 0: no hay variación de muestreo)
    by_cls = t[t["gen_seed"] == 42].assign(variation="classifier", s=lambda x: x["cls_seed"])
    by_gen = t[(t["cls_seed"] == 42) & t["evidence"].isin(t.loc[t["gen_seed"] != 42, "evidence"].unique())]
    by_gen = by_gen.assign(variation="generator", s=lambda x: x["gen_seed"])
    g = pd.concat([by_cls, by_gen]).groupby(["dataset", "classifier", "evidence", "input", "variation"])
    seeds = g.agg(n_seeds=("s", "nunique"), acc_mean=("acc", "mean"), acc_sd=("acc", "std"),
                  macro_mean=("macro_f1", "mean"), macro_sd=("macro_f1", "std"),
                  weighted_mean=("weighted_f1", "mean"), weighted_sd=("weighted_f1", "std")).reset_index()
    seeds.to_csv(os.path.join(TAB, "metrics_seeds.csv"), index=False)
    with open(os.path.join(TAB, "metrics_seeds.tex"), "w") as f:
        f.write(seeds.to_latex(index=False, float_format="%.3f"))
    print(seeds.round(3).to_string(index=False))
    print()
    t = t[t["seed"] == 42].drop(columns=["seed", "cls_seed", "gen_seed"])
    t.to_csv(os.path.join(TAB, "metrics.csv"), index=False)
    with open(os.path.join(TAB, "metrics.tex"), "w") as f:
        f.write(t.to_latex(index=False, float_format="%.3f",
                           columns=["dataset", "classifier", "evidence", "input", "acc", "macro_f1", "weighted_f1"]))
    print(t[["dataset", "classifier", "evidence", "input", "acc", "macro_f1", "weighted_f1"]].to_string(index=False))
    return t


def generators_table():
    rows = []
    for path in sorted(glob.glob(os.path.join(RES, "datasets", "*", "*_test.csv"))):
        gen = os.path.basename(os.path.dirname(path))
        ds = os.path.basename(path).split("_")[0]
        g, ref = pd.read_csv(path), pd.read_csv(GPT4O_TEST[ds])
        if "pred_derogation" not in g.columns:  # entradas multi-generador: no son un generador
            continue
        if len(g) != len(ref) or not (g["text"].astype(str).values == ref["text"].astype(str).values).all():
            print(f"[aviso] {path}: filas no alineadas con GPT-4o, se omite")
            continue
        for i in INTENTS:
            ok = g[f"pred_{i}"].notna() & ref[f"pred_{i}"].notna()
            a, b = g.loc[ok, f"pred_{i}"].astype(bool), ref.loc[ok, f"pred_{i}"].astype(bool)
            gold = ref.loc[ok, f"is_{i}"].astype(bool)
            rows.append(dict(dataset=ds, generator=gen, intent=i, n=int(ok.sum()), missing=int((~ok).sum()),
                             agree_gpt4o=(a == b).mean(), kappa_gpt4o=cohen_kappa_score(a, b),
                             f1_vs_gold=f1_score(gold, a, zero_division=0),
                             gpt4o_f1_vs_gold=f1_score(gold, b, zero_division=0),
                             mean_just_len=g.loc[ok, f"justification_{i}"].astype(str).str.len().mean()))
    t = pd.DataFrame(rows)
    if not t.empty:
        t.to_csv(os.path.join(TAB, "generators.csv"), index=False)
        print(t.groupby(["dataset", "generator"])[["agree_gpt4o", "kappa_gpt4o", "f1_vs_gold",
                                                   "gpt4o_f1_vs_gold"]].mean().round(3).to_string())
    return t


def cascade_table():
    """Etapa 1: modelo sin LLM (text_only o drop50 con entrada texto). Etapa 2: modelo con rationales.
    Para cada presupuesto b, el b % de mensajes con menor confianza (max prob) de la etapa 1 va a la etapa 2."""
    budgets = np.round(np.arange(0, 1.0001, 0.05), 2)
    stage1 = ["text_only__gpt4o__text", "drop50__gpt4o__text"]
    rows = []
    for ds in ("dh", "plead"):
        d = os.path.join(RES, "preds", ds)
        stage2 = [os.path.basename(p)[:-4] for p in glob.glob(os.path.join(d, "*__tgj.csv"))
                  if split_seed(os.path.basename(p).split("__")[0])[1] == 42]
        for s1 in stage1:
            if not os.path.exists(os.path.join(d, s1 + ".csv")):
                continue
            a = pd.read_csv(os.path.join(d, s1 + ".csv"))
            conf = a[[f"p_{x}" for x in LABELS]].max(axis=1).values
            order = np.argsort(conf)  # menor confianza primero
            for s2 in stage2:
                b = pd.read_csv(os.path.join(d, s2 + ".csv"))
                if len(b) != len(a):
                    continue
                ev = s2.split("__")[1]
                for bud in budgets:
                    k = int(round(bud * len(a)))
                    pred = a["pred"].values.copy()
                    pred[order[:k]] = b["pred"].values[order[:k]]
                    acc, m, w = scores(a["type"], pred)
                    rows.append(dict(dataset=ds, stage1=s1, stage2=s2, routed=bud,
                                     tau=float(conf[order[k - 1]]) if k else None,
                                     llm_calls_per_msg=bud * CALLS_PER_MSG.get(ev, 5), acc=acc, macro_f1=m,
                                     weighted_f1=w))
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t.to_csv(os.path.join(TAB, "cascade.csv"), index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for ds, g in t.groupby("dataset"):
            fig, ax = plt.subplots(figsize=(5, 3.6))
            for (s1, s2), h in g.groupby(["stage1", "stage2"]):
                ax.plot(100 * h["routed"], h["macro_f1"], marker=".", label=f"{s1.split('__')[0]} → {s2.replace('__tgj', '')}")
            ax.set_xlabel("% de mensajes enviados a los 5 especialistas")
            ax.set_ylabel("Macro-F1")
            ax.set_title(ds.upper())
            ax.grid(alpha=.3)
            ax.legend(fontsize=6)
            fig.tight_layout()
            fig.savefig(os.path.join(FIG, f"cascade_{ds}.pdf"))
            plt.close(fig)
    except ImportError:
        pass
    best = t[t["routed"].isin([0, 0.2, 0.3, 0.5, 1.0])]
    print(best.pivot_table(index=["dataset", "stage1", "stage2"], columns="routed", values="macro_f1").round(3).to_string())
    return t


def cost_table():
    rows = []
    for path in sorted(glob.glob(os.path.join(RES, "datasets", "*", "*_test.csv.stats.json"))):
        s = json.load(open(path))
        rows.append(dict(generator=os.path.basename(os.path.dirname(path)),
                         dataset=os.path.basename(path).split("_")[0], mode=s["mode"],
                         calls_per_msg=s["calls_per_message"], prompt_tok_per_msg=s["prompt_tokens_per_message"],
                         output_tok_per_msg=s["output_tokens_per_message"], msgs_per_s_1xH100=s["messages_per_second"],
                         parse_failures=s["parse_failures"]))
    for path in sorted(glob.glob(os.path.join(RES, "preds", "*", "*.metrics.json"))):
        s = json.load(open(path))
        name = os.path.basename(path).replace(".metrics.json", "")
        if name.startswith(("tgj_gpt4o__gpt4o__tgj", "text_only__")):
            rows.append(dict(generator="longformer:" + name.split("__")[0], dataset=os.path.basename(os.path.dirname(path)),
                             mode=s["input"], calls_per_msg=0, msgs_per_s_1xH100=1000 / s["ms_per_message"]))
    t = pd.DataFrame(rows)
    if not t.empty:
        t.to_csv(os.path.join(TAB, "cost.csv"), index=False)
        with open(os.path.join(TAB, "cost.tex"), "w") as f:
            f.write(t.to_latex(index=False, float_format="%.1f"))
        print(t.round(1).to_string(index=False))
    return t


def main():
    os.makedirs(TAB, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    for name, fn in (("MÉTRICAS", metrics_table), ("GENERADORES vs GPT-4o", generators_table),
                     ("CASCADA (macro-F1 por % enviado al LLM)", cascade_table), ("COSTO", cost_table)):
        print(f"\n===== {name} =====")
        fn()


if __name__ == "__main__":
    main()

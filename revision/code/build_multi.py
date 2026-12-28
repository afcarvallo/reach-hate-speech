"""Longformer input with the rationales of several generators at once.

For each message it concatenates the evidence of the 5 specialists of each generator, in numbered
blocks (without the model name):

    <text>

    [evidence 1]
    [derogation] target_group="..." | justification="..."
    ...
    [evidence 2]
    ...

Writes $RX/data/<name>/<ds>_<split>.csv with the label columns and a ready-made `tgj_text`
(common.load_labeled uses it as is).

  python build_multi.py --name multi_g4o_q9b --gens gpt4o qwen35_9b
"""

from __future__ import annotations

import argparse
import os

import pandas as pd

from common import KEEP_COLS, enriched_csv, evidence_lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--gens", nargs="+", required=True)
    ap.add_argument("--datasets", nargs="+", default=["plead", "dh"])
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    args = ap.parse_args()

    for ds in args.datasets:
        for split in args.splits:
            dfs = [pd.read_csv(enriched_csv(g, ds, split)) for g in args.gens]
            ref = dfs[0]["text"].astype(str).values
            for g, d in zip(args.gens, dfs):
                if len(d) != len(ref) or not (d["text"].astype(str).values == ref).all():
                    raise SystemExit(f"{g} {ds} {split}: rows not aligned with {args.gens[0]}")
            out = dfs[0][[c for c in KEEP_COLS if c in dfs[0].columns]].copy()
            texts = []
            for r in range(len(out)):
                parts = [str(out["text"].iat[r]), ""]
                for k, d in enumerate(dfs):
                    parts.append(f"[evidence {k + 1}]")
                    parts.extend(evidence_lines(d.iloc[r]))
                texts.append("\n".join(parts))
            out["tgj_text"] = texts
            path = enriched_csv(args.name, ds, split)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            out.to_csv(path, index=False)
            n = out["tgj_text"].str.len()
            print(f"{path}: {len(out)} filas | caracteres mediana {int(n.median())} p99 {int(n.quantile(.99))}")


if __name__ == "__main__":
    main()

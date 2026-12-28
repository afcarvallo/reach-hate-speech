"""A different backbone per specialist (R1.4), built from cached outputs (nothing is generated).

For each specialist it takes target_group_<intent> and justification_<intent> from the assigned generator and
builds the same T+G+J input as in the paper. Writes $RX/data/<name>/<ds>_<split>.csv.

  python build_mix.py --name mix_open --assign derogation=qwen35_27b animosity=qwen35_9b \
      dehumanization=llama31_8b threatening=qwen35_27b support=qwen35_9b
"""

from __future__ import annotations

import argparse
import os

import pandas as pd

from common import INTENTS, KEEP_COLS, build_tgj_text, enriched_csv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--assign", nargs=5, required=True, help="intent=generator for the 5 specialists")
    ap.add_argument("--datasets", nargs="+", default=["plead", "dh"])
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    args = ap.parse_args()
    assign = dict(a.split("=") for a in args.assign)
    assert set(assign) == set(INTENTS), assign
    for ds in args.datasets:
        for split in args.splits:
            src = {g: pd.read_csv(enriched_csv(g, ds, split)) for g in set(assign.values())}
            ref = next(iter(src.values()))
            for g, d in src.items():
                if len(d) != len(ref) or not (d["text"].astype(str).values == ref["text"].astype(str).values).all():
                    raise SystemExit(f"{g} {ds} {split}: filas no alineadas")
            out = ref[[c for c in KEEP_COLS if c in ref.columns]].copy()
            for intent, g in assign.items():
                for col in (f"target_group_{intent}", f"justification_{intent}", f"pred_{intent}"):
                    if col in src[g].columns:
                        out[col] = src[g][col].values
            out["tgj_text"] = out.apply(build_tgj_text, axis=1)
            path = enriched_csv(args.name, ds, split)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            out.to_csv(path, index=False)
            print(f"{path}: {len(out)} filas | {assign}", flush=True)


if __name__ == "__main__":
    main()

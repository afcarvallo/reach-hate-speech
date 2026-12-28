"""Builds the SFT data to internalize the codebook in an open LLM.

Target = the JSON returned by GPT-4o (`<intent>_output` columns of the train CSVs) for the
same text; the prompt does NOT include the codebook, only a specialist tag. Only the DH and
PLEAD train splits are used (the test sets are never touched).

  ft_intent: one row per (text, specialist)         -> 5 short calls at inference
  ft_joint:  one row per text with the 5 judgments  -> 1 call at inference

  python build_sft.py --out_dir $RX/sft
"""

from __future__ import annotations

import argparse
import json
import os
import random

import pandas as pd

from common import INTENTS, enriched_csv, messages_for, ordered_judgment, parse_output_cell


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--datasets", nargs="+", default=["dh", "plead"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    per_intent, joint, skipped = [], [], 0
    for ds in args.datasets:
        df = pd.read_csv(enriched_csv("gpt4o", ds, "train"))
        for _, row in df.iterrows():
            text = str(row["text"])
            judgments = {}
            for intent in INTENTS:
                j = parse_output_cell(row.get(f"{intent}_output"))
                if not j or j.get(intent) not in ("Yes", "No"):
                    skipped += 1
                    continue
                judgments[intent] = ordered_judgment(intent, j)
                per_intent.append({"dataset": ds, "intent": intent, "messages": messages_for("ft_intent", text, intent) + [
                    {"role": "assistant", "content": json.dumps(judgments[intent], ensure_ascii=False)}]})
            if len(judgments) == len(INTENTS):
                joint.append({"dataset": ds, "messages": messages_for("ft_joint", text) + [
                    {"role": "assistant", "content": json.dumps(judgments, ensure_ascii=False)}]})

    rng = random.Random(args.seed)
    for name, rows in (("ft_intent", per_intent), ("ft_joint", joint)):
        rng.shuffle(rows)
        path = os.path.join(args.out_dir, f"{name}.jsonl")
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{path}: {len(rows)} ejemplos")
    print(f"judgments dropped (no valid GPT-4o output): {skipped}")


if __name__ == "__main__":
    main()

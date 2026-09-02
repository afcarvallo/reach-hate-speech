"""
Run inference with a fine-tuned Longformer classifier on the T+G+J-enriched
test split, and report Accuracy / Macro-F1 / Weighted-F1 (the same metrics
used throughout the paper).

Usage:
    python -m reach.evaluate --dataset dh --model_dir models/dh-longformer
    python -m reach.evaluate --dataset plead --model_dir models/plead-longformer-pretrained
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, LongformerForSequenceClassification

from .dataset import TGJDataset, load_enriched_dataframe
from .utils import HF_DATASET_FILES, ID2LABEL, LABELS, project_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["dh", "plead"])
    parser.add_argument("--test_csv", default=None,
                         help="Defaults to data/<dataset>/<dataset>_test_meta_cot_one_shot_full.csv")
    parser.add_argument("--model_dir", required=True, help="Local path to a fine-tuned model "
                         "(output of train.py, or a model downloaded via download.py --what model).")
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--output_csv", default=None, help="Optional path to save per-row predictions.")
    args = parser.parse_args()

    test_csv = args.test_csv or os.path.join(
        project_root(), "data", args.dataset, HF_DATASET_FILES[args.dataset]["test"]
    )
    df = load_enriched_dataframe(test_csv)
    print(f"Test set: {len(df)} rows. Label distribution:\n{df['type'].value_counts()}")

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = LongformerForSequenceClassification.from_pretrained(args.model_dir).to(device).eval()

    dataset = TGJDataset(df, tokenizer, max_length=args.max_length)
    loader = DataLoader(dataset, batch_size=args.batch_size)

    all_preds = []
    with torch.no_grad():
        for batch in loader:
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            logits = model(**inputs).logits
            all_preds.extend(torch.argmax(logits, dim=-1).cpu().tolist())

    y_true = df["label_id"].tolist()
    y_pred = all_preds

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", labels=list(range(len(LABELS))), zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", labels=list(range(len(LABELS))), zero_division=0)

    print(f"\nAccuracy:     {acc:.4f}")
    print(f"Macro F1:     {macro_f1:.4f}")
    print(f"Weighted F1:  {weighted_f1:.4f}\n")
    print(classification_report(y_true, y_pred, labels=list(range(len(LABELS))),
                                 target_names=LABELS, zero_division=0))

    if args.output_csv:
        df["predicted_label"] = [ID2LABEL[p] for p in y_pred]
        df[["text", "type", "predicted_label"]].to_csv(args.output_csv, index=False)
        print(f"Saved predictions to {args.output_csv}")


if __name__ == "__main__":
    main()

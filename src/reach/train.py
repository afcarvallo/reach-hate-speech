"""
Fine-tune a Longformer sequence classifier on the T+G+J-enriched training
split of a dataset (DH or PLEAD).

NOTE on hyperparameters: the exact training configuration used for the
checkpoints published on the Hub (afcarvallo/reach-{dh,plead}-longformer)
was not preserved. The defaults below are reasonable, documented choices
for this task/model size, not a guaranteed bit-for-bit reproduction -
override them via CLI flags or `configs/config.yaml` as needed.

Usage:
    python -m reach.train --dataset dh --output_dir models/dh-longformer
    python -m reach.train --dataset plead --output_dir models/plead-longformer --epochs 5
"""

from __future__ import annotations

import argparse
import os

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoTokenizer,
    LongformerForSequenceClassification,
    Trainer,
    TrainingArguments,
)

from .dataset import TGJDataset, load_enriched_dataframe
from .utils import BASE_LONGFORMER_MODEL, HF_DATASET_FILES, ID2LABEL, LABEL2ID, project_root


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
        "weighted_f1": f1_score(labels, preds, average="weighted", zero_division=0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["dh", "plead"])
    parser.add_argument("--train_csv", default=None,
                         help="Defaults to data/<dataset>/<dataset>_Train_meta_cot_one_shot_full.csv")
    parser.add_argument("--eval_csv", default=None,
                         help="Optional held-out slice of train for eval-during-training; "
                              "the final test-set evaluation is done separately by evaluate.py.")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--base_model", default=BASE_LONGFORMER_MODEL)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=4.0)
    parser.add_argument("--train_batch_size", type=int, default=4)
    parser.add_argument("--eval_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_split_ratio", type=float, default=0.1,
                         help="If --eval_csv is not given, hold out this fraction of the "
                              "training set (stratified) to monitor training.")
    args = parser.parse_args()

    train_csv = args.train_csv or os.path.join(
        project_root(), "data", args.dataset, HF_DATASET_FILES[args.dataset]["train"]
    )
    df = load_enriched_dataframe(train_csv)

    if args.eval_csv:
        eval_df = load_enriched_dataframe(args.eval_csv)
    else:
        eval_df = (
            df.groupby("label_id", group_keys=False)
            .apply(lambda g: g.sample(frac=args.eval_split_ratio, random_state=args.seed))
        )
        df = df.drop(eval_df.index)

    print(f"Train: {len(df)} rows | Held-out eval: {len(eval_df)} rows")
    print(f"Label distribution (train):\n{df['type'].value_counts()}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = LongformerForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    train_dataset = TGJDataset(df, tokenizer, max_length=args.max_length)
    eval_dataset = TGJDataset(eval_df, tokenizer, max_length=args.max_length)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="weighted_f1",
        logging_steps=50,
        seed=args.seed,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved fine-tuned model to {args.output_dir}")


if __name__ == "__main__":
    main()

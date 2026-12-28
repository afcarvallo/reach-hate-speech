"""Longformer de REACH: entrenamiento y predicción con probabilidades por clase.

Entradas posibles (--input):
  tgj   texto + evidencia de los 5 especialistas (formato del paper)
  text  solo el texto (sin LLM en inferencia)

--rationale_dropout p: en entrenamiento, con probabilidad p la evidencia se reemplaza por el
texto solo. El mismo modelo sirve con o sin rationales en inferencia ("rationales solo en
entrenamiento" con p>0, evaluado con --input text) y como ambas etapas de la cascada.

Hiperparámetros por defecto = configs/config.yaml de reach-hate-speech (batch efectivo 16,
lr 2e-5, 4 épocas, max_length 1024, 10 % de train estratificado para elegir la mejor época).

  python longformer.py train --train_csv A.csv [B.csv ...] --input tgj --output_dir M
  python longformer.py predict --model_dir M --test_csv T.csv --input tgj --out_csv P.csv
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer,
                          TrainingArguments)

from common import ID2LABEL, INTENTS, LABEL2ID, LABELS, load_labeled

BASE = "allenai/longformer-base-4096"

# Entradas de la ablación (Tabla II). tgj y text son las de siempre; el resto se arma con las mismas líneas
# de evidence_lines, quitando el componente que falta.
COMPONENT_INPUTS = ("t", "g", "j", "tg", "tj", "gj")


def _val(row, col):
    v = row.get(col)
    return "n/a" if pd.isna(v) else str(v)


def component_text(row, comp: str, masked: str | None = None) -> str:
    lines = []
    for intent in INTENTS:
        tgt = "n/a" if intent == masked else _val(row, f"target_group_{intent}")
        jus = "n/a" if intent == masked else _val(row, f"justification_{intent}")
        if comp in ("tgj", "gj"):
            lines.append(f'[{intent}] target_group="{tgt}" | justification="{jus}"')
        elif comp in ("g", "tg"):
            lines.append(f'[{intent}] target_group="{tgt}"')
        elif comp in ("j", "tj"):
            lines.append(f'[{intent}] justification="{jus}"')
    if comp.startswith("t"):
        return "\n".join([str(row["text"]), ""] + lines)
    return "\n".join(lines)


def input_texts(df, mode):
    if mode in ("text", "t"):
        return df["plain_text"].tolist()
    if mode == "tgj":
        return df["tgj_text"].tolist()
    return [component_text(r, mode) for _, r in df.iterrows()]


def apply_merge(df, merge):
    """--merge_labels animosity:derogation -> tarea de 5 etiquetas de PLEAD (cabeza de 6, una clase sin ejemplos)."""
    for pair in merge or []:
        a, b = pair.split(":")
        df.loc[df["type"] == a, "type"] = b
        df["label_id"] = df["type"].map(LABEL2ID)
    return df


class EncDataset(torch.utils.data.Dataset):
    def __init__(self, df, tok, max_len, input_mode, dropout=0.0, seed=0):
        self.tgj = input_texts(df, input_mode if input_mode not in ("text", "t") else "tgj")
        self.plain = df["plain_text"].tolist()
        self.labels = df["label_id"].tolist()
        self.tok, self.max_len, self.mode, self.dropout = tok, max_len, input_mode, dropout
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        use_plain = self.mode in ("text", "t") or (self.dropout > 0 and self.rng.random() < self.dropout)
        enc = self.tok(self.plain[i] if use_plain else self.tgj[i], truncation=True, max_length=self.max_len)
        enc["labels"] = self.labels[i]
        return enc


def metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
            "weighted_f1": f1_score(labels, preds, average="weighted", zero_division=0)}


class WeightedTrainer(Trainer):
    class_weights = None

    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        labels = inputs.pop("labels")
        out = model(**inputs)
        loss = torch.nn.functional.cross_entropy(out.logits.float(), labels,
                                                 weight=self.class_weights.to(out.logits.device))
        return (loss, out) if return_outputs else loss


def train(args):
    df = pd.concat([load_labeled(p) for p in args.train_csv], ignore_index=True)
    df = apply_merge(df, args.merge_labels)
    # Mismo criterio que reach.train: 10 % estratificado de train para elegir la mejor época.
    eval_df = df.groupby("label_id").sample(frac=0.1, random_state=args.seed)
    train_df = df.drop(eval_df.index)
    print(f"train {len(train_df)} | eval {len(eval_df)} | entrada {args.input} | dropout {args.rationale_dropout}",
          flush=True)

    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSequenceClassification.from_pretrained(args.base, num_labels=len(LABELS), id2label=ID2LABEL,
                                                               label2id=LABEL2ID)
    targs = TrainingArguments(
        output_dir=args.output_dir, num_train_epochs=args.epochs, per_device_train_batch_size=8,
        per_device_eval_batch_size=16, gradient_accumulation_steps=2, learning_rate=2e-5, warmup_steps=0.1,
        weight_decay=0.01, eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="weighted_f1", logging_steps=50, seed=args.seed,
        bf16=True, report_to=[], dataloader_num_workers=4)
    tcls = Trainer
    if args.class_weight == "balanced":
        counts = np.bincount(train_df["label_id"], minlength=len(LABELS)).astype(float)
        w = np.where(counts > 0, counts.sum() / (len(LABELS) * np.maximum(counts, 1)), 0.0)
        WeightedTrainer.class_weights = torch.tensor(w, dtype=torch.float)
        tcls = WeightedTrainer
        print("pesos por clase", dict(zip(LABELS, np.round(w, 3))), flush=True)
    trainer = tcls(
        model=model, args=targs, compute_metrics=metrics, data_collator=DataCollatorWithPadding(tok),
        train_dataset=EncDataset(train_df, tok, args.max_len, args.input, args.rationale_dropout, args.seed),
        eval_dataset=EncDataset(eval_df, tok, args.max_len, args.input))
    trainer.train()
    final = os.path.join(args.output_dir, "final")
    trainer.save_model(final)
    tok.save_pretrained(final)
    with open(os.path.join(final, "reach_train_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    # Los checkpoints intermedios pesan ~600 MB cada uno; con el modelo final basta.
    for d in os.listdir(args.output_dir):
        if d.startswith("checkpoint-"):
            os.system(f"rm -rf '{os.path.join(args.output_dir, d)}'")
    print(f"modelo guardado en {final}")


@torch.no_grad()
def run_probs(model, tok, texts, args, device):
    probs = np.zeros((len(texts), len(LABELS)), dtype=np.float32)
    order = np.argsort([len(t) for t in texts])
    for s in range(0, len(texts), args.batch_size):
        idx = order[s:s + args.batch_size]
        enc = tok([texts[i] for i in idx], truncation=True, max_length=args.max_len, padding=True,
                  return_tensors="pt").to(device)
        probs[idx] = torch.softmax(model(**enc).logits.float(), dim=-1).cpu().numpy()
    return probs


@torch.no_grad()
def predict(args):
    df = load_labeled(args.test_csv)
    df = apply_merge(df, args.merge_labels)
    if args.n_rows:
        df = df.head(args.n_rows)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir, dtype=torch.bfloat16).to(device).eval()
    texts = input_texts(df, args.input)
    order = np.argsort([len(t) for t in texts])  # lotes de largo parecido
    probs = np.zeros((len(texts), len(LABELS)), dtype=np.float32)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for s in range(0, len(texts), args.batch_size):
        idx = order[s:s + args.batch_size]
        enc = tok([texts[i] for i in idx], truncation=True, max_length=args.max_len, padding=True,
                  return_tensors="pt").to(device)
        probs[idx] = torch.softmax(model(**enc).logits.float(), dim=-1).cpu().numpy()
    if device == "cuda":
        torch.cuda.synchronize()
    wall = time.time() - t0

    out = pd.DataFrame({"text": df["text"], "type": df["type"]})
    for k, label in enumerate(LABELS):
        out[f"p_{label}"] = probs[:, k]
    out["pred"] = [ID2LABEL[i] for i in probs.argmax(1)]
    if args.mask:
        # Enmascarar la evidencia del especialista de la clase predicha (y, como control, la de otro
        # especialista elegido al azar) y volver a predecir: ¿cambia la etiqueta?
        rng = np.random.default_rng(0)
        rows = list(df.iterrows())
        sel = [p if p != "none" else None for p in out["pred"]]
        other = [rng.choice([i for i in INTENTS if i != p]) if p else None for p in sel]
        for tag, which in (("masksel", sel), ("maskrand", other)):
            mt = [component_text(r, "tgj", masked=w) if w else texts[k] for k, ((_, r), w) in enumerate(zip(rows, which))]
            pm = run_probs(model, tok, mt, args, device)
            out[f"pred_{tag}"] = [ID2LABEL[i] for i in pm.argmax(1)]
            out[f"p_pred_{tag}"] = pm[np.arange(len(pm)), probs.argmax(1)]
        out["p_pred"] = probs[np.arange(len(probs)), probs.argmax(1)]
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    y, p = df["label_id"].values, probs.argmax(1)
    labs = sorted(set(y) | set(p)) if args.merge_labels else list(range(len(LABELS)))
    res = {"model_dir": args.model_dir, "test_csv": args.test_csv, "input": args.input, "n": len(df),
           "accuracy": accuracy_score(y, p),
           "macro_f1": f1_score(y, p, average="macro", labels=labs, zero_division=0),
           "weighted_f1": f1_score(y, p, average="weighted", labels=labs, zero_division=0),
           "wall_s": wall, "ms_per_message": 1000 * wall / max(len(df), 1)}
    with open(args.out_csv.replace(".csv", ".metrics.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--train_csv", nargs="+", required=True)
    t.add_argument("--output_dir", required=True)
    t.add_argument("--input", choices=["tgj", "text", *COMPONENT_INPUTS], default="tgj")
    t.add_argument("--rationale_dropout", type=float, default=0.0)
    t.add_argument("--epochs", type=float, default=4.0)
    t.add_argument("--max_len", type=int, default=1024)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--base", default=BASE, help="checkpoint base (p. ej. roberta-base para la fila RoBERTa)")
    t.add_argument("--merge_labels", nargs="*", default=None)
    t.add_argument("--class_weight", choices=["none", "balanced"], default="none")
    p = sub.add_parser("predict")
    p.add_argument("--model_dir", required=True)
    p.add_argument("--test_csv", required=True)
    p.add_argument("--out_csv", required=True)
    p.add_argument("--input", choices=["tgj", "text", *COMPONENT_INPUTS], default="tgj")
    p.add_argument("--max_len", type=int, default=1024)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--n_rows", type=int, default=None)
    p.add_argument("--merge_labels", nargs="*", default=None)
    p.add_argument("--mask", action="store_true", help="re-predice enmascarando la evidencia del especialista elegido")
    args = ap.parse_args()
    train(args) if args.cmd == "train" else predict(args)


if __name__ == "__main__":
    main()

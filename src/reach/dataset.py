"""
Build the concatenated T+G+J input sequence (raw text + the target group
and justification extracted by each of the five intent-specialist agents)
and wrap it in a torch Dataset ready for the Longformer classifier.

The evidence block format mirrors the one used for the paper's judge-based
aggregation experiments, so a row's model input reads:

    <raw text>

    [derogation] target_group="..." | justification="..."
    [animosity] target_group="..." | justification="..."
    [dehumanization] target_group="..." | justification="..."
    [threatening] target_group="..." | justification="..."
    [support] target_group="..." | justification="..."

Binary verdicts (`pred_<intent>`) and confidence scores are intentionally
NOT included in the model input - the classifier is trained to predict the
intent from the extracted evidence itself, not to copy the specialists'
own verdicts.
"""

from __future__ import annotations

import pandas as pd
import torch
from torch.utils.data import Dataset

from .prompts import INTENTS
from .utils import LABEL2ID, LABEL_COLUMN


def build_tgj_text(row: pd.Series) -> str:
    lines = [str(row["text"]), ""]
    for intent in INTENTS:
        target = row.get(f"target_group_{intent}")
        justification = row.get(f"justification_{intent}")
        target = "n/a" if pd.isna(target) else str(target)
        justification = "n/a" if pd.isna(justification) else str(justification)
        lines.append(f'[{intent}] target_group="{target}" | justification="{justification}"')
    return "\n".join(lines)


def load_enriched_dataframe(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(str).str.strip().str.lower()
    missing_label = ~df[LABEL_COLUMN].isin(LABEL2ID.keys())
    if missing_label.any():
        df = df[~missing_label].reset_index(drop=True)
    df["tgj_text"] = df.apply(build_tgj_text, axis=1)
    df["label_id"] = df[LABEL_COLUMN].map(LABEL2ID)
    return df


class TGJDataset(Dataset):
    """Tokenized (text, label) pairs ready for `LongformerForSequenceClassification`."""

    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int = 1024):
        self.texts = df["tgj_text"].tolist()
        self.labels = df["label_id"].tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

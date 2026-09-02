"""Shared constants and small helpers used across the pipeline."""

from __future__ import annotations

import os

from .prompts import INTENTS, LABELS  # noqa: F401  (re-exported)

# Unified label taxonomy shared by both datasets (DH and PLEAD are mapped to
# the same six classes so a single pipeline/model config works for either).
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}

# HuggingFace Hub repos published alongside the paper.
HF_DATASET_REPOS = {
    "dh": "afcarvallo/reach-dh",
    "plead": "afcarvallo/reach-plead",
}
HF_MODEL_REPOS = {
    "dh": "afcarvallo/reach-dh-longformer",
    "plead": "afcarvallo/reach-plead-longformer",
}

# Filenames inside each dataset repo.
HF_DATASET_FILES = {
    "dh": {"train": "DH_Train_meta_cot_one_shot_full.csv", "test": "DH_test_meta_cot_one_shot_full.csv"},
    "plead": {"train": "PLEAD_Train_meta_cot_one_shot_full.csv", "test": "PLEAD_Test_meta_cot_one_shot_full.csv"},
}

# Ground-truth label column: DH uses `type`, PLEAD uses `rule` in its raw
# columns but also carries a unified `type` column - we standardize on
# `type` for both so downstream code does not need per-dataset branches.
LABEL_COLUMN = "type"

BASE_LONGFORMER_MODEL = "allenai/longformer-base-4096"


def project_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def data_dir(*parts: str) -> str:
    path = os.path.join(project_root(), "data", *parts)
    os.makedirs(os.path.dirname(path) if os.path.splitext(path)[1] else path, exist_ok=True)
    return path

"""
Download the datasets and/or the published fine-tuned models from the
Hugging Face Hub.

The dataset repos already contain the T+G+J enrichment used in the paper
(one row per instance, with `target_group_<intent>`, `justification_<intent>`
and `confidence_<intent>` columns for each of the five intents). They are
downloaded as-is so you can go straight to `dataset.py` / `train.py`; run
`enrich.py` separately if you want to regenerate that enrichment from
scratch (e.g. on new data, or to verify determinism).

Usage:
    python -m reach.download --dataset dh --what datasets
    python -m reach.download --dataset plead --what model
    python -m reach.download --dataset dh --what both
"""

from __future__ import annotations

import argparse
import os

from huggingface_hub import hf_hub_download, snapshot_download

from .utils import HF_DATASET_FILES, HF_DATASET_REPOS, HF_MODEL_REPOS, project_root


def download_datasets(dataset: str) -> None:
    out_dir = os.path.join(project_root(), "data", dataset)
    os.makedirs(out_dir, exist_ok=True)
    repo_id = HF_DATASET_REPOS[dataset]
    for split, fname in HF_DATASET_FILES[dataset].items():
        path = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=fname,
                                local_dir=out_dir)
        print(f"[{dataset}/{split}] downloaded to {path}")


def download_model(dataset: str) -> None:
    out_dir = os.path.join(project_root(), "models", f"{dataset}-longformer-pretrained")
    os.makedirs(out_dir, exist_ok=True)
    repo_id = HF_MODEL_REPOS[dataset]
    path = snapshot_download(repo_id=repo_id, local_dir=out_dir)
    print(f"[{dataset}] published model downloaded to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["dh", "plead"])
    parser.add_argument("--what", default="datasets", choices=["datasets", "model", "both"])
    args = parser.parse_args()

    if args.what in ("datasets", "both"):
        download_datasets(args.dataset)
    if args.what in ("model", "both"):
        download_model(args.dataset)


if __name__ == "__main__":
    main()

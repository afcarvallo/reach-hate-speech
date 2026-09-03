# REACH: Reasoning-Enriched Agent Context for Hate Speech Intent Classification

REACH classifies the **intent** behind a piece of hate speech (`derogation`,
`animosity`, `dehumanization`, `threatening`, `support`, or `none`) by first
running the text through five specialized LLM classifiers — one per intent —
each of which extracts the **target group** it identifies and a natural-language
**justification** for its verdict. The raw text is then concatenated with all
five (target group, justification) pairs (**T+G+J**) and fed to a
fine-tuned **Longformer** classifier, which outputs the final intent label.

This repository contains the full, minimal pipeline behind that method:

1. **Enrich** — call an LLM with five intent-specialist prompts to produce
   the T+G+J evidence for every instance (`reach.enrich`).
2. **Train** — fine-tune a Longformer classifier on the T+G+J-enriched
   training split (`reach.train`).
3. **Evaluate** — run inference with the trained classifier on the
   T+G+J-enriched test split and report Accuracy / Macro-F1 / Weighted-F1
   (`reach.evaluate`).

It does **not** include the paper's LLM-as-a-judge or majority-vote
aggregation baselines — this repo is scoped to the enrichment + supervised
classifier pipeline only.

## Results

Weighted F1 of the supervised T+G+J classifier trained by this pipeline,
on the DH ([DynaHate](https://github.com/bvidgen/Dynamically-Generated-Hate-Speech-Dataset))
and [PLEAD](https://aclanthology.org/2022.emnlp-main.653/) test sets:

| Dataset | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| DH    | 0.80 | 0.65 | 0.79 |
| PLEAD | 0.76 | 0.74 | 0.75 |

## Repository structure

```
reach-hate-speech/
├── configs/config.yaml       # default hyperparameters (mirrored by CLI flags)
├── src/reach/
│   ├── prompts.py            # the 5 intent-specialist prompts + output schemas
│   ├── enrich.py             # LLM enrichment: text -> T+G+J
│   ├── dataset.py            # T+G+J text formatting + torch Dataset
│   ├── train.py              # Longformer fine-tuning
│   ├── evaluate.py           # inference + Acc/Macro-F1/Weighted-F1
│   ├── download.py           # fetch datasets/models from the Hugging Face Hub
│   └── utils.py              # shared constants (label maps, repo ids)
├── scripts/run_pipeline.sh   # end-to-end example: download -> enrich -> train -> evaluate
├── requirements.txt
└── .env.example
```

## Setup

```bash
git clone <this-repo-url>
cd reach-hate-speech
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .                 # makes the `reach` package importable

cp .env.example .env
# then edit .env and set OPENAI_API_KEY (only required for reach.enrich)
```

Requires Python >= 3.9. A GPU (or Apple Silicon MPS) is strongly recommended
for `reach.train`; `reach.evaluate` and `reach.enrich` run fine on CPU, just
slower.

## Data & model licensing

The published datasets and models on the Hugging Face Hub
([`afcarvallo/reach-dh`](https://huggingface.co/datasets/afcarvallo/reach-dh),
[`afcarvallo/reach-plead`](https://huggingface.co/datasets/afcarvallo/reach-plead),
[`afcarvallo/reach-dh-longformer`](https://huggingface.co/afcarvallo/reach-dh-longformer),
[`afcarvallo/reach-plead-longformer`](https://huggingface.co/afcarvallo/reach-plead-longformer))
are derived from the DynaHate and PLEAD research datasets. Check their
original licenses/usage terms before redistributing the enriched data
further. The code in this repository is MIT-licensed (see `LICENSE`).

## Usage

Every script can also be run as `python -m reach.<name> --help` for the
full flag list.

### 1. Download the data

The Hub datasets already ship with T+G+J enrichment precomputed (so you can
skip straight to step 3 if you just want to train/evaluate):

```bash
python -m reach.download --dataset dh --what datasets
# -> data/dh/DH_Train_meta_cot_one_shot_full.csv
# -> data/dh/DH_test_meta_cot_one_shot_full.csv
```

Pass `--what model` (or `both`) to also fetch the published fine-tuned
checkpoint, e.g. to run `reach.evaluate` without training anything yourself:

```bash
python -m reach.download --dataset dh --what model
# -> models/dh-longformer-pretrained/
```

### 2. Enrich (regenerate T+G+J from scratch)

Only needed if you want to reproduce the enrichment step itself (e.g. to
verify it, or to run the same prompts on new data) — the downloaded CSVs
already contain it. Requires only a `text` column in the input CSV; calls
`OPENAI_API_KEY` once per intent per row (5 calls/row) with structured
outputs, checkpointing progress so a long run can be resumed:

```bash
python -m reach.enrich \
  --input data/dh/DH_test_meta_cot_one_shot_full.csv \
  --output data/dh/DH_test_enriched.csv \
  --model gpt-4o --workers 10
```

Each of the five intents is detected independently, so this produces (for
`derogation`, `animosity`, `dehumanization`, `threatening`, `support`):
`pred_<intent>` (bool), `target_group_<intent>`, `main_type_<intent>`,
`justification_<intent>`, `confidence_<intent>` (self-reported, 0-1).

### 3. Train the Longformer classifier

```bash
python -m reach.train \
  --dataset dh \
  --output_dir models/dh-longformer \
  --epochs 4
```

The model input for each instance is the raw text followed by the target
group and justification extracted for each of the five intents (never the
specialists' binary verdicts or confidence — the classifier learns to
predict intent from the extracted evidence itself). See
`reach.dataset.build_tgj_text` for the exact format. Training uses
`allenai/longformer-base-4096` by default; see `configs/config.yaml` for
all defaults, which are documented, reasonable choices for this task/model
size rather than a guaranteed bit-for-bit reproduction of the checkpoints
published on the Hub (the original training configuration was not
preserved).

**No GPU handy?** [`notebooks/train_on_colab.ipynb`](notebooks/train_on_colab.ipynb)
runs this same step end-to-end on a free Colab GPU and publishes the
resulting checkpoint straight to the Hub -
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/afcarvallo/reach-hate-speech/blob/main/notebooks/train_on_colab.ipynb).
It also verifies the checkpoint isn't truncated (with `safetensors.safe_open`)
both before and after publishing - do this for any checkpoint you publish,
large-file transfers (e.g. through a Drive re-upload) can silently produce
a `model.safetensors` that looks complete but fails to load.

### 4. Evaluate on the enriched test set

```bash
python -m reach.evaluate \
  --dataset dh \
  --model_dir models/dh-longformer \
  --output_csv data/dh/dh_test_predictions.csv
```

Prints Accuracy, Macro-F1, Weighted-F1, and a full per-class
`sklearn.metrics.classification_report`. Works the same way against the
published pretrained checkpoint (`--model_dir models/dh-longformer-pretrained`
after `reach.download --what model`) to reproduce the numbers in the
Results table above without training anything.

### End-to-end

```bash
scripts/run_pipeline.sh dh      # or: scripts/run_pipeline.sh plead
```

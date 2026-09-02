#!/usr/bin/env bash
# End-to-end example: download -> enrich (regenerate T+G+J via the prompt) ->
# train -> evaluate, for one dataset.
#
# Usage: scripts/run_pipeline.sh dh
#        scripts/run_pipeline.sh plead
set -euo pipefail

DATASET="${1:?Usage: run_pipeline.sh <dh|plead>}"

case "$DATASET" in
  dh)    TRAIN_FILE="DH_Train_meta_cot_one_shot_full.csv";    TEST_FILE="DH_test_meta_cot_one_shot_full.csv" ;;
  plead) TRAIN_FILE="PLEAD_Train_meta_cot_one_shot_full.csv"; TEST_FILE="PLEAD_Test_meta_cot_one_shot_full.csv" ;;
  *) echo "Unknown dataset: $DATASET (expected dh or plead)"; exit 1 ;;
esac

echo "== 1/4 Downloading $DATASET datasets from the Hub =="
python -m reach.download --dataset "$DATASET" --what datasets

echo "== 2/4 Regenerating T+G+J enrichment via the intent prompts (calls OpenAI) =="
python -m reach.enrich \
  --input "data/$DATASET/$TRAIN_FILE" \
  --output "data/$DATASET/${DATASET}_train_enriched.csv"
python -m reach.enrich \
  --input "data/$DATASET/$TEST_FILE" \
  --output "data/$DATASET/${DATASET}_test_enriched.csv"

echo "== 3/4 Fine-tuning Longformer on the enriched training split =="
python -m reach.train \
  --dataset "$DATASET" \
  --train_csv "data/$DATASET/${DATASET}_train_enriched.csv" \
  --output_dir "models/${DATASET}-longformer"

echo "== 4/4 Evaluating on the enriched test split =="
python -m reach.evaluate \
  --dataset "$DATASET" \
  --test_csv "data/$DATASET/${DATASET}_test_enriched.csv" \
  --model_dir "models/${DATASET}-longformer" \
  --output_csv "data/$DATASET/${DATASET}_test_predictions.csv"

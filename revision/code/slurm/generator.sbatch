#!/bin/bash
# Experimento 1: cambiar el generador de justificaciones por un LLM abierto (mismo codebook).
#   - evidencia de test y train con el modelo abierto (vLLM, 5 especialistas)
#   - Longformer reentrenado con esa evidencia (REACH 100 % abierto), evaluado con su evidencia y,
#     en cruce, con la de GPT-4o
# El clasificador fijo (tgj_gpt4o) evaluado con esta evidencia se corre en crosseval.sbatch.
#   sbatch --export=ALL,MODEL=Qwen/Qwen3.5-9B,TAG=qwen35_9b slurm/generator.sbatch
#   modelo grande en 2 GPUs: sbatch --gres=gpu:2 --export=ALL,MODEL=Qwen/Qwen3.5-27B,TAG=qwen35_27b,TP=2 slurm/generator.sbatch
#SBATCH --job-name=reach_gen
#SBATCH --comment="REACH revision: regenerar justificaciones con LLM abierto (vLLM) y reentrenar Longformer"
#SBATCH --partition=gpu
#SBATCH --qos=regular
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=${REACH_HOME}/logs/%x_%j.out
set -euo pipefail
source ${REACH_HOME}/env_reach.sh
cd "$CODE"
: "${MODEL:?falta MODEL}" "${TAG:?falta TAG}"
mkdir -p "$RX/data/$TAG"

enrich() {  # dataset split
  step "enrich_${TAG}_$1_$2" "$PY" enrich_vllm.py --model "$MODEL" --mode codebook --tp "${TP:-1}" \
    --input "$(csv gpt4o "$1" "$2")" --output "$(csv "$TAG" "$1" "$2")"
}

for ds in plead dh; do enrich "$ds" test; done
for ds in plead dh; do enrich "$ds" train; done
for ds in plead dh; do
  step "train_tgj_${TAG}_${ds}" "$PY" longformer.py train --train_csv "$(csv "$TAG" "$ds" train)" \
    --input tgj --output_dir "$RX/models/tgj_${TAG}_${ds}"
  predict "$RX/models/tgj_${TAG}_${ds}/final" "$ds" "$TAG" tgj "tgj_${TAG}"
  predict "$RX/models/tgj_${TAG}_${ds}/final" "$ds" gpt4o tgj "tgj_${TAG}"
done
echo "listo: generador $TAG"

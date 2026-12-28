#!/bin/bash
# Experimento 1 (segunda parte): aumentar el entrenamiento con justificaciones de varios generadores.
# Longformer entrenado con la unión GPT-4o + Qwen3.5-9B + Llama-3.1-8B (cada texto aparece 3 veces con
# evidencia distinta; 2 épocas para igualar pasos) y evaluado con la evidencia de cada generador.
# Requiere que hayan terminado los dos generator.sbatch.
#   sbatch --dependency=afterok:<qwen>:<llama> slurm/aug.sbatch
#SBATCH --job-name=reach_aug
#SBATCH --comment="REACH revision: Longformer con justificaciones aumentadas de varios LLMs"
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
GENS="gpt4o qwen35_9b llama31_8b"

for ds in plead dh; do
  trains=(); for g in $GENS; do trains+=("$(csv "$g" "$ds" train)"); done
  step "train_aug_${ds}" "$PY" longformer.py train --train_csv "${trains[@]}" --input tgj --epochs 2 \
    --output_dir "$RX/models/aug_${ds}"
  for g in $GENS; do predict "$RX/models/aug_${ds}/final" "$ds" "$g" tgj aug; done
done
echo "listo: aug"

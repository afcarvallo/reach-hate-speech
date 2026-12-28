#!/bin/bash
# Clasificador fijo (Longformer T+G+J entrenado con evidencia GPT-4o) evaluado con la evidencia de test
# de cada generador: Qwen3.5-9B y Llama-3.1-8B con codebook, y los dos estudiantes LoRA.
# Solo inferencia del Longformer (minutos). Va al final, con dependencia de base, generadores y student.
#   sbatch --dependency=afterok:<base>:<qwen>:<llama>:<student> slurm/crosseval.sbatch
#SBATCH --job-name=reach_crosseval
#SBATCH --comment="REACH revision: clasificador fijo GPT-4o evaluado con evidencia de LLMs abiertos"
#SBATCH --partition=gpu
#SBATCH --qos=regular
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=${REACH_HOME}/logs/%x_%j.out
set -euo pipefail
source ${REACH_HOME}/env_reach.sh
cd "$CODE"

for ds in plead dh; do
  for ev in ${EVS:-qwen35_9b llama31_8b student_intent student_joint}; do
    predict "$(fixed "$ds")" "$ds" "$ev" tgj tgj_gpt4o
  done
done
echo "listo: crosseval"

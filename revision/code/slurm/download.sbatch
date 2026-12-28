#!/bin/bash
# Descarga un modelo de HF al cache de /workspace1 (sin GPU).
#   sbatch --export=ALL,MODEL=Qwen/Qwen3.5-27B slurm/download.sbatch
#SBATCH --job-name=reach_download
#SBATCH --comment="REACH revision: descargar pesos de LLM abierto para generar justificaciones"
#SBATCH --partition=gpu
#SBATCH --qos=cpu-only
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=${REACH_HOME}/logs/%x_%j.out
set -euo pipefail
source ${REACH_HOME}/env_reach.sh
: "${MODEL:?falta MODEL}"
"$PY" -c "from huggingface_hub import snapshot_download as d; print(d('$MODEL', allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja']))"
du -sh "$HF_HUB_CACHE"

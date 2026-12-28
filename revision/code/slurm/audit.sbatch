#!/bin/bash
# Análisis sin GPU de la revisión TCSS (audit.py): solapamiento DH<->PLEAD, clasificador de veredictos,
# PLEAD a 5 etiquetas, desacuerdo veredicto/etiqueta, consistencia de GPT-4o, bootstrap y tokens o200k.
#   sbatch slurm/audit.sbatch
#SBATCH --job-name=reach_audit
#SBATCH --comment="REACH revision TCSS: auditoria de solapamiento y analisis sin GPU"
#SBATCH --partition=gpu
#SBATCH --qos=cpu-only
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=${REACH_HOME}/logs/%x_%j.out
set -euo pipefail
source ${REACH_HOME}/env_reach.sh
cd "$CODE"
"$PY" -c "import tiktoken" 2>/dev/null || "$PY" -m pip install --target "$RX/pylib" tiktoken -q
"$PY" audit.py

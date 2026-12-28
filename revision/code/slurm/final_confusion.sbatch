#!/bin/bash
# Estadística final de la revisión (final_confusion.py) sobre las predicciones preds_rev: bootstrap, McNemar, IC por clase, enmascarado.
#   sbatch slurm/audit.sbatch
#SBATCH --job-name=reach_final_confusion
#SBATCH --comment="REACH revision TCSS: estadistica final sobre preds_rev"
#SBATCH --partition=gpu
#SBATCH --qos=cpu-only
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=${REACH_HOME}/logs/%x_%j.out
set -euo pipefail
source ${REACH_HOME}/env_reach.sh
cd "$CODE"

"$PY" final_confusion.py

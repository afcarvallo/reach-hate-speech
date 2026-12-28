#!/bin/bash
#SBATCH --job-name=reach_tx
#SBATCH --comment="REACH revision TCSS: agrega metricas de transferencia a CAD y EDOS"
#SBATCH --partition=gpu
#SBATCH --qos=cpu-only
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=${REACH_HOME}/logs/%x_%j.out
source ${REACH_HOME}/env_reach.sh
cd "$CODE" && "$PY" transfer_ext.py

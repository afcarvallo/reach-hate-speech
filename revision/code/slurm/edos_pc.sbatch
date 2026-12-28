#!/bin/bash
#SBATCH --job-name=reach_pc
#SBATCH --comment="REACH revision TCSS: F1 por clase en transferencia a CAD y EDOS"
#SBATCH --partition=gpu
#SBATCH --qos=cpu-only
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=${REACH_HOME}/logs/%x_%j.out
source ${REACH_HOME}/env_reach.sh
cd "$CODE" && "$PY" edos_perclass.py

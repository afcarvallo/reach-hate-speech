#!/bin/bash
#SBATCH --job-name=reach_mix
#SBATCH --comment="REACH revision TCSS: armar entradas con un backbone por especialista (CPU)"
#SBATCH --partition=gpu
#SBATCH --qos=cpu-only
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=${REACH_HOME}/logs/%x_%j.out
set -euo pipefail
source ${REACH_HOME}/env_reach.sh
cd "$CODE"
"$PY" build_mix.py --name mix_g4o --assign derogation=gpt4o animosity=qwen35_27b dehumanization=qwen35_9b \
  threatening=llama31_8b support=gpt4o
"$PY" build_mix.py --name mix_open --assign derogation=qwen35_27b animosity=qwen35_9b dehumanization=llama31_8b \
  threatening=qwen35_27b support=qwen35_9b

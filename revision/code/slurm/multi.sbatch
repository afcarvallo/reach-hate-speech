#!/bin/bash
# Experimento 1 (tercera parte): la entrada del Longformer lleva las justificaciones de VARIOS generadores
# a la vez (build_multi.py), max_len 2048. Se entrena y evalúa con la misma combinación.
#   sbatch --export=ALL,NAME=multi_g4o_q9b,GENS="gpt4o qwen35_9b" slurm/multi.sbatch
#SBATCH --job-name=reach_multi
#SBATCH --comment="REACH revision: Longformer con justificaciones de varios LLMs en la misma entrada"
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
: "${NAME:?falta NAME}" "${GENS:?falta GENS}"
step "build_$NAME" "$PY" build_multi.py --name "$NAME" --gens $GENS
for ds in plead dh; do
  step "train_${NAME}_${ds}" "$PY" longformer.py train --train_csv "$(csv "$NAME" "$ds" train)" --input tgj \
    --max_len 2048 --output_dir "$RX/models/${NAME}_${ds}"
  predict "$RX/models/${NAME}_${ds}/final" "$ds" "$NAME" tgj "$NAME" 2048
done
echo "listo: $NAME"

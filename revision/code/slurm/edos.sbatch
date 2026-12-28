#!/bin/bash
# Corpus de solo test (R1.6.3, R3.1): EDOS (Kirk et al., SemEval 2023; Reddit y Gab), especialistas GPT-4o vía Batch API.
# Para una semilla: entrena en DH y en PLEAD (T+G+J y solo texto) y predice el test de EDOS, sin datos de EDOS.
# Misma configuración que revision.sbatch (4096 tokens, 3 épocas). Cada modelo se borra tras predecir.
#   sbatch --export=ALL,SEED=42 slurm/edos.sbatch
#SBATCH --job-name=reach_edos
#SBATCH --comment="REACH revision TCSS: transferencia a EDOS (solo test)"
#SBATCH --partition=gpu
#SBATCH --qos=regular
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=${REACH_HOME}/logs/%x_%j.out
set -euo pipefail
source ${REACH_HOME}/env_reach.sh
cd "$CODE"
: "${SEED:?falta SEED}"
M=$RX/models/edos; P=$RX/preds_rev/edos; mkdir -p "$M" "$P"
ETE=$RX/data/gpt4o/EDOS/EDOS_test_meta_cot_one_shot_full.csv

# run <nombre> <train_csv> <input>: entrena y predice el test de EDOS con la misma entrada
run() {
  local name=$1 tr=$2 inp=$3 tag=${1}_s${SEED} d=$M/${1}_s${SEED}
  [[ -f $RX/markers/edos_$tag.done ]] && { echo "ya hecho: $tag"; return; }
  step "edos_train_$tag" "$PY" longformer.py train --train_csv "$tr" --input "$inp" --seed "$SEED" --max_len 4096 \
    --epochs 3 --output_dir "$d"
  "$PY" longformer.py predict --model_dir "$d/final" --test_csv "$ETE" --input "$inp" --max_len 4096 \
    --out_csv "$P/${name}_s${SEED}__${inp}__EDOS_test.csv"
  rm -rf "$d"; touch "$RX/markers/edos_$tag.done"
}

run dh2edos     "$(csv gpt4o dh train)"    tgj
run dh2edos_t   "$(csv gpt4o dh train)"    t
run plead2edos  "$(csv gpt4o plead train)" tgj
run plead2edos_t "$(csv gpt4o plead train)" t
echo "listo: EDOS seed $SEED"

#!/bin/bash
# Tercer corpus (R1.6.3): CAD (Vidgen et al., NAACL 2021; Reddit), especialistas GPT-4o vía Batch API.
# Para una semilla: REACH y solo texto entrenados en CAD; transferencia DH->CAD y PLEAD->CAD (T+G+J y solo texto).
# Misma configuración que revision.sbatch (4096 tokens, 3 épocas). Cada modelo se borra tras predecir.
#   sbatch --export=ALL,SEED=42 slurm/cad.sbatch
#SBATCH --job-name=reach_cad
#SBATCH --comment="REACH revision TCSS: tercer corpus CAD (in-domain y transferencia)"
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
M=$RX/models/cad; P=$RX/preds_rev/cad; mkdir -p "$M" "$P"
CTR=$RX/data/gpt4o/CAD/CAD_train_meta_cot_one_shot_full.csv
CTE=$RX/data/gpt4o/CAD/CAD_test_meta_cot_one_shot_full.csv

# run <nombre> <train_csv> <input>: entrena y predice el test de CAD con la misma entrada
run() {
  local name=$1 tr=$2 inp=$3 tag=${1}_s${SEED} d=$M/${1}_s${SEED}
  [[ -f $RX/markers/cad_$tag.done ]] && { echo "ya hecho: $tag"; return; }
  step "cad_train_$tag" "$PY" longformer.py train --train_csv "$tr" --input "$inp" --seed "$SEED" --max_len 4096 \
    --epochs 3 --output_dir "$d"
  "$PY" longformer.py predict --model_dir "$d/final" --test_csv "$CTE" --input "$inp" --max_len 4096 \
    --out_csv "$P/${name}_s${SEED}__${inp}__CAD_test.csv"
  rm -rf "$d"; touch "$RX/markers/cad_$tag.done"
}

run cad_tgj   "$CTR"                      tgj
run cad_t     "$CTR"                      t
run dh2cad    "$(csv gpt4o dh train)"     tgj
run dh2cad_t  "$(csv gpt4o dh train)"     t
run plead2cad "$(csv gpt4o plead train)"  tgj
run plead2cad_t "$(csv gpt4o plead train)" t
echo "listo: CAD seed $SEED"

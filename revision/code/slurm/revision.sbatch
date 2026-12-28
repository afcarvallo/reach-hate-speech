#!/bin/bash
# Revisión TCSS: todos los Longformer nuevos para una (DS, SEED), con la configuración del paper
# (max_len 4096, 3 épocas; la mejor época se elige con 10 % estratificado del train porque las validaciones
# oficiales no tienen evidencia GPT-4o). Cada modelo se entrena, predice y se BORRA (cuota de /workspace1).
#   A  ablación T, G, J, T+G, T+J, G+J, T+G+J (T+G+J además: enmascarado y predicción en el otro corpus)  R3.6, R3.5
#   B  mismo T+G+J con Longformer a 512 tokens y con RoBERTa-base (512)                                    R3.4
#   C  PLEAD a 5 etiquetas (T+G+J y T); pesos por clase balanceados (T+G+J)                                R3.2, R1.5
#   D  transferencia con familias disjuntas (train fuente sin las familias del test destino)              R3.1
#   E  un backbone distinto por especialista (mix_g4o, mix_open)                                          R1.4
#   sbatch --export=ALL,DS=plead,SEED=42 slurm/revision.sbatch
#SBATCH --job-name=reach_rev
#SBATCH --comment="REACH revision TCSS: ablacion con semillas, 512 vs 4096, 5 etiquetas, transferencia disjunta"
#SBATCH --partition=gpu
#SBATCH --qos=regular
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=23:00:00
#SBATCH --output=${REACH_HOME}/logs/%x_%j.out
set -euo pipefail
source ${REACH_HOME}/env_reach.sh
cd "$CODE"
: "${DS:?falta DS}" "${SEED:?falta SEED}"
OTHER=$([[ $DS == dh ]] && echo plead || echo dh)
M=$RX/models/rev; P=$RX/preds_rev; mkdir -p "$M" "$P/$DS" "$P/$OTHER"
TR=$(csv gpt4o "$DS" train); TE=$(csv gpt4o "$DS" test); TEO=$(csv gpt4o "$OTHER" test)

# run <nombre> <max_len> <args de train...> -- <test_csv:input:out_ds[:flags] ...>
run() {
  local name=$1 ml=$2; shift 2
  local targs=(); while [[ $1 != -- ]]; do targs+=("$1"); shift; done; shift
  local tag=${name}_s${SEED}_${DS} d=$M/${name}_s${SEED}_${DS}
  [[ -f $RX/markers/rev_$tag.done ]] && { echo "ya hecho: $tag"; return; }
  step "rev_train_$tag" "$PY" longformer.py train "${targs[@]}" --seed "$SEED" --max_len "$ml" --epochs 3 \
    --output_dir "$d"
  for spec in "$@"; do
    IFS=: read -r tcsv inp ods flags <<< "$spec"
    local suffix; suffix=$(basename "$tcsv" .csv | tr -c 'A-Za-z0-9_\n' '_')
    # predicciones sobre el otro corpus llevan _from<DS> (antes chocaban con las in-domain del otro job)
    [[ $ods != "$DS" ]] && suffix="${suffix}_from${DS}"
    "$PY" longformer.py predict --model_dir "$d/final" --test_csv "$tcsv" --input "$inp" --max_len "$ml" \
      ${flags//,/ } --out_csv "$P/$ods/${name}_s${SEED}__${inp}__${suffix}.csv"
  done
  rm -rf "$d"; touch "$RX/markers/rev_$tag.done"
}

# A. Ablación
for inp in t g j tg tj gj; do
  run abl_$inp 4096 --train_csv "$TR" --input $inp -- "$TE:$inp:$DS"
done
run abl_tgj 4096 --train_csv "$TR" --input tgj -- "$TE:tgj:$DS:--mask" "$TE:text:$DS" "$TEO:tgj:$OTHER"

# B. Codificador y truncamiento
run lf512 512 --train_csv "$TR" --input tgj -- "$TE:tgj:$DS"
run roberta512 512 --train_csv "$TR" --input tgj --base roberta-base -- "$TE:tgj:$DS"

# C. Cinco etiquetas (solo PLEAD) y pesos por clase
if [[ $DS == plead ]]; then
  run five_tgj 4096 --train_csv "$TR" --input tgj --merge_labels animosity:derogation -- \
    "$TE:tgj:$DS:--merge_labels,animosity:derogation"
  run five_t 4096 --train_csv "$TR" --input t --merge_labels animosity:derogation -- \
    "$TE:t:$DS:--merge_labels,animosity:derogation"
fi
run cw_tgj 4096 --train_csv "$TR" --input tgj --class_weight balanced -- "$TE:tgj:$DS"

# D. Transferencia con familias disjuntas: train de DS sin las familias del test de OTHER
DIS=$RX/audit/${DS}_train_disjoint_from_${OTHER}_test.csv
UNSEEN=$RX/audit/${OTHER}_test_unseen_by_${DS}_train.csv
run xfer_disjoint 4096 --train_csv "$DIS" --input tgj -- "$TEO:tgj:$OTHER" "$UNSEEN:tgj:$OTHER" "$TE:tgj:$DS"

# E. Backbone por especialista
for mix in mix_g4o mix_open; do
  run $mix 4096 --train_csv "$(csv $mix "$DS" train)" --input tgj -- "$(csv $mix "$DS" test):tgj:$DS"
done
echo "listo: $DS seed $SEED"

#!/bin/bash
# Seeds adicionales del Longformer (las generaciones de los LLM son con temperatura 0 y no se repiten).
# Reentrena cada clasificador con --seed $SEED, predice igual que la corrida seed 42 y BORRA el modelo
# (cuota de /workspace1). Las predicciones quedan como <clasificador>_s$SEED__<evidencia>__<entrada>.csv
#   sbatch --export=ALL,SEED=43,DS=dh slurm/seeds.sbatch
#SBATCH --job-name=reach_seeds
#SBATCH --comment="REACH revision: seeds adicionales del Longformer para intervalos entre corridas"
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
: "${SEED:?falta SEED}" "${DS:?falta DS}"
S=_s$SEED
M=$RX/models/seeds; mkdir -p "$M"

# run <clasificador> <max_len> <args de train...> -- <evidencia:entrada ...>
run() {
  local cls=$1 ml=$2; shift 2
  local targs=(); while [[ $1 != -- ]]; do targs+=("$1"); shift; done; shift
  local d=$M/${cls}${S}_$DS
  if [[ -f $RX/markers/seeddone_${cls}${S}_$DS.done ]]; then echo "ya hecho: $cls$S $DS"; return; fi
  step "train_${cls}${S}_$DS" "$PY" longformer.py train "${targs[@]}" --seed "$SEED" --max_len "$ml" --output_dir "$d"
  for ei in "$@"; do predict "$d/final" "$DS" "${ei%%:*}" "${ei##*:}" "$cls$S" "$ml"; done
  rm -rf "$d"; touch "$RX/markers/seeddone_${cls}${S}_$DS.done"
}

run tgj_gpt4o 1024 --train_csv "$(csv gpt4o $DS train)" --input tgj -- gpt4o:tgj gpt4o:text qwen35_9b:tgj \
  llama31_8b:tgj qwen35_27b:tgj student_intent:tgj student_joint:tgj soft_prompt:tgj
run text_only 1024 --train_csv "$(csv gpt4o $DS train)" --input text -- gpt4o:text
run drop50 1024 --train_csv "$(csv gpt4o $DS train)" --input tgj --rationale_dropout 0.5 -- gpt4o:tgj gpt4o:text
for g in qwen35_9b llama31_8b qwen35_27b; do
  run tgj_$g 1024 --train_csv "$(csv $g $DS train)" --input tgj -- $g:tgj gpt4o:tgj
done
run aug 1024 --train_csv "$(csv gpt4o $DS train)" "$(csv qwen35_9b $DS train)" "$(csv llama31_8b $DS train)" \
  --input tgj --epochs 2 -- gpt4o:tgj qwen35_9b:tgj llama31_8b:tgj
for m in multi_g4o_q9b multi_g4o_q27b multi_open3; do
  run $m 2048 --train_csv "$(csv $m $DS train)" --input tgj -- $m:tgj
done
echo "listo: seed $SEED $DS"

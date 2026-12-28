#!/bin/bash
# Seeds adicionales de los generadores entrenados (LoRA y soft prompt). Cambia el orden de los datos,
# el split de eval y la inicialización del adaptador; la generación sigue con temperatura 0.
# Evidencia de test en $RX/data/<tag>_s$SEED/; crosseval.sbatch (EVS=<tag>_s$SEED) la evalúa con el
# clasificador fijo. Borra checkpoints intermedios y deja solo el adaptador final.
#   sbatch --export=ALL,METHOD=intent,SEED=43 slurm/gen_seeds.sbatch     (METHOD = intent | joint | soft)
#SBATCH --job-name=reach_genseeds
#SBATCH --comment="REACH revision: seeds adicionales de LoRA y soft prompt (variacion del generador)"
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
: "${METHOD:?falta METHOD}" "${SEED:?falta SEED}"
step build_sft "$PY" build_sft.py --out_dir "$RX/sft"

if [[ $METHOD == soft ]]; then
  tag=soft_prompt_s$SEED; M=$RX/models/$tag
  for i in derogation animosity dehumanization threatening support; do
    step "sp_train_${i}_s$SEED" "$PY" softprompt.py train --intent "$i" --seed "$SEED" --output_dir "$M/$i"
  done
  mkdir -p "$RX/data/$tag"
  for ds in plead dh; do
    step "enrich_${tag}_${ds}_test" "$PY" softprompt.py generate --adapters_dir "$M" --backend hf \
      --input "$(csv gpt4o "$ds" test)" --output "$(csv "$tag" "$ds" test)"
  done
else
  tag=student_${METHOD}_s$SEED; M=$RX/models/$tag
  step "sft_${METHOD}_s$SEED" "$PY" sft_lora.py --data "$RX/sft/ft_$METHOD.jsonl" --seed "$SEED" --output_dir "$M"
  rm -rf "$M"/checkpoint-*
  mkdir -p "$RX/data/$tag"
  for ds in plead dh; do
    step "enrich_${tag}_${ds}_test" "$PY" enrich_vllm.py --model "$LLAMA" --mode "ft_$METHOD" \
      --lora "$M/adapter" --input "$(csv gpt4o "$ds" test)" --output "$(csv "$tag" "$ds" test)"
  done
fi
echo "listo: $tag"

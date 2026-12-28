#!/bin/bash
# Experimento 2: internalizar el codebook en Llama-3.1-8B-Instruct con LoRA (destilación de GPT-4o).
#   ft_intent: 5 llamadas cortas por mensaje (tag del especialista, sin codebook)
#   ft_joint:  1 llamada por mensaje que devuelve los 5 juicios (ataca también el costo)
# Genera la evidencia de test del estudiante; crosseval.sbatch la pasa al clasificador fijo (tgj_gpt4o).
# La línea base "mismo modelo con el codebook en el prompt" sale de generator.sbatch con TAG=llama31_8b.
#   sbatch slurm/student.sbatch
#SBATCH --job-name=reach_student
#SBATCH --comment="REACH revision: LoRA de Llama-3.1-8B para internalizar el codebook de los especialistas"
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

step build_sft "$PY" build_sft.py --out_dir "$RX/sft"

for mode in intent joint; do
  tag=student_$mode
  step "sft_$mode" "$PY" sft_lora.py --data "$RX/sft/ft_$mode.jsonl" --output_dir "$RX/models/$tag"
  mkdir -p "$RX/data/$tag"
  for ds in plead dh; do
    step "enrich_${tag}_${ds}_test" "$PY" enrich_vllm.py --model "$LLAMA" --mode "ft_$mode" \
      --lora "$RX/models/$tag/adapter" --input "$(csv gpt4o "$ds" test)" --output "$(csv "$tag" "$ds" test)"
  done
done
echo "listo: student"

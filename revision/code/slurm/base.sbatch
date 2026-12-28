#!/bin/bash
# Base sin LLM nuevo (evidencia GPT-4o del paper):
#   - tgj_gpt4o: Longformer T+G+J con la evidencia de GPT-4o = reproducción de REACH y clasificador
#     fijo para el resto de los experimentos (va primero)
#   - text_only: Longformer solo con el texto (etapa 1 de la cascada; cota sin LLM)
#   - drop50: rationale dropout 0.5 ("rationales solo en entrenamiento"), evaluado con y sin evidencia
# La cascada y las curvas costo/F1 se calculan después en el Mac con analyze.py.
#   sbatch slurm/base.sbatch
#SBATCH --job-name=reach_base
#SBATCH --comment="REACH revision: Longformer T+G+J con GPT-4o, solo texto y rationale dropout"
#SBATCH --partition=gpu
#SBATCH --qos=regular
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=${REACH_HOME}/logs/%x_%j.out
set -euo pipefail
source ${REACH_HOME}/env_reach.sh
cd "$CODE"

for ds in plead dh; do
  step "train_tgj_gpt4o_${ds}" "$PY" longformer.py train --train_csv "$(csv gpt4o "$ds" train)" \
    --input tgj --output_dir "$RX/models/tgj_gpt4o_${ds}"
  predict "$(fixed "$ds")" "$ds" gpt4o tgj tgj_gpt4o
  predict "$(fixed "$ds")" "$ds" gpt4o text tgj_gpt4o
done

for ds in plead dh; do
  step "train_text_${ds}" "$PY" longformer.py train --train_csv "$(csv gpt4o "$ds" train)" \
    --input text --output_dir "$RX/models/text_${ds}"
  predict "$RX/models/text_${ds}/final" "$ds" gpt4o text text_only

  step "train_drop50_${ds}" "$PY" longformer.py train --train_csv "$(csv gpt4o "$ds" train)" \
    --input tgj --rationale_dropout 0.5 --output_dir "$RX/models/drop50_${ds}"
  predict "$RX/models/drop50_${ds}/final" "$ds" gpt4o tgj drop50
  predict "$RX/models/drop50_${ds}/final" "$ds" gpt4o text drop50
done
echo "listo: base"

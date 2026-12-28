#!/bin/bash
# Prueba corta de todo el pipeline (QoS debug, <1 h) antes de lanzar las corridas completas.
# No deja marcadores: las salidas van a $RX/smoke y se pueden borrar.
#   sbatch slurm/smoke.sbatch
#SBATCH --job-name=reach_smoke
#SBATCH --comment="REACH revision: prueba corta de vLLM (Qwen3.5/Llama), LoRA y Longformer"
#SBATCH --partition=gpu
#SBATCH --qos=debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=${REACH_HOME}/logs/%x_%j.out
set -euo pipefail
source ${REACH_HOME}/env_reach.sh
cd "$CODE"
S=$RX/smoke
rm -rf "$S"/*
T=$(csv gpt4o plead test)
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv

echo "== 1. Qwen3.5-9B con codebook (10 filas)"
"$PY" enrich_vllm.py --model "$QWEN" --mode codebook --input "$T" --output "$S/qwen.csv" --n_rows 10
echo "== 2. Llama-3.1-8B con codebook (10 filas)"
"$PY" enrich_vllm.py --model "$LLAMA" --mode codebook --input "$T" --output "$S/llama.csv" --n_rows 10

echo "== 3-4. Longformer: entrenamiento corto (PLEAD test, 1 época, solo para probar) y predicción"
"$PY" longformer.py train --train_csv "$T" --output_dir "$S/lf" --epochs 1 --rationale_dropout 0.5
"$PY" longformer.py predict --model_dir "$S/lf/final" --test_csv "$S/qwen.csv" --out_csv "$S/pred_qwen.csv"
"$PY" longformer.py predict --model_dir "$S/lf/final" --test_csv "$T" --input text --out_csv "$S/pred_text.csv" --n_rows 50
echo "== 5. Datos SFT + LoRA corto + vLLM con el adaptador"
"$PY" build_sft.py --out_dir "$S/sft"
"$PY" sft_lora.py --data "$S/sft/ft_intent.jsonl" --output_dir "$S/student" --max_examples 256 --max_steps 5 --batch_size 8 --grad_accum 1
"$PY" enrich_vllm.py --model "$LLAMA" --mode ft_intent --lora "$S/student/adapter" --input "$T" --output "$S/student_intent.csv" --n_rows 5
"$PY" enrich_vllm.py --model "$LLAMA" --mode ft_joint --lora "$S/student/adapter" --input "$T" --output "$S/student_joint.csv" --n_rows 3
echo "== listo"
ls -la "$S"

#!/bin/bash
# Preparación sin GPU: peft en $RX/pylib, descarga de Llama-3.1-8B-Instruct, Longformer base y los
# dos Longformer publicados del paper (afcarvallo/reach-{dh,plead}-longformer).
#   sbatch slurm/setup.sbatch
#SBATCH --job-name=reach_setup
#SBATCH --comment="REACH revision: instalar peft y descargar Llama-3.1-8B y Longformers (sin GPU)"
#SBATCH --partition=gpu
#SBATCH --qos=cpu-only
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=${REACH_HOME}/logs/%x_%j.out
set -euo pipefail
source ${REACH_HOME}/env_reach.sh
cd "$CODE"

"$PY" -m pip install --no-deps --target "$RX/pylib" peft==0.21.2 -q
"$PY" - <<'PY'
import os
from huggingface_hub import snapshot_download
tok = open(os.path.join(os.environ["HF_HOME"], "token")).read().strip()
rx = os.environ["RX"]
pat = ["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"]
for repo in ["meta-llama/Llama-3.1-8B-Instruct", "allenai/longformer-base-4096"]:
    print("bajando", repo, flush=True)
    snapshot_download(repo, token=tok, allow_patterns=pat + ["*.bin"] if "longformer" in repo else pat)
for ds in ["dh", "plead"]:
    print("bajando Longformer publicado", ds, flush=True)
    snapshot_download(f"afcarvallo/reach-{ds}-longformer", token=tok, local_dir=f"{rx}/models/published_{ds}")
PY
"$PY" -c "import peft, vllm, transformers, torch; print('peft', peft.__version__, '| vllm', vllm.__version__, '| transformers', transformers.__version__, '| torch', torch.__version__)"
ls -la "$RX/models/published_dh" "$RX/models/published_plead"
du -sh "$WS" 2>/dev/null | tail -1

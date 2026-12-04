#!/usr/bin/env bash
# Build an isolated Python environment with vLLM in .local/vllm-env (CPU only; for scoring bigger VLMs later).
# vLLM pins its own PyTorch, so the new venv has no system packages.
# Base interpreter: any Python 3.12 (set BASE_PYTHON). Caches and temporary files stay inside the repo.
# Submit from the repository root:  sbatch occlusion_memory_benchmark/memory_v2/code/install_vllm.slurm
# Writes .local/vllm-env/ and .local/vllm-env/freeze.txt (exact package versions).
#SBATCH --job-name=install-vllm
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=occlusion_memory_benchmark/memory_v2/logs/install-vllm-%j.out
set -euo pipefail
cd -- "$SLURM_SUBMIT_DIR"
export PIP_CACHE_DIR="$PWD/.local/cache/pip" XDG_CACHE_HOME="$PWD/.local/cache" TMPDIR="$PWD/.scratch/tmp/install-vllm-$SLURM_JOB_ID"
export PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR"
ENV=.local/vllm-env
echo "node $(hostname); internet: $(curl -s -o /dev/null -w '%{http_code}' --max-time 10 https://pypi.org/simple/vllm/ || echo none)"
if [ ! -x "$ENV/bin/python" ]; then
  ${BASE_PYTHON:-python3.12} -m venv "$ENV"
fi
"$ENV/bin/python" -m pip install --upgrade pip
t0=$(date +%s)
"$ENV/bin/python" -m pip install "vllm==0.33.0"  # version used for the paper
echo "pip install vllm==0.33.0 took $(( $(date +%s) - t0 )) s"
"$ENV/bin/python" -m pip freeze > "$ENV/freeze.txt"
"$ENV/bin/python" -m pip check || echo "pip check reported conflicts (above)"
"$ENV/bin/python" - <<'EOF'
import torch, transformers, vllm
from vllm.model_executor.models import ModelRegistry
archs = ModelRegistry.get_supported_archs()
print(f'vllm {vllm.__version__}, torch {torch.__version__} (CUDA {torch.version.cuda}), transformers {transformers.__version__}')
for a in ('Qwen3VLForConditionalGeneration', 'Qwen3VLMoeForConditionalGeneration', 'InternVLChatModel', 'InternVLForConditionalGeneration'):
    print(f'  {a}: {"supported" if a in archs else "NOT in the registry"}')
EOF
du -sh "$ENV"
rm -rf -- "$TMPDIR"

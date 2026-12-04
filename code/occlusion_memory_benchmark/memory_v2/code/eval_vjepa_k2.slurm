#!/usr/bin/env bash
# Frozen V-JEPA 2-L surprise readout on the k = 2 dataset. Submit from the repository root:
#   sbatch occlusion_memory_benchmark/memory_v2/code/eval_vjepa_k2.slurm <tag> [eval_vjepa_k2.py args, e.g. --limit 1]
# Output: occlusion_memory_benchmark/memory_v2/${DATASET_DIR:-dataset_k2}/vjepa_runs/<tag>/groups.json
# Set-size series: sbatch --export=ALL,DATASET_DIR=dataset_sizes ... <tag> --dataset sizes
# A rerun with the same tag skips groups already in groups.json.
#SBATCH --job-name=mem2-k2-vjepa
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --comment=vram=24G
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=occlusion_memory_benchmark/memory_v2/logs/k2-vjepa-%j.out
set -euo pipefail
cd -- "$SLURM_SUBMIT_DIR"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TORCH_HOME="$SLURM_SUBMIT_DIR/.local/torch" XDG_CACHE_HOME="$SLURM_SUBMIT_DIR/.local/cache" MPLCONFIGDIR="$SLURM_SUBMIT_DIR/.local/matplotlib"
export PYTHONPATH="$SLURM_SUBMIT_DIR/.local/research-python${PYTHONPATH:+:$PYTHONPATH}"
PY=${PYTHON:-python3}
tag=${1:?tag}; shift
$PY occlusion_memory_benchmark/memory_v2/code/eval_vjepa_k2.py --output "occlusion_memory_benchmark/memory_v2/${DATASET_DIR:-dataset_k2}/vjepa_runs/$tag" "$@"

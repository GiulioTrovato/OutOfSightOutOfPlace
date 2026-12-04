#!/usr/bin/env bash
# VLM evaluation of the k = 2 dataset (answer-text likelihood). Submit from the repository root:
# fp32, 64 frames. With the default chunked prefill (--chunk 2048) the peak fits an RTX A6000 (normal partition); the
# unchunked prefill (--chunk 0) peaks at ~65 GB and needs bulk with --comment=vram=70G. Resumable: responses.jsonl is
# append-only and reread. Usage:
#   sbatch occlusion_memory_benchmark/memory_v2/code/eval_vlm_k2.slurm <model> <tag> [eval_vlm_k2.py args, e.g. --check --reference <check.json>]
# <model>: qwen3_vl_2b or internvl35_2b. Output: occlusion_memory_benchmark/memory_v2/${DATASET_DIR:-dataset_k2}/vlm_runs/<tag>/
# Set-size series: sbatch --export=ALL,DATASET_DIR=dataset_sizes ... <model> <tag> --dataset sizes
# A rerun with the same tag skips videos already in responses.jsonl.
#SBATCH --job-name=mem2-k2-vlm
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --comment=vram=40G
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=occlusion_memory_benchmark/memory_v2/logs/k2-vlm-%j.out
set -euo pipefail
cd -- "$SLURM_SUBMIT_DIR"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TORCH_HOME="$SLURM_SUBMIT_DIR/.local/torch" XDG_CACHE_HOME="$SLURM_SUBMIT_DIR/.local/cache" MPLCONFIGDIR="$SLURM_SUBMIT_DIR/.local/matplotlib"
PY=${PYTHON:-python3}
model=${1:?model}; tag=${2:?tag}; shift 2
$PY occlusion_memory_benchmark/memory_v2/code/eval_vlm_k2.py --model "$model" --output "occlusion_memory_benchmark/memory_v2/${DATASET_DIR:-dataset_k2}/vlm_runs/$tag" "$@"

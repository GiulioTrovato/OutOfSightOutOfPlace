#!/usr/bin/env bash
# Two-video VLM scoring with vLLM (eval_vlm_vllm.py) in .local/vllm-env. Resumable (pairs.jsonl), so bulk is allowed.
# Set partition, GPU count and VRAM at submission to fit the model (bf16 weights + ~10 GB of video cache), e.g.
#   8B on an RTX A6000:      sbatch -p normal --gres=gpu:1 --comment=vram=40G ... eval_vlm_vllm.slurm qwen3_vl_8b <tag> [args]
#   32B on RTX PRO 6000:     sbatch -p bulk --gres=gpu:1 --comment=vram=90G --mem=48G ... eval_vlm_vllm.slurm qwen3_vl_32b <tag> [args]
#   38B: two RTX PRO 6000:   sbatch -p bulk --gres=gpu:2 --comment=vram=90G --mem=96G ... internvl35_38b <tag> --tp 2 (one GPU leaves 2.8 GB of the 10 GB video cache)
# With --gres=gpu:N pass --tp N. Output: occlusion_memory_benchmark/memory_v2/${DATASET_DIR:-dataset_sizes}/vlm_runs/<tag>/.
#SBATCH --job-name=vlm-vllm
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --comment=vram=40G
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=occlusion_memory_benchmark/memory_v2/logs/vlm-vllm-%j.out
set -euo pipefail
cd -- "$SLURM_SUBMIT_DIR"
echo "restart count ${SLURM_RESTART_COUNT:-0} on $(hostname)"
L="$PWD/.local"
# every cache inside the repo; HOME too, so no library writes to the real home directory
export HOME="$L/home" XDG_CACHE_HOME="$L/cache" XDG_CONFIG_HOME="$L/config" HF_HOME="$L/cache/huggingface"
export VLLM_CACHE_ROOT="$L/cache/vllm" VLLM_CONFIG_ROOT="$L/config/vllm" TRITON_CACHE_DIR="$L/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$L/cache/torchinductor" TORCH_HOME="$L/torch" FLASHINFER_WORKSPACE_BASE="$L/cache"
export TMPDIR="$PWD/.scratch/tmp/vllm-$SLURM_JOB_ID" MPLCONFIGDIR="$L/matplotlib"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
# FlashInfer's sampler is compiled on first use and the system nvcc is too old for it ("Unknown option
# '--compress-mode=size'", jobs 25653/25654); scoring needs no sampling, so use vLLM's PyTorch sampler.
export VLLM_USE_FLASHINFER_SAMPLER=0
mkdir -p "$HOME" "$TMPDIR"
model=${1:?model}; tag=${2:?tag}; shift 2
.local/vllm-env/bin/python occlusion_memory_benchmark/memory_v2/code/eval_vlm_vllm.py --model "$model" \
    --output "occlusion_memory_benchmark/memory_v2/${DATASET_DIR:-dataset_sizes}/vlm_runs/$tag" "$@"
rm -rf -- "$TMPDIR"

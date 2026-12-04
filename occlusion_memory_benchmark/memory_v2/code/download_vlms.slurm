#!/usr/bin/env bash
# Download the bigger VLMs (Hugging Face format) into .local/models/vlm/<key>; one array task per model, CPU only.
# Uses the hf command line tool of .local/vllm-env (the shared venv is not touched). Caches stay inside the repo.
# Resumable: hf download skips files that are already complete.
# Submit from the repository root:  sbatch occlusion_memory_benchmark/memory_v2/code/download_vlms.slurm
#SBATCH --job-name=download-vlms
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --array=0-4
#SBATCH --output=occlusion_memory_benchmark/memory_v2/logs/download-vlms-%A_%a.out
set -euo pipefail
cd -- "$SLURM_SUBMIT_DIR"
KEYS=(qwen3_vl_8b qwen3_vl_32b qwen3_vl_30b_a3b internvl35_8b internvl35_38b)
REPOS=(Qwen/Qwen3-VL-8B-Instruct Qwen/Qwen3-VL-32B-Instruct Qwen/Qwen3-VL-30B-A3B-Instruct
       OpenGVLab/InternVL3_5-8B-HF OpenGVLab/InternVL3_5-38B-HF)
key=${KEYS[$SLURM_ARRAY_TASK_ID]}; repo=${REPOS[$SLURM_ARRAY_TASK_ID]}
export HF_HOME="$PWD/.local/cache/huggingface" XDG_CACHE_HOME="$PWD/.local/cache" HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
dest=.local/models/vlm/$key
echo "$(date +%T) downloading $repo -> $dest on $(hostname)"
t0=$(date +%s)
.local/vllm-env/bin/hf download "$repo" --local-dir "$dest" --max-workers 8
dt=$(( $(date +%s) - t0 )); size=$(du -sb "$dest" | cut -f1)
echo "$(date +%T) downloaded $repo: $(( size / 1000000000 )) GB in ${dt} s ($(( size / 1000000 / (dt + 1) )) MB/s)"
ls "$dest"

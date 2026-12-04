#!/usr/bin/env bash
# Set-size series layouts (k = 1, 2, 3, 4, 6), one array task per k = 2 layout type (CPU only). Submit from the repository root:
#   sbatch occlusion_memory_benchmark/memory_v2/code/layouts_sizes.slurm
#SBATCH --job-name=mem2-sizes-layouts
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --array=0-3
#SBATCH --output=occlusion_memory_benchmark/memory_v2/logs/sizes-layouts-%A_%a.out
set -euo pipefail
cd -- "$SLURM_SUBMIT_DIR"
export PYTHONDONTWRITEBYTECODE=1
KINDS=(wide staggered close in_line)

python3 occlusion_memory_benchmark/memory_v2/code/layouts_sizes.py --kind "${KINDS[$SLURM_ARRAY_TASK_ID]}" --workers 16 "$@"

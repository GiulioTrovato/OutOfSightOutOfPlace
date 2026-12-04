#!/usr/bin/env bash
# Assemble and verify the k = 2 dataset videos, one array task per layout (CPU only). Submit after render_k2.slurm:
#   sbatch --dependency=afterok:<render job id> occlusion_memory_benchmark/memory_v2/code/assemble_k2.slurm
#SBATCH --job-name=mem2-k2-assemble
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=occlusion_memory_benchmark/memory_v2/logs/k2-assemble-%A_%a.out
set -euo pipefail
cd -- "$SLURM_SUBMIT_DIR"
export PYTHONDONTWRITEBYTECODE=1
LAYOUTS=(k2_wide k2_staggered k2_close k2_in_line)
python3 occlusion_memory_benchmark/memory_v2/code/assemble_k2.py --layout "${LAYOUTS[$SLURM_ARRAY_TASK_ID]}"

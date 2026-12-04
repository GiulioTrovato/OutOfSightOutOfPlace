#!/usr/bin/env bash
# Assemble and verify the set-size series videos (assemble_k2.py with --root dataset_sizes --timings normal), one array
# task per layout (CPU only). Submit after render_sizes.slurm:
#   sbatch --dependency=afterok:<render job id> occlusion_memory_benchmark/memory_v2/code/assemble_sizes.slurm
# Other sizes / types: --array=0-<sizes x types - 1> --export=ALL,SIZES="...",KINDS="..." (layouts without renders are skipped).
#SBATCH --job-name=mem2-sizes-assemble
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=0-19
#SBATCH --output=occlusion_memory_benchmark/memory_v2/logs/sizes-assemble-%A_%a.out
set -euo pipefail
cd -- "$SLURM_SUBMIT_DIR"
export PYTHONDONTWRITEBYTECODE=1
SIZES=(${SIZES:-1 2 3 4 6}); KINDS=(${KINDS:-wide staggered close in_line}); NK=${#KINDS[@]}; t=$SLURM_ARRAY_TASK_ID
LAYOUT=s${SIZES[$((t / NK))]}_${KINDS[$((t % NK))]}
if [ ! -d occlusion_memory_benchmark/memory_v2/dataset_sizes/renders/$LAYOUT ]; then echo "task $t: no renders for $LAYOUT, nothing to assemble"; exit 0; fi
python3 occlusion_memory_benchmark/memory_v2/code/assemble_k2.py --layout "$LAYOUT" \
  --root occlusion_memory_benchmark/memory_v2/dataset_sizes --timings normal

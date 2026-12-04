#!/usr/bin/env bash
# Leak test, render step: 2 ground paths x 4 worlds = 8 CPU tasks, 3 lighting variants x 24 frames each.
# Submit from the repository root:
#   jid=$(sbatch --parsable occlusion_memory_benchmark/memory_v2/code/leak_test.slurm)
#   sbatch --dependency=afterok:$jid occlusion_memory_benchmark/memory_v2/code/leak_analyze.slurm
#SBATCH --job-name=mem2-leak-render
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --array=0-7
#SBATCH --output=occlusion_memory_benchmark/memory_v2/logs/leak-render-%A_%a.out
set -euo pipefail
cd -- "$SLURM_SUBMIT_DIR"
# keep every temporary and cache file inside the repository (user rule)
export TMPDIR="$PWD/.scratch/tmp/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" XDG_CACHE_HOME="$PWD/.local/cache"
mkdir -p "$TMPDIR"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8
unset DISPLAY WAYLAND_DISPLAY
.local/blender/blender --background --factory-startup --threads 8 --python-exit-code 1 \
  --python occlusion_memory_benchmark/memory_v2/code/leak_render.py -- --task "$SLURM_ARRAY_TASK_ID"
rm -rf -- "$TMPDIR"

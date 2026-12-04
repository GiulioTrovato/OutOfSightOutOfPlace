#!/usr/bin/env bash
# Sun along the view + camera pause, render step: 2 timings x 2 ground paths x 4 worlds = 16 CPU tasks, 64 frames each.
# Submit from the repository root:
#   jid=$(sbatch --parsable occlusion_memory_benchmark/memory_v2/code/sunpause.slurm)
#   sbatch --dependency=afterok:$jid occlusion_memory_benchmark/memory_v2/code/sunpause_analyze.slurm
#SBATCH --job-name=mem2-sunpause
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --array=0-15
#SBATCH --output=occlusion_memory_benchmark/memory_v2/logs/sunpause-render-%A_%a.out
set -euo pipefail
cd -- "$SLURM_SUBMIT_DIR"
export TMPDIR="$PWD/.scratch/tmp/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" XDG_CACHE_HOME="$PWD/.local/cache"
mkdir -p "$TMPDIR"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8
unset DISPLAY WAYLAND_DISPLAY
.local/blender/blender --background --factory-startup --threads 8 --python-exit-code 1 \
  --python occlusion_memory_benchmark/memory_v2/code/sunpause_render.py -- --task "$SLURM_ARRAY_TASK_ID"
rm -rf -- "$TMPDIR"

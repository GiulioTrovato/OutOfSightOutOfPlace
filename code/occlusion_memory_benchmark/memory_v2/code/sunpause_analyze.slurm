#!/usr/bin/env bash
# Sun along the view + camera pause, analysis step (CPU only). Submit after sunpause.slurm, see that file.
#SBATCH --job-name=mem2-sunpause-check
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=occlusion_memory_benchmark/memory_v2/logs/sunpause-analyze-%j.out
set -euo pipefail
cd -- "$SLURM_SUBMIT_DIR"
export TMPDIR="$PWD/.scratch/tmp/sunpause-analyze-$SLURM_JOB_ID" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR"
python3 occlusion_memory_benchmark/memory_v2/code/sunpause_analyze.py
rm -rf -- "$TMPDIR"

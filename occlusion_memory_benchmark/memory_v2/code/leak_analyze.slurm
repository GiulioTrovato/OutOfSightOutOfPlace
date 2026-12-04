#!/usr/bin/env bash
# Leak test, analysis step (CPU only). Submit after leak_test.slurm, see that file.
#SBATCH --job-name=mem2-leak-analyze
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=occlusion_memory_benchmark/memory_v2/logs/leak-analyze-%j.out
set -euo pipefail
cd -- "$SLURM_SUBMIT_DIR"
export PYTHONDONTWRITEBYTECODE=1
python3 occlusion_memory_benchmark/memory_v2/code/leak_analyze.py

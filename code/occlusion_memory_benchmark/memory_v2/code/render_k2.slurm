#!/usr/bin/env bash
# Render the k = 2 dataset: 4 layouts x 2 timings x 2 camera paths x 4 worlds x occluders on/off = 128 Blender runs,
# one per array task (64 frames each, RGB + ID + per-target reference silhouettes). A run whose record.json exists is
# skipped, so a resubmission only renders what is missing. Submit from the repository root:
#   sbatch occlusion_memory_benchmark/memory_v2/code/render_k2.slurm
# Output: occlusion_memory_benchmark/memory_v2/dataset_k2/renders/<layout>/<timing>/<path>/<world>_<occ>/
#SBATCH --job-name=mem2-k2-render
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --array=0-127%16
#SBATCH --output=occlusion_memory_benchmark/memory_v2/logs/k2-render-%A_%a.out
set -euo pipefail
cd -- "$SLURM_SUBMIT_DIR"
export TMPDIR="$PWD/.scratch/tmp/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" XDG_CACHE_HOME="$PWD/.local/cache"
mkdir -p "$TMPDIR"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8
unset DISPLAY WAYLAND_DISPLAY
LAYOUTS=(k2_wide k2_staggered k2_close k2_in_line); TIMINGS=(normal pause16); PATHS=(orbit translation)
WORLDS=(W0 W1 W2 W3); OCCS=(on off)
t=$SLURM_ARRAY_TASK_ID
LAYOUT=${LAYOUTS[$((t / 32))]}; TIMING=${TIMINGS[$((t / 16 % 2))]}; P=${PATHS[$((t / 8 % 2))]}
WORLD=${WORLDS[$((t / 2 % 4))]}; OCC=${OCCS[$((t % 2))]}
echo "task $t: layout=$LAYOUT timing=$TIMING path=$P world=$WORLD occluders=$OCC"
.local/blender/blender --background --factory-startup --threads 8 --python-exit-code 1 \
  --python occlusion_memory_benchmark/memory_v2/code/render_layout.py -- \
  --layout "occlusion_memory_benchmark/memory_v2/layouts/$LAYOUT.json" --path "$P" --timing "$TIMING" --world "$WORLD" \
  --occluders "$OCC" --out "occlusion_memory_benchmark/memory_v2/dataset_k2/renders/$LAYOUT/$TIMING/$P/${WORLD}_$OCC" \
  | grep -v '^frame ' || true
test -f "occlusion_memory_benchmark/memory_v2/dataset_k2/renders/$LAYOUT/$TIMING/$P/${WORLD}_$OCC/record.json"
rm -rf -- "$TMPDIR"

#!/usr/bin/env bash
# Render the set-size series (layouts_sizes.py): k = 1, 2, 3, 4, 6 x 4 layout types = 20 layouts, normal timing only,
# x 2 camera paths x 4 worlds x occluders on/off = 320 Blender runs, one per array task (64 frames each, RGB + ID +
# per-target reference silhouettes). A run whose record.json exists is skipped. Submit from the repository root:
#   sbatch occlusion_memory_benchmark/memory_v2/code/render_sizes.slurm
# Other sizes / types / layout folder (array = 16 x sizes x types - 1):
#   sbatch --array=0-191%16 --export=ALL,SIZES="1 2 3 4",KINDS="wide close in_line",LAYOUT_DIR=... render_sizes.slurm
# A task whose layout file does not exist (no series found for that type) exits without rendering.
# Output: occlusion_memory_benchmark/memory_v2/dataset_sizes/renders/<layout>/normal/<path>/<world>_<occ>/
#SBATCH --job-name=mem2-sizes-render
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --array=0-319%16
#SBATCH --output=occlusion_memory_benchmark/memory_v2/logs/sizes-render-%A_%a.out
set -euo pipefail
cd -- "$SLURM_SUBMIT_DIR"
export TMPDIR="$PWD/.scratch/tmp/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" XDG_CACHE_HOME="$PWD/.local/cache"
mkdir -p "$TMPDIR"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8
unset DISPLAY WAYLAND_DISPLAY
SIZES=(${SIZES:-1 2 3 4 6}); KINDS=(${KINDS:-wide staggered close in_line}); NK=${#KINDS[@]}
LAYOUT_DIR=${LAYOUT_DIR:-occlusion_memory_benchmark/memory_v2/layouts_sizes}; PATHS=(orbit translation); WORLDS=(W0 W1 W2 W3); OCCS=(on off)
t=$SLURM_ARRAY_TASK_ID
LAYOUT=s${SIZES[$((t / (16 * NK)))]}_${KINDS[$((t / 16 % NK))]}; P=${PATHS[$((t / 8 % 2))]}
WORLD=${WORLDS[$((t / 2 % 4))]}; OCC=${OCCS[$((t % 2))]}
OUT=occlusion_memory_benchmark/memory_v2/dataset_sizes/renders/$LAYOUT/normal/$P/${WORLD}_$OCC
if [ ! -f "$LAYOUT_DIR/$LAYOUT.json" ]; then echo "task $t: no layout file $LAYOUT_DIR/$LAYOUT.json, nothing to render"; exit 0; fi
echo "task $t: layout=$LAYOUT timing=normal path=$P world=$WORLD occluders=$OCC"
.local/blender/blender --background --factory-startup --threads 8 --python-exit-code 1 \
  --python occlusion_memory_benchmark/memory_v2/code/render_layout.py -- \
  --layout "$LAYOUT_DIR/$LAYOUT.json" --path "$P" --timing normal --world "$WORLD" \
  --occluders "$OCC" --out "$OUT" | grep -v '^frame ' || true
test -f "$OUT/record.json"
rm -rf -- "$TMPDIR"

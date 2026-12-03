#!/bin/bash -l

#SBATCH -J mgl
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32gb
#SBATCH --time=70:00:00
#SBATCH -o output/output.%A_%a.out
#SBATCH -e error/error.%A_%a.err
# To be emailed when a task ends, remove one '#' from each line below and add your address.
##SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=<your email>

# NOTE: --array, SAMPLE_NAME and DATASET_LIST are deliberately NOT set here.
# All are set at submit time by submit_mgl_batch.sh (via
# `sbatch --array=... --export=...`). Don't sbatch this file directly — run
# submit_mgl_batch.sh <sample_name> [category ...] instead.

# PROJECT_DIR is the root of this repository. submit_mgl_batch.sh requires it and passes it on.
if [ -z "${PROJECT_DIR:-}" ]; then
    echo "PROJECT_DIR is not set. Export it (the root of this repository) before running submit_mgl_batch.sh."
    exit 1
fi
cd "$PROJECT_DIR"

# -------------------------------
# Environment: activate.sh activates the Python environment that has PyAutoLens (JAX) installed;
# edit it, or set PYAUTO_HPC_BASE, to point at yours.
# -------------------------------
source "$PROJECT_DIR/activate.sh"
export JAX_ENABLE_X64=True

# -------------------------------
# Caches and temporary files on the shared disk, never on the node's OS disk.
#
# The worker nodes have tiny OS disks, which hold both /home and /tmp (the
# cluster admin asked all users to keep caches off them). Every tool that
# defaults to ~/.cache, ~/.config or /tmp (pip, matplotlib, numba, CUDA, Triton,
# the PyAuto JAX compile cache, astropy) is sent to $CACHE_ROOT on the shared
# disk instead. The JAX compile cache is shared between jobs. TMPDIR is private
# to this job and removed on exit.
# -------------------------------
CACHE_ROOT="${CACHE_ROOT:-$PROJECT_DIR/.cache}"

export XDG_CACHE_HOME="$CACHE_ROOT"
export XDG_CONFIG_HOME="$CACHE_ROOT/config"
export PIP_CACHE_DIR="$CACHE_ROOT/pip"
export MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
export NUMBA_CACHE_DIR="$CACHE_ROOT/numba"
export CUDA_CACHE_PATH="$CACHE_ROOT/nv"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export JAX_COMPILATION_CACHE_DIR="$CACHE_ROOT/pyauto_jax"
export ASTROPY_CACHE_DIR="$CACHE_ROOT/astropy"
export TMPDIR="$CACHE_ROOT/tmp/${SLURM_JOB_ID:-$$}"

mkdir -p "$XDG_CONFIG_HOME" "$PIP_CACHE_DIR" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" \
    "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$JAX_COMPILATION_CACHE_DIR" \
    "$ASTROPY_CACHE_DIR" "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

# -------------------------------
# Look up which dataset this array task should run
# -------------------------------
if [ -z "${SAMPLE_NAME:-}" ]; then
    echo "SAMPLE_NAME is not set. Submit this job via submit_mgl_batch.sh <sample_name> [category ...], don't run sbatch on it directly."
    exit 1
fi

# submit_mgl_batch.sh exports the list it wrote, whose name encodes which
# categories were submitted. The fallback keeps any array job queued before
# that export existed working.
DATASET_LIST="${DATASET_LIST:-dataset_lists/${SAMPLE_NAME}_datasets.txt}"

if [ ! -f "$DATASET_LIST" ]; then
    echo "Dataset list $DATASET_LIST not found. Run submit_mgl_batch.sh $SAMPLE_NAME first."
    exit 1
fi

# SLURM_ARRAY_TASK_ID is 0-indexed, sed lines are 1-indexed
entry=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$DATASET_LIST")

if [ -z "$entry" ]; then
    echo "No dataset found for array index $SLURM_ARRAY_TASK_ID in $DATASET_LIST"
    exit 1
fi

# Each list line is the dataset's path relative to dataset/$SAMPLE_NAME, i.e.
# "C1/<dataset>" for a classified system, or a bare "<dataset>" for one sitting
# directly under the sample. Split it back into the pair mgl_slam_batch.py takes.
dataset="${entry##*/}"
if [ "$entry" = "$dataset" ]; then
    category=""
else
    category="${entry%/*}"
fi

echo "=========================================="
echo "Array job index: $SLURM_ARRAY_TASK_ID"
echo "Sample: $SAMPLE_NAME"
echo "Category: ${category:-<none>}"
echo "Dataset: $dataset"
date
nvidia-smi

# Name the task "<category>-<last 3 chars of dataset>" so squeue shows at a
# glance which category a running job belongs to.
job_suffix="${category:+${category}-}${dataset: -3}"
scontrol update JobId=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} JobName="$job_suffix"

# -------------------------------
# Run the analysis script for this dataset.
#
# mgl_slam_batch.py only parses these three arguments; the pipeline itself lives
# in scripts/mgl/mgl_slam_pipeline.py alongside it, which is where
# pixel_scale, mask_radius and mask_centre are read from
# dataset/$SAMPLE_NAME/$category/$dataset/info.json automatically. The category
# also prefixes the output, so results land in output/$category/$dataset/.
# -------------------------------
python3 "$PROJECT_DIR/scripts/mgl/mgl_slam_batch.py" --sample="$SAMPLE_NAME" --category="$category" --dataset="$dataset"

echo "Finished dataset: $entry (sample: $SAMPLE_NAME)"
date

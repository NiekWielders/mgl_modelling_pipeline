#!/bin/bash
#SBATCH -J mgl_submit
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1gb
#SBATCH --time=00:10:00
#SBATCH -o output/submit.%j.out
#SBATCH -e error/submit.%j.err
#
# submit_mgl_batch.sh
#
# This script itself does no modelling - it just lists datasets and calls
# `sbatch` on mgl_batch.sh, so it needs no GPU (--gres is deliberately not
# set here). The #SBATCH directives above exist only so that if your cluster
# requires all work to go through `sbatch` (rather than running scripts
# directly on the login node), this still lands in the `gpu` partition
# instead of falling back to a default partition.
#
# Discovers every dataset in dataset/<SAMPLE>/, writes them to a list file, and
# submits mgl_batch.sh as a SLURM array job with one task per dataset. SLURM's
# scheduler spreads the array tasks across however many GPU nodes are free in
# the `gpu` partition (each task only asks for 1 GPU), so you don't need to
# hand-pick nodes — just run this once.
#
# Datasets are sorted into classification subdirectories
# (dataset/<SAMPLE>/C1/<dataset>/, C2, C3, dspl, no_lens). Naming one or more
# of those on the command line restricts the array to them; naming none runs
# every category in the sample. A dataset sitting directly under
# dataset/<SAMPLE>/ (uncategorised, as in the older euclid_dr1 layout) is still
# picked up by the no-category form.
#
# Usage:
#   sbatch submit_mgl_batch.sh <sample_name> [category ...]
#
# Examples:
#   sbatch submit_mgl_batch.sh euclid_q1          # every category in the sample
#   sbatch submit_mgl_batch.sh euclid_q1 C1       # only dataset/euclid_q1/C1/
#   sbatch submit_mgl_batch.sh euclid_q1 C1 C2    # C1 and C2 together
#
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <sample_name> [category ...]"
    echo "  e.g. $0 euclid_q1        (all categories)"
    echo "       $0 euclid_q1 C1     (C1 only)"
    exit 1
fi

SAMPLE_NAME="$1"
shift

# Tolerate the trailing slash tab-completion adds, so `C1/` and `C1` behave the
# same in the paths, the list-file name and the SLURM job name.
if [ $# -gt 0 ]; then
    set -- "${@%/}"
fi

# The root of this repository, e.g. `export PROJECT_DIR=$HOME/mgl_modelling_pipeline` before submitting.
PROJECT_DIR="${PROJECT_DIR:?Set PROJECT_DIR to the root of this repository before submitting}"
DATASET_ROOT="$PROJECT_DIR/dataset/$SAMPLE_NAME"
LIST_DIR="$PROJECT_DIR/dataset_lists"
ARRAY_SCRIPT="$PROJECT_DIR/hpc/batch_gpu/mgl_batch.sh"

# The list file is read later, by each array task as it starts — so its name
# carries the categories submitted. Two submissions for different categories
# would otherwise share one file, and the second would rewrite the list the
# first one's queued tasks are still reading.
if [ $# -gt 0 ]; then
    LIST_TAG=$(printf "_%s" "$@")
    LIST_TAG=${LIST_TAG//\//_}
else
    LIST_TAG=""
fi

LIST_FILE="$LIST_DIR/${SAMPLE_NAME}${LIST_TAG}_datasets.txt"
SKIPPED_FILE="$LIST_DIR/${SAMPLE_NAME}${LIST_TAG}_skipped.txt"

# Cap how many array tasks run at once, so you don't grab every GPU on the
# partition at once and starve other users/jobs. Set to a number <= the total
# GPUs in the partition, or remove the "%${MAX_CONCURRENT}" suffix below to
# let SLURM run as many concurrently as it can schedule.
MAX_CONCURRENT=8

if [ ! -d "$DATASET_ROOT" ]; then
    echo "Sample directory not found: $DATASET_ROOT"
    exit 1
fi

mkdir -p "$LIST_DIR" "$PROJECT_DIR/hpc/batch_gpu/output" "$PROJECT_DIR/hpc/batch_gpu/error"

> "$LIST_FILE"
> "$SKIPPED_FILE"

# A leaf dataset directory carries its own <name>.fits plus info.json; a
# classification directory carries neither. That distinction is what lets the
# no-category form walk a sample holding both.
is_dataset_dir() {
    local dir="$1"
    local name
    name=$(basename "$dir")
    [ -f "$dir/$name.fits" ] || [ -f "$dir/info.json" ]
}

# Only datasets with BOTH main_lens_centres.json and positions.json are
# runnable end-to-end. Both now fail fast inside mgl_slam_pipeline.py's run() —
# a missing positions.json raises on load, and a missing or empty
# main_lens_centres.json raises before the first search starts — so a doomed
# dataset costs a job slot and a few seconds rather than GPU hours.
#
# They are still filtered here so the array is sized to the work that can
# actually run, and so the skipped systems are listed in one place for you to
# fix, instead of showing up as a scatter of failed array tasks.
#
# Each recorded line is the dataset's path relative to dataset/<SAMPLE>/, i.e.
# "C1/<dataset>" or just "<dataset>" when uncategorised. mgl_batch.sh splits it
# back into the --category / --dataset pair.
record_dataset() {
    local category="$1"
    local name="$2"
    local dir="$DATASET_ROOT/${category:+$category/}$name"
    local entry="${category:+$category/}$name"

    if [ -f "$dir/main_lens_centres.json" ] && [ -f "$dir/positions.json" ]; then
        echo "$entry" >> "$LIST_FILE"
    else
        echo "$entry" >> "$SKIPPED_FILE"
    fi
}

scan_category() {
    local category="$1"
    local d name

    for d in "$DATASET_ROOT/$category"/*/; do
        [ -d "$d" ] || continue
        name=$(basename "$d")
        record_dataset "$category" "$name"
    done
}

if [ $# -gt 0 ]; then
    for category in "$@"; do
        if [ ! -d "$DATASET_ROOT/$category" ]; then
            echo "Category directory not found: $DATASET_ROOT/$category"
            echo "Available categories in $SAMPLE_NAME:"
            for d in "$DATASET_ROOT"/*/; do
                is_dataset_dir "$d" || echo "  $(basename "$d")"
            done
            exit 1
        fi
    done

    for category in "$@"; do
        scan_category "$category"
    done

    echo "Categories requested: $*"
else
    for d in "$DATASET_ROOT"/*/; do
        [ -d "$d" ] || continue
        name=$(basename "$d")

        if is_dataset_dir "$d"; then
            record_dataset "" "$name"
        else
            scan_category "$name"
        fi
    done

    echo "Categories requested: all"
fi

sort -o "$LIST_FILE" "$LIST_FILE"
sort -o "$SKIPPED_FILE" "$SKIPPED_FILE"

N=$(wc -l < "$LIST_FILE")
N_SKIPPED=$(wc -l < "$SKIPPED_FILE")

if [ "$N" -eq 0 ]; then
    echo "No runnable datasets found in $DATASET_ROOT (missing main_lens_centres.json and/or positions.json for all $N_SKIPPED systems checked)"
    exit 1
fi

echo "Found $N runnable datasets in $SAMPLE_NAME (see $LIST_FILE):"
cat "$LIST_FILE"

if [ "$N_SKIPPED" -gt 0 ]; then
    echo "Skipped $N_SKIPPED datasets missing main_lens_centres.json and/or positions.json (see $SKIPPED_FILE):"
    cat "$SKIPPED_FILE"
fi
echo "=========================================="
echo "Submitting array job for sample '$SAMPLE_NAME': 0-$((N - 1))%${MAX_CONCURRENT}"

# Pass the sample name and the list file through to mgl_batch.sh as environment
# variables, so each array task knows which sample it belongs to and which list
# to read its category/dataset pair from.
sbatch --array=0-$((N - 1))%${MAX_CONCURRENT} \
    --export=ALL,PROJECT_DIR="$PROJECT_DIR",SAMPLE_NAME="$SAMPLE_NAME",DATASET_LIST="$LIST_FILE" \
    "$ARRAY_SCRIPT"

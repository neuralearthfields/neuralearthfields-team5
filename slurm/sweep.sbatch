#!/bin/bash
#SBATCH --job-name=sweep
#SBATCH --account=ag_igg_roscher
#SBATCH --partition=mlgpu_medium
#SBATCH --reservation=hackathon_team5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A_%a.out

# One array task per line of a sweep file; each line holds train.py arguments
# (# comments and blank lines are skipped). Submit from the repo root:
#   f=sweeps/satclip.txt; sbatch --array=1-$(grep -cvE '^\s*(#|$)' $f) slurm/sweep.sbatch $f
# Args after the file go to every run, e.g. ... slurm/sweep.sbatch $f --steps 40000
# SCRIPT=region.py runs the regional test bed instead of train.py:
#   f=sweeps/region.txt; SCRIPT=region.py sbatch --array=1-$(grep -cvE '^\s*(#|$)' $f) slurm/sweep.sbatch $f
# Lines are read when a task starts: don't edit the file while tasks are pending.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

ARGS=$(grep -vE '^\s*(#|$)' "$1" | sed -n "${SLURM_ARRAY_TASK_ID}p")
echo "job $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID on $(hostname): $ARGS ${*:2}"
# shellcheck disable=SC2086  # word-split the line into arguments
uv run --frozen --no-sync python "${SCRIPT:-train.py}" $ARGS "${@:2}"

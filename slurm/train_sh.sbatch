#!/bin/bash
#SBATCH --job-name=sh
#SBATCH --account=ag_igg_roscher
#SBATCH --partition=mlgpu_medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --reservation=hackathon_team5

# One array task per spherical-harmonics degree L.
# Submit from the repo root:  sbatch slurm/train_sh.sbatch
# Extra args go to train_sh.py: sbatch slurm/train_sh.sbatch --network mlp --steps 30000
# Data must already be in data/ and the venv set up (uv sync) on the login node.
set -euo pipefail

DEGREES=(60 80 100 120)
L=${DEGREES[$SLURM_ARRAY_TASK_ID]}

cd "$SLURM_SUBMIT_DIR"
echo "job $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID on $(hostname): L=$L"
nvidia-smi -L || true

uv run --frozen --no-sync python train_sh.py --degree "$L" "$@"

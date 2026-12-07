#!/bin/bash
#SBATCH --job-name=sh-eval
#SBATCH --account=ag_igg_roscher
#SBATCH --partition=mlgpu_medium
#SBATCH --reservation=hackathon_team5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out

# Evaluate all runs in outputs/ against baselines; extra args go to evaluate.py.
#   sbatch slurm/evaluate.sbatch
#   sbatch --dependency=afterany:<train_jobid> slurm/evaluate.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
uv run --frozen --no-sync python evaluate.py "$@"

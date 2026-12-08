#!/bin/bash
#SBATCH --job-name=pretrain
#SBATCH --account=ag_igg_roscher
#SBATCH --partition=mlgpu_medium
#SBATCH --reservation=hackathon_team5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

# Image pretraining (stages 0+1, pretrain.py) then WorldCover fine-tuning (stage 2, train.py).
# Model flags ("$@") go to both scripts, so the architecture matches; pretraining-only flags
# go in PRE_ARGS. Submit from the repo root:
#   PRE_ARGS="--shards 10" sbatch slurm/pretrain.sbatch --degree 39
#   LINK=--frozen-from PRE_ARGS="--shards 100 --objective sigreg" sbatch slurm/pretrain.sbatch --degree 39
# Stage 0 caches the image embeddings in data/, later runs with the same --shards reuse them.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PRE=pre_${SLURM_JOB_ID}
LINK=${LINK:---init-from}  # or LINK=--frozen-from: pretrained encoder as a frozen second branch
echo "job $SLURM_JOB_ID on $(hostname): model args: $* | pretrain args: ${PRE_ARGS:-}"
# shellcheck disable=SC2086  # word-split PRE_ARGS into arguments
uv run --frozen --no-sync python pretrain.py "$@" ${PRE_ARGS:-} --name "$PRE"
uv run --frozen --no-sync python train.py "$@" "$LINK" "outputs/$PRE"

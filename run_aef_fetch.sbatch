#!/bin/bash
#SBATCH --job-name=aef-fetch
#SBATCH --partition=mlgpu_medium
#SBATCH --account=ag_ilr_russwurm
#SBATCH --reservation=hackathon_team5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.log

# Reads the coarse layers of the AlphaEarth satellite embeddings at our places. It uses no graphics card,
# the card is asked for only because this partition hands out machines by card.
#
# Before the first run, once on the login node
#   uv pip install --python ~/.venvs/neuralearthfields/bin/python zstandard "numpy==2.5.3"
# Needs outputs/places_train.npy and outputs/places_fresh.npy from the baseline with BASELINE_SAVE_PLACES=1.
#   start it      sbatch run_aef_fetch.sbatch
#   watch it      tail -f slurm-<job number>.log
# A quarter of the data for a first test (1.28 km and 2.56 km per pixel only)
#   AEF_LEVELS=7,8 AEF_FIRST_BYTES=420000 sbatch run_aef_fetch.sbatch
# A second run continues where the first one stopped. Files on disk are not fetched again.

set -eo pipefail
source "$HOME/.venvs/neuralearthfields/bin/activate"
cd "$SLURM_SUBMIT_DIR"
python -u aef_fetch.py

#!/bin/bash
#SBATCH --job-name=hybrid-grid
#SBATCH --partition=mlgpu_medium
#SBATCH --account=ag_ilr_russwurm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.log
#SBATCH --reservation=hackathon_team5

# Trains the 12-face grid network twice on one graphics card of the Bonn cluster,
# once against the neighbour vote and once on the real labels.
#
# Put this file and hybrid_grid.py into one folder on the cluster, best the starter folder, because the
# training file is then already in its data/ folder. From that folder
#   start it      sbatch run_hybrid.sbatch
#   watch it      squeue --me          and          tail -f slurm-<job number>.log
#   stop it       scancel <job number>
#
# The account above is the one from the HPC team's mail. Your own check is
#   sacctmgr -n show assoc user=$USER format=account%25,partition%20
# The job runs on the team's reserved cards (reservation hackathon_team5, checked with scontrol).
# For the normal queue, put a second # in front of the reservation line above.
# The results land in outputs/ next to this file.

set -eo pipefail
source "$HOME/.venvs/neuralearthfields/bin/activate"     # the Python set-up the organisers' tool builds on the login node
cd "$SLURM_SUBMIT_DIR"

# Only one of the two trainings. Remove the # to use it.
# export HYBRID_RUNS="labels"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u hybrid_grid.py

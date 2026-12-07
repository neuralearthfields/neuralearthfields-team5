#!/bin/bash
#SBATCH --job-name=implicit-baseline
#SBATCH --partition=mlgpu_medium
#SBATCH --account=ag_ilr_russwurm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.log
#SBATCH --reservation=hackathon_team5

# Trains the implicit baseline on one graphics card of the Bonn cluster.
#
# Put this file and implicit_baseline.py into one folder on the cluster, best the starter folder, because the
# training file is then already in its data/ folder. From that folder
#   start it      sbatch run_baseline.sbatch
#   watch it      squeue --me          and          tail -f slurm-<job number>.log
#   stop it       scancel <job number>
#
# The job runs on the team's reserved cards (reservation hackathon_team5, checked with scontrol).
# For the normal queue, put a second # in front of the reservation line above.
# The results land in outputs/ next to this file.

set -eo pipefail
source "$HOME/.venvs/neuralearthfields/bin/activate"     # the Python set-up the organisers' tool builds on the login node
cd "$SLURM_SUBMIT_DIR"

# Several encodings in one job, the neighbour vote is asked only once. Remove the # to use it.
# export BASELINE_RUNS="harmonics waves random wrap direct harmonics+waves"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u implicit_baseline.py

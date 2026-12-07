#!/bin/bash
#SBATCH --job-name=aef-teacher
#SBATCH --partition=mlgpu_medium
#SBATCH --account=ag_ilr_russwurm
#SBATCH --reservation=hackathon_team5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.log

# Trains the classifier on the satellite embeddings, tests the two gates, and writes outputs/teacher_train.npy
# only if both pass. Run it after run_aef_fetch.sbatch has finished.
#   start it      sbatch run_aef_teacher.sbatch
#   watch it      tail -f slurm-<job number>.log
# If the fetch job ran with AEF_LEVELS=7,8, give the same layers here
#   TEACHER_LEVELS=7,8 sbatch run_aef_teacher.sbatch

set -eo pipefail
source "$HOME/.venvs/neuralearthfields/bin/activate"
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u aef_teacher.py

#!/bin/bash
#SBATCH --job-name=big-teacher
#SBATCH --partition=mlgpu_medium
#SBATCH --account=ag_ilr_russwurm
#SBATCH --reservation=hackathon_team5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=01:30:00
#SBATCH --output=slurm-%j.log

# Builds the teacher's answers for a larger set of places without filling the home folder.
#
# The satellite numbers at the places (about 16 GB for 65.5 million places) are only an in-between
# product. This job keeps them in the machine's memory (/dev/shm) and throws them away at the end.
# Only the teacher file (about 1.4 GB) is copied to outputs/. The first try wrote them to the home
# folder and ran into the disk quota.
#
# Needs outputs/places_train_big.npy and outputs/vote_train_big.npy, from the baseline with
#   BASELINE_SET=_big BASELINE_SAVE_PLACES=1 BASELINE_PLACES_ONLY=1
# and the raw satellite bytes in outputs/aef_cache.
#   start it      sbatch run_big_teacher.sbatch
#   another set   BIG_SET=_huge sbatch run_big_teacher.sbatch

set -eo pipefail
source "$HOME/.venvs/neuralearthfields/bin/activate"
cd "$SLURM_SUBMIT_DIR"
SET="${BIG_SET:-_big}"
HERE="$PWD"
WORK="/dev/shm/${USER}_${SLURM_JOB_ID}"
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT
for f in "places_train${SET}.npy" "vote_train${SET}.npy"; do
  if [ ! -f "outputs/$f" ]; then echo "outputs/$f is missing"; exit 1; fi
  ln -s "$HERE/outputs/$f" "$WORK/$f"
done
ln -s "$HERE/outputs/aef_cache" "$WORK/aef_cache"
echo "work folder $WORK"
df -h /dev/shm | tail -n 1

AEF_OUT="$WORK" AEF_SET="$SET" AEF_LEVELS=5,6,7,8 AEF_FIRST_BYTES=4500000 python -u aef_fetch.py
TEACHER_OUT="$WORK" TEACHER_SET="$SET" TEACHER_LEVELS=5,6,7,8 TEACHER_NAME=_v5 python -u aef_teacher.py

cp "$WORK/teacher_train${SET}_v5.npy" "outputs/teacher_train${SET}_v5.npy.part"
mv "outputs/teacher_train${SET}_v5.npy.part" "outputs/teacher_train${SET}_v5.npy"
cp "$WORK/teacher_report${SET}_v5.json" outputs/ 2>/dev/null || true
ls -la "outputs/teacher_train${SET}_v5.npy"
echo "big teacher done"

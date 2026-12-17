#!/bin/bash
#SBATCH --partition=gpu-bio           # partition you want to run job in
#SBATCH -A ksibio                # use account project instead of default
#SBATCH --time=1-00:00:00      # walltime for the job in format (days-)hours:minutes:seconds
#SBATCH --nodes=1                 # number of nodes
#SBATCH --ntasks-per-node=1       # processes per node
#SBATCH --cpus-per-task=6         # cpus per tasks
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=8G          # memory resource per cpu
#SBATCH --array=0-9               # one release run per task, see below
#SBATCH --job-name="release_train"     # change to your job name
#SBATCH --error=release-train-error_%A_%a.txt      # %A is the array's job id, so a resubmission keeps the earlier logs
#SBATCH --output=release-train-output_%A_%a.txt
#SBATCH --mail-user=samofanci@gmail.com # send email when job changes state to email address user@example.com

# Release training on Slurm: one task per release run, an array over the two release datasets and
# the five residue sets. Each task trains the five folds of its run one after another, then checks
# the restored ensemble. What a task trains, the arguments and the MODEL choice are in
# release_training.sh, which this script calls; release_training_pbs.sh is the PBS variant.
#
#   index 0-4: dbptm, 5-9: dbptm_v2; residue set S, T, Y, ST, STY (index modulo 5)
#
#   sbatch release_training_slurm.sh                   # all ten runs
#   sbatch --array=5-9 release_training_slurm.sh       # dbptm_v2 only
#   sbatch --array=3 release_training_slurm.sh         # a single run
#   MODEL=lora sbatch release_training_slurm.sh        # the LoRA family instead of selective finetuning
#
# Walltime. A task that is killed before its fifth fold has lost nothing but the running epoch:
# submitting the same command again continues every unfinished run at its first unfinished fold, and
# a finished run exits at once. A longer limit: sbatch --time=4-00:00:00 release_training_slurm.sh
#
# The runs go to scripts/new_logs/, like the other runs on this cluster (LOGS of
# identity_cross_eval.sh and demo_eval_slurm.sh). The repository is /work/fancis/phossil; PHOSSIL_DIR
# overrides it.
#
# To see what an index would run without the queue: DRY_RUN=1 RUN_FROM=scripts ./release_training.sh <index>

source ~/.bashrc
shopt -s expand_aliases

start_conda
conda activate phossil

task="${1:-${SLURM_ARRAY_TASK_ID:-}}"
RUN_FROM=scripts bash "${PHOSSIL_DIR:-/work/fancis/phossil}"/scripts/release_training.sh "$task"

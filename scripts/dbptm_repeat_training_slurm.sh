#!/bin/bash
#SBATCH --partition=gpu-bio
#SBATCH -A ksibio
#SBATCH --time=1-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=8G
#SBATCH --array=0-5
#SBATCH --job-name=dbptm_repeat
#SBATCH --output=dbptm-repeat-%A_%a.log

# Submit from the repository root, once per MODEL. See dbptm_repeat_training.sh.
#   MODEL=finetuning sbatch scripts/dbptm_repeat_training_slurm.sh
#   MODEL=lora sbatch scripts/dbptm_repeat_training_slurm.sh
repo="${PHOSSIL_DIR:-${SLURM_SUBMIT_DIR:?Submit with sbatch from the repository root}}"
if [[ ! -x "$repo/venv/bin/python" ]]; then
    source ~/.bashrc
    shopt -s expand_aliases
fi
# Bash reads aliases when it parses the block, after loading the cluster's start_conda.
if [[ ! -x "$repo/venv/bin/python" ]]; then
    start_conda || exit 1
    conda activate "${CONDA_ENV:-phossil}" || exit 1
fi

exec bash "$repo/scripts/dbptm_repeat_training.sh" "${SLURM_ARRAY_TASK_ID:?Missing Slurm array index}"

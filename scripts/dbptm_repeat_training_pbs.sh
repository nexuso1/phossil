#!/bin/bash
#PBS -N dbptm_repeat
#PBS -q gpu
#PBS -l select=1:ncpus=6:ngpus=1:gpu_mem=24gb:mem=48gb:scratch_local=10gb
#PBS -l walltime=24:00:00
#PBS -J 0-5

# Submit from the repository root. Request a larger GPU for LoRA.
#   qsub -v MODEL=finetuning scripts/dbptm_repeat_training_pbs.sh
#   qsub -v MODEL=lora -l select=1:ncpus=6:ngpus=1:gpu_mem=48gb:mem=48gb:scratch_local=10gb scripts/dbptm_repeat_training_pbs.sh
repo="${PHOSSIL_DIR:-${PBS_O_WORKDIR:?Submit with qsub from the repository root}}"
if [[ -n "${SCRATCHDIR:-}" ]]; then
    export TMPDIR="$SCRATCHDIR"
fi
if [[ ! -x "$repo/venv/bin/python" ]]; then
    module add mambaforge || exit 1
    mamba activate "${CONDA_ENV:-$PBS_O_WORKDIR/.conda/envs/phossil}" || exit 1
fi

exec bash "$repo/scripts/dbptm_repeat_training.sh" "${PBS_ARRAY_INDEX:?Missing PBS array index}"

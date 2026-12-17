#!/bin/bash
# Trains one release run: the five folds of one run family on the release splits of one dataset and
# residue set (scripts/release_splits.py), with the arguments of the family's cross-validation runs.
# This is the part the scheduler scripts share; release_training_pbs.sh and
# release_training_slurm.sh set up the environment and call it with their array index.
#
#   release_training.sh <task 0-9>
#
#   task   dataset   splits                                  task   dataset   splits
#   0-4    dbptm     splits_<res>_chunked_50_max_release     5-9    dbptm_v2  splits_<res>_chunked_50_sc_release
#   <res> = S, T, Y, ST, STY in that order (task modulo 5)
#
# Environment:
#   MODEL     the run family, with the arguments of its archived cross-validation runs:
#               finetuning (default)  ft_selective.py, finetuning_drop_<res>_2_650M_<dataset><splits suffix>
#               lora                  lora_model.py,   lora_no_hpc_rank128_strength8_<res>_2_650M_...
#   RUN_FROM  directory of the repository to run from, which is where new_logs/<run> goes: model
#             (default, the PBS runs) or scripts (the Slurm runs). The data paths stored in the run's
#             metadata are ../data/... either way, as in the archived runs.
#   DRY_RUN   when set, check the files and print the training command instead of running anything:
#               for i in $(seq 0 9); do DRY_RUN=1 ./release_training.sh $i; done
#
# A run that was interrupted continues where it stopped when the same task is launched again: at its
# first unfinished fold, from that fold's checkpoint. A finished run exits at once. The folds of one
# run must not be trained by parallel jobs (--fold): each job rewrites the whole metadata.json from
# the copy it loaded at its start, so they would overwrite each other's folds.
#
# When the last fold finishes, training writes the ensemble thresholds to new_logs/<run>/ensemble.json,
# and the restored ensemble is then checked against the saved validation predictions
# (ensemble_predict.py --verify). The run is ready for
#   python ensemble_predict.py new_logs/<run> --entry <entry> --fasta proteins.fasta -o predictions.tsv.gz
# (ensemble_prediction.md).
#
# Needs data/<dataset>/splits_<res>_<...>_release.json and dbptm_info_chunked.json.

set -u

# "<dataset> <splits suffix>" per block of five tasks
datasets=(
    "dbptm _chunked_50_max_release"
    "dbptm_v2 _chunked_50_sc_release"
)
# The order of batch_training.sh, which picks the residue set by index
residues=(S T Y ST STY)
type=650M
pos_weight=2

task="${1:-}"
n_tasks=$(( ${#datasets[@]} * ${#residues[@]} ))
if [[ ! "$task" =~ ^[0-9]+$ ]] || (( task >= n_tasks )); then
    echo "Task '$task' has to be 0-$(( n_tasks - 1 )); usage: $0 <task>" >&2
    exit 1
fi
read -r dataset splits_suffix <<< "${datasets[$(( task / ${#residues[@]} ))]}"
index=$(( task % ${#residues[@]} ))

# Arguments shared by both families (metadata.json of the archived runs)
train_args=(--epochs=30 --batch_size=4 --accum=8 --lr=5e-5 --patience=5 --weight_decay=1e-4 --num_workers=5)
model="${MODEL:-finetuning}"
case "$model" in
    finetuning)
        entry=ft_selective
        name=finetuning_drop
        train_args+=(--dropout=0.15 "--indices=[-1, -2, -3]")
        ;;
    lora)
        entry=lora_model
        name=lora_no_hpc_rank128_strength8
        train_args+=(--dropout=0 --lora_rank=128 --lora_alpha=90.5097 --lora_dropout=0.05)
        ;;
    *)
        echo "Unknown MODEL '$model', has to be finetuning or lora" >&2
        exit 1
        ;;
esac

run_from="${RUN_FROM:-model}"
if [[ "$run_from" != model && "$run_from" != scripts ]]; then
    echo "Unknown RUN_FROM '$run_from', has to be model or scripts" >&2
    exit 1
fi
dry_run="${DRY_RUN:-}"

# Every path below is relative to a directory next to model/, scripts/ and data/
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir"/../"$run_from" || exit 1

# The run directory batch_training.sh assembles
run=new_logs/"$name"_"${residues[$index]}"_"$pos_weight"_"$type"_"$dataset""$splits_suffix"
echo "task $task: $model, $dataset, residues ${residues[$index]} -> $run_from/$run"

bash ../scripts/batch_training.sh --index "$index" --job_script ../model/"$entry".py --dataset "$dataset" \
    --splits_suffix "$splits_suffix" --type "$type" --pos_weight "$pos_weight" --name "$name" \
    --data_dir ../data ${dry_run:+--dry_run} "${train_args[@]}"
status=$?
if [[ "$status" -ne 0 || -n "$dry_run" ]]; then
    exit "$status"
fi

if [[ ! -f "$run"/ensemble.json ]]; then
    echo "$run has no ensemble.json: not every fold is finished, submit the job again to continue" >&2
    exit 1
fi
python ../model/ensemble_predict.py "$run" --entry "$entry" --verify

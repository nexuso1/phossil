#!/bin/bash
# One five-fold dbPTM run per task. The first six tasks cover the paper comparison.
#   DRY_RUN=1 MODEL=finetuning bash scripts/dbptm_repeat_training.sh 0
#   DRY_RUN=1 MODEL=lora       bash scripts/dbptm_repeat_training.sh 3
#   DRY_RUN=1 MODEL=deeppsp    bash scripts/dbptm_repeat_training.sh 0
# External models also accept EXTERNAL_FOLD=0..4 and EXTERNAL_PYTHON=/path/to/python.
#
# Task     0   1   2   3   4   5   6   7    8   9
# Split   43  43  43  44  44  44  43  43   44  44
# Residue  S   T   Y   S   T   Y  ST  STY  ST  STY
set -eu

if [[ $# != 1 || ! "$1" =~ ^[0-9]$ ]]; then
    echo "Usage: MODEL=finetuning|lora|deeppsp|musitedeep|phosf3c $0 <task 0-9>" >&2
    exit 1
fi

# Pairs of split seed and residue index in batch_training.sh.
tasks=("43 0" "43 1" "43 2" "44 0" "44 1" "44 2" "43 3" "43 4" "44 3" "44 4")
read -r split_seed index <<< "${tasks[$1]}"
cd "$(dirname "${BASH_SOURCE[0]}")/../model"

# Match the archived chunked_max runs, including their training seed and worker counts.
args=(--seed=42 --epochs=30 --batch_size=4 --accum=8 --lr=5e-5 --patience=5 --weight_decay=1e-4)
case "${MODEL:-finetuning}" in
    deeppsp|musitedeep|phosf3c)
        residues=(S T Y ST STY)
        driver=python
        if [[ -x ../venv/bin/python ]]; then driver=../venv/bin/python; fi
        exec "$driver" ../scripts/dbptm_repeat_external.py "$MODEL" "$split_seed" "${residues[index]}"
        ;;
    finetuning)
        entry=ft_selective.py
        name=finetuning_drop
        workers=0
        if (( index >= 3 )); then workers=5; fi
        args+=(--num_workers="$workers" --dropout=0.15 "--indices=[-1, -2, -3]")
        ;;
    lora)
        entry=lora_model.py
        name=lora_no_hpc_rank128_strength8
        args+=(--num_workers=5 --dropout=0 --lora_rank=128 --lora_alpha=90.5097 --lora_dropout=0.05)
        ;;
    *)
        echo "MODEL must be finetuning, lora, deeppsp, musitedeep or phosf3c" >&2
        exit 1
        ;;
esac

# batch_training.sh invokes python. Prefer the checkout's venv when present.
export PATH="$PWD/../venv/bin:$PATH"
exec bash ../scripts/batch_training.sh --data_dir ../data --dataset dbptm \
    --splits_suffix "_chunked_max_split${split_seed}" --index "$index" \
    --job_script "$entry" --name "$name" --type 650M --pos_weight 2 \
    ${DRY_RUN:+--dry_run} "${args[@]}"

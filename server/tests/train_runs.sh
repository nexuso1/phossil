#!/bin/bash
# Trains the tiny release runs of the server tests on the toy dataset (make_dataset.py): ESM2 8M,
# 2 epochs, selective finetuning (ft_<res>) and LoRA (lora_<res>) for S, T, Y, ST and STY, into
# new_logs/. About 1 min per run on a CPU. The runs mean nothing as predictors; they are real
# checkpoints with real ensemble.json files to test the export and the server against.
# new_logs/ and bundles/ are not in git (2 GB of checkpoints); this script rebuilds both from
# scratch, deleting what is there, and ends with the export:
#   python ../export_bundle.py --name ft --entry ft_selective -o bundles/ft new_logs/ft_{S,T,Y,ST,STY}
#   python ../export_bundle.py --name lora --entry lora_model -o bundles/lora new_logs/lora_{S,T,Y,ST,STY}
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
PY="${PYTHON:-../../venv/bin/python}"
rm -rf new_logs bundles
common=(--type 8M --epochs 2 --batch_size 4 --accum 1 --lr 1e-3 --prot_info_path info.json --dataset_path splits.json)
for res in S T Y ST STY; do
    residues="[$(echo "$res" | sed "s/./'&',/g; s/,$//")]"
    "$PY" ../../model/ft_selective.py "${common[@]}" --residues "$residues" --indices "[-1,-2]" -o ft_"$res" \
        > log_ft_"$res".txt 2>&1 || echo "FAILED: ft $res"
    "$PY" ../../model/lora_model.py "${common[@]}" --residues "$residues" --lora_rank 4 -o lora_"$res" \
        > log_lora_"$res".txt 2>&1 || echo "FAILED: lora $res"
done
# The resume checkpoints and TensorBoard logs are half of the size and of no use here
rm -rf new_logs/*/fold_*/chkpt.ckpt new_logs/*/fold_*/tb_log
"$PY" ../export_bundle.py --name ft --entry ft_selective -o bundles/ft new_logs/ft_{S,T,Y,ST,STY} || exit 1
"$PY" ../export_bundle.py --name lora --entry lora_model -o bundles/lora new_logs/lora_{S,T,Y,ST,STY} || exit 1

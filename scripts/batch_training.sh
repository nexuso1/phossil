#!/bin/bash
# Launches a job with residues chosen according to the PBS job array index.
#
# Arguments are named and may be given in any order, either as "--arg value" or
# "--arg=value". Anything that is not one of the arguments below is passed
# through to the job script, after the positional arguments it already expects.
#
#   --index          PBS job array index, selects the residue set (required)
#   --job_script     script to launch (required)
#   --dataset        dbptm | dbptm_v2 | phos | deeppsp (required); dbptm_v2 is the rebuilt dbPTM
#                    info file (scripts/build_dbptm_info.py) and its clusterings in data/dbptm_v2
#   --splits_suffix  suffix of the splits file, e.g. "_max" (default: empty); for dbptm_v2
#                    "_chunked[_50|_70]_sc" (set cover) or "_chunked[_50|_70][_c20|_c20_both]_max"
#   --type           model type passed to the job script
#   --pos_weight     positive class weight (default: empty, the training default)
#   --data_dir       root of the data directory (default: <repo dir>/data)
#   --name           run name prefix
#   --dry_run        check the files and print commands without running them (takes no value)
#
# The run directory is <name>_<residues>_<pos_weight>_<type>_<suffix>, passed to
# the job script as -o. Relaunching with the same arguments resumes the run:
# training reads new_logs/<run dir>/metadata.json, continues at the first
# unfinished fold and picks up that fold's checkpoint if it has one.

set -u

usage() {
    awk 'NR > 1 && /^#/ {print; next} NR > 1 {exit}' "$0"
    exit "${1:-1}"
}

index=""
job_script=""
dataset=""
splits_suffix=""
type=""
pos_weight=""
repo_dir=/work/fancis/phossil
script_dir="$repo_dir"/scripts
data_dir="$repo_dir"/data
name=""
dry_run=0

# Arguments that are not recognized below, forwarded to the job script as-is
extra_args=()

while [[ $# -gt 0 ]]; do
    if [[ "$1" == "--dry_run" ]]; then
        dry_run=1
        shift
        continue
    fi

    # Split "--arg=value" into an argument and a value, leave "--arg value" alone
    case "$1" in
        --*=*)
            arg="${1%%=*}"
            value="${1#*=}"
            has_inline_value=1
            ;;
        *)
            arg="$1"
            value="${2-}"
            has_inline_value=0
            ;;
    esac

    known=1
    case "$arg" in
        --index) index="$value" ;;
        --job_script) job_script="$value" ;;
        --dataset) dataset="$value" ;;
        --splits_suffix) splits_suffix="$value" ;;
        --pos_weight) pos_weight="$value" ;;
        --type) type="$value" ;;
        --data_dir) data_dir="$value" ;;
        --name) name="$value" ;;
        -h|--help) usage 0 ;;
        *) known=0 ;;
    esac

    if [[ "$known" -eq 0 ]]; then
        extra_args+=("$1")
        shift
        continue
    fi

    if [[ "$has_inline_value" -eq 1 ]]; then
        shift
    else
        if [[ $# -lt 2 ]]; then
            echo "Missing value for $arg" >&2
            exit 1
        fi
        shift 2
    fi
done

residues=( [0]=S [1]=T [2]=Y [3]=ST [4]=STY )

if [[ -z "$index" || -z "$job_script" || -z "$dataset" ]]; then
    echo "--index, --job_script and --dataset are required" >&2
    usage
fi

if [[ ! "$index" =~ ^[0-9]+$ ]] || [[ -z "${residues[$index]+set}" ]]; then
    echo "Invalid index '$index', has to be one of: ${!residues[*]}" >&2
    exit 1
fi

declare -A prot_info
prot_info=( ["dbptm"]="$data_dir"/dbptm/dbptm_info_chunked.json ["dbptm_v2"]="$data_dir"/dbptm_v2/dbptm_info_chunked.json ["phos"]="$data_dir"/phosphosite_sequences/phosphosite_df_chunked.json ["deeppsp"]="$data_dir"/deeppsp/dpsp_info_"${residues[$index]}"_chunked.json )
suffix="$dataset""$splits_suffix"

if [[ -z "${prot_info[$dataset]+set}" ]]; then
    echo "Unknown dataset '$dataset', has to be one of: ${!prot_info[*]}" >&2
    exit 1
fi

splits_path="$data_dir"/"$dataset"/splits_"${residues[$index]}""$splits_suffix".json

# A wrong suffix would otherwise only fail inside the job, after the environment is set up
for path in "$splits_path" "${prot_info[$dataset]}"; do
    if [[ ! -f "$path" ]]; then
        echo "Missing file: $path" >&2
        exit 1
    fi
done

run_command() {
    if (( dry_run )); then
        printf '%q ' "$@"
        echo
    else
        "$@"
    fi
}

out_dirname="$name"_"${residues[$index]}"_"$pos_weight"_"$type"_"$suffix"

# The training script resumes an existing run on its own, from the metadata and the checkpoints in
# new_logs/"$out_dirname", so the same command line launches a run and continues it
echo "launching $job_script with index $index, residues ${residues[$index]}, splits path: $splits_path prot info: ${prot_info[$dataset]} suffix $suffix out dir $out_dirname"
run_command python "$job_script" --residues="${residues[$index]}" --dataset_path="$splits_path" \
    --prot_info_path="${prot_info[$dataset]}" --type="$type" -o "$out_dirname" \
    ${pos_weight:+--pos_weight="$pos_weight"} ${extra_args[@]+"${extra_args[@]}"}

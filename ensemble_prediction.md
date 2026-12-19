# Ensemble prediction

`model/ensemble_predict.py` predicts phosphorylation sites with the five fold models of one release run
used together. It reports the mean of the members' probabilities and calls sites by a vote: each member
calls a site at its own threshold, tuned on its validation predictions, and the majority decides (3 of 5).
Training tunes and saves the thresholds itself, so prediction is a single command.

A release run is an ordinary 5-fold training run on the `_release` splits of `scripts/release_splits.py`,
in which every fold trains on 80 % of the proteins and validates on the other 20 %.

## What the run directory must hold

```
<run dir>/
    metadata.json                              training arguments (residues, backbone, paths)
    ensemble.json                              the tuned thresholds             (prediction)
    fold_N/best.ckpt                           the member's checkpoint          (prediction, --verify)
    fold_N/val_preds_fold_N_stitched.json      its validation predictions       (tuning again)
    fold_N/val_preds_fold_N.json               the same per chunk               (--verify)
```

Training writes all of these (`scripts/release_training_pbs.sh` and `release_training_slurm.sh` submit the
release runs as a job array and finish each with the check of step 1 below; the PBS runs are in
`model/new_logs/`, the Slurm ones in `scripts/new_logs/`, and the commands below work from either directory
as `python ../model/ensemble_predict.py new_logs/<run> ...`). `ensemble.json` appears when the last fold of a run on release splits
finishes, whether the folds were trained in one job or one after another with `--fold N` (never in
parallel jobs, which overwrite each other's `metadata.json`): the training log then
shows `wrote new_logs/<run>/ensemble.json` and the thresholds. Before that it prints how many folds have
validation predictions so far. Runs on other splits get no `ensemble.json`.

The archive in `model/logs/` has no checkpoints. Prediction needs the run directory with its `best.ckpt`
files (`model/new_logs/<run>` on the machine that trained it).

The pretrained backbone is fetched from Hugging Face on first use, as in training.

## Running it

Run everything from `model/`.

### 1. Check the restored models (once per run)

```bash
python ensemble_predict.py new_logs/<run> --entry ft_selective --verify
```

Rebuilds the five members and compares each with its saved validation predictions on the first 16 chunks
of its dev partition (`--verify_chunks`). It also compares the shared forward pass with separate passes,
in values and in time. It exits with an error when a difference is above 1e-3 logits, which means the
wrong `--entry` or checkpoints that do not belong to the run. It reads the run's splits and info file
from the paths in `metadata.json`, which are relative to `model/`.

### 2. Predict

```bash
python ensemble_predict.py new_logs/<run> --entry ft_selective --fasta proteins.fasta -o predictions.tsv.gz
python ensemble_predict.py new_logs/<run> --entry lora_model --info ../data/x/x_info.json -o predictions.tsv
```

`--entry` is the module that trained the run: `ft_selective` for the finetuning runs, `lora_model` for
LoRA. The thresholds are read from `ensemble.json`.

### Tuning the thresholds again

Not needed for a run trained with the current code. For a run that has no `ensemble.json` (trained before
training wrote it), prediction tunes and writes it on first use. To redo it by hand:

```bash
python ensemble_predict.py new_logs/<run>
```

This needs neither GPU nor checkpoints, only the validation predictions, so it also works on a copy in
`model/logs/`. It overwrites `ensemble.json` and prints the thresholds.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--entry <module>` | – | Module whose `create_model` rebuilds the model. Required for prediction and `--verify`. |
| `--fasta <file>` | – | Input proteins as FASTA. |
| `--info <file>` | – | Input proteins as an info file. |
| `-o <file>` | – | Output table. Required with `--fasta` / `--info`. A name ending in `.gz` is compressed. |
| `--members` | off | Also write each member's probability. |
| `--per_residue_thresholds` | off | Joint runs: every member votes with its own threshold of the residue (S, T or Y). |
| `--threshold <p>` | tuned | Every member votes with this threshold; `ensemble.json` is not read. |
| `--retune` | off | Tune again and overwrite `ensemble.json`. |
| `--folds 0,1,2` | all finished | Use only these folds. The thresholds are then tuned on them in memory; `ensemble.json` is left as it is. With an even number of folds a tie is no call. |
| `--batch_size <n>` | 8 | Chunks per batch. Lower it when the GPU runs out of memory. |
| `--max_length`, `--overlap` | 1022, 256 | Chunking of long proteins, as in `scripts/chunk_proteins.py`. Keep the defaults. |
| `--no_shared_trunk` | off | Run every member's full forward pass. |
| `--verify` | off | Check the restored members instead of predicting. |
| `--verify_chunks <n>` | 16 | Dev chunks per fold compared by `--verify`. |
| `--cpu` | off | Run on the CPU even when a GPU is available. |

## Input formats

### FASTA (`--fasta`)

```
>P04637 any description
MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGP...
>sp|P31749|AKT1_HUMAN
MSDVAIVKEGWLHKRGEYIKTWRPRYFLLKNDGTFIGYKERPQDVDQREAPLNNFSVAQC...
```

- The protein id is the header up to the first whitespace (`P04637`, `sp|P31749|AKT1_HUMAN`). Ids must be
  unique.
- Sequences are converted to upper case and a trailing `*` is removed.
- Any length is accepted. Proteins longer than 1022 residues are split into overlapping chunks and the
  predictions are stitched back, exactly as for the training datasets.

### Info file (`--info`)

The project's dataset format: a JSON dataframe (anything `pandas.read_json` reads) with at least the
columns `id` and `sequence`.

```json
{"id": {"0": "P04637", "1": "P31749"},
 "sequence": {"0": "MEEPQSDPSV...", "1": "MSDVAIVKEG..."}}
```

- A `sites` column is ignored.
- A chunked info file (columns `parent_id`, `offset`, `parent_length`, as written by
  `scripts/chunk_proteins.py`) is accepted too. Its chunks are put back together into whole proteins first,
  so the output is the same as for the unchunked file.

## Output formats

### Prediction table (`-o`)

Tab-separated, with a header and one row per candidate residue. The candidates are the residues the run
was trained on (its `--residues`): an S model scores only serines, a joint STY model every S, T and Y.

| Column | Content |
|---|---|
| `id` | Protein id from the input. |
| `position` | Position in the whole protein, **1-based** (UniProt numbering of the given sequence). |
| `residue` | The residue at that position (`S`, `T` or `Y`). |
| `probability` | Mean of the members' probabilities, 5 decimals. Not what the call is made on. |
| `votes` | Number of members whose own probability reaches their own threshold. |
| `phosphosite` | `1` if more than half of the members vote for the site (`votes >= 3` of 5), else `0`. |
| `probability_fold_N` | Only with `--members`: the probability of the member of fold N, one column per fold. |

```
id      position  residue  probability  votes  phosphosite  probability_fold_0  probability_fold_1  ...
F4HW65  2         S        0.45324      4      1            0.49380             0.48853
F4HW65  7         S        0.47118      5      1            0.51828             0.51698
F4HW65  10        S        0.41327      2      0            0.48388             0.39162
```

- Rows of one protein are together and sorted by position. The proteins are not in input order (long
  proteins come first), so sort or join on `id` and `position`.
- A protein without any candidate residue has no rows.
- The votes use the unrounded member probabilities, so a printed value that equals a threshold after
  rounding can fall on either side.
- The members have different thresholds, so a called residue can have a lower mean probability than one
  that is not called.

### `ensemble.json`

Written into the run directory by training (see above).

| Key | Content |
|---|---|
| `folds` | The folds the thresholds were tuned on. |
| `residues` | The run's residues. |
| `fold_thresholds` | Each fold's own MCC-optimal threshold: what the member votes with. |
| `fold_residue_thresholds` | Joint runs only: per fold, one threshold per residue, used by `--per_residue_thresholds`. |
| `threshold` | The MCC-optimal threshold of the pooled validation predictions. For reference; not used for calls. |
| `validation` | Metrics of the pooled validation predictions at `threshold`: `positions`, `sites`, `mcc`, `precision`, `recall`, `auprc`, `auroc`. |
| `proteins` | Number of proteins in the pool. |
| `residue_thresholds` | Joint runs only: one pooled threshold per residue. For reference; not used for calls. |
| `residue_validation` | Joint runs only: per residue, the pooled metrics at its own threshold (`own_threshold`) and at the shared one (`shared_threshold`). |
| `warning` | Present when a protein is in several folds' dev partitions, i.e. the run is not on release splits. |

The per-residue thresholds need the run's info file (`--prot_info_path`), which is there during training.
When tuning again elsewhere, the path in `metadata.json` is used as given (relative to the directory the
run was trained from); if the file is missing the per-residue thresholds are left out and a note is printed.

## How to read the numbers

- **Each member's threshold** maximises MCC on its own validation predictions, so it is the operating
  point of that one model. The vote of five has no tuned operating point of its own, and neither would a
  threshold on the mean: no protein of the dataset is unseen by more than one member, so the ensemble
  cannot be scored on the dataset. The pooled numbers in `ensemble.json` are single-member numbers too (on
  release splits every protein is in the dev partition of exactly one member).
- **The `validation` metrics are not a performance estimate.** The checkpoint of every member and the
  threshold were selected on those same predictions. Quote the cross-validation run of the same splits
  instead.
- **Predictions on proteins of the training dataset are not predictions on new proteins**: four of the
  five members trained on each of them.

## Speed and memory

The members share every tensor that training left frozen. The script compares the checkpoints and runs
the backbone layers below the first differing one once per batch, then each member's remaining layers
and head on that output.

- **Finetuning** (last 3 of 33 layers unfrozen, 650M backbone): 30 + 5 × 3 layer passes instead of 5 × 33,
  3.66× faster than separate passes, with identical logits; 4.1 GiB peak GPU memory at batch size 4 and
  full-length chunks.
- **LoRA**: the adapters sit in the attention of every layer, so there is no shared part and every member
  runs the whole backbone. Only the memory is shared (one backbone, five sets of adapters).

The first batch is run both ways. If the shared pass does not reproduce the separate ones, a warning is
printed and the members are run separately from then on.

## Troubleshooting

- **`... does not hold the model built by the entry point`**: wrong `--entry` for this run.
- **`No finished fold with a best.ckpt`**: the run directory has no checkpoints (e.g. a copy in `logs/`),
  or `metadata.json` marks no fold as finished.
- **`... is a sharded (deepspeed) checkpoint`**: the run was trained on several GPUs; consolidate the
  checkpoint first.
- **`ensemble.json has no per-residue thresholds of the folds`**: the run is not a joint run, or the
  thresholds were tuned without the info file or by a version from before the vote. Tune again as
  described above. (`--threshold` overrides `--per_residue_thresholds`.)
- **`WARNING: the ensemble thresholds were not saved`** in the training log: tuning failed after the last
  fold; the models and predictions are complete. Tune again as described above.
- **No `ensemble.json` after training**: a fold has no validation predictions yet, or the run is not on
  release splits (a fold's `test` partition differs from its `dev`).
- **Out of memory**: lower `--batch_size`. The longest chunks are run first, so this shows at once.

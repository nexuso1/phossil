# Release ensembles and inference

[Component guide](README.md) · [Training](training.md) · [Server](server.md) · [CLI reference](../ensemble_prediction.md)

A **run** covers one set of candidate residues, such as ST. Each completed fold
provides a **member**. The CLI uses the members of one run as an **ensemble**.
A server **bundle** can contain several compatible runs from the same model family.

## Preparing release models

[release_splits.py](../scripts/release_splits.py) derives five release folds
from the chosen cross-validation (CV) split. Within each fold, CV train and dev
become release train. CV test becomes both release dev and release test.
Every selected protein is held out from training by one member and seen in
training by the other four. **Report performance from the matching CV runs.**
No release protein provides an independent test of the ensemble.

[release_training.sh](../scripts/release_training.sh) uses the ordinary fold
loop on these files. Avoid the legacy `--release` path, which monitors validation
without supplying a validation loader. The launcher's tasks select the following
runs in order.

| Tasks | Dataset and split suffix | Residues in task order |
| --- | --- | --- |
| 0–4 | `dbptm`, `_chunked_50_max_release` | S, T, Y, ST, STY |
| 5–9 | `dbptm_v2`, `_chunked_50_sc_release` | S, T, Y, ST, STY |

These previews require the local dataset files. They leave the splits and runs
unchanged.

```bash
(cd scripts && ../venv/bin/python release_splits.py --dry_run)
DRY_RUN=1 bash scripts/release_training.sh 9
MODEL=lora RUN_FROM=scripts DRY_RUN=1 bash scripts/release_training.sh 9
```

With `DRY_RUN` unset, the launcher trains one run, resumes interrupted folds and
verifies the resulting ensemble. `MODEL` defaults to `finetuning`. `RUN_FROM`
selects `model/` or `scripts/` as the parent of `new_logs/`. Activate the virtual
environment before a real run because the launcher invokes `python`.

## How a position gets its prediction

[ensemble_predict.py](../model/ensemble_predict.py) chunks long inputs, computes
member logits and stitches them back onto the protein. Each member votes yes
when its probability reaches its own validation-tuned MCC threshold. A strict
majority determines `phosphosite`. The reported `probability` is the mean of the
member probabilities.

For example, with probabilities `[0.41, 0.44, 0.47, 0.20, 0.28]` and thresholds
`[0.40, 0.42, 0.45, 0.50, 0.50]`, three members vote yes. The mean is 0.36
and the prediction is positive. Compare unrounded probabilities when checking
a vote. Output positions are 1-based.

Training writes `ensemble.json` once all release folds have stitched validation
predictions. `fold_thresholds` holds the member cutoffs. Joint runs can also
provide `fold_residue_thresholds` for `--per_residue_thresholds` when the info
file is available. The pooled `threshold` and `residue_thresholds` are descriptive.
Running the CLI with just a run directory recomputes and **overwrites** this file.

## Verify and export a toy run

These examples use existing [toy checkpoints](server.md#test-fixtures). Work
from `server/tests/` because the fixture metadata refers to `info.json` and
`splits.json` there. For research runs, use their original working directory.

```bash
(
  set -e
  cd server/tests
  ../../venv/bin/python ../../model/ensemble_predict.py new_logs/ft_STY \
    --entry ft_selective --verify
)
```

Verification compares member logits with saved validation predictions, and
shared computation with separate passes when available. Selective fine-tuning
can reuse layers before the first difference between members. LoRA adapters
in the first layer usually prevent this reuse.

### Predict from FASTA

The [data example](data.md#from-protein-to-batch) and the
[API request](server.md#following-one-request) use the same five residues.
This command writes one row each for S2, T3 and Y4. Use the ID and position to
compare outputs. Votes use the full probabilities before TSV rounding.

```bash
(
  set -e
  cd server/tests
  out=$(mktemp -d /tmp/phossil-predict.XXXXXXXX)
  printf '>example\nMSTYA\n' > "$out/example.fasta"
  ../../venv/bin/python ../../model/ensemble_predict.py new_logs/ft_STY \
    --entry ft_selective --fasta "$out/example.fasta" --members -o "$out/result.tsv"
  cat "$out/result.tsv"
)
```

For table inputs use `--info`. See the [format reference](../ensemble_prediction.md#input-formats).

### Export a bundle

Export a single STY run to a fresh directory. This example produces just the
`sty` mode. The full [export examples](../server/README.md#1-export-the-models)
combine all five residue sets per family.

```bash
(
  set -e
  cd server/tests
  out=$(mktemp -d /tmp/phossil-bundles.XXXXXXXX)
  echo "$out"
  ../../venv/bin/python ../export_bundle.py --name ft --entry ft_selective \
    -o "$out/ft" new_logs/ft_STY
)
```

[export_bundle.py](../server/export_bundle.py) checks model compatibility.
[bundle.py](../server/bundle.py) writes `bundle.json` with arguments, thresholds
and self-test logits, plus `<residues>/fold_<N>.safetensors` containing only
tensors that differ from the untrained model. The server still needs access
to the pretrained backbone. Pass the printed **parent directory** to `--bundles`.
Use `--synthetic` bundles for integration or timing only. Their predictions
have no scientific interpretation.

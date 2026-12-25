# Phossil

Phossil predicts phosphorylation at serine, threonine and tyrosine (S/T/Y) positions
with ESM2 or ESM-C. Training uses per-token binary classification and five-fold
cross-validation on proteins grouped by sequence similarity. PhosFT is the web UI.

## Component documentation

Start with [docs/README.md](docs/README.md) for the project map. Read the guide
for the area you are changing and check the linked implementation. Update the
relevant guide when a change affects a command, file format or workflow.

| Task | Guides |
| --- | --- |
| Prepare datasets, build models or run experiments | [Data](docs/data.md), [Models](docs/models.md), [Training](docs/training.md) |
| Compare runs, analyze results or regenerate figures | [Evaluation](docs/evaluation.md), [Research and reporting](docs/research.md) |
| Prepare checkpoints, export bundles or serve predictions | [Release ensembles](docs/release.md), [Server](docs/server.md) |
| Change PhosFT or either Streamlit app | [User interfaces](docs/interfaces.md) |

## Working in this repository

- Use the local `venv/`. Install dependencies with `venv/bin/python -m pip install -r requirements.txt`
  if needed. Commands below start at the repository root.
- Run training from `model/` and dataset scripts from `scripts/`. Relative paths such
  as `../data/` and `new_logs/` resolve from the working directory. Check the launcher
  before using a run's stored paths.
- Check `git status --short` before editing. This research checkout mixes tracked
  data, local analysis scripts, notebooks and large generated files. Preserve existing
  work and keep unrelated data, run outputs, bundles and credentials out of commits.
- See `CLAUDE.md` for the detailed experiment history and analysis script catalog,
  `hyperparameters.md` for run settings, `ensemble_prediction.md` for inference and
  `server/README.md` for the API, deployment and tests. Verify run availability and
  dataset counts locally. Historical notes describe several points in time.

## Models and training

- Start with `model/ft_selective.py`. A trainer can add its own options with
  `add_arguments(parser)`. It supplies `create_model(args)` returning the model and
  tokenizer, and calls `run_training(args, create_model)`. Keep shared Lightning,
  fold, metric and resume logic in `model/training.py`. See `lora_model.py` for
  adapters and `llrd_model.py` for custom optimizer groups via `get_param_groups`.
- `TokenClassifier` in `model/token_classifier_base.py` uses `self.base` and
  `self.classifier`. Its forward pass returns `(logits, base_model_outputs)`. If
  wrapping the backbone, check both `freeze_phase()` and `unfreeze_phase()` during
  frozen warmup. ESM2 uses `encoder.layer` and ESM-C uses `transformer.blocks`.
  Keep the `import esm` in `model/utils.py` for ESM-C registration with Transformers.
- Select layers with `--indices "[-1,-2,-3]"` for selective fine-tuning. The shared
  legacy flag `--unfreeze_indices` has no effect there. Keep input perturbation
  (`--modify_prob`) confined to training.
- Use a fresh `-o` name for a new experiment. Reusing one restores arguments from
  `new_logs/<name>/metadata.json` and resumes from `fold_finished`, `frozen_finished`
  and the fold checkpoint. An explicit `--fold N` overrides the stored fold.
  **Never run folds sharing an output directory concurrently.** Each job rewrites
  the entire metadata file and can erase other folds' results.
- `scripts/batch_training.sh` defines run names and dataset paths. PBS and Slurm
  wrappers contain cluster-specific paths and environment setup. To inspect the
  training options or preview a release command without launching a job, run

  ```bash
  (cd model && ../venv/bin/python ft_selective.py --help)
  DRY_RUN=1 bash scripts/release_training.sh 9
  ```

## Data and evaluation

1. Pair each `splits_*.json` with the exact info file used to create it. Fold
   partitions contain **dataframe index labels** (`.loc`). A mismatched file can
   silently select different proteins. In saved chunk predictions, `df_index` is
   instead a **position within the evaluated subset** (`.iloc`).
2. Info files contain `id`, `sequence` and **1-based** `sites`. In `model/data_loading.py`,
   `load_prot_data` converts sites to zero-based indices. Candidate labels are 1 for
   known sites and 0 otherwise. Ignore all other tokens, including padding and
   special tokens, with `-1`. Stitched indices are zero-based. Inference TSV positions
   are one-based.
3. `prep_batch` does no truncation. For ESM2, `scripts/chunk_proteins.py` splits
   sequences over 1,022 residues into overlapping chunks. Keep each site in **every**
   containing chunk. Use explicit `parent_id` and `offset` fields because protein IDs
   can contain underscores. Keep all chunks of a parent together across train, dev
   and test. Supply an explicit dev partition for chunked data. Without one,
   `FullProteinDataset.get_fold` splits training rows 80/20 with seed 42.
4. `stitch_chunk_predictions` adds the offset and chooses the prediction closest to
   a chunk center for each position. Raw metrics can count overlaps twice. Stitched
   metrics only cover included chunks. `scripts/dataset_creation.py` filters out
   chunks without positives for the selected residues. Use `model/evaluate_checkpoints.py`
   with the original checkpoints to score all chunks of the listed test proteins.

### Comparing runs

- Keep original `data/dbptm/` separate from `data/dbptm_v2/`, which resolves sequence
  mismatches per site. For connected components, the default splits use the cluster
  representative and `_max` selects the member with the most relevant sites. Set
  cover (`_sc`) selects representatives separately for each residue set.
- **Do not pair folds by number across different splits.** Even default and `_max`
  folds are assigned independently. See `scripts/cross_representative_splits.py`
  for aligning by cluster and `scripts/identity_cross_splits.py` for comparisons
  across identity levels. Check the latter's hardcoded filenames before using it
  with set cover. When pooling separate residue runs, check whether their test
  proteins match those of the joint ST or STY model.
- Early stopping and `fold_N/best.ckpt` maximize `val_mcc`. Rank settings and tune
  thresholds on validation predictions. Reserve test predictions for reporting.
  From `model/`, `../venv/bin/python threshold_metrics.py --dry-run` previews changes
  to archived `logs/` metadata. Without the flag it writes optimized metrics.
  Older runs may lack validation, stitched or optimized metrics. Skip empty folds
  and handle missing keys explicitly.

## Release ensembles and server

- Use ordinary five-fold training on the `_release` files from `scripts/release_splits.py`.
  The launcher uses `dbptm` with `_chunked_50_max_release` for tasks 0–4 and
  `dbptm_v2` with `_chunked_50_sc_release` for tasks 5–9, each in S, T, Y, ST, STY order.
  The legacy `--release` path lacks the validation loader its callbacks expect.
  Release training merges CV train and dev, uses CV test as dev and repeats dev as
  test. **Report performance from the matching CV run.** Release test scores reuse
  the data used to choose checkpoints and thresholds.
- `model/ensemble_predict.py` reports the mean probability. A positive prediction
  requires at least three of five members to vote yes using their own validation
  thresholds in `ensemble.json`. Preserve this distinction in exports, API and UI.
  Use `--entry ft_selective --verify` or `--entry lora_model --verify` to compare
  members with saved validation predictions before export.
- `server/export_bundle.py` stores changed tensors and a self-test. `server/predictor.py`
  loads one ensemble per family. Check the bundle's `synthetic` flag before interpreting
  results. Synthetic bundles are for timing and tests only.
- Run `server/app.py` as one process because jobs and models live in memory. Keep
  local testing on loopback. Follow `server/README.md` for authenticated external
  access. Keep `server/users.txt` private.
- Edit the build-free HTML, CSS and ES modules in `server/static/` for PhosFT.
  `gui/` is the older Streamlit demo. Keep `server/static/js/fasta.js` in sync with
  `parse_sequences` in `server/app.py`. Use UniProt and AlphaFold annotations only
  when the retrieved sequence matches the submission exactly.

## Verification

For model or data changes, exercise the affected path with a small fixture or a
single fold in a fresh output directory. Check boundary positions, overlapping
chunks and partition membership when changing indexing. See the
[one-fold example](docs/training.md#run-one-small-fold) and
[focused training checks](docs/training.md#focused-training-checks).

For server changes, run the relevant standalone scripts with the tiny 8M fixtures.
`test_predictions.py` checks both families against the CLI, including long inputs.

```bash
(
  set -e
  cd server/tests
  ../../venv/bin/python test_api.py
  ../../venv/bin/python test_security.py
  ../../venv/bin/python test_mixed_bundle.py
  ../../venv/bin/python test_predictions.py
)
```

The toy dataset is tracked. Its runs and bundles are local. **`server/tests/train_runs.sh`
deletes and rebuilds both fixture directories.** Check their contents before using it.
For manual frontend checks, run the toy server and exercise submission, job status
and synchronized residue selection across the track, sequence, table and 3D view.

```bash
venv/bin/python server/app.py --bundles server/tests/bundles --port 8765 --lazy
```

# Evaluation and comparisons

[Component guide](README.md) · [Data](data.md) · [Training](training.md) · [Research](research.md)

Use validation metrics to choose checkpoints, thresholds and hyperparameters.
Use held-out cross-validation (CV) test predictions for reporting. In
[release splits](release.md), test repeats validation. Check the actual
partitions before interpreting a run with `test_*` fields.

## Reading a run

The training loop writes `new_logs/` relative to its working directory. Many
analysis tools use the separate `model/logs/` archive, which may contain
predictions and metadata without checkpoints. Open `metadata.json` and inspect
`data.args`, especially `prot_info_path`, `dataset_path`, `residues` and `type`.
Resolve relative paths from the original launch directory.

| Question | Where to look |
| --- | --- |
| Which fold finished? | `data.fold_finished` if available, then the per-fold files and populated metric entries. |
| How was the checkpoint chosen? | Maximum `val_mcc` during training. This is measured on batches of chunks before stitching. |
| Which predictions were saved? | `fold_N/{val,test}_preds_fold_N.json` for chunks and the corresponding `_stitched.json` files for proteins. |
| What was reported? | `data.val_metrics` and `data.test_metrics` contain per-fold dictionaries. `val_metric_avg` and `test_metric_avg` summarize folds where present. |
| What does `stitched_test_mcc_opt` mean? | Test Matthews correlation coefficient on deduplicated positions at the fold's validation-tuned threshold. |

Older runs may lack finished flags, validation predictions, stitched metrics
or tuned thresholds. Skip empty dictionaries and report the number of folds
used for each summary. A mean of fold metrics can differ from a metric computed
after concatenating all folds.

## What stitching counts

Raw files hold parallel lists of `logits`, `labels` and zero-based
`sequence_indices` per chunk. Use `df_index` to retrieve the chunk from the
evaluated subset. [stitch_chunk_predictions](../model/data_loading.py) adds
`offset` and groups by parent ID. For an overlapping position it keeps the
prediction nearest a chunk center, using the first one on ties. The resulting
row contains the protein `id` and sorted whole-protein positions.

**Stitching only covers the chunks that were evaluated.** The split builder
can exclude a chunk with no positive site for the selected residues. This removes
negatives even from a protein represented by other chunks. For whole-protein
coverage, [evaluate_checkpoints.py](../model/evaluate_checkpoints.py) expands
the test parents to all their chunks by default.

## Thresholds

[threshold_metrics.py](../model/threshold_metrics.py) sweeps distinct validation
probabilities to maximize MCC within each fold, preferring stitched predictions
and falling back to chunk predictions. It applies the chosen threshold to available
validation and test files. The decision rule is `sigmoid(logit) >= threshold`.
F1, precision, recall and MCC depend on this cutoff. AUROC and average precision
(`auprc`) do not.

Preview a calculation on the toy run if the [server fixtures](server.md#test-fixtures)
are installed. The command only reads saved predictions and metadata.

```bash
(cd model && ../venv/bin/python threshold_metrics.py ../server/tests/new_logs/ft_STY --dry-run)
```

Removing `--dry-run` writes `opt_threshold` and `*_opt` fields into
`metadata.json` and updates summaries. With no run arguments the script scans
`logs/`. Use `--logs-root new_logs` to select current runs. The
[results dashboard](interfaces.md#experiment-dashboard) exposes the same write
operation. Ensemble votes use a separate [threshold file](release.md).

## Choose a comparison

| Situation | Approach |
| --- | --- |
| Two runs on the same held-out candidates | [significance_test.py](../model/significance_test.py) pairs stitched test positions. It reports protein-level bootstrap and permutation results, with a corrected t-test for CV fold differences. `--threshold opt` uses each run's own validation cutoffs. |
| Separate S, T and Y predictors | [combine_residue_models.py](../model/combine_residue_models.py) pools disjoint candidate sets within each fold. `--auto --list` previews groups. Its output under `logs/combined/` is a metrics-only run with `combined_from` in the saved arguments. |
| Joint ST or STY versus separate models | Check the actual test proteins. Native residue splits differ. Use aligned splits or re-evaluation on held-out candidates common to both designs. `--test-split` selects alternate prediction files when combining runs. |
| Default versus `_max` representatives | [cross_representative_splits.py](../scripts/cross_representative_splits.py) places test proteins into folds by cluster. The same fold number alone does not establish a match. |
| Different identity levels | [identity_cross_splits.py](../scripts/identity_cross_splits.py) checks nesting and builds cross-evaluation partitions. Inspect `VERSIONS` before applying it to other clustering families. [identity_cross_significance.py](../scripts/identity_cross_significance.py) groups paired results by the two source folds. |

Re-evaluation requires `fold_N/best.ckpt` and the matching `--entry` module.
Use `--metadata` to take the target splits and info file together, or `--splits`
when it indexes the run's own table. `--listed-chunks-only` disables expansion.
Choose a unique `--name` for the new prediction and metric files in each fold
directory. This tool can backfill missing validation predictions. It leaves
`metadata.json` unchanged. Check train/test separation before interpreting the
new scores.

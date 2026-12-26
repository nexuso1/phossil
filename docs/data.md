# Data preparation and loading

[Component guide](README.md) · [Training](training.md) · [Evaluation](evaluation.md)

The training input is a pair of files. The **info file** is a pandas table saved as
JSON. The **splits file** is a list of folds. Its integer values select dataframe
index labels in the info file. Reordering or regenerating the table can silently
change which proteins a split selects. Keep the two files together.

## From protein to batch

| Stage | Representation | Example for sequence `MSTYA` with a known site at T |
| --- | --- | --- |
| Info row | `id`, `sequence` and 1-based `sites` | `sites = [3]` |
| [load_prot_data](../model/data_loading.py) | Convert sites to zero-based offsets and filter to S/T/Y | T is at offset `2` |
| `labeling_fn` for STY | Positive `1`, other candidates `0`, ignored `-1` | `[-1, 0, 1, 0, -1]` |
| `prep_batch` | Add ignored labels for special tokens and padding | `[-1, -1, 0, 1, 0, -1, -1]` before any extra padding |
| Saved predictions | `sequence_indices` contain zero-based candidate offsets | `[1, 2, 3]` |
| Inference table | 1-based positions for readers | `[2, 3, 4]` |

A 0 means the candidate has no recorded positive label. With `--residues S`, even
a known T site is ignored. [FullProteinDataset.get_fold](../model/prot_dataset.py)
selects `train`, `dev` and `test` with `.loc`. Each resulting `ProteinDataset` returns
a position within that subset, later stored as `df_index`. Resolve it with `.iloc`
on the same subset in the same order. The optional `total` list describes the
selected population.

## Building splits

Run preparation scripts from `scripts/`. The usual dbPTM workflow has two inputs
to the split builder.

- [chunk_proteins.py](../scripts/chunk_proteins.py) converts the protein table to
  a chunk table. [info_to_fasta.py](../scripts/info_to_fasta.py) supports sequence
  export. Cluster the **parent proteins** so that the cluster member IDs match
  `parent_id`.
- [dataset_creation.py](../scripts/dataset_creation.py) joins the table to a
  headerless TSV of representative and member IDs, filters rows by residue set,
  selects representatives and splits by parent. It writes `splits_<res><suffix>.json`,
  a `_max` variant, dataset summaries and a site-count comparison. Choose a separate
  `--out_folder` for experiments because matching output names are reused.

The default five-fold split stratifies parents by length and holds out 20% of
the remaining parents for validation. With no explicit `dev` key the loader
instead partitions training **rows** using seed 42. On chunked data, supply
`dev` explicitly to keep siblings together.

### Recognizing dataset variants

| Name | Meaning |
| --- | --- |
| `data/dbptm/` | Original build in [dbptm.ipynb](../notebooks/dbptm.ipynb). A mismatched site window could exclude the protein. |
| `data/dbptm_v2/` | The local `scripts/build_dbptm_info.py` resolves mismatches per site. The separate `dbptm_v2_uniprot` variant adds UniProt sites. |
| `_chunked`, `_chunked_50`, `_chunked_70` | For the dbPTM series, the implicit cluster identity is 30%. Explicit suffixes select 50% or 70%. |
| Default or `_max` | Use the assigned representative or choose the member with the most distinct relevant sites. Ties in `_max` favor length, then ascending ID. Folds are drawn separately. |
| `_c20`, `_c20_both` | Connected-component variants with coverage constraints, recorded with the clustering arguments. |
| `_sc` | Set cover chooses representatives for each residue set independently. Check the residue-specific cluster file. There is no additional `_max` suffix. |
| `_release` after the variant | [Release partitions](release.md) derived from a CV split. Older single-split files can also end in `_release`, so inspect their keys. |

For example, `data/dbptm_v2/splits_STY_chunked_50_sc.json` indexes
`data/dbptm_v2/dbptm_info_chunked.json`. The original dbPTM release series uses
`data/dbptm/splits_STY_chunked_50_max_release.json` and the **v1** chunk table.
The local scripts `cluster_dbptm.sh` and `set_cover_clusters.py` in `scripts/` produce
the two clustering families. See [research tooling](research.md) for overlap checks.

### Repeated dbPTM chunked max splits

The dbPTM v1 chunked max splits use seed 42 at each identity threshold.
Repeats append `_split43` or `_split44` to the original filename stem, for
example `splits_S_chunked_50_max_split43.json`. All use
`data/dbptm/dbptm_info_chunked.json`. For each threshold and residue set
(S, T, Y, ST and STY), the repeats keep the original selected chunks.
The matching `dataset_info` CSVs give chunk counts per partition and fold.

Regenerate both seeds for the desired identity thresholds from the repository root.

```bash
# 30% identity (default)
(cd scripts && ../venv/bin/python dbptm_repeat_splits.py)

# 50% and 70% identity
(cd scripts && ../venv/bin/python dbptm_repeat_splits.py --identity 50 70)
```

[dbptm_repeat_splits.py](../scripts/dbptm_repeat_splits.py) takes the ordered
`total` rows from each original split and checks that seed 42 reproduces all five
folds before writing files. Each new seed changes both the stratified test folds
and the development holdouts. It keeps chunks of the same parent together.
Pair methods by identity threshold, residue set, split seed and fold.
The [repeat launcher](training.md#repeated-dbptm-cross-validation) targets
30% identity and fixes the training seed at 42. For the other thresholds,
use the [batch launcher](../scripts/batch_training.sh) with `--dataset dbptm`,
the matching suffix (e.g. `--splits_suffix _chunked_50_max_split43`) and `--seed=42`.

#### External predictor inputs

At 30% identity the checkout includes the FASTAs and per-fold configs for both repeats and all
five residue sets. To rebuild them from the split JSONs, run
[dbptm_repeat_external_data.py](../scripts/dbptm_repeat_external_data.py).

```bash
(cd scripts && ../venv/bin/python dbptm_repeat_external_data.py)
```

Each split produces five directories named like `splits_S_chunked_max_split43_fold0`.
All three tools make their own validation sets from the combined train and dev
proteins. The outer test set stays separate.

- `data/dbptm/fastas/` contains chunk records shared by DeepPSP and MuSiteDeep.
  The plain files are `train.fasta` and `test.fasta`. In `train###.fasta` and
  `test###.fasta`, a `#` follows each positive residue of the selected type.
- `data/phosf3c/dbptm/` contains marked whole-protein FASTAs and the two stage
  configs. Paths in the YAML files resolve from `model/new_logs/external/phosf3c/`.
  Reassembly uses all chunks of each listed parent, including flanks absent from
  the split. The [launcher](training.md#external-predictors-on-the-repeats) scores
  the final predictions on the listed chunk positions only.
- `data/dbptm/dataset_info_external_repeats.csv` lists chunk and parent counts
  and whole-protein annotation counts. The `invalid` column counts source
  annotations outside S/T/Y, which are left unmarked.

### Other datasets

- [parse_deeppsp.py](../scripts/parse_deeppsp.py) reads marked FASTA and preserves
  the original partition. [dpsp_dataset_creation.py](../scripts/dpsp_dataset_creation.py)
  rotates validation folds within the original training set and keeps a fixed test set.
- For `phos`, the [batch launcher](../scripts/batch_training.sh) reads splits in
  `data/phos/` but the chunk table in `data/phosphosite_sequences/`.
- [prepare_kinases.py](../scripts/prepare_kinases.py) prepares additional kinase
  labels. Preserve their order relative to the S/T/Y sites when subsetting rows.

## Check chunking

ESM2 has room for 1,022 residues plus two special tokens. The collator pads to the
longest sequence without truncation. Chunking uses a default overlap of 256 and
aligns the last chunk to the end, so the last overlap can be larger.

Force several splits on the small fixture without changing any source files.

```bash
(
  set -e
  cd scripts
  out=$(mktemp -d /tmp/phossil-chunks.XXXXXXXX)
  echo "$out"
  ../venv/bin/python chunk_proteins.py ../server/tests/info.json \
    --max_length 128 --overlap 32 -o "$out/info_chunked.json"
)
```

The script checks lengths, sequence slices and site recovery. The tracked fixture
has 50 proteins and yields 87 chunks with these settings. Its original splits
still index the **unchunked** table. Use the output here only for inspecting chunks.

Each row carries `parent_id`, `parent_length`, `chunk_index` and a zero-based
`offset`. Never infer the parent by stripping an ID suffix. A site at parent
position 105 belongs at local site 9 in a chunk starting at offset 96. Retain
that site in **every** chunk covering it. The [stitching step](evaluation.md)
maps local index 8 back to parent index 104 and chooses one prediction per position.

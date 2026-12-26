# Research and reporting

[Component guide](README.md) · [Data](data.md) · [Evaluation](evaluation.md) · [Dashboard](interfaces.md#experiment-dashboard)

The analysis workflow usually starts from archived `model/logs/<run>/metadata.json`
and saved fold predictions. Some work requires checkpoints, additional sequence
resources or MMseqs2 search results. Run Python tools from their own directories
and check their input and output defaults before regenerating a report. Several
tools under `scripts/` are local to the research checkout. The linked modules
below are tracked, while filenames marked as local may be absent from a fresh clone.

## Similarity, leakage and matched comparisons

Cluster membership determines how the dataset was constructed. Alignment results
answer a different question about how much of a held-out protein resembles the
training data for its particular fold.

| Question | Tools and inputs |
| --- | --- |
| Which sequences are representatives? | [fasta_from_clusters.py](../scripts/fasta_from_clusters.py) selects assigned representatives from a cluster TSV and FASTA or info table. For `_max`, use the actual split to identify the selected proteins. |
| How similar are two sequence collections? | [identity_manual.py](../scripts/identity_manual.py) computes pairwise alignment results. [remove_similar.py](../scripts/remove_similar.py) filters from similarity data. Check the ID mapping and threshold before reusing an output. |
| Are test positions covered by training matches? | Local `all_vs_all_search.sh` produces MMseqs2 hits. `split_leakage.py` counts affected proteins and sites. `nearest_train_similarity.py` distinguishes train from dev hits. Check the identity measure, coverage and search cap. |
| How do different training populations affect scores? | Use the [cross-evaluation tools](evaluation.md#choose-a-comparison) for matched test positions. Local `leakage_did.py` and `leakage_curve.py` relate gains to similarity. `giant_cluster_bootstrap.py` examines the largest cluster separately. |
| Are joint and single-residue runs comparable? | Local `derive_residue_splits.py` narrows a joint split while retaining its folds. [train_max_residue_splits.py](../scripts/train_max_residue_splits.py) changes training representatives while preserving joint dev and test rows. Local `per_residue_thresholds.py` compares joint and residue-specific cutoffs. |

For a cross-evaluation, record both the model's training split and the split
defining the evaluated candidates. When two different folds score the same
protein, the pair of fold IDs defines the comparison group. Such groups are
not independent CV folds.

## Embeddings and attention

[compute_embeddings.py](../model/compute_embeddings.py) exports final hidden
states from a pretrained model or a saved checkpoint. In analysis mode it writes
compressed `.npz` files per protein. Use `--residues` to limit saved positions and
`--splits`, `--fold` and `--partition` to scope the proteins. Keep the info file,
fold, layer selection and checkpoint with the analysis record. The separate
[training cache](training.md#cached-embeddings-for-selective-fine-tuning) stores
inputs to an intermediate block for each chunk.

- [compute_umap.py](../model/compute_umap.py) projects the embeddings and saves
  coordinates and a figure. `--fit_size` limits the sample used for fitting.
  `--pca_dim` enables incremental dimensionality reduction for larger exports.
- Request `--attention_layers` during export for
  [attention_analysis.py](../model/attention_analysis.py). Attention maps grow
  quadratically with chunk length. The analysis summarizes attention by head,
  distance, residue composition and entropy. For TP/FP/TN/FN subsets, use the
  same run, fold and partition for attention and prediction labels.
- [attention_viz.ipynb](../notebooks/attention_viz.ipynb) and
  [embeddings.ipynb](../notebooks/embeddings.ipynb) are useful for inspecting
  individual examples. Use the Python scripts for repeatable batch output.

## Demo proteins and error analysis

[demo_evaluation.py](../model/demo_evaluation.py) selects a scoring fold for each
demo protein by inspecting train/dev membership and homologous regions. It uses
saved predictions where available and can fill gaps from checkpoints.
[demo_summary.py](../model/demo_summary.py) reads `sites.csv` under
`data/demo_eval/` and produces per-protein, pooled and canonical-site reports.
It reapplies fold thresholds from the selected logs, falling back to 0.5
where unavailable. These selected examples complement the full test metrics.

[demo_extra_proteins.py](../model/demo_extra_proteins.py) handles missing demo
entries. [demo_site_references.py](../model/demo_site_references.py) gathers
site evidence. [demo_mutagenesis.py](../model/demo_mutagenesis.py) collects
descriptions for review against the hand-labeled functional sites. Keep those
annotations separate from the dbPTM labels used to calculate metrics.

Local tools under `scripts/` group errors by sequence context
(`error_window_clusters.py`), motif (`prosite_error_motifs.py`), domain
(`uniprot_error_domains.py`) or selected regions (`region_scores.py`).
Check the version of any cached annotation data before comparing outputs.

## External predictors and figures

For the seed 43 and 44 dbPTM repeats, use the [targeted FASTA export](data.md#external-predictor-inputs)
and [external training jobs](training.md#external-predictors-on-the-repeats).
Pair results using the same split seed, residue set and fold. The original paper
comparison reads the seed 42 archive separately.

- [fold_to_fasta.py](../scripts/fold_to_fasta.py) exports fold sequences.
  The historical [training](../scripts/dpsp_dbptm.sh) and
  [prediction](../scripts/dpsp_test.sh) wrappers expect a separate DeepPSP
  checkout and environment.
  [parse_dpsp_results.py](../scripts/parse_dpsp_results.py) reads DeepPSP results.
  [external_per_residue_metrics.py](../scripts/external_per_residue_metrics.py) stitches DeepPSP and MuSiteDeep outputs
  for per-residue comparisons.
- [phosf3c_dataset.py](../scripts/phosf3c_dataset.py) writes marked FASTA and
  configurations per fold, reassembling whole proteins by default. Local
  `phosf3c_auprc.py` and [phosf3c_chunk_metrics.py](../scripts/phosf3c_chunk_metrics.py) support rescoring. Compare
  the same candidate positions across predictors, including negatives.
- [Notebook sources](../notebooks/) cover dataset preparation, similarity,
  kinase analysis, predictions and visualization. Start with
  [per_residue_pred_analysis.ipynb](../notebooks/per_residue_pred_analysis.ipynb)
  for position-level inspection or [stats.ipynb](../notebooks/stats.ipynb) for
  exploratory summaries. Inspect paths and writes before rerunning cells.
- Local `scripts/plot_*.py` and `scripts/table_*.py` turn metrics and analysis
  outputs into figures and tables, often under `img/`. `results_table.py` builds
  the external comparison. For a manuscript figure or table in `paper/`, trace
  its filename back to the generating script and confirm the run names, dataset,
  cutoff and included folds before replacing generated output.

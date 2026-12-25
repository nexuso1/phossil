# Fine-tuning methods for phosphorylation site prediction

This is the main repository containing source code and data used in our project.

``data`` contains both our dataset splits as well as the data obtained from the UniPTM repository and Kinase Library repository.
- Residue datasets located in ``data/*/splits_*.json``.
- These contain indices into ``data/*/*info.json``. The files themselves are split into a list of 5 dictionaries, one for each fold. Each dictionary contains a list of train and test protein indices.

- Datasets are created at runtime using the indices from the split file

``model`` contains the source code for our models and the training loop

``notebooks`` contains various JuPyter notebooks for the creation of visualizations, data gathering and dataset preparation.

## Selective fine-tuning with precomputed embeddings

Cache the input to the earliest transformer block you plan to train. For example,
the following commands run from the repository root and use the small ESM2 fixture.

```bash
cd model
py=../venv/bin/python
info=../server/tests/info.json
splits=../server/tests/splits.json
cache=../data/embeddings/toy_8M_before_last_three

"$py" compute_embeddings.py --type 8M --prot_info "$info" \
    --before_layer -3 --out_folder "$cache"

"$py" ft_selective.py --type 8M --prot_info_path "$info" --dataset_path "$splits" \
    --embedding_cache "$cache" --indices "[-3,-1]" --fold 0 --epochs 1 -o toy_cached_31
```

With `--before_layer -3`, training skips the frozen prefix and runs the final
three blocks. In this example gradients flow through the middle block while
its weights stay frozen. Reuse this cache with `[-1]`, `[-2,-1]` or any subset
of those three blocks. Use a fresh `-o` for each experiment. Positive indices
are zero-based. For head-only training, use `--indices "[]"` and optionally
cache after every block by setting `--before_layer` to the model depth.

- Use the same pretrained backbone and info file for export and training.
  The cache includes both special tokens and all residues of each distinct
  chunk. It stores no labels or fold assignments. The existing final-layer
  analysis `.npz` files lack the token context needed for this.
- By default the exporter covers the entire info file. To limit disk use,
  add `--splits "$splits" --fold 0 --partition total` when that partition
  covers every row you will use. Rerunning the export adds missing sequences.
  Use separate directories for different models, boundaries or dtypes.
- Cache storage defaults to float32. `--dtype float16` halves disk usage and
  introduces rounding, which can affect comparisons with full-model inference.
- Training, validation and testing read the cache. Input perturbation
  (`--modify_prob`), full fine-tuning and training earlier layers require
  removing `--embedding_cache` or, for earlier layers, exporting an earlier boundary.
  Checkpoints retain the full backbone for normal inference without cache files.


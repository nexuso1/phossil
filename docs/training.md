# Training and launchers

[Component guide](README.md) · [Models](models.md) · [Evaluation](evaluation.md) · [Release](release.md)

Start an experiment by choosing a [model entry point](models.md), its
[matching info and splits files](data.md), a residue set and a fresh output name.
The trainer uses paths relative to its working directory. Running from `model/`
makes the default `../data/` paths resolve correctly.

## Run one small fold

This checks data loading, optimization, checkpoint selection, prediction saving
and threshold calculation. It needs the ESM2 8M weights and tokenizer. The example
uses an absolute temporary output path so a repeated run starts fresh.

```bash
(
  set -e
  cd model
  run_dir=$(mktemp -d /tmp/phossil-smoke.XXXXXXXX)
  echo "$run_dir"
  ../venv/bin/python ft_selective.py --type 8M --indices '[-1,-2]' \
    --prot_info_path ../server/tests/info.json --dataset_path ../server/tests/splits.json \
    --residues STY --epochs 1 --fold 0 --batch_size 4 --accum 1 -o "$run_dir"
  ../venv/bin/python threshold_metrics.py "$run_dir" --dry-run
)
```

The first line prints the run directory. Expect `metadata.json` and `fold_0/`
with checkpoints and prediction files. The [toy splits](../server/tests/splits.json)
have 40 training and 10 validation proteins per fold, with test equal to validation.
Scores here only verify that the pipeline runs. A single fold is insufficient to
write a five-member `ensemble.json`.

## What happens during a run

1. [run_training](../model/training.py) handles the choice of seeds. For each run
   the trainer resolves `-o`, reads existing metadata if present, seeds the run
   and calls `prepare_datasets`. For each unfinished fold it builds a model,
   tokenizer and train, dev and test loaders.
2. [prep_batch](../model/data_loading.py) pads tokens and labels. Only the training
   loader shuffles and applies `--modify_prob`. The relative weights `--mask_prob`,
   `--rand_prob` and `--sub_prob` select masking, random changes and BLOSUM62
   substitutions. [constants.py](../model/constants.py) holds the mappings.
3. `LightningWrapper` runs the loss and metrics. The default loss is binary cross
   entropy with logits and `--pos_weight`. With `--focal` the same flag supplies
   focal alpha. AdamW uses a cosine schedule by default. `--step_lr` selects StepLR.
   `--accum` counts batches per optimizer update.
4. Optional `--frozen_epochs` runs a warmup at `--frozen_lr` and restores its best
   weights for the main phase. Both checkpoint selection and early stopping maximize
   `val_mcc`. The trainer reloads the best main checkpoint before validation and test.
5. The trainer saves [predictions and metrics](evaluation.md), marks the fold
   finished and checks whether [release thresholds](release.md) can be written.

## Repeated experiments and memory use

- `--seeds 43 44 -o trial` runs two independent experiments sequentially as
  `trial_seed43` and `trial_seed44`. Use `--seed` for one seed without a suffix.
- `--group_by_length` groups similar lengths within random windows of training
  examples to reduce padding. `--train_bf16` uses bfloat16 autocast during training
  and keeps validation and test in full precision. Keep both options fixed when
  comparing seeds. Regrouping changes how many labeled residues contribute to
  each batch's mean loss.
- `--grad_checkpointing` recomputes backbone activations during backward using
  non-reentrant checkpointing. `--compile` compiles the backbone forward method
  or, for cached inputs, the classifier's forward method. More than one visible GPU
  selects Lightning's `deepspeed_stage_2` strategy. Check the cluster environment
  for that dependency when using multiple GPUs.

### Cached embeddings for selective fine-tuning

When several experiments freeze the same initial layers, use
[compute_embeddings.py](../model/compute_embeddings.py) with `--before_layer`
and pass the output folder to `ft_selective.py --embedding_cache`. With
`--before_layer -3` the cache stores the inputs to the final three blocks.
A run can train any subset of these blocks. Training an earlier block requires
an earlier cache boundary or ordinary inputs.

`model/embedding_cache.py` stores a manifest (`cache.json`) and a `.npy` array
per distinct chunk sequence and tokenization, including both special tokens.
[prep_batch](../model/data_loading.py) pads these arrays alongside the current
batch. Use the same backbone, revision and chunk sequences for export and
training. Cover train, dev and test. Labels and partitions still come from the
dataset. Input perturbation and full fine-tuning invalidate the frozen prefix.
The [analysis embeddings](research.md#embeddings-and-attention) omit the context
needed for this training path. Checkpoints retain the full backbone for inference.

### Focused training checks

Where available, these offline tests exercise the cache, layer gradients,
batching, precision and multi-seed resume behavior.

```bash
(
  set -e
  cd model
  ../venv/bin/python test_embedding_cache.py
  ../venv/bin/python test_lora_training.py
)
```

## Output and resume behavior

A relative `-o example` creates `new_logs/example/` under the launch directory.
The active run contains the following files.

```text
metadata.json
fold_0/
  best.ckpt                 highest validation MCC
  chkpt.ckpt                training state for resume
  tb_log/                   TensorBoard events
  val_preds_fold_0.json     per-chunk validation predictions
  val_preds_fold_0_stitched.json
  test_preds_fold_0.json
  test_preds_fold_0_stitched.json
```

Other folds use their own number. Warmup adds `best_frozen.ckpt` and
`chkpt_frozen.ckpt`. In `metadata.json`, look under `data` for saved `args`,
`fold_finished`, `frozen_finished`, metrics and any fold averages. The resume
checkpoints also store random number generator state.

- **Continue a run** by invoking the same trainer in the same directory with the
  same `-o`. Stored arguments replace the new arguments. An explicitly supplied
  `--fold N` overrides the saved fold. A run started with `--fold 0` can retain
  that restriction when relaunched, so specify the next fold explicitly.
- **Change settings** by choosing a new output name. Changing flags while reusing
  a name can leave you running the previous experiment.
- **Keep one writer per run.** Separate jobs sharing `-o` rewrite the entire
  metadata file. Schedule separate runs in parallel and the folds within each
  run in sequence. Single-fold invocations can leave aggregate metrics absent.

## Batch jobs

[batch_training.sh](../scripts/batch_training.sh) selects `S`, `T`, `Y`, `ST` or
`STY` by index 0–4. It constructs the data paths and the run name from the prefix,
residues, positive weight, model type, dataset and split suffix. It invokes plain
`python`, so activate the intended environment for actual jobs. Pass `--data_dir`
explicitly outside the configured cluster.

This preview needs the indicated local dataset files. It checks paths and prints
the command without starting a training job.

```bash
(
  cd model || exit 1
  bash ../scripts/batch_training.sh --dry_run --data_dir ../data \
    --index 4 --job_script ft_selective.py --name example --type 650M \
    --pos_weight 2 --dataset dbptm_v2 --splits_suffix _chunked_50_sc \
    --indices '[-1,-2,-3]'
)
```

### Scheduler and experiment scripts

[release_training_slurm.sh](../scripts/release_training_slurm.sh) maps an array
task to one [release run](release.md#preparing-release-models). The local PBS
counterpart is `scripts/release_training_pbs.sh`. Check scheduler directives,
environment activation and working directories before submitting either.

The older wrappers document historical experiments. Some depend on cluster
paths, a missing `pip_install.sh` or the obsolete `--checkpoint_path` flag.
Use the [current resume procedure](#output-and-resume-behavior) with a run's
own metadata to reproduce it.

- [launch_batch_5.sh](../scripts/launch_batch_5.sh) passes a residue label and
  list to the older job scripts, including [ft_pert2_dbptm.sh](../scripts/ft_pert2_dbptm.sh)
  for substitution experiments and [uniptm_dbptm.sh](../scripts/uniptm_dbptm.sh)
  for the UniPTM baseline.
- [baseline.sh](../scripts/baseline.sh), [finetuning.sh](../scripts/finetuning.sh)
  and [hyperparameters.md](../hyperparameters.md) record earlier optimizer and
  model settings. [pw_sweep.sh](../scripts/pw_sweep.sh) invokes
  [baseline_pw.sh](../scripts/baseline_pw.sh) for each positive weight on fold 0.

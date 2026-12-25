# Phossil component guide

Phossil assigns a phosphorylation score to individual serine, threonine and tyrosine
residues (S, T and Y) in a protein sequence. Researchers use cross-validation to
compare models. The command-line predictor and the PhosFT website use ensembles
of trained models to score new sequences.

## Where to start

| I want to… | Read | Main entry point |
| --- | --- | --- |
| Understand a dataset, split or residue position | [Data preparation and loading](data.md) | [dataset_creation.py](../scripts/dataset_creation.py) |
| Choose or change a model | [Model architectures](models.md) | [ft_selective.py](../model/ft_selective.py) |
| Train one fold, resume a run or inspect a job | [Training and launchers](training.md) | [training.py](../model/training.py) |
| Recompute metrics or compare runs fairly | [Evaluation](evaluation.md) | [threshold_metrics.py](../model/threshold_metrics.py) |
| Prepare release splits, predict from checkpoints or export weights | [Release ensembles](release.md) | [ensemble_predict.py](../model/ensemble_predict.py) |
| Serve predictions or test the HTTP API | [Prediction server](server.md) | [app.py](../server/app.py) |
| Change PhosFT, inspect a dashboard or run the older demo | [User interfaces](interfaces.md) | [Web frontend](../server/static/) |
| Trace a figure, a notebook, an external comparison or an analysis | [Research and reporting](research.md) | [Analysis scripts](../scripts/) |

## How the components fit together

1. **Prepare the inputs.** An info file holds sequences and labeled sites. A splits
   file selects rows from that exact table for each fold. A trainer uses both files
   and a residue set such as `S` or `STY`.
2. **Train and evaluate.** Each fold produces a checkpoint, validation and test
   predictions, and metrics. Use the validation set to choose settings and the
   held-out test set to report results. Analysis scripts can often use the saved
   predictions alone.
3. **Prepare a release.** Train a separate set of folds on release splits. Each
   member gets a validation threshold. The CLI loads these runs directly. Export
   converts compatible runs into a family bundle for the CPU server.
4. **Serve predictions.** The server queues jobs and returns one result per
   candidate position. PhosFT displays the same positions across its chart,
   sequence, table and structure views.

The word *fold* has different implications across datasets. Standard dbPTM
cross-validation rotates the held-out test proteins. DeepPSP keeps its original
test set. Release splits reuse validation as test and cannot supply an independent
performance estimate.

## Local setup

Examples start at the repository root in Bash and use `venv/bin/python`. For a
fresh environment, create the virtual environment and install the
[Python requirements](../requirements.txt). The requirements include a Git dependency.
The first model load needs the corresponding pretrained weights and tokenizer in
the Hugging Face cache or access to download them.

```bash
python3 -m venv venv
venv/bin/python -m pip install -r requirements.txt
```

The [small info file](../server/tests/info.json) and [splits](../server/tests/splits.json)
are tracked. Start with the [chunking check](data.md#check-chunking) or
[one-fold check](training.md#run-one-small-fold). Neither requires a full research
dataset. Full dataset variants, archived experiments, trained checkpoints, bundles
and some analysis scripts are local to research checkouts. Check what exists before
following a run-specific example.

For detailed option lists, see the [ensemble CLI reference](../ensemble_prediction.md)
and [server reference](../server/README.md). [CLAUDE.md](../CLAUDE.md) records
experiment history, including results tied to particular dataset versions.

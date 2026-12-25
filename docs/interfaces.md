# User interfaces

[Component guide](README.md) · [Server](server.md) · [Evaluation](evaluation.md)

| Interface | Use it for | Reads |
| --- | --- | --- |
| PhosFT | Submit sequences and explore ensemble results | The prediction API |
| Experiment dashboard | Filter runs and inspect metrics by fold | Run directories containing `metadata.json` |
| Legacy Streamlit demo | Inspect a compatible single checkpoint | Files under `gui/models/` |

## PhosFT

The [server](server.md#local-startup) serves [index.html](../server/static/index.html),
[CSS](../server/static/css/style.css) and ES modules directly. There is no build
step. [app.js](../server/static/js/app.js) routes `#/` to the form,
`#/job/<id>` to job status and then results, `#/job/<id>/<sequence id>` to a
specific protein and `#/help` to help. [api.js](../server/static/js/api.js)
handles HTTP calls and error responses.

### Input and job state

[predict.js](../server/static/js/predict.js) manages the form, model choices and
recent jobs. [example.js](../server/static/js/example.js) supplies the sample
input. [util.js](../server/static/js/util.js) provides DOM helpers, formatting
and browser storage for recent job references. The server owns the result and
can expire it independently.
[fasta.js](../server/static/js/fasta.js) mirrors `parse_sequences` in
[app.py](../server/app.py). Keep both parsers aligned on whitespace, header
tokens, ID uniqueness, terminal `*`, allowed characters and size limits. Use
the limits advertised by `/api/models`. The backend validates every submission.

### Results and structure

[result.js](../server/static/js/result.js) joins parallel arrays from the API by
candidate index, then coordinates selection by **1-based sequence position**.
The [SVG track](../server/static/js/track.js), [sequence view](../server/static/js/seqview.js),
sortable table and [3D viewer](../server/static/js/structure.js) all receive that
position. Sorting the table must preserve the selected residue. Display the
API's `phosphosites` and `votes` fields alongside the mean probabilities.

[uniprot.js](../server/static/js/uniprot.js) handles optional browser lookups.
For a recognized accession the browser requests annotations from UniProt and
structures from AlphaFold DB. It sends accessions, checks the retrieved sequence
against the submitted one and omits canonical site annotations for isoforms.
The content security policy in `index.html` lists permitted external hosts.

A user-supplied PDB or mmCIF stays in the browser. `matchChain` requires at least
95% agreement at a constant numbering offset. Mismatching residues receive no
prediction. The [vendored 3Dmol.js](../server/static/vendor/) includes its license.

### Manual checks

1. Start the [toy server](server.md#local-startup). Submit a short FASTA with two
   IDs, one sequence containing S/T/Y and one without candidates. Check that the
   results switch cleanly between them.
2. Select a residue on the chart, in the sequence and in the sorted table. Confirm
   the same position stays selected. With a matching structure loaded, check the
   same selection in 3D.
3. Compare a downloaded TSV row with the UI by ID and position. Verify that
   toggling external lookups does not change model scores.
4. Try a duplicate ID and an expired or deleted job. Check that both cases show
   a useful error and that a fresh submission still works.

## Experiment dashboard

Launch [results_gui.py](../result_gui/results_gui.py) from its directory so the
default `../model/new_logs` points to the current runs.

```bash
(cd result_gui && ../venv/bin/python -m streamlit run results_gui.py)
```

Set **Experiments Root Directory** to `../model/logs` for archived experiments.
The dashboard loads metadata recursively, exposes run argument filters and shows
fold details. **Reload Data** clears the cache. **Compute for all runs** calls
[threshold_metrics.py](../model/threshold_metrics.py) and **writes** optimized
metrics into the selected runs. Use the [CLI preview](evaluation.md#thresholds)
first if you only want to inspect the available computations.

## Legacy prediction demo

[gui.py](../gui/gui.py) builds a selective fine-tuning model from a checkpoint's
saved hyperparameters and state dictionary. Its working directory must contain
`models/` with compatible local checkpoints.

```bash
(cd gui && ../venv/bin/python -m streamlit run gui.py)
```

The user picks a model and a matching residue type. This demo shows single-model
probabilities. Changes to release voting, job handling and structure display
belong in PhosFT and the prediction server.

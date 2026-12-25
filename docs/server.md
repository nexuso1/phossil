# Prediction server

[Component guide](README.md) · [Release bundles](release.md) · [User interfaces](interfaces.md) · [API and deployment reference](../server/README.md)

[server/app.py](../server/app.py) provides a FastAPI application for CPU inference.
One process owns the loaded models, a queue and the results in memory. A single
worker thread runs jobs sequentially. Multiple web workers would have separate
queues, so a client polling another process could lose sight of a submitted job.

## Local startup

With the [toy bundles](#test-fixtures) installed, run the following command and
open [PhosFT on loopback](http://127.0.0.1:8765/).

```bash
venv/bin/python server/app.py --bundles server/tests/bundles --port 8765 --lazy
```

`--bundles` names the directory **above** the family folders. The server discovers
`bundle.json` one level down and requires distinct family names. Each family
loads the pretrained backbone plus its saved tensors and checks the result
against the exporter's reference logits. With `--lazy` this happens at the
first job for a family. A failed load disables that family until restart.
Without `--lazy` a failed load stops startup.

[access.py](../server/access.py) wraps the API, frontend and documentation.
Local startup defaults to loopback with no accounts. For external access, follow
the [account and HTTPS instructions](../server/README.md#access-from-the-internet)
and keep the users file private. Treat job URLs as private too. Restarting
clears all jobs and results.

## Following one request

1. `GET /api/health` reports the worker, family load state and active job count.
   `GET /api/models` lists the available families, modes, thresholds and limits.
   Check the `synthetic` field before interpreting predictions.
2. `POST /api/jobs` accepts a bare sequence or FASTA in `sequences`. For example,
   the following body requests the joint model from the toy fine-tuning family.

   ```json
   {"sequences": ">example\nMSTYA", "family": "ft", "mode": "sty", "members": true}
   ```

3. `parse_sequences` validates the input. `JobQueue.submit` returns a queued job
   through HTTP 202. Poll `GET /api/jobs/{id}` until `done` or `failed`.
4. [predictor.py](../server/predictor.py) chooses members by mode, batches chunks
   within a padded token budget, stitches results and uses the CLI's
   [prediction rule](release.md#how-a-position-gets-its-prediction).
5. Fetch `GET /api/jobs/{id}/result` for JSON or add `?format=tsv` for a table.
   The example returns positions 2, 3 and 4 for S, T and Y. JSON keeps proteins
   without candidates as empty lists of positions and scores. TSV has no candidate
   rows for them.
6. `DELETE /api/jobs/{id}` removes a finished or queued job. A running job stops
   at a batch boundary. Results can also expire by age or by the retention limit.

| Mode | Runs required in one family | Which models vote on a T position? |
| --- | --- | --- |
| `single` (default) | S, T, Y | T folds |
| `st_y` | ST, Y | ST folds |
| `sty` | STY | STY folds |

Only complete modes are advertised. If a family only provides STY, request
`sty` explicitly. The [API reference](../server/README.md#api) covers the other
fields and status codes. For timing work, [benchmark.py](../server/benchmark.py)
measures prediction time across modes. Record the backbone, thread count,
sequence lengths and token budget when comparing runs.

## Test fixtures

[make_dataset.py](../server/tests/make_dataset.py) selects 50 short proteins
and writes the tracked `info.json` and `splits.json`. The tiny trained runs under
`server/tests/new_logs/` and exported `server/tests/bundles/{ft,lora}/` are local.
**[train_runs.sh](../server/tests/train_runs.sh) deletes and rebuilds both output
directories.** Inspect them before regenerating fixtures. The script trains both
8M families on the tracked data and exports them. These fixtures check software
behavior only.

| Standalone check | What it exercises |
| --- | --- |
| [test_api.py](../server/tests/test_api.py) | Parsing, limits, queueing, cancellation, JSON and TSV results |
| [test_security.py](../server/tests/test_security.py) | Account checks, origin and body limits, headers and job caps |
| [test_mixed_bundle.py](../server/tests/test_mixed_bundle.py) | A member missing a changed tensor falls back to the pretrained value |
| [test_predictions.py](../server/tests/test_predictions.py) | Agreement with CLI probabilities, votes and decisions for both families, including long sequences |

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

The last script regenerates local `test.fasta` and `ref_*.tsv` files. For UI work,
also run the [manual PhosFT checks](interfaces.md#manual-checks).

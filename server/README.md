# Prediction server

This HTTP API predicts phosphorylation sites with the release ensembles. It uses CPUs only. The same
process serves the web frontend (`static/`, refer to [Frontend](#frontend)).
The user selects a model family (finetuning or LoRA) and a mode:

| Mode | Models | Fold models |
|---|---|---|
| `single` | One model for each residue: S, T and Y | 15 |
| `st_y` | One model for S and T together, and one model for Y | 10 |
| `sty` | One model for S, T and Y together | 5 |

Each model is an ensemble of five fold models from one release run. The probability of a residue is
the mean of the five fold models.

The fold models make the decision by a vote. Each fold model has its own threshold in the
`ensemble.json` file of the run. A fold model votes for a residue if its own probability is equal to
or more than its own threshold. The residue is a phosphosite if a minimum of three of the five fold
models vote for it. Thus the mean probability does not make the decision.

The results are the same as those of `model/ensemble_predict.py`. Refer to `ensemble_prediction.md`
for the meaning of the thresholds.

## Files

| File | Function |
|---|---|
| `export_bundle.py` | Makes a bundle from the release runs of one family. |
| `bundle.py` | Defines the bundle format. |
| `predictor.py` | Loads one family as one ensemble and makes the predictions. |
| `app.py` | Contains the FastAPI application and the job queue. |
| `benchmark.py` | Measures the prediction time. |
| `access.py` | Contains the accounts and the access checks. It is also the command to add and remove accounts. |
| `static/` | Contains the web frontend. |
| `tests/` | Contains the test data and the test scripts. |

## 1. Export the models

The server does not read the training checkpoints. It reads bundles. A bundle contains only the
tensors that training changed. The server gets the pretrained backbone from Hugging Face.

Do the export on the computer that has the checkpoints. No GPU is necessary.

1. Go to the directory in which you trained the runs (`model/` or `scripts/`).
2. Make sure that each run has `metadata.json`, `fold_N/best.ckpt` and `ensemble.json`.
3. Do a check of each run with `ensemble_predict.py --verify`. The export does not do this check.
4. Export the finetuning runs:

   ```bash
   python ../server/export_bundle.py --name finetuning --entry ft_selective -o ../bundles/finetuning new_logs/finetuning_drop_{S,T,Y,ST,STY}_2_650M_dbptm_v2_chunked_50_sc_release
   ```

5. Export the LoRA runs:

   ```bash
   python ../server/export_bundle.py --name lora --entry lora_model -o ../bundles/lora new_logs/lora_no_hpc_rank128_strength8_{S,T,Y,ST,STY}_2_650M_dbptm_v2_chunked_50_sc_release
   ```

Notes:

- You can export some of the residue sets only. The server then gives only the modes for which the
  bundle has all the runs.
- All runs of one family must have the same model arguments. Examples are the LoRA rank, the LoRA
  scale and the layers that training changed. If these arguments are different, the export stops.
  The data arguments and the optimizer arguments can be different.
- For ESM2 650M, the finetuning bundle is approximately 5.6 GiB and the LoRA bundle is approximately
  3.2 GiB.
- The export calculates the logits of one test sequence for each fold model and saves them in the
  bundle. The server calculates these logits again when it loads the bundle. If the difference is
  more than 1e-3, the server does not use the bundle.

### Synthetic bundles

There are no release runs at this time. For tests and for time measurements, you can make a
synthetic bundle. Its fold models are the pretrained backbone with noise added, and its thresholds
are 0.5. Its size and its speed are the same as those of a real bundle.

**Its predictions have no meaning.** The API identifies such a bundle with `"synthetic": true`.

The directory `bundles/` (not in git) contains the two synthetic bundles that these commands make:

```bash
python export_bundle.py --synthetic --name finetuning --entry ft_selective -o ../bundles/finetuning --args "--type 650M --indices=[-1,-2,-3]"
```

```bash
python export_bundle.py --synthetic --name lora --entry lora_model -o ../bundles/lora --args "--type 650M --lora_rank 128 --lora_alpha 90.5097"
```

## 2. Start the server

Install `fastapi` and `uvicorn` in addition to the training requirements. Then start the server from
the top directory of the repository:

```bash
python server/app.py --bundles bundles --port 8000
```

- The server loads each bundle in `--bundles` when it starts. This takes approximately 20 seconds
  for each family. If a bundle is defective, the server stops.
- With `--lazy`, the server loads a family when the first job for that family starts. If the family
  is defective, the server refuses all subsequent jobs for it (`503`). `/api/health` then shows
  `failed` for the family.
- At the first start, the server downloads the backbone into the Hugging Face cache.
- Start **only one process**. The jobs and the models are in the memory of that process.
- One worker thread does the jobs in sequence. Each job uses all the threads.

| Option | Default | Function |
|---|---|---|
| `--bundles` | `bundles` | The directory that contains the bundles. |
| `--host`, `--port` | `127.0.0.1`, `8000` | The address of the server. |
| `--threads` | The CPU cores | The number of torch threads. |
| `--default_family` | The first family | The family for requests that give no family. |
| `--lazy` | Off | Load each family at its first job. |
| `--max_proteins` | 100 | The maximum number of sequences in one job. |
| `--max_residues` | 50,000 | The maximum number of residues in one job. |
| `--max_queue` | 20 | The maximum number of jobs that wait or run. |
| `--result_ttl` | 86,400 | The time in seconds that the server keeps a completed job. |
| `--max_results` | 500 | The maximum number of completed jobs that the server keeps. |
| `--token_budget` | 2048 | The maximum number of tokens in one batch. |
| `--cors_origins` | None | The origins of the frontend, if the frontend is on a different host. |
| `--static` | `server/static` | The directory of the frontend. With `--static ''`, the server gives only the API. |
| `--users` | None | The file with the accounts. With this option, each request must have a sign-in. |
| `--max_user_jobs` | 3 | The maximum number of jobs that wait or run for one account. |
| `--no_docs` | Off | Do not give `/docs`, `/redoc` and `/openapi.json`. |
| `--client_ip_header` | None | The header in which a proxy gives the address of the client, for example `CF-Connecting-IP`. |

You can also start the server with `uvicorn --app-dir server app:app`. The server then reads the same
settings from environment variables with the names `PHOSSIL_<OPTION>`, for example `PHOSSIL_BUNDLES`.

**Safety of operation:**

- Without `--users`, the server has no authentication. Use it without `--users` only on your own
  computer (`--host 127.0.0.1`, the default). For all other uses, refer to
  [Access from the internet](#access-from-the-internet).
- The server always refuses a request body that is larger than the maximum input (`413`). It also
  refuses a `POST` or a `DELETE` that a browser sends from a different website (`403`).
- The results are only in memory. If the server starts again, all jobs are lost.

## Access from the internet

The server can stay on a local computer and be available to a small number of persons. For this, the
server needs accounts and a tunnel with HTTPS.

### 1. Make the accounts

Each person gets one account. The file `server/users.txt` (not in git) contains the names and the
hashes of the passwords (scrypt, with a salt). It does not contain the passwords.

```bash
python server/access.py add alice
```

The command asks for a password (a minimum of 12 characters). With `--generate`, the command makes a
random password and shows it one time. Send the password to the person through a private channel.

| Command | Function |
|---|---|
| `python server/access.py add <name>` | Adds an account. For an existing account, it changes the password. |
| `python server/access.py remove <name>` | Removes an account. |
| `python server/access.py list` | Shows the names of the accounts. |

The server reads the file again when the file changes. Thus it is not necessary to start the server
again.

### 2. Start the server with the access checks

```bash
python server/app.py --bundles bundles --port 8000 --users server/users.txt --no_docs --client_ip_header CF-Connecting-IP
```

- Keep `--host 127.0.0.1` (the default). Then only the tunnel on the same computer can connect.
- `--users`: the browser asks for the name and the password one time (HTTP Basic authentication).
  This applies to the website, to the API and to scripts (`curl -u <name> ...`). If the file is absent
  or empty, the server does not start.
- `--no_docs`: the pages `/docs` and `/redoc` get their scripts from a public CDN. These scripts
  would run on the same address as the website.
- `--client_ip_header CF-Connecting-IP`: behind a tunnel, all connections come from the local
  computer. Cloudflare puts the address of the client in this header. The server uses the address to
  count the incorrect sign-ins. Use this option only if the tunnel is the only path to the server,
  because a client that connects directly can write this header itself.

### 3. Start the tunnel

```bash
cloudflared tunnel --url http://127.0.0.1:8000
```

`cloudflared` shows an address of the form `https://<random words>.trycloudflare.com`. Send this
address to the persons who have an account. The address changes each time that the tunnel starts.
Cloudflare gives no guarantee for the availability of these quick tunnels. The data go through
Cloudflare, which decrypts them between the browser and the tunnel.

### What the access checks do

| Check | Effect |
|---|---|
| Sign-in | Without a correct name and password, each address gives `401`. This includes the website and its files. |
| Incorrect sign-ins | After 10 incorrect sign-ins in 10 minutes from one client address, that address gets `429`. After 200 from all addresses, each new sign-in gets `429`. A person who is signed in can continue. |
| Requests from other websites | A browser adds the name and the password to each request automatically. Thus the server refuses a `POST` or a `DELETE` that comes from a different website (`403`). |
| Size of the request | The server counts the body while it reads it and stops at the limit (`413`). |
| Jobs for each account | One account can have a maximum of 3 jobs that wait or run (`429`). Thus one person cannot fill the queue. |
| Headers | Each reply has headers against content sniffing, against frames, and against referrers. Replies of the API are not put in a cache. With HTTPS, the reply also has `Strict-Transport-Security`. |
| Log | The server writes each incorrect sign-in and each job with the account name. |

Limits of this protection:

- HTTP Basic authentication sends the password with each request. It is safe only with HTTPS. Do not
  give `--host 0.0.0.0` together with accounts on a network that you do not trust.
- There is no sign-out. The browser keeps the sign-in until it closes.
- A person with an account can read each result of which the person knows the address. Thus persons
  can send results to each other. The address of a result is not a secret from the other accounts.
- The counter of incorrect sign-ins is in memory. It starts again from zero when the server starts.
- `tests/test_security.py` does a test of these checks.

## Frontend

The directory `static/` contains the web pages. They are plain HTML, CSS and JavaScript modules. There
is no build step and no Node dependency. The server gives them at `/`, thus the address of the server
is the address of the website: `http://127.0.0.1:8000/`.

| File | Function |
|---|---|
| `index.html` | Contains the three views (Predict, job and result, Help) and the content security policy. |
| `css/style.css` | Contains the styles. The colours have a light and a dark value. The system setting selects them. |
| `js/app.js` | Does the routing and shows the status of a job. |
| `js/predict.js` | Controls the form: input, model, mode, and the list of recent jobs. |
| `js/fasta.js` | Applies the input rules of the server in the browser. The server applies them again. |
| `js/result.js` | Shows a result: the list of sequences, the table, and the selection of a residue. |
| `js/track.js` | Draws the probability of each candidate residue along the sequence (SVG). |
| `js/seqview.js` | Shows the sequence with the predictions. |
| `js/structure.js` | Shows the 3D structure with the predictions. |
| `js/uniprot.js` | Gets data from UniProt and from AlphaFold DB. |
| `js/api.js`, `js/util.js`, `js/example.js` | The API calls, small functions, and the example sequence. |
| `vendor/3Dmol-min.js` | 3Dmol.js 3.0.0 (BSD-3-Clause, `3Dmol-LICENSE.txt`), from the npm package `3dmol`. |

Addresses (the part after `#`):

| Address | View |
|---|---|
| `#/` | The form. |
| `#/job/<id>` | The status of a job. When the job is completed, the result. |
| `#/job/<id>/<sequence id>` | The result, with this sequence selected. |
| `#/help` | The help page. |

Notes:

- The address of a job is the only key to its result. The browser keeps a list of its recent jobs in
  `localStorage`. The server does not know this list.
- A sequence id that is a UniProt accession (`P04637`, `sp|P04637|P53_HUMAN`, `P04637-2`) starts two
  lookups in the browser of the user. UniProt gives the known phosphorylation sites. AlphaFold DB gives
  the structure. The frontend uses them only if the sequence is identical to the submitted sequence.
  The browser sends only the accession. The user can stop these lookups with a switch on the form and
  on the result page.
- The known sites of an isoform are not shown, because UniProt gives the positions for the canonical
  sequence only.
- The user can load a structure file (PDB or mmCIF) for any sequence. The file stays in the browser.
  The frontend uses the chain of which a minimum of 95 % of the residues agree with the sequence. Thus
  a tag or some mutations are permitted. The residues that are different get no prediction. If the
  numbers of the residues have a constant difference from the positions, the frontend finds this
  difference.
- The server sends the files with `Cache-Control: no-cache`. Thus the browser makes sure that each file
  is current, and a user does not get old and new files together after an update.
- `js/fasta.js` must give the same result as `parse_sequences` in `app.py`. If you change one, change
  the other.
- The content security policy in `index.html` permits scripts from the server only. It permits
  connections to the server, to `rest.uniprot.org` and to `alphafold.ebi.ac.uk`.
- 3Dmol.js 3.0.0 writes a WebGL warning in the browser console when it draws a second structure in the
  same view ("no buffer is bound to enabled attribute"). The picture is correct.

To put the frontend on a different host: copy `static/` to that host, write the address of the API in
`<meta name="api-base">` in `index.html`, add this address to `connect-src` in the content security
policy, and start the server with `--cors_origins <address of the frontend>`.

There is no automatic test of the frontend. To do a check by hand, start the server with the small
bundles and open the address in a browser:

```bash
python server/app.py --bundles server/tests/bundles --port 8765 --lazy
```

## API

The page `/docs` shows the interactive OpenAPI description.

| Method and path | Function |
|---|---|
| `GET /api/health` | Shows the status of the server, the families and the number of active jobs. |
| `GET /api/models` | Shows the families, their modes, their models, their thresholds and the input limits. |
| `POST /api/jobs` | Sends sequences. The reply is the new job (`202`). |
| `GET /api/jobs/{id}` | Shows the status of the job, the progress, the queue position and the remaining time. |
| `GET /api/jobs/{id}/result` | Gives the predictions as JSON. `?format=tsv` gives a table. |
| `DELETE /api/jobs/{id}` | Cancels a job that waits or runs. Deletes a completed job. |

After a `DELETE`, the job does not exist (`404`). A job that runs stops after its current batch.

### Send a job

```json
{"sequences": ">P04637\nMEEPQSDPSV...", "family": "finetuning", "mode": "single",
 "per_residue_thresholds": false, "members": false}
```

| Field | Default | Function |
|---|---|---|
| `sequences` | – | FASTA text, or one sequence with no header. |
| `family` | The default family | The model family. |
| `mode` | `single` | `single`, `st_y` or `sty`. |
| `per_residue_thresholds` | `false` | In a model for more than one residue, each fold model votes with its own threshold for that residue. |
| `members` | `false` | Include the probability from each fold model in the result. |

Rules for the input:

- The identifier of a sequence is the header text before the first space. Each identifier must occur
  only one time.
- An identifier can have a maximum of 100 characters. Only letters, digits and `_ . | : -` are
  permitted.
- A sequence can contain the 20 amino acids and `X`, `B`, `Z`, `U`, `O`. Lower case letters are
  permitted.
- A sequence can have any length. The server divides a sequence of more than 1022 residues into
  chunks that overlap. Then it joins the predictions, as the training datasets do.
- The server refuses `per_residue_thresholds` if the bundle has no such thresholds for the model.

### Job status

`status` is `queued`, `running`, `done` or `failed`.

- `progress` is the fraction of the residues that the server has completed.
- `eta_seconds` is the estimated remaining time. With `--lazy`, the estimate for the first job
  includes the time to load the models.
- `queue_position` is the number of jobs that are before this job.

### Result

The JSON result has one entry for each sequence, in the sequence of the input. Each entry has
parallel lists. Each list has one value for each candidate residue.

```json
{"job": {"id": "...", "status": "done", "family": "finetuning", "mode": "single", "...": "..."},
 "synthetic": false,
 "models": [{"model": "S", "residues": ["S"], "folds": [0, 1, 2, 3, 4],
             "fold_thresholds": {"0": 0.41, "1": 0.38, "2": 0.45, "3": 0.40, "4": 0.43}, "...": "..."}],
 "candidates": 71, "called": 23,
 "proteins": [{"id": "P04637", "length": 393, "sequence": "MEEPQSDPSV...",
               "positions": [6, 9, 15], "residues": ["S", "S", "S"],
               "probabilities": [0.71, 0.40, 0.93], "votes": [5, 2, 5],
               "phosphosites": [1, 0, 1], "models": ["S", "S", "S"]}]}
```

| Field | Content |
|---|---|
| `positions` | The position of the residue in the sequence. The first residue has the position 1. |
| `residues` | The residue (`S`, `T` or `Y`). |
| `probabilities` | The mean probability of the fold models. |
| `votes` | The number of fold models that vote for the residue (0 to 5). |
| `phosphosites` | `1` if more than half of the fold models vote for the residue. If not, `0`. |
| `models` | The model that gave the prediction (`S`, `T`, `Y`, `ST` or `STY`). |
| `members` | Only with `members`: the probabilities from each fold model. |

`models` in the result gives the thresholds of each fold model (`fold_thresholds`). For a model for
more than one residue, `fold_residue_thresholds` gives the thresholds for each residue.

The TSV table has one row for each candidate residue. Its columns are `id`, `position`, `residue`,
`probability`, `votes`, `phosphosite` and `model`. With `members`, it also has one
`probability_fold_N` column for each fold model.

### Errors

| Code | Cause | `detail` |
|---|---|---|
| `400` | The input is incorrect, a limit is exceeded, or the family or mode is not available. | A text message. |
| `422` | The request body is incorrect. | A list from FastAPI. |
| `404` | The job does not exist. Possibly the server deleted it. | A text message. |
| `401` | The sign-in is absent or incorrect (only with `--users`). | A text message. |
| `403` | A browser sent the request from a different website. | A text message. |
| `409` | The job is not completed, thus there is no result. | A text message. |
| `413` | The request body is larger than the maximum input. | A text message. |
| `429` | The account has too many jobs, or there were too many incorrect sign-ins. | A text message. |
| `503` | The queue is full, or the family is defective. | A text message. |

If a job fails, the status shows only that it failed. The server log shows the cause.

## Operation on a CPU

All fold models of one family have the same architecture and the same pretrained backbone. Thus the
server puts them into one ensemble (`predictor.py`). The backbone is in memory only one time for each
family. Each fold model adds only its own tensors.

- **Finetuning** changes only the last 3 of the 33 layers. Thus the server calculates the first 30
  layers one time for each batch. All fold models of all residue sets use this result. The number of
  layer calculations is 30 + 15 × 3 for `single`, 30 + 10 × 3 for `st_y` and 30 + 5 × 3 for `sty`.
- **LoRA** has adapters in each layer. Thus the fold models can share only the memory. Each fold
  model calculates all 33 layers: 15 full calculations for `single`, 10 for `st_y` and 5 for `sty`.

### Prediction time

The table shows the time in seconds for one protein. The conditions were: synthetic ESM2 650M
bundles, an AMD Ryzen 7 250 CPU (8 cores, laptop), 8 threads, float32. The time is a function of the
architecture only. Thus trained models have the same time. The file `benchmark_ryzen7_8threads.csv`
contains the measurements.

| Family | Mode | Fold models | 200 residues | 500 residues | 1022 residues |
|---|---|---|---|---|---|
| finetuning | `single` | 15 | 1.3 | 3.3 | 7.3 |
| finetuning | `st_y` | 10 | 1.0 | 2.8 | 6.1 |
| finetuning | `sty` | 5 | 0.8 | 2.0 | 4.8 |
| LoRA | `single` | 15 | 9.1 | 23.5 | 52.1 |
| LoRA | `st_y` | 10 | 6.0 | 16.2 | 39.1 |
| LoRA | `sty` | 5 | 3.0 | 7.5 | 16.9 |

- One layer calculation for a full chunk takes approximately 0.11 seconds for the two families.
  LoRA is 3.5 to 7 times slower because it does more layer calculations.
- A protein of more than 1022 residues uses approximately one full chunk for each 766 residues.
  Example: titin (34,350 residues, 45 chunks) takes approximately 5.5 minutes with finetuning
  `single` and approximately 39 minutes with LoRA `single`. These two values are estimates.
- The time increases a small amount faster than the length. Thus many short proteins are faster
  than one long protein with the same number of residues.

Memory: with all five residue sets, the finetuning family uses approximately 8 GB and the LoRA family
approximately 6 GB. These values are estimates from the bundle sizes (backbone 2.6 GB).

To measure the time on a different computer:

```bash
python server/benchmark.py bundles/finetuning bundles/lora --threads 8 -o benchmark.csv
```

## Tests

The directory `tests/` contains:

- A small dataset (`info.json`, `splits.json`): 50 short dbPTM v2 proteins in release splits.
  `make_dataset.py` makes it.
- Ten small release runs on this dataset (`new_logs/ft_<residues>` and `new_logs/lora_<residues>`):
  ESM2 8M, 2 epochs, all five residue sets.
- The bundles from these runs (`bundles/ft` and `bundles/lora`).

The small runs are not good predictors. But they are real checkpoints with real `ensemble.json`
files.

`new_logs/` and `bundles/` are not in git (2 GB). `tests/train_runs.sh` deletes them and makes them
again. This takes approximately 10 minutes on a CPU.

Do the tests from `server/tests/`:

| Script | Function |
|---|---|
| `test_predictions.py` | Compares the server predictions with those of `model/ensemble_predict.py`. It does this for the two families and all modes, with long proteins included. Approximately 3 minutes. |
| `test_api.py [<bundles> <family>]` | Does a test of the API: input errors, the queue limit, cancellation, JSON and TSV results. It needs `httpx`. |
| `test_mixed_bundle.py` | Makes sure that the server correctly loads a bundle in which the fold models contain different tensors. |
| `test_security.py` | Does a test of the access checks: sign-in, incorrect sign-ins, requests from other websites, the size limit, the job limit for each account, the headers. |

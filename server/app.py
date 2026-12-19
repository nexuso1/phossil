# HTTP backend of the phosphorylation site predictor: ensemble prediction on CPUs.
#
#   python server/app.py --bundles bundles [--port 8000] [--threads 16]
#
# `--bundles` is a directory of model bundles (export_bundle.py), one per model family, e.g.
# bundles/finetuning and bundles/lora. Every family found is offered; the request picks the family and
# the mode (single: S + T + Y models, st_y: ST + Y models, sty: the joint model).
#
# Prediction on CPUs takes seconds to minutes per protein, so the API is a job queue:
#
#   GET    /api/health                     liveness, loaded families, queue length
#   GET    /api/models                     families, their modes, models and thresholds, input limits
#   POST   /api/jobs                       submit sequences -> job (id, status)
#   GET    /api/jobs/{id}                  status, progress, queue position, time estimate
#   GET    /api/jobs/{id}/result           the predictions as JSON; ?format=tsv for the table
#   DELETE /api/jobs/{id}                  cancel a queued or running job, or forget a finished one
#   GET    /                               the frontend (server/static), unless --static ''
#
# (/docs has the interactive OpenAPI description.) One worker thread runs the jobs one at a time, each
# using every core torch is given, so run a single process: jobs and models live in its memory. Job ids
# are random and are the only access control; results are forgotten after --result_ttl seconds.
#
# Errors of the server's own checks (input, limits, unknown family) are 400 with a string `detail`;
# 422 is left to FastAPI's validation of the request body, whose `detail` is a list.

import argparse
import io
import os
import queue
import re
import threading
import time
import traceback
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Literal, Optional

import torch
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from access import USER_KEY, Guard, Users
from predictor import MODES, Cancelled, Family, find_bundles

# What the ESM tokenizers know: the 20 amino acids plus X, B, Z (ambiguous), U and O
RESIDUES = set('ACDEFGHIKLMNPQRSTVWYXBZUO')
# The frontend (static files, no build step), served at / next to the API
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static')
# Sequence ids are echoed into JSON and TSV results, so they are kept to what database ids are made of
ID_PATTERN = re.compile(r'[A-Za-z0-9_.|:\-]{1,100}')


@dataclass
class Settings:
    bundles: str = 'bundles'
    default_family: Optional[str] = None
    threads: Optional[int] = None       # torch intra-op threads; None leaves torch's default (the cores)
    lazy: bool = False                  # load a family at its first job instead of at startup
    token_budget: int = 2048            # padded tokens per batch
    max_proteins: int = 100
    max_residues: int = 50_000          # per job, over all proteins
    max_queue: int = 20                 # jobs waiting or running
    max_results: int = 500              # finished jobs kept, the oldest forgotten first
    result_ttl: float = 24 * 3600
    cors_origins: list = field(default_factory=list)
    static: Optional[str] = STATIC_DIR  # the frontend's directory; empty serves the API only
    # Access control (access.py), for a server that is reachable from outside this machine
    users: Optional[str] = None         # users file; with it every request needs a sign-in
    max_user_jobs: int = 3              # jobs waiting or running per signed-in user
    docs: bool = True                   # /docs, /redoc and /openapi.json (their pages load scripts from a CDN)
    client_ip_header: Optional[str] = None  # header a trusted proxy puts the client's address in

    @classmethod
    def from_env(cls):
        """Settings from PHOSSIL_<NAME> environment variables, for `uvicorn app:app`."""
        settings = cls()
        for name, default in vars(settings).items():
            value = os.environ.get(f'PHOSSIL_{name.upper()}')
            if value is None:
                continue
            if name == 'cors_origins':
                value = [origin for origin in value.split(',') if origin]
            elif name in ('lazy', 'docs'):
                value = value.lower() in ('1', 'true', 'yes')
            elif name in ('threads', 'token_budget', 'max_proteins', 'max_residues', 'max_queue', 'max_results',
                          'max_user_jobs'):
                value = int(value)
            elif name == 'result_ttl':
                value = float(value)
            setattr(settings, name, value)
        return settings


class Frontend(StaticFiles):
    """
    The frontend's files, revalidated on every use (they carry an ETag, so that is a cheap 304). Without
    the header a browser may reuse files for a while by its own guess, and after an update run old
    modules together with new ones.
    """
    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers['Cache-Control'] = 'no-cache'
        return response


class JobRequest(BaseModel):
    sequences: str = Field(description='Proteins as FASTA, or one bare sequence. Any length; proteins longer '
                                       'than 1022 residues are predicted in overlapping chunks.')
    family: Optional[str] = Field(None, description='Model family (GET /api/models); the default one if left out.')
    mode: Literal['single', 'st_y', 'sty'] = Field(
        'single', description='single: S, T and Y models; st_y: a joint S/T model and a Y model; '
                              'sty: one joint S/T/Y model.')
    per_residue_thresholds: bool = Field(
        False, description='In a joint model, every fold model votes with its own threshold of the residue '
                           'instead of its one threshold for all residues. No effect on single-residue models.')
    members: bool = Field(False, description='Also return the probability of every fold model.')


class InputError(ValueError):
    pass


def parse_sequences(text, settings):
    """{id: sequence} of FASTA text or of one bare sequence, validated against the limits."""
    # Bounds the work below; the residue limit plus generous room for headers and line breaks
    if len(text) > max_input_characters(settings):
        raise InputError(f'The input is too long, at most {settings.max_residues} residues per job.')
    if not text.isascii():
        raise InputError('The input has characters that are not ASCII.')
    proteins, current = {}, None
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith('>'):
            current = line[1:].split()[0] if line[1:].split() else f'sequence_{len(proteins) + 1}'
            if not ID_PATTERN.fullmatch(current):
                raise InputError('Sequence ids (the header up to the first space) can have letters, digits and '
                                 f'_ . | : - and at most 100 characters; got {current[:100]!r}.')
            if current in proteins:
                raise InputError(f'The sequence id {current} is repeated.')
            if len(proteins) >= settings.max_proteins:
                raise InputError(f'The input has more than {settings.max_proteins} sequences, the most per job.')
            proteins[current] = []
        else:
            if current is None:
                current = 'sequence_1'
                proteins[current] = []
            proteins[current].append(''.join(line.split()).upper())
    proteins = {protein: ''.join(parts).rstrip('*') for protein, parts in proteins.items()}

    if not proteins:
        raise InputError('No sequence given.')
    if len(proteins) > settings.max_proteins:
        raise InputError(f'The input has {len(proteins)} sequences, at most {settings.max_proteins} per job.')
    for protein, sequence in proteins.items():
        if not sequence:
            raise InputError(f'The sequence {protein} is empty.')
        unknown = sorted(set(sequence) - RESIDUES)
        if unknown:
            raise InputError(f'The sequence {protein} has characters that are not amino acids: {" ".join(unknown[:10])}.')
    residues = sum(map(len, proteins.values()))
    if residues > settings.max_residues:
        raise InputError(f'The input has {residues} residues in total, at most {settings.max_residues} per job.')
    return proteins


def max_input_characters(settings):
    return 2 * settings.max_residues + 300 * settings.max_proteins


class Job:
    def __init__(self, request, family, proteins, owner=None):
        self.id = uuid.uuid4().hex
        self.owner = owner              # the signed-in user, when the server has accounts
        self.request = request
        self.family = family
        self.proteins = proteins
        self.status = 'queued'          # queued | running | done | failed | cancelled
        self.progress = 0.0
        self.error = None
        self.table = None
        self.created = time.time()
        self.started = self.finished = None
        self.cancel = threading.Event()

    def describe(self, position=None):
        now = time.time()
        info = {'id': self.id, 'status': self.status, 'family': self.family.name, 'mode': self.request.mode,
                'per_residue_thresholds': self.request.per_residue_thresholds, 'members': self.request.members,
                'proteins': len(self.proteins), 'residues': sum(map(len, self.proteins.values())),
                'progress': round(self.progress, 4), 'queue_position': position, 'error': self.error,
                'created': self.created, 'started': self.started, 'finished': self.finished,
                'elapsed_seconds': None, 'eta_seconds': None}
        if self.started is not None:
            info['elapsed_seconds'] = round((self.finished or now) - self.started, 2)
            if self.status == 'running' and self.progress > 0:
                info['eta_seconds'] = round((now - self.started) * (1 - self.progress) / self.progress, 1)
        return info


class JobQueue:
    """The jobs and the thread that runs them, one at a time."""
    def __init__(self, settings):
        self.settings = settings
        self.jobs = {}
        self.pending = queue.Queue()
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._work, daemon=True, name='prediction-worker')

    def start(self):
        self.thread.start()

    def stop(self):
        self.pending.put(None)

    def active(self):
        """Queued and running jobs; call with the lock held."""
        return [job for job in self.jobs.values() if job.status in ('queued', 'running')]

    def n_active(self):
        with self.lock:
            return len(self.active())

    def submit(self, job):
        with self.lock:
            self._forget_old()
            if len(self.active()) >= self.settings.max_queue:
                raise HTTPException(503, 'The server is busy, try again later.')
            # One person cannot fill the queue for everybody else
            mine = sum(1 for other in self.active() if other.owner == job.owner) if job.owner is not None else 0
            if mine >= self.settings.max_user_jobs:
                raise HTTPException(429, f'You already have {mine} jobs waiting or running; wait for one to '
                                         'finish, or cancel it.')
            self.jobs[job.id] = job
        self.pending.put(job)
        return job

    def position(self, job):
        """Jobs ahead of a queued one, the running one included; None once it runs."""
        if job.status != 'queued':
            return None
        with self.lock:
            return sum(1 for other in self.active() if other.created < job.created or other.status == 'running')

    def get(self, job_id):
        with self.lock:
            self._forget_old()
            job = self.jobs.get(job_id)
        if job is None:
            raise HTTPException(404, 'No such job; results are kept for a limited time.')
        return job

    def remove(self, job):
        job.cancel.set()
        with self.lock:
            if job.status == 'queued':
                job.status, job.finished = 'cancelled', time.time()
            if job.status != 'running':
                # A running job is dropped by the worker once the current batch is done
                self.jobs.pop(job.id, None)

    def _forget_old(self):
        """Drops finished jobs past their time, and the oldest beyond the number kept. Lock held."""
        finished = sorted((job for job in self.jobs.values() if job.finished is not None),
                          key=lambda job: job.finished)
        limit = time.time() - self.settings.result_ttl
        excess = len(finished) - self.settings.max_results
        for i, job in enumerate(finished):
            if job.finished < limit or i < excess:
                del self.jobs[job.id]

    def _work(self):
        while True:
            job = self.pending.get()
            if job is None:
                return
            with self.lock:
                if job.status != 'queued':
                    continue
                job.status, job.started = 'running', time.time()
            try:
                def progress(fraction):
                    job.progress = fraction
                job.table = job.family.predict(job.proteins, job.request.mode, job.request.per_residue_thresholds,
                                               job.request.members, progress, job.cancel.is_set)
                status = 'done'
            except Cancelled:
                status = 'cancelled'
            except BaseException:           # the worker has to survive a failed job, SystemExit included
                # The details (paths, library messages) go to the log, not to the client
                print(f'job {job.id} failed:')
                traceback.print_exc()
                job.error = 'The prediction failed on the server.'
                status = 'failed'
            with self.lock:
                job.status, job.finished = status, time.time()
                if status == 'done':
                    job.progress = 1.0
                # Deleted while its last batch was running: the result is not kept either
                if job.cancel.is_set():
                    self.jobs.pop(job.id, None)


def result_json(job):
    """The predictions per protein, as parallel lists over its candidate residues."""
    table = job.table
    member_columns = [column for column in table.columns if column.startswith('probability_fold_')]
    groups = {protein: rows for protein, rows in table.groupby('id', sort=False)}
    proteins = []
    for protein, sequence in job.proteins.items():
        entry = {'id': protein, 'length': len(sequence), 'sequence': sequence, 'positions': [], 'residues': [],
                 'probabilities': [], 'votes': [], 'phosphosites': [], 'models': []}
        rows = groups.get(protein)
        if rows is not None:
            entry.update(positions=rows['position'].tolist(), residues=rows['residue'].tolist(),
                         probabilities=rows['probability'].round(5).tolist(),
                         votes=rows['votes'].tolist(), phosphosites=rows['phosphosite'].tolist(),
                         models=rows['model'].tolist())
        if member_columns:
            entry['members'] = {}
        if rows is not None:
            if member_columns:
                # null where a fold is of another model than the residue's
                entry['members'] = {column.removeprefix('probability_fold_'):
                                    [None if value != value else round(value, 5) for value in rows[column]]
                                    for column in member_columns}
        proteins.append(entry)
    family = job.family.describe()
    return {'job': job.describe(), 'synthetic': family['synthetic'],
            'models': family['modes'][job.request.mode]['models'],
            'candidates': int(len(table)), 'called': int(table['phosphosite'].sum()) if len(table) else 0,
            'proteins': proteins}


def create_app(settings=None):
    settings = settings or Settings.from_env()
    families = {name: Family(path, settings.token_budget)
                for name, path in find_bundles(settings.bundles).items()}
    if not families:
        raise SystemExit(f'No model bundle in {settings.bundles} (see export_bundle.py).')
    default_family = settings.default_family or next(iter(families))
    if default_family not in families:
        raise SystemExit(f'The default family {default_family} is not among {sorted(families)}.')
    jobs = JobQueue(settings)
    users = None
    if settings.users:
        try:
            users = Users(settings.users)
        except (OSError, ValueError) as error:
            # Never fall back to an open server when accounts were asked for
            raise SystemExit(f'The users file cannot be used: {error}')

    @asynccontextmanager
    async def lifespan(app):
        if settings.threads:
            torch.set_num_threads(settings.threads)
        if not settings.lazy:
            for family in families.values():
                family.load()
        jobs.start()
        yield
        jobs.stop()

    app = FastAPI(title='Phosphorylation site prediction', lifespan=lifespan,
                  description='Ensemble prediction of S/T/Y phosphorylation sites with ESM2-based models.',
                  docs_url='/docs' if settings.docs else None, redoc_url='/redoc' if settings.docs else None,
                  openapi_url='/openapi.json' if settings.docs else None)
    app.state.settings, app.state.families, app.state.jobs = settings, families, jobs
    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=['*'],
                           allow_headers=['*'])
    # Added last, so outermost: nothing of the API, the frontend or /docs is reached before its checks.
    # A JSON body is at most twice the input's characters (escaped line breaks) plus the other fields.
    app.add_middleware(Guard, users=users, max_body=2 * max_input_characters(settings) + 4096,
                       client_ip_header=settings.client_ip_header, allowed_origins=settings.cors_origins)

    @app.get('/api/health')
    def health():
        worker = jobs.thread.is_alive()
        return {'status': 'ok' if worker else 'worker stopped',
                'families': {name: 'failed' if family.load_error else 'loaded' if family.loaded else 'not loaded'
                             for name, family in families.items()},
                'jobs_active': jobs.n_active(), 'threads': torch.get_num_threads()}

    @app.get('/api/models')
    def models():
        return {'default_family': default_family,
                'families': [family.describe() for family in families.values()],
                'modes': list(MODES), 'docs': settings.docs,
                'limits': {'max_proteins': settings.max_proteins, 'max_residues': settings.max_residues,
                           'max_characters': max_input_characters(settings), 'id_pattern': ID_PATTERN.pattern,
                           'result_ttl_seconds': settings.result_ttl, 'residues': ''.join(sorted(RESIDUES))}}

    @app.post('/api/jobs', status_code=202)
    def submit(request: JobRequest, http: Request):
        family = families.get(request.family or default_family)
        if family is None:
            raise HTTPException(400, f'Unknown family; available: {", ".join(families)}.')
        if family.load_error is not None:
            raise HTTPException(503, f'The {family.name} models are not available.')
        if request.mode not in family.modes:
            raise HTTPException(400, f'The family {family.name} has no {request.mode} mode; '
                                     f'available: {", ".join(family.modes)}.')
        if request.per_residue_thresholds and not family.per_residue_thresholds(request.mode):
            raise HTTPException(400, f'The {request.mode} models of {family.name} have no per-residue thresholds.')
        try:
            proteins = parse_sequences(request.sequences, settings)
        except InputError as error:
            raise HTTPException(400, str(error))
        job = jobs.submit(Job(request, family, proteins, owner=http.scope.get(USER_KEY)))
        if job.owner is not None:
            print(f'{time.strftime("%Y-%m-%d %H:%M:%S")} job {job.id[:8]} by {job.owner}: {len(proteins)} sequences, '
                  f'{sum(map(len, proteins.values()))} residues, {family.name} {request.mode}')
        return job.describe(jobs.position(job))

    @app.get('/api/jobs/{job_id}')
    def status(job_id: str):
        job = jobs.get(job_id)
        return job.describe(jobs.position(job))

    @app.get('/api/jobs/{job_id}/result')
    def result(job_id: str, format: Literal['json', 'tsv'] = Query('json')):
        job = jobs.get(job_id)
        if job.status != 'done':
            raise HTTPException(409, f'The job is {job.status}' + (f': {job.error}' if job.error else '') + '.')
        if format == 'tsv':
            buffer = io.StringIO()
            job.table.to_csv(buffer, sep='\t', index=False, float_format='%.5f')
            return PlainTextResponse(buffer.getvalue(), media_type='text/tab-separated-values', headers={
                'Content-Disposition': f'attachment; filename="phosphosites_{job.id[:8]}.tsv"'})
        return result_json(job)

    @app.delete('/api/jobs/{job_id}', status_code=204)
    def delete(job_id: str):
        jobs.remove(jobs.get(job_id))

    # Last, so that the API routes and /docs take precedence over the frontend's files
    if settings.static:
        if not os.path.isfile(os.path.join(settings.static, 'index.html')):
            raise SystemExit(f'No index.html in the frontend directory {settings.static}.')
        app.mount('/', Frontend(directory=settings.static, html=True), name='frontend')

    return app


def main():
    import uvicorn

    defaults = Settings()
    parser = argparse.ArgumentParser(description='Prediction server (CPU).')
    parser.add_argument('--bundles', default=defaults.bundles, help='Directory of model bundles.')
    parser.add_argument('--default_family', default=None, help='Family of requests that name none.')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--threads', type=int, default=None, help='torch threads (default: torch\'s choice, the physical cores).')
    parser.add_argument('--lazy', action='store_true', help='Load each family at its first job.')
    parser.add_argument('--token_budget', type=int, default=defaults.token_budget)
    parser.add_argument('--max_proteins', type=int, default=defaults.max_proteins)
    parser.add_argument('--max_residues', type=int, default=defaults.max_residues)
    parser.add_argument('--max_queue', type=int, default=defaults.max_queue)
    parser.add_argument('--max_results', type=int, default=defaults.max_results, help='Finished jobs kept.')
    parser.add_argument('--result_ttl', type=float, default=defaults.result_ttl, help='Seconds results are kept.')
    parser.add_argument('--cors_origins', nargs='*', default=[], help='Origins of the frontend, if elsewhere.')
    parser.add_argument('--static', default=defaults.static,
                        help='Directory of the frontend, served at /. An empty string serves the API only.')
    parser.add_argument('--users', default=None,
                        help='Users file (access.py). With it, every request needs a sign-in.')
    parser.add_argument('--max_user_jobs', type=int, default=defaults.max_user_jobs,
                        help='Jobs waiting or running per signed-in user.')
    parser.add_argument('--no_docs', dest='docs', action='store_false',
                        help='Do not serve /docs, /redoc and /openapi.json.')
    parser.add_argument('--client_ip_header', default=None,
                        help='Header in which a trusted proxy gives the client address, e.g. CF-Connecting-IP. '
                             'Only when the server cannot be reached except through that proxy.')
    cli = parser.parse_args()
    settings = Settings(**{name: getattr(cli, name) for name in vars(defaults)})
    if not settings.users and cli.host not in ('127.0.0.1', 'localhost', '::1'):
        print(f'WARNING: listening on {cli.host} without accounts (--users): anyone who can reach this '
              'machine can use the server.')
    uvicorn.run(create_app(settings), host=cli.host, port=cli.port, server_header=False)


if __name__ == '__main__':
    main()
else:
    def __getattr__(name):
        # `uvicorn app:app`, configured by PHOSSIL_* environment variables
        if name == 'app':
            globals()['app'] = create_app()
            return globals()['app']
        raise AttributeError(name)

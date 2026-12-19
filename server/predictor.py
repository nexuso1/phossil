# One model family of the prediction server: every residue set's fold models as a single ensemble.
#
# model/ensemble_predict.py runs the five members of one run on a shared trunk. Here the members of
# all residue sets of a family (S, T, Y, ST, STY; 25 models) are members of one Ensemble, since they
# are the same architecture over the same pretrained backbone. A prediction mode then runs a subset of
# them on each batch:
#
#   single   S + T + Y models, each scoring its own residue      15 members
#   st_y     ST model for S and T, Y model for Y                 10 members
#   sty      the joint STY model                                  5 members
#
# What that buys on a CPU: the backbone is in memory once per family (2.6 GB for ESM2 650M, plus each
# member's own tensors), and for selective finetuning the frozen layers run once per batch for every
# member of every residue set, e.g. 30 + 15 * 3 layer passes for `single` instead of 15 * 33. LoRA has
# adapters in every layer, so its members share the memory only and `single` costs 15 full passes.
#
# Chunking, stitching, averaging and the call are those of ensemble_predict.py: the fold models of a
# residue set vote, each at its own threshold from the run's ensemble.json (or, for a joint run on
# request, at its own threshold of the residue), and the majority decides.

import os
import threading
import time

import numpy as np
import pandas as pd
import torch

import bundle
from bundle import RESIDUE_SETS, build_model, load_member, read_bundle

from data_loading import stitch_chunk_predictions  # noqa: E402 -- model/ is on the path via bundle
from ensemble_predict import MAX_SHARED_DIFF, Ensemble, chunk_table, prediction_table  # noqa: E402

MODES = {'single': ['S', 'T', 'Y'], 'st_y': ['ST', 'Y'], 'sty': ['STY']}
MODE_DESCRIPTIONS = {'single': 'one model per residue (S, T, Y)',
                     'st_y': 'a joint S/T model and a Y model',
                     'sty': 'one joint S/T/Y model'}
MAX_LENGTH, OVERLAP = 1022, 256     # chunking of long proteins, as in scripts/chunk_proteins.py
COLUMNS = ['id', 'position', 'residue', 'probability', 'votes', 'phosphosite', 'model']


class Cancelled(Exception):
    pass


class Family:
    """A bundle (bundle.py). Cheap to create; `load` builds the model."""
    def __init__(self, bundle_dir, token_budget=2048, share_trunk=True):
        self.dir = bundle_dir
        self.meta = read_bundle(bundle_dir)
        self.name = self.meta['name']
        self.runs = {residues: self.meta['runs'][residues] for residues in RESIDUE_SETS
                     if residues in self.meta['runs']}
        for residues, run in self.runs.items():
            if 'fold_thresholds' not in run['thresholds']:
                raise ValueError(f'{bundle_dir}: no fold thresholds for {residues}, export the bundle again')
        self.modes = [mode for mode, needed in MODES.items() if all(r in self.runs for r in needed)]
        self.token_budget = token_budget
        self.share_trunk = share_trunk
        self.ensemble = None
        self.load_seconds = None
        self.load_error = None      # set when loading failed; it is not tried again
        self._lock = threading.Lock()

    @property
    def loaded(self):
        return self.ensemble is not None

    def describe(self):
        """What the API tells about the family."""
        modes = {}
        for mode in self.modes:
            runs = [self.runs[residues] for residues in MODES[mode]]
            modes[mode] = {
                'description': MODE_DESCRIPTIONS[mode],
                'members': sum(len(run['folds']) for run in runs),
                'per_residue_thresholds': any(len(run['residues']) > 1 for run in runs)
                and self.per_residue_thresholds(mode),
                'models': [{'model': residues, 'residues': self.runs[residues]['residues'],
                            'folds': self.runs[residues]['folds'], 'run': self.runs[residues]['run'],
                            'fold_thresholds': self.runs[residues]['thresholds']['fold_thresholds'],
                            'fold_residue_thresholds': self.runs[residues]['thresholds'].get(
                                'fold_residue_thresholds') if len(residues) > 1 else None}
                           for residues in MODES[mode]]}
        return {'name': self.name, 'entry': self.meta['entry'], 'backbone': self.meta['args'].get('type'),
                'synthetic': bool(self.meta.get('synthetic')), 'note': self.meta.get('note'),
                'loaded': self.loaded, 'available': self.load_error is None, 'shared_trunk': self.trunk_description() if self.loaded else None,
                'modes': modes}

    def per_residue_thresholds(self, mode):
        """
        Whether per-residue thresholds can be asked for: not when a joint model of the mode has none
        (its ensemble.json was tuned without the info file). Single-residue models have nothing to switch.
        """
        return all('fold_residue_thresholds' in self.runs[residues]['thresholds']
                   for residues in MODES[mode] if len(residues) > 1)

    def trunk_description(self):
        return self.ensemble.describe()

    def load(self):
        with self._lock:
            if self.loaded:
                return self
            if self.load_error is not None:
                raise RuntimeError(f'{self.name} failed to load before: {self.load_error}')
            start = time.perf_counter()
            try:
                ensemble = self._build()
            except BaseException as error:
                self.load_error = f'{type(error).__name__}: {error}'
                raise
            self.ensemble = ensemble
            self.load_seconds = time.perf_counter() - start
            print(f'{self.name}: {ensemble.describe()} (loaded in {self.load_seconds:.0f} s)')
        return self

    def _build(self):
        model, self.tokenizer = build_model(self.meta['entry'], self.meta['args'])
        # The model's own tensors: a member is these with its stored tensors in place of some
        pretrained = model.state_dict()
        self.members, order = {}, []
        for residues, run in self.runs.items():
            self.members[residues] = list(range(len(order), len(order) + len(run['folds'])))
            order += [(residues, fold) for fold in run['folds']]
        stored = [load_member(self.dir, residues, fold) for residues, fold in order]
        # A tensor some members store and others do not is the pretrained one in the others. They get a
        # copy of it: `pretrained` is the model's own storage, which the Ensemble overwrites with its
        # first member (load_state_dict), so a member pointing into it would silently become that member
        varying = set().union(*stored)
        states = ({**pretrained, **{key: pretrained[key].clone() for key in varying - tensors.keys()}, **tensors}
                  for tensors in stored)
        ensemble = Ensemble(model, states, torch.device('cpu'), self.share_trunk)
        self._selftest(ensemble, order)
        return ensemble

    def _selftest(self, ensemble, order):
        """
        The members against the logits stored at export, and the shared forward pass against separate
        ones. A mismatch with the export is an error; a trunk that does not reproduce is switched off.
        """
        selftest = self.meta['selftest']
        batch = self.tokenizer([selftest['sequence']], return_tensors='pt')
        expected = np.array([selftest['logits'][residues][str(fold)] for residues, fold in order])
        separate = ensemble.member_logits(batch['input_ids'], batch['attention_mask'], shared=False)
        separate = separate[:, 0, 1:-1].float().numpy()
        worst = float(np.abs(separate - expected).max())
        if not worst <= MAX_SHARED_DIFF:
            residues, fold = order[int(np.abs(separate - expected).max(axis=1).argmax())]
            raise RuntimeError(f'{self.dir}: the restored models differ from the exported ones by {worst:.2e} '
                               f'logits (worst: {residues} fold {fold})')
        if ensemble.shared:
            shared = ensemble.member_logits(batch['input_ids'], batch['attention_mask'], shared=True)
            diff = float(np.abs(shared[:, 0, 1:-1].float().numpy() - separate).max())
            if not diff <= MAX_SHARED_DIFF:
                print(f'WARNING: {self.name}: the shared forward pass differs from separate ones by {diff:.2e} '
                      f'logits, running the members separately')
                ensemble.shared = False
        print(f'{self.name}: self-test passed, max |logit diff| to the export {worst:.2e}')

    def batches(self, lengths):
        """Chunk indices per batch, longest first, each batch within the token budget once padded."""
        order = np.argsort(-np.asarray(lengths), kind='stable')
        batch = []
        for index in order:
            # Sorted, so the first chunk of a batch is its longest
            if batch and (len(batch) + 1) * (lengths[batch[0]] + 2) > self.token_budget:
                yield batch
                batch = []
            batch.append(int(index))
        if batch:
            yield batch

    def predict(self, proteins, mode, per_residue_thresholds=False, members=False, progress=None,
                should_stop=None):
        """
        One row per candidate residue of `proteins` ({id: sequence}), in the order of the proteins and
        by position: 1-based position, residue, mean probability, the number of fold models voting
        for it, the call (their majority) and the model (residue set) that scored it; with `members`
        also every fold's probability.
        """
        if mode not in self.modes:
            raise ValueError(f'{self.name} has no {mode} mode')
        self.load()
        run_names = MODES[mode]
        member_ids = [index for residues in run_names for index in self.members[residues]]
        slices, start = {}, 0
        for residues in run_names:
            slices[residues] = slice(start, start + len(self.members[residues]))
            start += len(self.members[residues])

        chunks = chunk_table(proteins, set().union(*run_names), MAX_LENGTH, OVERLAP)
        lengths = chunks['sequence'].str.len().to_numpy()
        records = {residues: [] for residues in run_names}
        done, total = 0, int(lengths.sum())
        for rows in self.batches(lengths):
            if should_stop is not None and should_stop():
                raise Cancelled
            batch = self.tokenizer([chunks['sequence'].iat[row] for row in rows], padding='longest',
                                   return_tensors='pt')
            logits = self.ensemble.member_logits(batch['input_ids'], batch['attention_mask'], members=member_ids)
            logits = logits.float().numpy()
            for i, row in enumerate(rows):
                sequence = chunks['sequence'].iat[row]
                candidates = np.asarray(chunks['positions'].iat[row])
                for residues in run_names:
                    positions = candidates[[sequence[position] in residues for position in candidates]]
                    if len(positions):
                        # Token 0 is [CLS], so residue p is token p + 1
                        records[residues].append((list(logits[slices[residues], i, positions + 1].T),
                                                  np.zeros(len(positions)), positions, row))
            done += int(lengths[rows].sum())
            if progress is not None:
                progress(done / total)

        tables = []
        for residues in run_names:
            if not records[residues]:
                continue
            run = self.runs[residues]
            frame = pd.DataFrame.from_records(records[residues],
                                              columns=['logits', 'labels', 'sequence_indices', 'df_index'])
            stitched = stitch_chunk_predictions(frame, chunks)
            tuned = run['thresholds']
            own = per_residue_thresholds and len(residues) > 1 and 'fold_residue_thresholds' in tuned
            table = prediction_table(stitched, proteins, run['folds'], tuned, own, members)
            table['model'] = residues
            tables.append(table)
        if not tables:
            return pd.DataFrame(columns=COLUMNS)
        table = pd.concat(tables, ignore_index=True)
        rank = {protein: i for i, protein in enumerate(proteins)}
        table = table.iloc[np.lexsort((table['position'].to_numpy(), table['id'].map(rank).to_numpy()))]
        extra = [column for column in table.columns if column not in COLUMNS]
        return table[COLUMNS + extra].reset_index(drop=True)


def find_bundles(bundles_dir):
    """{family name: bundle directory} of the bundles in a directory."""
    found = {}
    for name in sorted(os.listdir(bundles_dir)):
        path = os.path.join(bundles_dir, name)
        if os.path.exists(os.path.join(path, bundle.BUNDLE_FILE)):
            family = read_bundle(path)['name']
            if family in found:
                raise ValueError(f'{path} and {found[family]} both hold the family {family}')
            found[family] = path
    return found

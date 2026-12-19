# Ensemble inference for a release run: the fold models of one run directory, used together.
#
# A release run (splits of scripts/release_splits.py) holds five models, each trained on 80 % of the
# proteins and validated on the remaining 20 %. This script averages their probabilities, calls sites
# at a threshold tuned on the run's own validation predictions, and avoids computing anything twice
# that the members share.
#
# Shared forward pass. The members start from the same pretrained backbone, so every tensor training
# left frozen is identical in all of them. The checkpoints are compared tensor by tensor (nothing is
# assumed from the entry point or its arguments), and the backbone layers below the first one in
# which any member differs are run once per batch. Their output is then fed to each member's
# remaining layers and head. For selective finetuning of the last 3 of 33 layers that is 30 + 5 * 3
# layer passes instead of 5 * 33. Only one model is held in memory, plus each member's own tensors,
# which are swapped in per call (torch.func.functional_call).
#   LoRA has no such trunk: the adapters sit in the attention of every layer, the first included, so
#   the members' hidden states differ from layer 0 on and every member needs its full forward pass.
#   What is still shared is the memory (one backbone, five sets of adapters).
# The split is done with hooks on the model's own forward, so it needs no copy of the backbone's
# forward code; the first batch is run both ways and the trunk is dropped (with a warning) should the
# two disagree.
#
# Call. The members vote: each one calls a site when its own probability reaches its own threshold,
# the MCC-maximising threshold of its validation predictions (the sweep of threshold_metrics.py), and
# a residue is called a site when more than half of the members call it (3 of 5; a tie of an even
# number of --folds is no call). The reported probability is still the members' mean; it is not what
# the call is made on, so a called residue can have a lower mean than an uncalled one. Each threshold
# is the operating point of the one model it was tuned for. Nothing can be tuned for the five
# together, vote or mean: no protein of the dataset is unseen by more than one member. Joint runs
# (several residues) also get one threshold per member and residue (--per_residue_thresholds votes
# with them).
#   The thresholds go to <run dir>/ensemble.json, with those of the pooled validation predictions
# (on a release run every protein is the dev protein of exactly one member, so the pool is the
# out-of-fold predictions of the whole dataset) and the pool's metrics, for reference: `threshold`
# and `residue_thresholds` are not used for calls. Those metrics are selection-biased validation
# numbers, not an estimate.
#   The training loop writes that file itself when the last fold of a run on release splits finishes
#   (training.save_ensemble_thresholds), so prediction only reads it. It is tuned here only for runs
#   that lack it, on request (below, or --retune), or in memory for a subset of the folds (--folds).
#
# Usage, from model/:
#   python ensemble_predict.py logs/<run>                          # tune the threshold again (no GPU,
#                                                                  # no checkpoints), write ensemble.json
#   python ensemble_predict.py new_logs/<run> --entry ft_selective --fasta proteins.fasta -o preds.tsv.gz
#   python ensemble_predict.py new_logs/<run> --entry lora_model --info ../data/x/x_info.json -o preds.tsv
#   python ensemble_predict.py new_logs/<run> --entry ft_selective --verify
#
# Output: one row per candidate residue (the run's --residues) of every input protein, with its
# 1-based position, the mean probability, the number of members voting for it and the call;
# --members adds each member's probability.
# Proteins longer than the model context are chunked and stitched exactly as the datasets are
# (chunk_proteins.py's bounds, stitch_chunk_predictions).
#
# --verify restores the ensemble and compares each member with its saved validation predictions on
# the first --verify_chunks chunks of its dev partition, and the shared forward pass with separate
# ones (values and time). Needs the checkpoints, which are not in logs/.

import argparse
import importlib
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.func import functional_call
from tqdm import tqdm

from data_loading import parse_residues, stitch_chunk_predictions
from threshold_metrics import flatten_predictions, optimal_mcc_threshold, read_preds, sigmoid

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
from chunk_proteins import chunk_bounds  # noqa: E402

ENSEMBLE_FILE = 'ensemble.json'
# Transformer layers of the backbone in a state dict key: ESM2 nests them under encoder.layer, ESM-C
# under transformer.blocks
LAYER_KEY = re.compile(r'^(.*(?:encoder\.layer|transformer\.blocks))\.(\d+)\.')
# Largest logit difference between the shared and the separate forward passes that is float noise
MAX_SHARED_DIFF = 1e-3


class _TrunkDone(Exception):
    """Raised by the hook on the first member-specific layer once its input has been captured."""


class Ensemble:
    """
    The members of an ensemble as one model plus, per member, the tensors in which it differs from
    the others.

    `states` yields the members' state dicts one at a time; only the first is kept whole.
    """
    def __init__(self, model, states, device, share_trunk=True):
        self.model = model
        reference = next(states)
        own = [{}]
        for state in states:
            if state.keys() != reference.keys():
                raise ValueError('the members have different state dict keys')
            # The same tensor object needs no comparison (states built over one set of shared tensors)
            own.append({key: value for key, value in state.items()
                        if value is not reference[key] and not torch.equal(value, reference[key])})
        self.specific = sorted(set().union(*own))
        model.load_state_dict(reference)
        model.eval().to(device)
        self.members = [{key: member.get(key, reference[key]).to(device) for key in self.specific}
                        for member in own]

        self.mode = None            # 'capture' | 'inject' while a shared pass is running
        self.hidden = None
        self.tuple_output = False
        self.first_layer, self.n_layers = self._trunk_depth(reference)
        self.shared = share_trunk and self.first_layer > 0
        if self.shared:
            self._install_hooks()

    def _trunk_depth(self, reference):
        """
        (index of the first backbone layer the members do not share, number of layers). The first is
        0 when there is nothing to share and at most the last layer, so that there is always a layer
        to hook.
        """
        prefixes = {match.group(1) for match in map(LAYER_KEY.match, reference) if match}
        if len(prefixes) != 1:
            return 0, 0
        self.layer_prefix = prefixes.pop()
        n_layers = len(self.model.get_submodule(self.layer_prefix))
        first = n_layers - 1
        for key in self.specific:
            match = LAYER_KEY.match(key)
            if match:
                first = min(first, int(match.group(2)))
            elif 'embed' in key:
                # Something below the layers differs, so nothing above it is shared either
                return 0, n_layers
        return first, n_layers

    def _install_hooks(self):
        layers = self.model.get_submodule(self.layer_prefix)

        def record_output_type(module, args, output):
            self.tuple_output = isinstance(output, tuple)

        def capture_or_inject(module, args, kwargs):
            if self.mode == 'capture':
                self.hidden = args[0]
                raise _TrunkDone
            if self.mode == 'inject':
                return (self.hidden,) + tuple(args[1:]), kwargs
            return None

        def skippable(layer):
            forward = layer.forward

            def skip_or_forward(hidden, *args, **kwargs):
                # The trunk layers are passed through while a member's own layers are run on the
                # cached trunk output, in the form the layer itself returns
                if self.mode == 'inject':
                    return (hidden,) if self.tuple_output else hidden
                return forward(hidden, *args, **kwargs)
            return skip_or_forward

        layers[0].register_forward_hook(record_output_type)
        layers[self.first_layer].register_forward_pre_hook(capture_or_inject, with_kwargs=True)
        for layer in list(layers)[:self.first_layer]:
            layer.forward = skippable(layer)

    def describe(self):
        layers = sorted({int(match.group(2)) for match in map(LAYER_KEY.match, self.specific) if match})
        # e.g. classifier, and base.pooler: transformers initialises the unused ESM2 pooler randomly
        other = sorted({'.'.join(key.split('.')[:2 if key.startswith('base.') else 1])
                        for key in self.specific if not LAYER_KEY.match(key)})
        text = f'{len(self.members)} members differing in {len(self.specific)} tensors'
        if layers:
            text += f' (backbone layers {layers[0]}-{layers[-1]} of {self.n_layers}' + \
                    (f', {", ".join(other)}' if other else '') + ')'
        if self.shared:
            return text + f'; layers 0-{self.first_layer - 1} run once per batch'
        return text + '; no shared forward pass, every member runs the whole backbone'

    @torch.no_grad()
    def member_logits(self, input_ids, attention_mask, shared=None, members=None):
        """
        Logits of every member, (members, batch, tokens); of the members with the given indices only
        when `members` is set (the trunk is still run once for all of them).
        """
        shared = self.shared if shared is None else shared
        selected = self.members if members is None else [self.members[index] for index in members]
        inputs = {'input_ids': input_ids, 'attention_mask': attention_mask}
        try:
            if shared:
                self.mode = 'capture'
                try:
                    self.model(**inputs)
                except _TrunkDone:
                    pass
                else:
                    raise RuntimeError('the first member-specific layer was never called')
                self.mode = 'inject'
            logits = [functional_call(self.model, member, (), inputs)[0] for member in selected]
        finally:
            self.mode, self.hidden = None, None
        logits = torch.stack(logits)
        if logits.shape[-1] != 1:
            raise ValueError(f'expected one logit per token, got {logits.shape[-1]}')
        return logits.squeeze(-1)

    def check_shared(self, input_ids, attention_mask):
        """
        Largest logit difference between the shared and the separate forward passes on one batch.
        Turns the shared pass off when they disagree.
        """
        if not self.shared:
            return 0.0
        try:
            diff = float((self.member_logits(input_ids, attention_mask, shared=True)
                          - self.member_logits(input_ids, attention_mask, shared=False)).abs().max())
        except Exception as error:  # the hooks assume the layer calling convention of the backbone
            print(f'WARNING: the shared forward pass failed ({error!r}), running the members separately')
            self.shared = False
            return float('nan')
        if not diff <= MAX_SHARED_DIFF:
            print(f'WARNING: the shared forward pass differs from separate ones by {diff:.2e} logits, '
                  f'running the members separately')
            self.shared = False
        return diff


def member_states(checkpoints, keys):
    """The model state dicts of the Lightning checkpoints, one at a time."""
    prefix = 'classifier.'
    for path in checkpoints:
        if os.path.isdir(path):
            raise ValueError(f'{path} is a sharded (deepspeed) checkpoint, consolidate it first')
        # Our own checkpoints; they hold the args Namespace and RNG state, which weights_only rejects
        state = torch.load(path, map_location='cpu', weights_only=False)['state_dict']
        state = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
        if state.keys() != keys:
            difference = sorted(state.keys() ^ keys)
            raise ValueError(f'{path} does not hold the model built by the entry point, e.g. {difference[:3]} '
                             f'({len(difference)} keys differ); wrong --entry?')
        yield state


def load_ensemble(run_dir, entry, folds, device, share_trunk=True):
    # Imported here: they pull in lightning and the global training parser, which tuning does not need
    from evaluate_checkpoints import folds_to_evaluate, load_run_args
    from training import prepare_model

    module = importlib.import_module(entry)
    args, data = load_run_args(run_dir, module, {})
    folds = folds_to_evaluate(run_dir, data, folds)
    if not folds:
        raise SystemExit(f'No finished fold with a best.ckpt in {run_dir}.')
    model, tokenizer = prepare_model(args, module.create_model)
    checkpoints = [os.path.join(run_dir, f'fold_{fold}', 'best.ckpt') for fold in folds]
    ensemble = Ensemble(model, member_states(checkpoints, model.state_dict().keys()), device, share_trunk)
    print(f'folds {folds}: {ensemble.describe()}')
    return ensemble, tokenizer, args, folds


# ---------------------------------------------------------------------------------------------------
# Threshold tuning


def whole_sequences(info):
    """{protein id: sequence} of an info file, with the chunks of a chunked one put back together."""
    if 'parent_id' not in info:
        return dict(zip(info['id'], info['sequence']))
    sequences = {}
    for parent, offset, length, sequence in zip(info['parent_id'], info['offset'], info['parent_length'],
                                                info['sequence']):
        whole = sequences.setdefault(parent, [''] * int(length))
        whole[int(offset):int(offset) + len(sequence)] = sequence
    return {parent: ''.join(residues) for parent, residues in sequences.items()}


def scores_at(logits, labels, threshold):
    """Metrics of one logit/label set at a probability threshold (`prob >= threshold`)."""
    from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

    calls = sigmoid(logits) >= threshold
    positives = labels == 1
    tp = int((calls & positives).sum())
    both = len(np.unique(labels)) == 2
    return {'threshold': float(threshold), 'positions': int(len(labels)), 'sites': int(positives.sum()),
            'mcc': float(matthews_corrcoef(positives, calls)),
            'precision': tp / max(int(calls.sum()), 1), 'recall': tp / max(int(positives.sum()), 1),
            'auprc': float(average_precision_score(positives, logits)) if both else float('nan'),
            'auroc': float(roc_auc_score(positives, logits)) if both else float('nan')}


def tune_thresholds(run_dir, run_args, folds=None):
    """
    Thresholds of the ensemble from the pooled stitched validation predictions of its members, as a
    dict ready for ensemble.json.
    """
    if folds is None:
        folds = sorted(int(name.split('_')[1]) for name in os.listdir(run_dir)
                       if re.fullmatch(r'fold_\d+', name)
                       and os.path.exists(os.path.join(run_dir, name, f'val_preds_{name}_stitched.json')))
    frames = {}
    for fold in folds:
        frame = read_preds(os.path.join(run_dir, f'fold_{fold}'), 'val', 'stitched')
        if frame is None:
            raise FileNotFoundError(f'fold {fold} of {run_dir} has no stitched validation predictions')
        frames[fold] = frame
    if not frames:
        raise FileNotFoundError(f'no stitched validation predictions in {run_dir}')
    pooled = pd.concat(frames.values(), ignore_index=True)

    result = {'folds': folds, 'residues': parse_residues(run_args['residues']),
              'tuned_on': 'pooled stitched validation predictions of the members, one member per protein',
              'proteins': int(pooled['id'].nunique())}
    repeated = int(pooled['id'].duplicated().sum())
    if repeated:
        # Dev partitions of a cross-validation run overlap; then some proteins count several times
        result['warning'] = (f'{repeated} validation predictions are of a protein also in another fold\'s '
                             f'dev partition: not the splits of release_splits.py')
        print(f'WARNING: {result["warning"]}')

    logits, labels = flatten_predictions(pooled)
    threshold, _ = optimal_mcc_threshold(logits, labels)
    result['threshold'] = threshold
    result['validation'] = scores_at(logits, labels, threshold)
    result['fold_thresholds'] = {str(fold): optimal_mcc_threshold(*flatten_predictions(frame))[0]
                                 for fold, frame in frames.items()}

    if len(result['residues']) > 1:
        info_path = run_args.get('prot_info_path')
        if not info_path or not os.path.exists(info_path):
            print(f'{info_path} not found, no per-residue thresholds (paths in metadata are relative to model/)')
            return result
        sequences = whole_sequences(pd.read_json(info_path))
        letters = np.array([sequences[row.id][int(position)] for row in pooled.itertuples()
                            for position in row.sequence_indices])
        # The member of every pooled prediction, in the order flatten_predictions pools them
        member = np.concatenate([np.full(int(frame['sequence_indices'].str.len().sum()), fold)
                                 for fold, frame in frames.items()])
        result['fold_residue_thresholds'] = {
            str(fold): {residue: optimal_mcc_threshold(logits[(member == fold) & (letters == residue)],
                                                       labels[(member == fold) & (letters == residue)])[0]
                        for residue in result['residues']}
            for fold in frames}
        result['residue_thresholds'], result['residue_validation'] = {}, {}
        for residue in result['residues']:
            of_residue = letters == residue
            own, _ = optimal_mcc_threshold(logits[of_residue], labels[of_residue])
            result['residue_thresholds'][residue] = own
            result['residue_validation'][residue] = {
                'own_threshold': scores_at(logits[of_residue], labels[of_residue], own),
                'shared_threshold': scores_at(logits[of_residue], labels[of_residue], threshold)}
    return result


def print_thresholds(tuned):
    validation = tuned['validation']
    print('thresholds of the folds (the vote): '
          + ', '.join(f'{fold}: {value:.3f}' for fold, value in tuned['fold_thresholds'].items()))
    for fold, thresholds in tuned.get('fold_residue_thresholds', {}).items():
        print(f'  fold {fold} per residue: ' + ', '.join(f'{r}: {value:.3f}' for r, value in thresholds.items()))
    print(f'pooled, for reference: threshold {tuned["threshold"]:.4f} on {tuned["proteins"]} proteins, '
          f'{validation["positions"]} candidates, {validation["sites"]} sites (folds {tuned["folds"]}); '
          f'single-member validation MCC {validation["mcc"]:.4f}, precision {validation["precision"]:.3f}, recall '
          f'{validation["recall"]:.3f}, AUPRC {validation["auprc"]:.4f}, AUROC {validation["auroc"]:.4f}')
    for residue, scores in tuned.get('residue_validation', {}).items():
        own, shared = scores['own_threshold'], scores['shared_threshold']
        print(f'  {residue}: own threshold {own["threshold"]:.4f} -> MCC {own["mcc"]:.4f}, recall '
              f'{own["recall"]:.3f}, precision {own["precision"]:.3f}; shared threshold -> MCC '
              f'{shared["mcc"]:.4f}, recall {shared["recall"]:.3f}, precision {shared["precision"]:.3f}')


def save_thresholds(run_dir, run_args, folds=None):
    """Tunes the thresholds of the run and writes them to <run_dir>/ensemble.json."""
    tuned = tune_thresholds(run_dir, run_args, folds)
    path = os.path.join(run_dir, ENSEMBLE_FILE)
    with open(path, 'w') as f:
        json.dump(tuned, f, indent=4)
    print(f'wrote {path}')
    return tuned


def save_release_thresholds(run_dir, run_args, split_info):
    """
    Called by the training loop after every fold: once the last fold of a run on release splits has
    its validation predictions, the ensemble's thresholds are tuned and saved, so that prediction
    finds them in the run directory. Returns them, or None when there is nothing to write yet.

    Release splits (scripts/release_splits.py) hold no test data, every fold's test partition repeats
    its dev one. Runs on other splits are left alone: their dev partitions overlap, so pooling them is
    not out-of-fold, and their folds are evaluated one by one (threshold_metrics.py).
    """
    if not all('dev' in fold and fold['dev'] == fold['test'] for fold in split_info):
        return None
    done = [fold for fold in range(len(split_info))
            if os.path.exists(os.path.join(run_dir, f'fold_{fold}', f'val_preds_fold_{fold}_stitched.json'))]
    if len(done) < len(split_info):
        print(f'Release run: the ensemble thresholds are written once every fold has validation predictions '
              f'({len(done)} of {len(split_info)} so far).')
        return None
    tuned = save_thresholds(run_dir, run_args, done)
    print_thresholds(tuned)
    return tuned


def load_thresholds(run_dir, folds=None, retune=False):
    """
    The thresholds training saved in <run_dir>/ensemble.json. They are tuned here instead when the
    file is missing (a run trained before training wrote it) or `retune` is set, and then written;
    and when other folds are used than the file is of, without touching the file.
    """
    path = os.path.join(run_dir, ENSEMBLE_FILE)
    saved = None
    if os.path.exists(path) and not retune:
        with open(path) as f:
            saved = json.load(f)
        if folds is None or saved['folds'] == folds:
            return saved
    with open(os.path.join(run_dir, 'metadata.json')) as f:
        run_args = json.load(f)['data']['args']
    if saved is not None:
        print(f'{path} is of folds {saved["folds"]}; tuning for folds {folds}, the file is left as it is')
        return tune_thresholds(run_dir, run_args, folds)
    return save_thresholds(run_dir, run_args, folds)


# ---------------------------------------------------------------------------------------------------
# Prediction


def read_proteins(fasta=None, info=None):
    """{protein id: sequence} of a FASTA file or an info file (chunked or not)."""
    if fasta is not None:
        from Bio import SeqIO
        records = [(record.id, str(record.seq).upper().rstrip('*')) for record in SeqIO.parse(fasta, 'fasta')]
        ids = [protein_id for protein_id, _ in records]
        if len(set(ids)) != len(ids):
            raise ValueError(f'{fasta} has repeated sequence ids')
        return dict(records)
    return whole_sequences(pd.read_json(info))


def chunk_table(proteins, residues, max_length, overlap):
    """
    One row per chunk holding a candidate residue, in the layout of a chunked info file. `positions`
    are the 0-based candidates within the chunk.
    """
    residues = set(residues)
    rows = []
    for protein_id, sequence in proteins.items():
        bounds = chunk_bounds(len(sequence), max_length, overlap)
        for i, (start, end) in enumerate(bounds):
            chunk = sequence[start:end]
            positions = [position for position, residue in enumerate(chunk) if residue in residues]
            if positions:
                rows.append({'id': protein_id if len(bounds) == 1 else f'{protein_id}_{i}', 'sequence': chunk,
                             'parent_id': protein_id, 'offset': start, 'positions': positions})
    return pd.DataFrame(rows, columns=['id', 'sequence', 'parent_id', 'offset', 'positions'])


def predict_chunks(ensemble, tokenizer, chunks, batch_size, device, progress=True):
    """
    Member logits of every chunk's candidates: a frame in the format stitch_chunk_predictions takes,
    whose `logits` hold one vector (a logit per member) per candidate.
    """
    # Longest first: similar lengths share a batch, and a batch that does not fit fails at once
    order = np.argsort(-chunks['sequence'].str.len().to_numpy(), kind='stable')
    records = []
    for start in tqdm(range(0, len(order), batch_size), disable=not progress, unit='batch'):
        rows = order[start:start + batch_size]
        batch = tokenizer([chunks['sequence'].iat[row] for row in rows], padding='longest', return_tensors='pt')
        input_ids, attention_mask = batch['input_ids'].to(device), batch['attention_mask'].to(device)
        if start == 0:
            ensemble.check_shared(input_ids, attention_mask)
        logits = ensemble.member_logits(input_ids, attention_mask).float().cpu().numpy()
        for i, row in enumerate(rows):
            positions = np.asarray(chunks['positions'].iat[row])
            # Token 0 is [CLS], so residue p is token p + 1
            records.append((list(logits[:, i, positions + 1].T), np.zeros(len(positions)), positions, int(row)))
    return pd.DataFrame.from_records(records, columns=['logits', 'labels', 'sequence_indices', 'df_index'])


def member_thresholds(residues, folds, tuned, per_residue=False):
    """
    The threshold of every member for every row, (rows, members): its own tuned one, of the row's
    residue when `per_residue` is set. `tuned` with a `threshold` only (--threshold) gives every
    member that one.
    """
    if 'fold_thresholds' not in tuned:
        return np.full((len(residues), len(folds)), float(tuned['threshold']))
    if per_residue:
        if 'fold_residue_thresholds' not in tuned:
            raise SystemExit('ensemble.json has no per-residue thresholds of the folds (not a joint run, tuned '
                             'without the info file, or by an older version: tune again)')
        return np.column_stack([pd.Series(residues).map(tuned['fold_residue_thresholds'][str(fold)]).to_numpy()
                                for fold in folds]).astype(float)
    return np.tile([float(tuned['fold_thresholds'][str(fold)]) for fold in folds], (len(residues), 1))


def prediction_table(stitched, proteins, folds, tuned, per_residue=False, members=False):
    """
    One row per candidate residue: mean probability over the members, the number of members that
    call it at their own thresholds, and the call, which is their majority.
    """
    ids = np.repeat(stitched['id'].to_numpy(), stitched['sequence_indices'].str.len())
    positions = np.concatenate([np.asarray(p, dtype=int) for p in stitched['sequence_indices']])
    probabilities = sigmoid(np.vstack([np.vstack(logits) for logits in stitched['logits']]).astype(float))
    table = pd.DataFrame({'id': ids, 'position': positions + 1,
                          'residue': [proteins[protein][position] for protein, position in zip(ids, positions)],
                          'probability': probabilities.mean(axis=1)})
    thresholds = member_thresholds(table['residue'].to_numpy(), folds, tuned, per_residue)
    table['votes'] = (probabilities >= thresholds).sum(axis=1)
    table['phosphosite'] = (2 * table['votes'].to_numpy() > len(folds)).astype(int)
    if members:
        for i, fold in enumerate(folds):
            table[f'probability_fold_{fold}'] = probabilities[:, i]
    return table


def predict(ensemble, tokenizer, proteins, residues, folds, tuned, cli, device):
    chunks = chunk_table(proteins, residues, cli.max_length, cli.overlap)
    print(f'{len(proteins)} proteins, {len(chunks)} chunks with a candidate residue ({"".join(residues)})')
    if chunks.empty:
        raise SystemExit('No candidate residue in the input.')
    predictions = predict_chunks(ensemble, tokenizer, chunks, cli.batch_size, device)
    stitched = stitch_chunk_predictions(predictions, chunks)
    table = prediction_table(stitched, proteins, folds, tuned, cli.per_residue_thresholds, cli.members)
    table.to_csv(cli.out, sep='\t', index=False, float_format='%.5f')
    print(f'wrote {cli.out}: {len(table)} candidates of {table["id"].nunique()} proteins, '
          f'{int(table["phosphosite"].sum())} called')


def verify(ensemble, tokenizer, args, folds, run_dir, n_chunks, batch_size, device):
    """
    Each member against its saved validation predictions on the first chunks of its dev partition,
    and the shared forward pass against separate ones.
    """
    from data_loading import load_prot_data
    from evaluate_checkpoints import MAX_LOGIT_DIFF
    from prot_dataset import FullProteinDataset

    info = load_prot_data(args.prot_info_path, residues=parse_residues(args.residues),
                          ignore_index=args.ignore_label, kinases=False)
    with open(args.dataset_path) as f:
        dataset = FullProteinDataset(info, json.load(f))

    failed = False
    seconds = {True: 0.0, False: 0.0}
    for member, fold in enumerate(folds):
        saved = pd.read_json(os.path.join(run_dir, f'fold_{fold}', f'val_preds_fold_{fold}.json')).head(n_chunks)
        dev = dataset.get_fold(fold)[1].data
        worst, worst_shared, n_positions = 0.0, 0.0, 0
        for start in range(0, len(saved), batch_size):
            rows = saved.iloc[start:start + batch_size]
            batch = tokenizer([dev.iloc[index]['sequence'] for index in rows['df_index']], padding='longest',
                              return_tensors='pt')
            input_ids, attention_mask = batch['input_ids'].to(device), batch['attention_mask'].to(device)
            logits = {}
            for shared in ([True, False] if ensemble.shared else [False]):
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                begin = time.perf_counter()
                logits[shared] = ensemble.member_logits(input_ids, attention_mask, shared=shared)
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                # The first batch pays for the warm-up of whichever pass runs first
                if start > 0 or member > 0:
                    seconds[shared] += time.perf_counter() - begin
            if ensemble.shared:
                worst_shared = max(worst_shared, float((logits[True] - logits[False]).abs().max()))
            own = logits[ensemble.shared][member].float().cpu().numpy()
            for i, row in enumerate(rows.itertuples()):
                positions = np.asarray(row.sequence_indices, dtype=int)
                worst = max(worst, float(np.abs(own[i, positions + 1] - np.asarray(row.logits)).max()))
                n_positions += len(positions)
        line = (f'fold {fold}: {len(saved)} dev chunks, {n_positions} positions, max |logit diff| vs saved '
                f'validation predictions {worst:.2e}')
        if ensemble.shared:
            line += f', shared vs separate passes {worst_shared:.2e}'
        if worst > MAX_LOGIT_DIFF or worst_shared > MAX_SHARED_DIFF:
            line += '  <-- MISMATCH'
            failed = True
        print(line)
    if ensemble.shared and seconds[True] > 0:
        print(f'forward time: shared trunk {seconds[True]:.2f} s, separate passes {seconds[False]:.2f} s '
              f'({seconds[False] / seconds[True]:.2f}x)')
    if failed:
        raise SystemExit('The ensemble does not reproduce the saved predictions; check --entry.')


def main():
    parser = argparse.ArgumentParser(description='Ensemble inference with the fold models of one run.')
    parser.add_argument('run_dir', help='Run directory with metadata.json and fold_N/ (best.ckpt, val predictions).')
    parser.add_argument('--entry', default=None,
                        help='Module that trained the run, e.g. ft_selective or lora_model. Needed for everything '
                             'but tuning the threshold.')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--fasta', help='Proteins to predict, as FASTA.')
    source.add_argument('--info', help='Proteins to predict, as an info file (id, sequence; chunked or not).')
    source.add_argument('--verify', action='store_true',
                        help='Compare the restored members with their saved validation predictions.')
    parser.add_argument('-o', '--out', default=None, help='Output table (tab-separated; .gz compresses).')
    parser.add_argument('--folds', default=None, help='Comma-separated folds (default: every finished fold).')
    parser.add_argument('--retune', action='store_true', help='Tune the threshold again even if ensemble.json exists.')
    parser.add_argument('--threshold', type=float, default=None, help='Use this threshold for every member instead of the tuned ones.')
    parser.add_argument('--per_residue_thresholds', action='store_true',
                        help='Joint runs: every member votes with its own threshold of the residue.')
    parser.add_argument('--members', action='store_true', help='Also write the probability of every member.')
    parser.add_argument('--no_shared_trunk', action='store_true', help='Run every member\'s full forward pass.')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--max_length', type=int, default=1022, help='Chunk length, as in chunk_proteins.py.')
    parser.add_argument('--overlap', type=int, default=256, help='Chunk overlap, as in chunk_proteins.py.')
    parser.add_argument('--verify_chunks', type=int, default=16, help='Dev chunks per fold compared by --verify.')
    parser.add_argument('--cpu', action='store_true')
    cli = parser.parse_args()

    run_dir = os.path.normpath(cli.run_dir)
    folds = [int(fold) for fold in cli.folds.split(',')] if cli.folds else None
    predicting = cli.fasta is not None or cli.info is not None
    if predicting and cli.out is None:
        parser.error('--fasta / --info need -o')
    if (predicting or cli.verify) and cli.entry is None:
        parser.error('--entry is needed to rebuild the models')

    if not (predicting or cli.verify):
        with open(os.path.join(run_dir, 'metadata.json')) as f:
            print_thresholds(save_thresholds(run_dir, json.load(f)['data']['args'], folds))
        return

    device = torch.device('cuda' if torch.cuda.is_available() and not cli.cpu else 'cpu')
    ensemble, tokenizer, args, folds = load_ensemble(run_dir, cli.entry, folds, device, not cli.no_shared_trunk)
    if cli.verify:
        verify(ensemble, tokenizer, args, folds, run_dir, cli.verify_chunks, cli.batch_size, device)
        return

    if cli.threshold is not None:
        tuned = {'threshold': cli.threshold}
    else:
        tuned = load_thresholds(run_dir, folds, cli.retune)
        print_thresholds(tuned)
    predict(ensemble, tokenizer, read_proteins(cli.fasta, cli.info), parse_residues(args.residues), folds, tuned,
            cli, device)


if __name__ == '__main__':
    main()

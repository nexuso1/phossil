"""Rescores the MuSiteDeep and DeepPSP predictions per residue, on whole proteins.

Both tools were run on the chunked test FASTAs. This parses their raw per-site output, stitches it
back onto whole proteins with the same centre-distance rule as stitch_chunk_predictions, and scores
S, T and Y apart, so the numbers line up with the 'stitched_test_*' metrics of a phossil run.

S and T come from the tool's dedicated S and T models where it has any predictions of them, scored on
the test folds of splits_S / splits_T like our own S and T runs; otherwise from its joint ST model,
which reports S and T together and is split apart here.

    cd scripts && python external_per_residue_metrics.py --dataset dbptm
"""
import argparse
import json
import os

import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)

# (label to report, splits files the test fold may come from in order of preference, residues to score)
SUBSETS = [('S', ['S', 'ST'], {'S'}), ('T', ['T', 'ST'], {'T'}), ('Y', ['Y'], {'Y'}),
           ('ST', ['ST'], {'S', 'T'})]

DATASETS = {
    'dbptm': {'info': '../data/dbptm/dbptm_info_chunked.json', 'splits': '../data/dbptm',
              'musitedeep': '../data/musite/dbptm', 'deeppsp': '../data/dpsp_results/dbptm'},
    'phos': {'info': '../data/phosphosite_sequences/phosphosite_df_chunked.json', 'splits': '../data/phos',
             'musitedeep': '../data/musite/phos', 'deeppsp': '../data/dpsp_results/phos'},
}

# MuSiteDeep writes one quoted record per line, DeepPSP a FASTA-like block per protein
PREDICTION_FILES = {
    'musitedeep': 'splits_{split}_chunked_max_fold{fold}_test_result_custom.txt',
    'deeppsp': 'splits_{split}_chunked_max_fold{fold}_test_result',
}


def parse_predictions(path):
    """Yields (chunk_id, 1-based position, residue, probability) for either tool's format."""
    current = None
    with open(path) as handle:
        for line in handle:
            line = line.rstrip('\n')
            if not line.strip():
                continue
            if line.startswith('>'):
                current = line[1:].strip()
                continue
            parts = line.split('\t')
            if len(parts) == 4:
                yield parts[0].strip('"').lstrip('>'), int(parts[1]), parts[2].strip('"'), float(parts[3])
            elif len(parts) == 3 and current is not None:
                yield current, int(parts[0]), parts[1].strip('"'), float(parts[2])


def score(info, splits_dir, split, fold, path, residues):
    """Metrics for one tool, one fold, one residue set, counting each protein position once."""
    test = info.loc[json.load(open(f'{splits_dir}/splits_{split}_chunked_max.json'))[fold]['test']]
    return score_chunks(test, path, residues)


def score_chunks(test, path, residues, strict=False):
    """Score an explicit test partition. Repeated CV requires every listed candidate."""
    chunks, truth = {}, {}
    remaining = set()
    for chunk in test.itertuples():
        offset = int(chunk.offset)
        chunks[chunk.id] = (chunk.parent_id, offset, (len(chunk.sequence) - 1) / 2)
        if strict:
            remaining.update((chunk.id, pos, aa) for pos, aa in enumerate(chunk.sequence, 1)
                             if aa in residues)
        for site in chunk.sites:
            i = int(site) - 1
            if chunk.sequence[i] in residues:
                truth.setdefault(chunk.parent_id, set()).add(i + offset)

    best = {}
    for chunk_id, position, residue, probability in parse_predictions(path):
        if strict:
            key = (chunk_id, position, residue)
            if key not in remaining or not 0 <= probability <= 1:
                raise ValueError(f'{path}: duplicate, unexpected or invalid prediction at {key}')
            remaining.remove(key)
        if residue not in residues or chunk_id not in chunks:
            continue
        parent, offset, centre = chunks[chunk_id]
        i = position - 1
        distance = abs(i - centre)
        key = (parent, i + offset)
        if key in best and best[key][0] <= distance:
            continue
        best[key] = (distance, probability)

    if remaining:
        raise ValueError(f'{path}: missing predictions for {len(remaining)} candidate positions')
    y_true = [1 if position in truth.get(parent, ()) else 0 for parent, position in best]
    y_score = [probability for _, probability in best.values()]
    y_pred = [1 if s >= 0.5 else 0 for s in y_score]
    return {
        'n': len(y_true), 'n_pos': sum(y_true),
        'auroc': roc_auc_score(y_true, y_score), 'auprc': average_precision_score(y_true, y_score),
        'mcc': matthews_corrcoef(y_true, y_pred), 'f1': f1_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred), 'recall': recall_score(y_true, y_pred),
    }


def collect(dataset, verbose=True):
    """Per-fold metrics for every tool, residue set and fold that has a predictions file."""
    paths = DATASETS[dataset]
    info = pd.read_json(paths['info']).dropna()
    rows = []
    for tool, pattern in PREDICTION_FILES.items():
        for label, splits, residues in SUBSETS:
            # one model per subset: a fold the preferred model lacks is left out, not filled in
            # from the joint model
            split = next((split for split in splits
                          if any(os.path.exists(os.path.join(paths[tool], pattern.format(split=split, fold=fold)))
                                 for fold in range(5))), None)
            if split is None:
                continue
            for fold in range(5):
                path = os.path.join(paths[tool], pattern.format(split=split, fold=fold))
                if not os.path.exists(path):
                    continue
                rows.append({'tool': tool, 'residue': label, 'model': split, 'fold': fold,
                             **score(info, paths['splits'], split, fold, path, residues)})
                if verbose:
                    print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def default_cache(dataset):
    return f'../data/external_per_residue_metrics_{dataset}.csv'


def load(dataset, refresh=False):
    """Cached per-fold metrics; rescoring takes a couple of minutes, so it is only done once."""
    cache = default_cache(dataset)
    if not refresh and os.path.exists(cache):
        return pd.read_csv(cache)
    frame = collect(dataset, verbose=False)
    frame.to_csv(cache, index=False)
    return frame


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='dbptm', choices=sorted(DATASETS))
    parser.add_argument('-o', '--out', default=None)
    args = parser.parse_args()

    out = args.out or default_cache(args.dataset)
    frame = collect(args.dataset)
    frame.to_csv(out, index=False)
    metrics = ['n', 'n_pos', 'auroc', 'auprc', 'mcc', 'f1', 'precision', 'recall']
    print()
    print(frame.groupby(['tool', 'residue'])[metrics].mean().to_string())
    print(f'\nper-fold values written to {out}')

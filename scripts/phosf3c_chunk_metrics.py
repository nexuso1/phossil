"""Rescores PhosF3C on the positions of the dbPTM test chunks only.

PhosF3C was run on reassembled whole proteins (see phosf3c_dataset.py), so its own metrics also
count the positions of the chunks that the residue-set filter of dataset_creation.py drops from the
splits. The other rows of the comparison are scored on the listed chunks only, each position of the
protein once. This keeps the PhosF3C predictions at exactly those positions -- the candidate residues
of every test chunk the splits file lists, shifted by the chunk offset and deduplicated where chunks
overlap -- and writes the metrics into each fold's '<name>_test_metrics.json' under "chunk_metrics",
next to PhosF3C's own "metrics", which are left untouched.

Labels come from the listed chunks, not from PhosF3C's records. The info file has ids that occur in
more than one row with different sites, and phosf3c_dataset.py merges such rows by 'parent_id' --
including rows the splits do not list -- so PhosF3C may label as a site a position that is negative
in the chunk our models were scored on. Such positions are counted and reported.

Every fold is first scored on all of its predictions as well, which has to reproduce PhosF3C's own
metrics; that checks the metric definitions and that the files belong together.

    cd scripts && python phosf3c_chunk_metrics.py
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

THRESHOLD = 0.5
# '<stage>_<splits name>_fold<N>_test_preds.json', e.g. conformer_splits_S_chunked_max_fold0_test_preds.json
PREDS_PATTERN = re.compile(r'^[^_]+_(?P<splits>splits_(?P<residues>[STY]+)_.+)_fold(?P<fold>\d+)_test_preds\.json$')


def compute_metrics(y_true, y_score):
    """The metrics PhosF3C reports, plus AUPRC, under PhosF3C's key names."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    y_pred = y_score >= THRESHOLD
    tp = int(np.sum(y_pred & (y_true == 1)))
    fp = int(np.sum(y_pred & (y_true == 0)))
    tn = int(np.sum(~y_pred & (y_true == 0)))
    fn = int(np.sum(~y_pred & (y_true == 1)))

    def ratio(a, b):
        return a / b if b else 0.0

    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    mcc = ratio(tp * tn - fp * fn, np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    metrics = {
        'Threshold': THRESHOLD,
        'Accuracy': ratio(tp + tn, len(y_true)),
        'AUC': roc_auc_score(y_true, y_score),
        'AUPRC': average_precision_score(y_true, y_score),
        'MCC': mcc,
        'Precision': precision,
        'Recall': recall,
        'F1 Score': ratio(2 * precision * recall, precision + recall),
        'Positive Accuracy': recall,
        'Negative Accuracy': ratio(tn, tn + fp),
    }
    metrics = {key: round(float(value), 4) for key, value in metrics.items()}
    metrics.update({'TP': tp, 'FP': fp, 'TN': tn, 'FN': fn})
    return metrics


def chunk_positions(info, splits_dir, splits_name, fold, residues):
    """{(parent_id, 0-based whole-protein position): label} over the listed test chunks."""
    splits = json.load(open(os.path.join(splits_dir, f'{splits_name}.json')))
    positions = {}
    for chunk in info.loc[splits[fold]['test']].itertuples():
        offset = int(chunk.offset)
        sites = {int(site) - 1 for site in chunk.sites}
        for i, residue in enumerate(chunk.sequence):
            if residue in residues:
                key = (chunk.parent_id, i + offset)
                # overlapping chunks keep a site in each of them, so either chunk gives the label
                positions[key] = max(positions.get(key, 0), int(i in sites))
    return positions


def check_full(preds, stored, path):
    """Scoring every prediction has to give back PhosF3C's own metrics."""
    full = compute_metrics([p['label'] for p in preds], [p['output'] for p in preds])
    mismatched = [key for key, value in stored.items()
                  if key in full and abs(full[key] - value) > (0 if key in ('TP', 'FP', 'TN', 'FN') else 1e-3)]
    if mismatched:
        raise ValueError(f'{path}: recomputed metrics differ from PhosF3C\'s in {mismatched}: '
                         f'{ {k: (stored[k], full[k]) for k in mismatched} }')


def rescore(preds_path, info, splits_dir, dry_run=False):
    match = PREDS_PATTERN.match(os.path.basename(preds_path))
    if match is None:
        print(f'skipping {os.path.basename(preds_path)}: unexpected file name')
        return None
    metrics_path = preds_path.replace('_test_preds.json', '_test_metrics.json')
    if not os.path.exists(metrics_path):
        print(f'skipping {os.path.basename(preds_path)}: no {os.path.basename(metrics_path)}')
        return None

    preds = json.load(open(preds_path))
    data = json.load(open(metrics_path))
    check_full(preds, data['metrics'], metrics_path)

    by_position = {(p['id'], p['position']): p for p in preds}
    if len(by_position) != len(preds):
        raise ValueError(f'{preds_path} scores some positions more than once; were the predictions '
                         f'made on chunks rather than reassembled proteins?')

    wanted = chunk_positions(info, splits_dir, match['splits'], int(match['fold']), set(match['residues']))
    missing = [key for key in wanted if key not in by_position]
    if missing:
        raise ValueError(f'{preds_path} has no prediction for {len(missing)} chunk positions, e.g. {missing[:3]}')
    # PhosF3C's labels are a union over every row of the protein, so they can only add sites
    lost = [key for key, label in wanted.items() if label and not by_position[key]['label']]
    if lost:
        raise ValueError(f'{preds_path} labels {len(lost)} sites of the listed chunks as negatives, e.g. {lost[:3]}')
    relabelled = sum(1 for key, label in wanted.items() if by_position[key]['label'] != label)

    metrics = compute_metrics(list(wanted.values()), [by_position[key]['output'] for key in wanted])
    data['chunk_metrics'] = metrics
    if not dry_run:
        with open(metrics_path, 'w') as handle:
            json.dump(data, handle, indent=4)
    print(f'{os.path.basename(metrics_path)}: {len(wanted)}/{len(preds)} positions kept, '
          f'{relabelled} relabelled negative, '
          f'MCC {data["metrics"]["MCC"]} -> {metrics["MCC"]}, AUC {data["metrics"]["AUC"]} -> {metrics["AUC"]}, '
          f'AUPRC {metrics["AUPRC"]}')
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--result_dir', default='../data/phosf3c/result/dbptm/conformer')
    parser.add_argument('--prot_info', default='../data/dbptm/dbptm_info_chunked.json')
    parser.add_argument('--splits_dir', default='../data/dbptm',
                        help='directory holding the splits_<residues>_chunked_max.json files')
    parser.add_argument('--dry-run', action='store_true', help='compute and print, but write nothing')
    args = parser.parse_args()

    paths = sorted(glob.glob(os.path.join(args.result_dir, '*_test_preds.json')))
    if not paths:
        raise SystemExit(f'no *_test_preds.json files in {args.result_dir}')
    info = pd.read_json(args.prot_info)
    for path in paths:
        rescore(path, info, args.splits_dir, args.dry_run)

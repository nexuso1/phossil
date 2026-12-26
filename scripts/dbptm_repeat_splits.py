"""Repartition dbPTM v1 chunked max cohorts, keeping all selected rows."""
import argparse
import json
from pathlib import Path

import pandas as pd

from dataset_creation import compute_length_labels, get_kfold_splits, save_dataset, write_dataset_info


DATA = Path(__file__).resolve().parents[1] / 'data' / 'dbptm'
SEEDS = (43, 44)
SUFFIXES = {30: '_chunked_max', 50: '_chunked_50_max', 70: '_chunked_70_max'}


def check_partitions(rows, folds):
    """Each parent belongs to one partition per fold and is tested exactly once."""
    seen = set()
    for i, fold in enumerate(folds):
        train, dev, test = (set(rows.loc[fold[key], 'parent_id']) for key in ('train', 'dev', 'test'))
        if train & dev or train & test or dev & test or seen & test:
            raise ValueError(f'Fold {i} has overlapping partitions or repeated test proteins')
        indices = fold['train'] + fold['dev'] + fold['test']
        if len(indices) != len(rows) or set(indices) != set(rows.index):
            raise ValueError(f'Fold {i} does not partition the original chunks')
        seen.update(test)
    if seen != set(rows.parent_id):
        raise ValueError('Some proteins are missing from the test folds')


def generate_repeats(info, identity):
    base = SUFFIXES[identity]
    repeats = {seed: {} for seed in SEEDS}
    for residues in ('S', 'T', 'Y', 'ST', 'STY'):
        source = DATA / f'splits_{residues}{base}.json'
        original = json.loads(source.read_text())
        # Preserve both the dataframe labels and their order for StratifiedKFold.
        rows = compute_length_labels(info.loc[original[0]['total']].copy())
        if get_kfold_splits(rows, seed=42) != original:
            raise ValueError(f'Cannot reproduce {source.name} at seed 42. Check the info file and splitter.')
        for seed in SEEDS:
            folds = get_kfold_splits(rows, seed=seed)
            check_partitions(rows, folds)
            repeats[seed][residues] = folds
        print(f'{identity}% {residues}: {rows.parent_id.nunique()} proteins, {len(rows)} chunks')

    for seed, splits in repeats.items():
        suffix = f'{base}_split{seed}'
        save_dataset(splits, DATA, suffix)
        write_dataset_info(splits, DATA, suffix)
        print(f'Wrote five-fold splits and dataset summary for {suffix} in {DATA}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--identity', type=int, nargs='+', choices=SUFFIXES, default=[30],
                        help='One or more sequence identity percentages (default: 30)')
    args = parser.parse_args()
    info = pd.read_json(DATA / 'dbptm_info_chunked.json')
    for identity in args.identity:
        generate_repeats(info, identity)


if __name__ == '__main__':
    main()

"""Release splits: the cross-validation splits of a dataset with their test partitions given up.

A release model should train on as much data as the validated settings allow, and those settings
need a dev partition: best.ckpt and early stopping follow val_mcc, and the decision threshold is
tuned on the validation predictions. So the release keeps five folds, each built from the
corresponding fold of the cross-validation splits file:

    train = CV train + CV dev      (80 % of the proteins instead of 64 %)
    dev   = CV test                (20 %, the five dev partitions partition the dataset)
    test  = dev                    (a copy, see below)

The proteins, the cluster representatives and the folds are therefore those of the
cross-validation runs, every protein is the dev protein of exactly one model and a training
protein of the other four, and the five models are meant to be used together (mean probability).

The training loop needs a test partition (FullProteinDataset.get_fold) and reports metrics on it.
There is no held-out data left, so `test` repeats `dev`: the test_* metrics and predictions of a
release run are its validation ones under another name, biased by the checkpoint and threshold
selection, and no estimate of anything. Quote the cross-validation run of the same splits instead.
Nor can a release model be evaluated on any protein of its dataset.

    cd scripts
    python release_splits.py                      # v1 and v2 at 50 %, every residue set
    python release_splits.py --targets dbptm_v2:chunked_50_sc --residues S T Y
    python release_splits.py --dry_run            # report only, write nothing

A target is <data folder>:<variant>; the source is ../data/<folder>/splits_<res>_<variant>.json and
the output splits_<res>_<variant>_release.json next to it, indexing the same info file
(<folder>/dbptm_info_chunked.json, --info_name). The name does not end in "_max.json" or
"_sc.json", so the analysis scripts that select runs by those suffixes leave release runs out.
Train on it as on any splits file:

    ./batch_training.sh --dataset dbptm_v2 --splits_suffix _chunked_50_sc_release ...

A summary of every file written goes to <folder>/release_splits_<variant>.csv.
"""
import argparse
import json
import os

import pandas as pd

DEFAULT_TARGETS = ['dbptm:chunked_50_max', 'dbptm_v2:chunked_50_sc']
DEFAULT_RESIDUES = ['S', 'T', 'Y', 'ST', 'STY']


def load_info(path):
    info = pd.read_json(path)
    if 'parent_id' not in info:
        # Unchunked info files: every protein is its own single chunk
        info['parent_id'] = info['id']
        info['offset'] = 0
    return info


def release_folds(cv_splits):
    """
    The release folds of a cross-validation splits file, after checking that the file is what the
    construction assumes: disjoint train / dev / test in every fold, covering `total`, and test
    partitions that partition `total`.
    """
    total = set(cv_splits[0]['total'])
    seen_test = set()
    folds = []
    for i, fold in enumerate(cv_splits):
        missing = {'train', 'dev', 'test', 'total'} - set(fold)
        if missing:
            raise ValueError(f'fold {i} has no {sorted(missing)} partition')
        train, dev, test = set(fold['train']), set(fold['dev']), set(fold['test'])
        if set(fold['total']) != total:
            raise ValueError(f'fold {i}: `total` differs from fold 0')
        if len(train) + len(dev) + len(test) != len(total) or (train | dev | test) != total:
            raise ValueError(f'fold {i}: train, dev and test do not partition `total`')
        if seen_test & test:
            raise ValueError(f'fold {i}: test partition overlaps an earlier fold')
        seen_test |= test

        folds.append({'train': list(fold['train']) + list(fold['dev']),
                      'dev': list(fold['test']),
                      'test': list(fold['test']),
                      'total': list(fold['total'])})
    if seen_test != total:
        raise ValueError('the test partitions do not cover `total`')
    return folds


def count_sites(rows: pd.DataFrame, residues):
    """
    Distinct sites of the residue set in whole-protein positions (a site in the overlap of two
    chunks is one site).
    """
    sites = set()
    for parent, offset, chunk_sites, sequence in zip(rows['parent_id'], rows['offset'], rows['sites'],
                                                     rows['sequence']):
        sites.update((parent, offset + site) for site in chunk_sites if sequence[site - 1] in residues)
    return len(sites)


def summarize(folds, cv_splits, info, residues, source):
    """
    One row per fold, after checking the release folds against the info file: no protein on both
    sides of a train / dev split, every protein in the dev partition of exactly one fold.
    """
    missing = set(folds[0]['total']) - set(info.index)
    if missing:
        raise ValueError(f'{source}: {len(missing)} index labels are not in the info file')

    parents = info['parent_id']
    dev_count = pd.Series(0, index=parents.loc[folds[0]['total']].unique())
    rows = []
    for i, (fold, cv_fold) in enumerate(zip(folds, cv_splits)):
        train_parents = set(parents.loc[fold['train']])
        dev_parents = set(parents.loc[fold['dev']])
        if train_parents & dev_parents:
            raise ValueError(f'{source}, fold {i}: {len(train_parents & dev_parents)} proteins in train and dev')
        dev_count.loc[list(dev_parents)] += 1

        train, dev = info.loc[fold['train']], info.loc[fold['dev']]
        rows.append({'residues': residues, 'fold': i,
                     'train_proteins': len(train_parents), 'dev_proteins': len(dev_parents),
                     'train_chunks': len(train), 'dev_chunks': len(dev),
                     'train_sites': count_sites(train, residues), 'dev_sites': count_sites(dev, residues),
                     'cv_train_proteins': parents.loc[cv_fold['train']].nunique(),
                     'cv_train_sites': count_sites(info.loc[cv_fold['train']], residues)})
    if not (dev_count == 1).all():
        raise ValueError(f'{source}: {(dev_count != 1).sum()} proteins are not in exactly one dev partition')
    return rows


def main(args):
    for target in args.targets:
        folder, variant = target.split(':')
        data_dir = os.path.join(args.data_dir, folder)
        info = load_info(os.path.join(data_dir, args.info_name))

        summary = []
        for residues in args.residues:
            source = os.path.join(data_dir, f'splits_{residues}_{variant}.json')
            with open(source) as f:
                cv_splits = json.load(f)
            folds = release_folds(cv_splits)
            summary += summarize(folds, cv_splits, info, residues, source)

            out = os.path.join(data_dir, f'splits_{residues}_{variant}_release.json')
            if not args.dry_run:
                with open(out, 'w') as f:
                    json.dump(folds, f, indent='\t')
            print(f'{"would write" if args.dry_run else "wrote"} {out}')

        summary = pd.DataFrame(summary)
        summary['train_sites_gain'] = (summary['train_sites'] / summary['cv_train_sites']).round(3)
        print(summary.to_string(index=False))
        if not args.dry_run:
            summary.to_csv(os.path.join(data_dir, f'release_splits_{variant}.csv'), index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--targets', nargs='+', default=DEFAULT_TARGETS,
                        help='<data folder>:<variant> pairs, e.g. dbptm_v2:chunked_50_sc')
    parser.add_argument('--residues', nargs='+', default=DEFAULT_RESIDUES, help='Residue sets to build')
    parser.add_argument('--data_dir', default='../data', help='Folder holding the dataset folders')
    parser.add_argument('--info_name', default='dbptm_info_chunked.json',
                        help='Info file the splits index, inside each data folder')
    parser.add_argument('--dry_run', action='store_true', help='Check and report, write nothing')
    main(parser.parse_args())

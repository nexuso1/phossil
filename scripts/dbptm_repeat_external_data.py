"""Export the two dbPTM repeat splits for DeepPSP, MuSiteDeep and PhosF3C."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

from dbptm_repeat_splits import DATA, SEEDS, check_partitions
from fold_to_fasta import add_hashes
from phosf3c_dataset import build_records, write_configs, write_partition


ROOT = DATA.parents[1]
PHOS_DIR = ROOT / 'data' / 'phosf3c' / 'dbptm'
PHOS_WORK = ROOT / 'model' / 'new_logs' / 'external' / 'phosf3c'


def chunk_fastas(rows, residues):
    """Render each chunk once, with and without the selected residue markers."""
    records = {}
    if not rows.id.is_unique:
        raise ValueError('Duplicate chunk IDs in the selected rows')
    for row in rows.itertuples():
        sites = {int(site) - 1 for site in row.sites}
        marked = add_hashes(row.sequence, sites, residues)
        if '#' not in marked:
            raise ValueError(f'{row.id} has no {residues} positives')
        records[row.Index] = tuple(SeqRecord(Seq(seq), id=row.id, description='').format('fasta')
                                   for seq in (row.sequence, marked))
    return records


def export_fold(name, fold, residues, chunks, proteins, parents):
    chunk_dir = DATA / 'fastas' / name
    whole_dir = PHOS_DIR / name
    for folder in (chunk_dir, whole_dir):
        folder.mkdir(parents=True, exist_ok=True)

    # All three predictors hold validation data out internally, as in the original runs.
    paths = {}
    summary = []
    for part, indices in [('train', fold['train'] + fold['dev']), ('test', fold['test'])]:
        for variant, suffix in enumerate(('', '###')):
            with (chunk_dir / f'{part}{suffix}.fasta').open('w') as stream:
                stream.writelines(chunks[i][variant] for i in indices)

        keys = list(dict.fromkeys(parents[i] for i in indices))
        path = whole_dir / f'{part}.fasta'
        totals = write_partition(path, keys, proteins, set(residues), width=60, allow_duplicate_ids=False)
        paths[part] = os.path.relpath(path, PHOS_WORK)
        summary.append(dict(run=name, partition=part, chunks=len(indices), **totals))

    dev_fraction = len({parents[i] for i in fold['dev']}) / summary[0]['proteins']
    settings = SimpleNamespace(device='cuda:0', window_size=15, num_epoch=10, batch=64)
    write_configs(whole_dir, name, paths, residues, dev_fraction, settings)
    return summary


def main():
    info = pd.read_json(DATA / 'dbptm_info_chunked.json')
    splits = {}
    selected = set()
    for residues in ('S', 'T', 'Y', 'ST', 'STY'):
        source = DATA / f'splits_{residues}_chunked_max.json'
        total = json.loads(source.read_text())[0]['total']
        rows = info.loc[total]
        selected.update(rows.parent_id)
        for seed in SEEDS:
            name = f'{source.stem}_split{seed}'
            folds = json.loads((DATA / f'{name}.json').read_text())
            if len(folds) != 5 or any(fold['total'] != total for fold in folds):
                raise ValueError(f'{name} does not match the original cohort')
            check_partitions(rows, folds)
            splits[residues, name] = folds

    # Reassemble from all chunks of each included protein, including unlisted flanks.
    proteins, parents = build_records(info[info.parent_id.isin(selected)], unchunk=True)
    summary = []
    for (residues, name), folds in splits.items():
        chunks = chunk_fastas(info.loc[folds[0]['total']], residues)
        for i, fold in enumerate(folds):
            summary.extend(export_fold(f'{name}_fold{i}', fold, residues, chunks, proteins, parents))
        print(f'{name}: exported {len(folds)} folds', flush=True)

    pd.DataFrame(summary).to_csv(DATA / 'dataset_info_external_repeats.csv', index=False)


if __name__ == '__main__':
    main()

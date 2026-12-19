# Times CPU prediction of model bundles, per mode and protein length.
#
#   python server/benchmark.py bundles/finetuning bundles/lora --threads 8 -o benchmark.csv
#
# Each measurement is Family.predict on one random protein, i.e. what a job of the server costs
# (tokenising and stitching included, queueing not). The time depends on the architecture only, so a
# synthetic bundle (export_bundle.py --synthetic) measures the same as trained models would.
# Proteins above 1022 residues are chunked with a 256-residue overlap, so they cost about one
# 1022-residue chunk per 766 residues.

import argparse
import time

import numpy as np
import pandas as pd
import torch

from predictor import MODES, Family

# Amino acid frequencies of UniProt, roughly; the time does not depend on the composition
ALPHABET = 'ACDEFGHIKLMNPQRSTVWY'
FREQUENCIES = np.array([8.3, 1.4, 5.5, 6.8, 3.9, 7.1, 2.3, 5.9, 5.8, 9.7, 2.4, 4.1, 4.7, 3.9, 5.5, 6.6, 5.3, 6.9,
                        1.1, 2.9])


def random_protein(length, rng):
    return ''.join(rng.choice(list(ALPHABET), size=length, p=FREQUENCIES / FREQUENCIES.sum()))


def main():
    parser = argparse.ArgumentParser(description='Time CPU prediction of model bundles.')
    parser.add_argument('bundles', nargs='+', help='Bundle directories.')
    parser.add_argument('--lengths', type=int, nargs='+', default=[200, 500, 1022])
    parser.add_argument('--modes', nargs='+', default=list(MODES), choices=list(MODES))
    parser.add_argument('--threads', type=int, nargs='+', default=[None],
                        help='torch thread counts to time (default: torch\'s own choice).')
    parser.add_argument('--repeats', type=int, default=2, help='Runs per measurement; the fastest is kept.')
    parser.add_argument('--no_shared_trunk', action='store_true', help='Also time without the shared trunk.')
    parser.add_argument('-o', '--out', default=None, help='CSV of the measurements.')
    cli = parser.parse_args()

    rng = np.random.default_rng(0)
    proteins = {length: random_protein(length, rng) for length in cli.lengths}
    rows = []
    for path in cli.bundles:
        for share_trunk in ([True, False] if cli.no_shared_trunk else [True]):
            family = Family(path, share_trunk=share_trunk).load()
            if not share_trunk and not family.ensemble.first_layer:
                continue    # nothing to switch off
            for threads in cli.threads:
                if threads:
                    torch.set_num_threads(threads)
                family.predict({'warmup': proteins[min(proteins)]}, family.modes[0])
                for mode in cli.modes:
                    if mode not in family.modes:
                        continue
                    for length, sequence in proteins.items():
                        seconds = []
                        for _ in range(cli.repeats):
                            start = time.perf_counter()
                            family.predict({'protein': sequence}, mode)
                            seconds.append(time.perf_counter() - start)
                        rows.append({'family': family.name, 'entry': family.meta['entry'],
                                     'backbone': family.meta['args'].get('type'), 'shared_trunk': family.ensemble.shared,
                                     'threads': torch.get_num_threads(), 'mode': mode,
                                     'members': sum(len(family.members[r]) for r in MODES[mode]),
                                     'length': length, 'seconds': min(seconds),
                                     'residues_per_second': length / min(seconds)})
                        print('  '.join(f'{key}={value:.2f}' if isinstance(value, float) else f'{key}={value}'
                                        for key, value in rows[-1].items()), flush=True)
            del family

    table = pd.DataFrame(rows)
    if cli.out:
        table.to_csv(cli.out, index=False, float_format='%.3f')
    wide = table.pivot_table(index=['family', 'shared_trunk', 'threads', 'mode', 'members'], columns='length',
                             values='seconds', sort=False)
    print('\nseconds per protein, by length')
    print(wide.round(1).to_string())


if __name__ == '__main__':
    main()

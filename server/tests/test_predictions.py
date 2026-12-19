# The server's predictions against those of model/ensemble_predict.py, on the tiny runs in new_logs/
# and the bundles exported from them (bundles/; see train_runs.sh). For both families and every mode,
# with and without per-residue thresholds: the same rows, residues, models, votes and calls (the vote
# is also recomputed here from the member probabilities), and the same
# mean and member probabilities up to the 5 decimals of the reference table. The input has a short,
# a 700-residue, a 1023-residue (two chunks) and a 2500-residue protein and one without S/T/Y.
#
#   cd server/tests && ../../venv/bin/python test_predictions.py
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
from benchmark import random_protein  # noqa: E402
from predictor import MODES, Family  # noqa: E402

rng = np.random.default_rng(1)
proteins = {'short': random_protein(120, rng), 'long': random_protein(2500, rng), 'mid': random_protein(700, rng),
            'noSTY': 'MAAGLLKKAAGG', 'edge': random_protein(1023, rng)}
with open('test.fasta', 'w') as f:
    for protein, sequence in proteins.items():
        f.write(f'>{protein} description\n{sequence}\n')

for name, entry in [('ft', 'ft_selective'), ('lora', 'lora_model')]:
    family = Family(f'bundles/{name}', token_budget=3000).load()
    reference = {}
    for residues in ['S', 'T', 'Y', 'ST', 'STY']:
        for per_residue in ([False, True] if len(residues) > 1 else [False]):
            out = f'ref_{name}_{residues}_{int(per_residue)}.tsv'
            subprocess.run([sys.executable, '../../model/ensemble_predict.py', f'new_logs/{name}_{residues}',
                            '--entry', entry, '--fasta', 'test.fasta', '-o', out, '--members', '--cpu']
                           + (['--per_residue_thresholds'] if per_residue else []), check=True, capture_output=True)
            reference[residues, per_residue] = pd.read_csv(out, sep='\t')
    for mode, runs in MODES.items():
        for per_residue in [False, True]:
            table = family.predict(proteins, mode, per_residue_thresholds=per_residue, members=True)
            expected = pd.concat([reference[residues, per_residue and len(residues) > 1].assign(model=residues)
                                  for residues in runs])
            merged = table.merge(expected, on=['id', 'position'], how='outer', suffixes=('', '_ref'), indicator=True)
            assert (merged['_merge'] == 'both').all(), merged['_merge'].value_counts()
            assert (merged['residue'] == merged['residue_ref']).all()
            assert (merged['model'] == merged['model_ref']).all()
            columns = ['probability'] + [column for column in table if column.startswith('probability_fold')]
            diff = max(float((merged[column] - merged[column + '_ref']).abs().max()) for column in columns)
            calls = int((merged['phosphosite'] != merged['phosphosite_ref']).sum())
            calls += int((merged['votes'] != merged['votes_ref']).sum())
            # The vote, recomputed here from the member probabilities and the thresholds in the bundle
            for residues in runs:
                tuned, rows = family.runs[residues]['thresholds'], table[table['model'] == residues]
                own = per_residue and len(residues) > 1
                votes = sum((rows[f'probability_fold_{fold}'].to_numpy()
                             >= (rows['residue'].map(tuned['fold_residue_thresholds'][str(fold)]).to_numpy() if own
                                 else tuned['fold_thresholds'][str(fold)])).astype(int)
                            for fold in family.runs[residues]['folds'])
                assert (votes == rows['votes'].to_numpy()).all()
                assert ((votes >= 3) == (rows['phosphosite'].to_numpy() == 1)).all()
            in_order = list(dict.fromkeys(table['id'])) == [p for p in proteins if p in set(table['id'])]
            print(f'{name} {mode} per_residue={per_residue}: {len(table)} rows, max |probability diff| {diff:.1e}, '
                  f'{calls} calls differ, input order {in_order}')
            assert diff < 2e-5 and calls == 0 and in_order
print('OK')

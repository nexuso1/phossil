# The toy dataset of the server tests: 50 unchunked dbPTM v2 proteins of at most 250 residues with an
# S, a T and a Y site each (info.json), in release-style splits (splits.json: five folds, each fold's
# dev = test = a fifth of the proteins, train = the rest), so that training writes ensemble.json.
# Run from server/tests/.
import json

import numpy as np
import pandas as pd

info = pd.read_json('../../data/dbptm_v2/dbptm_info_chunked.json')


def usable(row):
    sequence = row['sequence']
    if len(sequence) > 250 or row['id'] != row['parent_id']:
        return False
    return {'S', 'T', 'Y'} <= {sequence[int(site) - 1] for site in row['sites']}


selected = info[info.apply(usable, axis=1)].head(50).reset_index(drop=True)
selected.to_json('info.json')
index = np.arange(len(selected))
splits = []
for fold in range(5):
    dev = index[fold::5].tolist()
    splits.append({'train': [i for i in index.tolist() if i not in dev], 'dev': dev, 'test': dev,
                   'total': index.tolist()})
with open('splits.json', 'w') as f:
    json.dump(splits, f)
print(f'{len(selected)} proteins')

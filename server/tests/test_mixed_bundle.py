# A bundle whose members do not all store the same tensors (e.g. runs that unfroze different layers):
# a member without a tensor the first member stores has to get the pretrained one, not the first
# member's. Makes such a bundle from bundles/ft by dropping one layer tensor from T fold 0, recomputes
# that member's self-test logits the plain way, and loads it.
#   cd server/tests && ../../venv/bin/python test_mixed_bundle.py
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from safetensors.torch import load_file, save_file  # noqa: E402

from bundle import build_model, member_path, read_bundle, selftest_logits  # noqa: E402
from predictor import Family  # noqa: E402

with tempfile.TemporaryDirectory() as folder:
    mixed = os.path.join(folder, 'ft')
    shutil.copytree(os.path.join(HERE, 'bundles', 'ft'), mixed)
    meta = read_bundle(mixed)
    tensors = load_file(member_path(mixed, 'T', 0))
    dropped = next(key for key in tensors if 'layer' in key and key.endswith('weight'))
    del tensors[dropped]
    save_file(tensors, member_path(mixed, 'T', 0))
    model, tokenizer = build_model(meta['entry'], meta['args'])
    state = {**{key: value.clone() for key, value in model.state_dict().items()}, **tensors}
    meta['selftest']['logits']['T']['0'] = selftest_logits(model, tokenizer, state)
    with open(os.path.join(mixed, 'bundle.json'), 'w') as f:
        json.dump(meta, f)
    Family(mixed).load()
    print(f'OK: loaded with {dropped} left pretrained in T fold 0')

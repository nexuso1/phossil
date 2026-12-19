# Model bundles: what the prediction server loads instead of training checkpoints.
#
# A bundle holds one model family (e.g. the finetuning release runs, or the LoRA ones) with all of its
# residue sets, S, T, Y, ST and STY, five fold models each:
#
#   <bundle>/bundle.json                   entry point, training arguments, thresholds, self-test
#   <bundle>/<residues>/fold_<N>.safetensors   the tensors of that member that are not the pretrained ones
#
# A member is stored as the tensors in which its checkpoint differs from the model its entry point
# builds before training. Everything training left frozen is the pretrained backbone, which the server
# gets from Hugging Face as training did, so a member of selective finetuning of 3 layers is ~240 MB
# and a rank-128 LoRA member ~130 MB, against a 2.6 GB checkpoint. The randomly initialised parts (the
# head, the adapters, the unused ESM2 pooler) always differ and so are always stored.
#
# The self-test is one short sequence with the logits every member gives for it, computed at export
# with the checkpoint loaded the plain way (load_state_dict, one forward pass). The server repeats it
# through its ensemble when it loads the bundle, so a bundle that does not restore the trained models
# (another backbone version, a damaged file) is refused instead of served.
#
# Written by export_bundle.py, read by predictor.py.

import importlib
import json
import os
import sys
from argparse import Namespace

import torch
from safetensors.torch import load_file, save_file

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'model')
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

BUNDLE_FILE = 'bundle.json'
FORMAT = 1
# The order residue sets are listed in everywhere
RESIDUE_SETS = ['S', 'T', 'Y', 'ST', 'STY']
# An arbitrary sequence with every amino acid and S, T and Y in several contexts
SELFTEST_SEQUENCE = ('MSDVAIVKEGWLHKRGEYIKTWRPRYFLLKNDGTFIGYKERPQDVDQREAPLNNFSVAQCQLMKTERPRPNTFIIRCLQWTTV'
                     'IERTFHVETPEEREEWTTAIQTVADGLKKQEEEEMDFRSGSPSDNSGAEEMEVSLAKPKHRVTMNEFEYLKLLGKGTFGKV')


def build_model(entry, args):
    """The untrained model of an entry point (ft_selective, lora_model, ...) and its tokenizer."""
    module = importlib.import_module(entry)
    model, tokenizer = module.create_model(Namespace(**args))
    return model.eval(), tokenizer


def member_path(bundle_dir, residues, fold):
    return os.path.join(bundle_dir, residues, f'fold_{fold}.safetensors')


def read_bundle(bundle_dir):
    with open(os.path.join(bundle_dir, BUNDLE_FILE)) as f:
        meta = json.load(f)
    if meta.get('format') != FORMAT:
        raise ValueError(f'{bundle_dir}: bundle format {meta.get("format")}, this code reads {FORMAT}')
    return meta


def load_member(bundle_dir, residues, fold):
    return load_file(member_path(bundle_dir, residues, fold))


def difference(state, untrained):
    """The tensors of a state dict that are not those of the untrained model."""
    if state.keys() != untrained.keys():
        missing = sorted(state.keys() ^ untrained.keys())
        raise ValueError(f'the state dict is not of this model, e.g. {missing[:3]} ({len(missing)} keys differ)')
    own = {}
    for key, value in state.items():
        if value.shape != untrained[key].shape:
            raise ValueError(f'{key} has shape {tuple(value.shape)}, the model {tuple(untrained[key].shape)}')
        if not torch.equal(value, untrained[key]):
            own[key] = value.contiguous()
    return own


@torch.no_grad()
def selftest_logits(model, tokenizer, state=None):
    """Logits of the self-test sequence, one per residue; with `state` loaded into the model first."""
    if state is not None:
        model.load_state_dict(state)
    batch = tokenizer([SELFTEST_SEQUENCE], return_tensors='pt')
    logits = model.eval()(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'])[0]
    return logits[0, 1:-1, 0].float().tolist()


def write_bundle(bundle_dir, name, entry, args, runs, members, selftest, extra=None):
    """
    `runs` is {residue set: its description}, `members` yields (residue set, fold, tensors) and
    `selftest` is filled while they are written, so only one member is in memory at a time.
    """
    os.makedirs(bundle_dir, exist_ok=True)
    size = 0
    for residues, fold, tensors in members:
        path = member_path(bundle_dir, residues, fold)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        save_file(tensors, path)
        size += os.path.getsize(path)
        print(f'  {residues} fold {fold}: {len(tensors)} tensors, {os.path.getsize(path) / 2**20:.0f} MiB')
    meta = {'format': FORMAT, 'name': name, 'entry': entry, 'args': args, 'runs': runs,
            'selftest': {'sequence': SELFTEST_SEQUENCE, 'logits': selftest}, **(extra or {})}
    with open(os.path.join(bundle_dir, BUNDLE_FILE), 'w') as f:
        json.dump(meta, f, indent=1)
    print(f'wrote {bundle_dir}: {sum(len(run["folds"]) for run in runs.values())} members, {size / 2**30:.2f} GiB')
    return meta

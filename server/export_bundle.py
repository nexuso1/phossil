# Packs the release runs of one model family into a bundle for the prediction server (bundle.py).
#
# From the directory the runs were trained from (model/ or scripts/), on the machine that holds the
# checkpoints:
#
#   python ../server/export_bundle.py --name finetuning --entry ft_selective -o ../bundles/finetuning \
#       new_logs/finetuning_drop_{S,T,Y,ST,STY}_2_650M_dbptm_v2_chunked_50_sc_release
#   python ../server/export_bundle.py --name lora --entry lora_model -o ../bundles/lora \
#       new_logs/lora_no_hpc_rank128_strength8_{S,T,Y,ST,STY}_2_650M_dbptm_v2_chunked_50_sc_release
#
# Each run directory needs metadata.json, fold_N/best.ckpt and ensemble.json (written by training on
# release splits; tuned here from the validation predictions when missing, see ensemble_predict.py).
# The residue set of a run is read from its arguments. Any subset of S, T, Y, ST, STY can be exported;
# the server offers the modes whose runs are there (S + T + Y, ST + Y, STY). No GPU is needed.
#
# --synthetic writes a bundle of made-up members instead: the pretrained backbone with noise added to
# the tensors the entry point would train, and thresholds of 0.5. Its predictions mean nothing. It has
# the size and the cost of the real thing, for timing (benchmark.py) and for developing against the
# server before the release runs exist:
#
#   python export_bundle.py --synthetic --name finetuning --entry ft_selective -o ../bundles/finetuning \
#       --args "--type 650M --indices=[-1,-2,-3]"
#   python export_bundle.py --synthetic --name lora --entry lora_model -o ../bundles/lora \
#       --args "--type 650M --lora_rank 128 --lora_alpha 90.5097"

import argparse
import datetime
import importlib
import json
import os
import shlex

import torch

import bundle
from bundle import RESIDUE_SETS, build_model, difference, selftest_logits, write_bundle

from data_loading import parse_residues  # noqa: E402 -- model/ is on the path once bundle is imported


def training_parser(entry):
    from training import parser
    module = importlib.import_module(entry)
    if hasattr(module, 'add_arguments'):
        module.add_arguments(parser)
    return parser


# Training arguments two runs of one family may differ in: data, optimisation and bookkeeping. Every
# other argument may shape the model (layers unfrozen, LoRA rank and scaling, backbone, ...), and the
# whole family is rebuilt from one set of them
DATA_ARGUMENTS = {'residues', 'dataset_path', 'prot_info_path', 'o', 'n', 'logdir', 'seed', 'fold', 'num_workers',
                  'batch_size', 'epochs', 'frozen_epochs', 'lr', 'frozen_lr', 'weight_decay', 'accum', 'patience',
                  'step_lr', 'fix_decay', 'modify_prob', 'mask_prob', 'rand_prob', 'sub_prob', 'debug', 'hpc',
                  'compile', 'grad_checkpointing', 'release', 'pos_weight', 'dropout', 'lora_dropout'}


def model_arguments(args):
    return {key: value for key, value in args.items() if key not in DATA_ARGUMENTS}


def run_arguments(run_dir, defaults):
    """Training arguments of a run and its metadata, as evaluate_checkpoints.load_run_args builds them."""
    with open(os.path.join(run_dir, 'metadata.json')) as f:
        data = json.load(f)['data']
    args = {**defaults, **data['args'], 'compile': False, 'grad_checkpointing': False}
    return args, data


def export_runs(cli):
    from ensemble_predict import load_thresholds, member_states
    from evaluate_checkpoints import folds_to_evaluate

    defaults = vars(training_parser(cli.entry).parse_args([]))
    folds = [int(fold) for fold in cli.folds.split(',')] if cli.folds else None

    described, sources, arguments = {}, {}, {}
    for run_dir in map(os.path.normpath, cli.runs):
        args, data = run_arguments(run_dir, defaults)
        residues = ''.join(sorted(parse_residues(args['residues'])))
        if residues not in RESIDUE_SETS:
            raise SystemExit(f'{run_dir} is of residues {residues}, expected one of {RESIDUE_SETS}')
        if residues in described:
            raise SystemExit(f'{run_dir} and {sources[residues][0]} are both of residues {residues}')
        run_folds = folds_to_evaluate(run_dir, data, folds)
        if not run_folds:
            raise SystemExit(f'No finished fold with a best.ckpt in {run_dir}.')
        thresholds = load_thresholds(run_dir, run_folds)
        if len(residues) > 1 and 'fold_residue_thresholds' not in thresholds:
            print(f'NOTE: {run_dir}/ensemble.json has no per-residue thresholds of the folds (tuned by an older '
                  f'version or without the info file); `python ensemble_predict.py {run_dir}` tunes it again')
        described[residues] = {'run': os.path.basename(run_dir), 'residues': list(residues), 'folds': run_folds,
                               'thresholds': thresholds, 'args': data['args']}
        sources[residues] = (run_dir, run_folds)
        arguments[residues] = args
    described = {residues: described[residues] for residues in RESIDUE_SETS if residues in described}
    first_args = arguments[next(iter(described))]
    for residues, args in arguments.items():
        mine, first = model_arguments(args), model_arguments(first_args)
        differing = sorted(key for key in mine.keys() | first.keys() if mine.get(key) != first.get(key))
        if differing:
            raise SystemExit(f'{sources[residues][0]} was trained with other model arguments than '
                             f'{sources[next(iter(described))][0]} ({", ".join(differing)}): not one family, '
                             f'export it as a bundle of its own')

    # One model for the whole family: its runs differ in data only (checked above; keys and shapes of
    # every checkpoint are checked below)
    model, tokenizer = build_model(cli.entry, first_args)
    untrained = {key: value.clone() for key, value in model.state_dict().items()}
    selftest = {}

    def members():
        for residues in described:
            run_dir, run_folds = sources[residues]
            checkpoints = [os.path.join(run_dir, f'fold_{fold}', 'best.ckpt') for fold in run_folds]
            for fold, state in zip(run_folds, member_states(checkpoints, untrained.keys())):
                tensors = difference(state, untrained)
                selftest.setdefault(residues, {})[str(fold)] = selftest_logits(model, tokenizer, state)
                yield residues, fold, tensors

    write_bundle(cli.out, cli.name, cli.entry, first_args, described, members(), selftest,
                 {'created': datetime.datetime.now().isoformat(timespec='seconds')})


def export_synthetic(cli):
    args = vars(training_parser(cli.entry).parse_args(shlex.split(cli.args)))
    torch.manual_seed(0)
    model, tokenizer = build_model(cli.entry, args)
    untrained = {key: value.clone() for key, value in model.state_dict().items()}
    trained = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trained:
        raise SystemExit(f'{cli.entry} builds a model without trainable parameters')
    folds = list(range(cli.n_folds))
    note = 'synthetic members (pretrained backbone plus noise): for timing and development only'
    described = {residues: {'run': f'synthetic_{residues}', 'residues': list(residues), 'folds': folds,
                            'thresholds': {'folds': folds, 'residues': list(residues), 'threshold': 0.5,
                                           'fold_thresholds': {str(fold): 0.5 for fold in folds},
                                           'fold_residue_thresholds': {
                                               str(fold): {residue: 0.5 for residue in residues} for fold in folds},
                                           'tuned_on': note}}
                 for residues in cli.residue_sets}
    selftest = {}

    def members():
        for residues in described:
            for fold in folds:
                tensors = {}
                for name in trained:
                    value = untrained[name]
                    scale = float(value.std()) if value.numel() > 1 else 1.0
                    tensors[name] = value + 0.05 * max(scale, 1e-2) * torch.randn_like(value)
                selftest.setdefault(residues, {})[str(fold)] = selftest_logits(model, tokenizer,
                                                                             {**untrained, **tensors})
                yield residues, fold, tensors

    write_bundle(cli.out, cli.name, cli.entry, args, described, members(), selftest,
                 {'synthetic': True, 'note': note,
                  'created': datetime.datetime.now().isoformat(timespec='seconds')})


def main():
    parser = argparse.ArgumentParser(description='Pack release runs into a bundle for the prediction server.')
    parser.add_argument('runs', nargs='*', help='Run directories of one family, one per residue set.')
    parser.add_argument('--name', required=True, help='Name of the family in the API, e.g. finetuning or lora.')
    parser.add_argument('--entry', required=True, help='Module that trained the runs: ft_selective, lora_model.')
    parser.add_argument('-o', '--out', required=True, help='Bundle directory to write.')
    parser.add_argument('--folds', default=None, help='Comma-separated folds (default: every finished fold).')
    parser.add_argument('--synthetic', action='store_true', help='Write made-up members instead of runs.')
    parser.add_argument('--args', default='', help='--synthetic: training arguments that define the model.')
    parser.add_argument('--residue_sets', nargs='+', default=RESIDUE_SETS, choices=RESIDUE_SETS,
                        help='--synthetic: residue sets to make up.')
    parser.add_argument('--n_folds', type=int, default=5, help='--synthetic: members per residue set.')
    cli = parser.parse_args()
    if cli.synthetic == bool(cli.runs):
        parser.error('give either run directories or --synthetic')
    if os.path.exists(os.path.join(cli.out, bundle.BUNDLE_FILE)):
        parser.error(f'{cli.out} already holds a bundle')
    (export_synthetic if cli.synthetic else export_runs)(cli)


if __name__ == '__main__':
    main()

"""Train, predict and score one repeated dbPTM task. See dbptm_repeat_training.sh."""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'dbptm'
CHECKOUTS = {'deeppsp': 'DeepPSP', 'musitedeep': 'MusiteDeep', 'phosf3c': 'PhosF3C'}
SEED_SCRIPT = ROOT / 'scripts' / 'seed_external.py'
PHOS_FIELDS = {'mcc': 'MCC', 'auroc': 'AUC', 'auprc': 'AUPRC', 'f1': 'F1 Score',
               'precision': 'Precision', 'recall': 'Recall'}


def require(path):
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f'Missing or empty file: {path}')


def run_fold(model, seed, residues, fold, checkout, python, work, dry_run):
    split = f'splits_{residues}_chunked_max_split{seed}'
    name = f'{split}_fold{fold}'
    split_path = DATA / f'{split}.json'
    require(split_path)
    if model == 'phosf3c':
        inputs = ROOT / 'data' / 'phosf3c' / 'dbptm' / name
        files = ['train.fasta', 'test.fasta', 'lora.yaml', 'conformer.yaml']
    else:
        inputs = DATA / 'fastas' / name
        files = ['train###.fasta', 'test.fasta', 'test###.fasta']
    for filename in files:
        require(inputs / filename)

    metrics_path = work / f'{name}_metrics.json'
    if not dry_run and metrics_path.is_file():
        print(f'{model} {name} already scored')
        return

    def step(stage, entry, args, outputs):
        marker = work / f'{name}_{stage}.done'
        command = [str(x) for x in (python, SEED_SCRIPT, model, checkout / entry, *args)]
        if dry_run:
            print(shlex.join(command))
            return
        if marker.exists():
            for path in outputs:
                require(path)
            print(f'Reusing {name} {stage}')
            return
        print(shlex.join(command), flush=True)
        subprocess.run(command, cwd=work, check=True,
                       env=dict(os.environ, KERAS_BACKEND='torch', PYTHONHASHSEED='42'))
        for path in outputs:
            require(path)
        marker.touch()

    prefix = work / 'models' / name
    train = inputs / 'train###.fasta'
    if model == 'deeppsp':
        shared = ['-residue', residues, '-name', name, '-model-dir', prefix.parent, '-batch-size', 1024]
        step('train', 'train.py', ['-input', train, '-train-type', 'general', *shared,
                                  '-epochs', 1000, '-earlystop', 50, '-iterations', 25, '-workers', 1],
             [prefix / 'weights1.weights.h5'])
        preds = work / f'{name}_test_result'
        step('predict', 'predict.py', ['-input', inputs / 'test.fasta', '-train-input', train,
                                       '-predict-type', 'general', *shared, '-output', preds,
                                       '-dev-scores', f'{prefix}_dev_scores.tsv'], [preds])
    elif model == 'musitedeep':
        types = ','.join(residues)
        step('train', 'train_general.py', ['-input', train, '-residue-types', types,
                                           '-output-prefix', prefix, '-earlystop', 20],
             [Path(f'{prefix}_parameters'), Path(f'{prefix}_dev_scores.tsv')])
        preds = work / f'{name}_test_result_custom.txt'
        step('predict', 'predict_batch.py', ['-input', inputs / 'test###.fasta', '-residue-types', types,
                                             '-predict-type', 'custom', '-model-prefix', prefix,
                                             '-output', work / f'{name}_test_result'], [preds])
    else:
        for stage in ('lora', 'conformer'):
            config = ['--config_path', inputs / f'{stage}.yaml']
            checkpoint = work / 'model_ckp' / stage / f'{stage}_{name}.pt'
            step(stage, 'train.py', config, [checkpoint])
            preds = work / 'result' / stage / f'{stage}_{name}_test_preds.json'
            step(f'{stage}_test', 'evaluate.py', [*config, '--split', 'test'],
                 [preds, preds.with_name(f'{stage}_{name}_test_metrics.json')])

    if dry_run:
        print(f'Score {preds} against {split_path}, fold {fold} -> {metrics_path}')
        return

    # Keep fixed-cutoff scores comparable with the manuscript. PhosF3C's final
    # stage predicts whole proteins, including positions outside the listed chunks.
    import pandas as pd
    info = pd.read_json(DATA / 'dbptm_info_chunked.json')
    if model == 'phosf3c':
        from phosf3c_chunk_metrics import rescore
        result = rescore(str(preds), info, DATA)
        if result is None:
            raise ValueError(f'Could not rescore {preds}')
        scores = {key: result[field] for key, field in PHOS_FIELDS.items()}
        scores.update(n=sum(result[k] for k in ('TP', 'FP', 'FN', 'TN')), n_pos=result['TP'] + result['FN'])
    else:
        from external_per_residue_metrics import score_chunks
        test = json.loads(split_path.read_text())[fold]['test']
        scores = score_chunks(info.loc[test], preds, set(residues), strict=True)
    record = dict(model=model, split_seed=seed, seed=42, residue=residues, fold=fold, threshold=0.5, **scores)
    tmp = metrics_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    tmp.replace(metrics_path)
    print(record, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=CHECKOUTS)
    parser.add_argument('seed', type=int, choices=[43, 44], help='Split seed')
    parser.add_argument('residues', choices=['S', 'T', 'Y', 'ST', 'STY'])
    args = parser.parse_args()
    model = args.model
    checkout = Path(os.environ.get('EXTERNAL_ROOT', ROOT.parent / CHECKOUTS[model])).resolve()
    if model == 'musitedeep':
        checkout = checkout / 'MusiteDeep_Keras2.0' / 'MusiteDeep'
    env = 'f3c' if model == 'phosf3c' else 'musite'
    local = Path.home() / 'miniforge3' / 'envs' / env / 'bin' / 'python'
    python = shutil.which(os.environ.get('EXTERNAL_PYTHON', str(local) if local.is_file() else 'python'))
    if not python:
        parser.error('Set EXTERNAL_PYTHON to the predictor environment’s Python executable')
    # Check the prediction and scoring scripts before spending a job on training.
    require(SEED_SCRIPT)
    require(DATA / 'dbptm_info_chunked.json')
    scorer = 'phosf3c_chunk_metrics.py' if model == 'phosf3c' else 'external_per_residue_metrics.py'
    require(ROOT / 'scripts' / scorer)
    require(checkout / ('train_general.py' if model == 'musitedeep' else 'train.py'))
    predict = {'deeppsp': 'predict.py', 'musitedeep': 'predict_batch.py', 'phosf3c': 'evaluate.py'}
    require(checkout / predict[model])
    dry_run = bool(os.environ.get('DRY_RUN'))
    single = os.environ.get('EXTERNAL_FOLD')
    if single is not None and single not in ('0', '1', '2', '3', '4'):
        parser.error('EXTERNAL_FOLD must be 0 to 4')
    work = ROOT / 'model' / 'new_logs' / 'external' / model
    print(f'{model} working directory: {work}, split seed {args.seed}, training seed 42', flush=True)
    if not dry_run:
        (work / 'models').mkdir(parents=True, exist_ok=True)
    for fold in range(5) if single is None else [int(single)]:
        run_fold(model, args.seed, args.residues, fold, checkout, python, work, dry_run)


if __name__ == '__main__':
    main()

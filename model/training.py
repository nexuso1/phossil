# This source file is the backbone of model training. When training
# a model, we use the run_training function defined in this 
# file

import torch
import lightning as L
import numpy as np
import random
import os.path
import datetime
import matplotlib.pyplot as plt
import io
import json
import pandas as pd

from torchmetrics import F1Score, MatthewsCorrCoef, Precision, Recall, AUROC, \
MeanMetric, AveragePrecision, PrecisionRecallCurve, MetricCollection, ConfusionMatrix
from torch.utils.data import DataLoader
from data_loading import prep_batch
from functools import partial
from torchvision.transforms import ToTensor
from PIL import Image
from token_classifier_base import TokenClassifier
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping, Callback
from utils import Metadata, sigmoid_focal_loss
from lightning.pytorch.loggers import TensorBoardLogger
from data_loading import prepare_datasets, prepare_full_dataset, stitch_chunk_predictions
from transformers import AutoTokenizer
from argparse import Namespace, ArgumentParser

parser = ArgumentParser()

parser.add_argument('--seed', type=int, help='Random seed', default=42)
parser.add_argument('--batch_size', type=int, help='Batch size)', default=4)
parser.add_argument('--epochs', type=int, help='Number of training epochs', default=20)
parser.add_argument('--frozen_epochs', type=int, default=0, help='Number of training epochs with the base model frozen')
parser.add_argument('--prot_info_path', type=str, 
                     help='Path to the protein dataset. Expects a dataframe with columns ("id", "sequence", "sites"). "sequence" is the protein AA string, "sites" is a list of phosphorylation sites.',
                     default='../data/dbptm/dbptm_info_chunked.json')
parser.add_argument('--dataset_path', type=str, help='Path to the prepared dataset, with information about train, test sets; and folds.', default='../data/dbptm/splits_S_chunked_max.json')
parser.add_argument('--weight_decay', type=float, help='Weight decay', default=1e-4)
parser.add_argument('--accum', type=int, help='Number of gradient accumulation steps', default=8)
parser.add_argument('--hidden_size', type=int, help='Classifier hidden size', default=128)
parser.add_argument('--lr', type=float, help='Learning rate', default=3e-4)
parser.add_argument('--frozen_lr', type=float, help='Frozen phase starting learning rate', default=1e-3)
parser.add_argument('-o', type=str, help='Output folder', default=None)
parser.add_argument('-n', type=str, help='Model name', default='esm')
parser.add_argument('--compile', action='store_true', default=False, help='Compile the model')
parser.add_argument('--grad_checkpointing', action='store_true', default=False,
                    help='Recompute base model activations in the backward pass instead of keeping them. Large memory saving for roughly a third more compute per step.')
parser.add_argument('--lora', action='store_true', help='Use LoRA', default=False)
parser.add_argument('--dropout', type=float, help='Dropout probability', default=0)
parser.add_argument('--type', help='ESM Model type', type=str, default='650M')
parser.add_argument('--pos_weight', help='Positive class weight', type=float, default=3)
parser.add_argument('--num_workers', help='Number of multiprocessing workers', type=int, default=0)
parser.add_argument('--n_layers', help='Number of RNN/Transformer classifier layers', type=int, default=1)
parser.add_argument('--model_path', help='Load model from this path (not a checkpoint)', type=str, default=None)
parser.add_argument('--focal', help='Use focal loss. In this mode, pos_weight will be treated as the alpha parameter.', action='store_true', default=False)
parser.add_argument('--residues', help='List of residues to train on', default="['S', 'T', 'Y']", type=str)
parser.add_argument('--ignore_label', help='Label that will be ignored by the loss', default=-1, type=int)
parser.add_argument('--patience', help='Patience during training', default=5, type=int)
parser.add_argument('--debug', help='Debug mode', default=False, action='store_true')
parser.add_argument('--step_lr', help='Use StepLR scheduler', default=False, action='store_true')
parser.add_argument('--release', help='Train in the release mode (using ALL data available, no test set)', default=False, action='store_true')
parser.add_argument('--modify_prob', help='Probabilty of modifying input residues during training', default=0, type=float)
parser.add_argument('--mask_prob', help='Relative probabilty of masking input residues during training. Only relevant if "modify_prob" > 0', default=0.7, type=float)
parser.add_argument('--rand_prob', help='Relative probability of randomly changing input residues during training. Only relevant if "modify_prob" > 0',
                     default=0.15, type=float)
parser.add_argument('--sub_prob', help='Relative probability of substituting input residues via a substitution matrix (BLOSUM62) during training. Only relevant if "modify_prob" > 0',
                     default=0.15, type=float)
parser.add_argument('--fix_decay', action='store_true', help="Do not apply weight decay to bias and layer norm parameters.")
parser.add_argument('--kinase', action='store_true', help='Use kinase labels in prediction')
parser.add_argument('--unfreeze_indices', type=str, default="[]", help="Indices of base model layers to unfreeze")
parser.add_argument('--fold', type=int, default=None, help='Train only this fold index. Leave None for default all-fold training')
parser.add_argument('--hpc', action='store_true', help='Use torch.set_float32_matmul_precision on gpus with tensor cores')

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class LightningWrapper(L.LightningModule):
    def __init__(self, args, module : TokenClassifier, epoch_metrics : MetricCollection,
                 step_metrics : MetricCollection, ds_size : int, logdir : str, train_epochs, lr):
        super(LightningWrapper, self).__init__()
        self.classifier = module
        self.ds_size = ds_size
        self.train_epochs = train_epochs
        self.logdir = logdir
        self.predicting_kinases = args.kinase
        self.lr = lr

        for prefix in ['train_', 'val_', 'test_']:
            for kind, metrics in zip(['epoch', 'step'], [epoch_metrics, step_metrics]):
                self.__setattr__(f'{prefix}{kind}_metrics', metrics.clone(prefix=prefix))

                # Add kinase metrics if we are using them
                if self.predicting_kinases:
                    self.__setattr__(f'{prefix}kinase_{kind}_metrics', metrics.clone(prefix=f'{prefix}kinase_'))
        
        self.loss_metric = MeanMetric()
        self.test_preds = []
        self.val_preds = []
        self.save_val_preds = False
        self.debug = False
        if hasattr(args, "debug") and args.debug:
            self.debug = True
            self.print_counter = 0
            
        self.save_hyperparameters(args)

    def on_save_checkpoint(self, checkpoint):
        """
        Lightning does not checkpoint the state of the random number generators. Without it a
        resumed run shuffles the data and perturbs the residues differently than an uninterrupted
        one would have from the same point on.
        """
        # The numpy state holds an array that torch.load refuses to unpickle in its default
        # weights_only mode, so it is stored decomposed into a tensor and plain numbers
        bit_generator, keys, pos, has_gauss, cached_gaussian = np.random.get_state()
        checkpoint['rng_state'] = {
            'python' : random.getstate(),
            'numpy' : {
                'bit_generator' : bit_generator,
                'keys' : torch.as_tensor(keys.astype(np.int64)),
                'pos' : int(pos),
                'has_gauss' : int(has_gauss),
                'cached_gaussian' : float(cached_gaussian),
            },
            'torch' : torch.get_rng_state(),
            'torch_cuda' : torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }

    def on_load_checkpoint(self, checkpoint):
        rng_state = checkpoint.get('rng_state')
        # Checkpoints written before the state was saved can still be resumed from
        if rng_state is None:
            print('Checkpoint has no RNG state, resuming with a freshly seeded one')
            return

        numpy_state = rng_state['numpy']
        random.setstate(rng_state['python'])
        np.random.set_state((numpy_state['bit_generator'], numpy_state['keys'].numpy().astype(np.uint32),
                             numpy_state['pos'], numpy_state['has_gauss'], numpy_state['cached_gaussian']))
        torch.set_rng_state(rng_state['torch'].cpu().to(torch.uint8))
        if torch.cuda.is_available() and len(rng_state['torch_cuda']) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(rng_state['torch_cuda'])

    def _compute_metrics_step(self, logits, labels, step_metrics, epoch_metrics, batch_size=None, **kwargs):
        step_vals = step_metrics(logits, labels)
        epoch_metrics.update(logits, labels.int())
        self.log_dict(step_vals, sync_dist=True, prog_bar=True, logger=True, batch_size=batch_size)

    def training_step(self, batch, batch_idx):
        loss, logits, outputs = self.classifier.train_predict(**batch)
        self.log('train_loss', loss, logger=True, prog_bar=True, sync_dist=True, batch_size=self.hparams.batch_size)
        self._compute_metrics_step(logits.view(-1), batch['labels'].view(-1),
                                   self.train_step_metrics, self.train_epoch_metrics)
        
        if self.predicting_kinases:
            self._compute_metrics_step(outputs['kinase_logits'][batch['labels'] == 1].view(-1), batch['kinase_labels'].view(-1),
                                       self.train_kinase_step_metrics, self.train_kinase_epoch_metrics, batch_size=int((batch['labels'] == 1).sum()))
        
        if self.debug:
            if self.print_counter >= 250:
                with torch.no_grad():
                    print(batch)
                    print(torch.sigmoid(logits))
                self.print_counter = 0
            
            self.print_counter += 1

        return loss

    def _eval_step(self, batch, batch_idx, type : str):
        loss, logits, outputs = self.classifier.predict(**batch)
        self.log(f'{type}_loss', loss, logger=True, prog_bar=True, sync_dist=True, batch_size=self.hparams.batch_size)
        self._compute_metrics_step(logits.view(-1), batch['labels'].view(-1), 
                                   self.__getattr__(f'{type}_step_metrics'), self.__getattr__(f'{type}_epoch_metrics'))
        
        if self.predicting_kinases:
            self._compute_metrics_step(outputs['kinase_logits'][batch['labels'] == 1].view(-1), batch['kinase_labels'].view(-1),
                                       self.__getattr__(f'{type}_kinase_step_metrics'), self.__getattr__(f'{type}_kinase_epoch_metrics'),
                                       batch_size=int((batch['labels'] == 1).sum()))
            
        return loss, logits, outputs
    
    def _save_predictions(self, batch, logits, outputs, predictions : list):
        # Relevant positions mask
        mask = batch['labels'] != -1
        # Save predictions of one batch
        for i in range(mask.shape[0]):
            preds = (logits[i][mask[i]].cpu().numpy().reshape(-1), # prediction logits
                                    batch['labels'][i][mask[i]].cpu().numpy().reshape(-1), # labels
                                    (torch.nonzero(mask[i] ) - 1).cpu().numpy().reshape(-1), # sequence indices (0-based) of relevant positions
                                    int(batch['indices'][i].cpu().numpy()))
            if self.predicting_kinases:
                preds = preds + (outputs['kinase_logits'][i][mask[i]].cpu().numpy(),)

            predictions.append(preds) # index into the evaluated set

    def validation_step(self, batch, batch_idx):
        loss, logits, outputs = self._eval_step(batch, batch_idx, 'val')

        # Only collected during the explicit validation run of the best checkpoint, collecting them
        # in every epoch of the training loop would just be thrown away
        if self.save_val_preds:
            self._save_predictions(batch, logits, outputs, self.val_preds)

    def test_step(self, batch, batch_idx):
        loss, logits, outputs = self._eval_step(batch, batch_idx, 'test')

        self._save_predictions(batch, logits, outputs, self.test_preds)

    def _shared_epoch_start(self, type):

        # Make sure all metrics are reset
        for m_type in ['step','epoch']:
            self.__getattr__(f'{type}_{m_type}_metrics').reset()

            if self.predicting_kinases:
                self.__getattr__(f'{type}_kinase_{m_type}_metrics').reset()

    def on_validation_epoch_start(self):
        # Keep only the predictions of the current validation run
        self.val_preds = []
        self._shared_epoch_start('val')

    def on_test_epoch_start(self):
        self._shared_epoch_start('test')

    def on_train_epoch_start(self):
        self._shared_epoch_start('train')

    def _log_epoch_metrics(self, epoch_metrics, save_image=True):
        epoch_metrics.compute()
        log_directly = { k : v for k, v in epoch_metrics.items() if not (k.endswith('prcurve') or k.endswith('confusion_matrix'))}
        self.log_dict(log_directly, prog_bar=True, logger=True, sync_dist=True)
        
        if not save_image:
            return
        
        log_image_metrics = { k for k in epoch_metrics.keys() if (k.endswith('prcurve') or k.endswith('confusion_matrix'))}
        for metric in log_image_metrics:
            fig, ax = plt.subplots(figsize=(10, 10))
            try:
                if metric.endswith('prcurve'):
                    epoch_metrics[metric].plot(ax=ax, score=True)
                else:
                    epoch_metrics[metric].plot(ax=ax)
            except IndexError:
                print(epoch_metrics[metric].compute())
                break
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight")
            buf.seek(0)
            im = ToTensor()(Image.open(buf))

            self.logger.experiment.add_image(
                metric,
                im,
                global_step=self.current_epoch,
            )
            plt.close(fig=fig)

    def find_optimal_threhsold(self):
        precision, recall, thresholds = self.val_epoch_metrics['val_prcurve'].compute()
        # Slice precision and recall to match the exact size of the thresholds tensor
        precision_bound = precision[:len(thresholds)]
        recall_bound = recall[:len(thresholds)]

        f1_scores = (2 * precision_bound * recall_bound) / (precision_bound + recall_bound + 1e-10)
        best_idx = torch.argmax(f1_scores)
        if f1_scores[best_idx].cpu().numpy() < self.optimal_dev_metric_values['f1']:
            return
        
        optimal_threshold = thresholds[best_idx]
        print(f'optimum_changed: {optimal_threshold}')
        self.optimal_threshold = float(optimal_threshold.cpu())
        
        self.optimal_dev_metric_values = {
            'f1' : float(torch.max(f1_scores).cpu().numpy()),
            'precision' : float(precision_bound[best_idx].cpu()),
            'recall' : float(recall_bound[best_idx].cpu())
        }

        if self.predicting_kinases:
            precision, recall, thresholds = self.val_kinase_epoch_metrics['val_kinase_prcurve'].compute()
            precision_bound = precision[:len(thresholds)]
            recall_bound = recall[:len(thresholds)]

            f1_scores = (2 * precision_bound * recall_bound) / (precision_bound + recall_bound + 1e-10)
            best_idx = torch.argmax(f1_scores)

            self.optimal_kinase_threshold = thresholds[best_idx]
            self.optimal_kinase_dev_metric_values = {
                'f1' : float(torch.max(f1_scores).cpu().numpy()),
                'precision' : float(precision_bound[best_idx].cpu()),
                'recall' : float(recall_bound[best_idx].cpu())
            }
    
    def _shared_epoch_end(self, mode, save_image=True):
        epoch_metrics = self.__getattr__(f'{mode}_epoch_metrics')
        self._log_epoch_metrics(epoch_metrics, save_image=save_image)

    def on_train_epoch_end(self) -> None:
        self._shared_epoch_end('train', save_image=False)
        if self.predicting_kinases:
            self._shared_epoch_end('train_kinase', save_image=False)

    def on_validation_epoch_end(self) -> None:
        # self.find_optimal_threhsold()
        self._shared_epoch_end('val')
        if self.predicting_kinases:
            self._shared_epoch_end('val_kinase')
        
    def on_test_epoch_end(self):
        self._shared_epoch_end('test')
        #self._log_epoch_metrics(self.optimum_metrics)
        if self.predicting_kinases:
            self._shared_epoch_end('test_kinase')
            #self._log_epoch_metrics(self.optimum_kinase_metrics)

    def get_parameter_names(self, model : torch.nn.Module, forbidden_layer_types):
        """
        Returns the names of the model parameters that are not inside a forbidden layer.
        
        Based on https://github.com/huggingface/transformers/blob/main/src/transformers/trainer_pt_utils.py#L1026
        """
        result = []
        
        for name, child in model.named_children():
            child_params = self.get_parameter_names(child, forbidden_layer_types)
            result += [
                f"{name}.{n}"
                for n in child_params
                if not isinstance(child, tuple(forbidden_layer_types))
            ]
        result += [k for k in model._parameters]

        return result

    def configure_optimizers(self):
        optimizer_kwargs = {
                "betas": (0.9, 0.98),
                "eps": 1e-8,
                'lr' : self.lr,
            }
        # Models can build their own parameter groups, e.g. for layer-wise learning rate decay
        if hasattr(self.classifier, 'get_param_groups'):
            optimizer_parameters = self.classifier.get_param_groups(self.lr, self.hparams.weight_decay,
                                                                    fix_decay=self.hparams.fix_decay)
        elif self.hparams.fix_decay:
            decay_parameters = self.get_parameter_names(self.classifier, [torch.nn.LayerNorm])
            decay_parameters = [name for name in decay_parameters if "bias" not in name]
            optimizer_parameters = [
                {
                    "params": [p for n, p in self.classifier.named_parameters() if n in decay_parameters],
                    "weight_decay": self.hparams.weight_decay,
                },
                {
                    "params": [p for n, p in self.classifier.named_parameters() if n not in decay_parameters],
                    "weight_decay": 0.0,
                },
            ]
        else:
            optimizer_parameters = self.classifier.parameters()
            optimizer_kwargs['weight_decay'] = self.hparams.weight_decay

        optim = torch.optim.AdamW(optimizer_parameters, **optimizer_kwargs)
        if self.hparams.step_lr:
            # Needed for UniPTM training
            schedule = torch.optim.lr_scheduler.StepLR(optim, step_size=20, gamma=0.92)
        else:
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=self.train_epochs)
        return {'optimizer' : optim, 'lr_scheduler' : { 
            "scheduler" : schedule,
            "interval": "epoch",
            "monitor" : "train_loss",
            "frequency" : 1
        }}

def save_model(args, model : TokenClassifier, name : str):
    """
    Saves the model to the folder args.o if given, otherwise to args.logdir, with the batch['kinase_labels']given name.
    """
    if args.o is None:
        folder = args.logdir
    else:
        folder = args.o

    save_path = f'{folder}/{name}.pt'
    if not os.path.exists(f'{folder}'):
        os.mkdir(f'{folder}')

    model.save(save_path)
    print(f'Model saved to {save_path}')

def create_loss(args):
    # Create a loss function
    if args.focal:
        return partial(sigmoid_focal_loss, alpha=args.pos_weight, reduction='mean')
    
    return torch.nn.BCEWithLogitsLoss(pos_weight=torch.Tensor([args.pos_weight]))
    
def find_checkpoint(logdir, suffix=''):
    """
    Training checkpoint of a phase, or None if the phase has not been started yet.

    Resuming is automatic and only ever looks at this one expected location: a phase whose
    checkpoint is already in its log directory continues from it, one without a checkpoint starts
    from scratch.
    """
    path = os.path.join(logdir, f'chkpt{suffix}.ckpt')

    if os.path.exists(path):
        print(f'Resuming from checkpoint {path}')
        return path

    return None

def create_callbacks(logdir, patience, suffix=''):

    # Best model checkpoint
    best_callback = ModelCheckpoint(logdir, filename=f'best{suffix}', monitor='val_mcc', mode='max',
                                      save_on_train_epoch_end=1, auto_insert_metric_name=True)
    # Training checkpoint (because having a defined ModelCheckpoint overrides the default checkpointing)
    chkpt_callback = ModelCheckpoint(logdir, filename=f'chkpt{suffix}')
    es_callback = EarlyStopping('val_mcc', patience=patience, mode="max")
    return [best_callback, chkpt_callback, es_callback]

def train_model(args, train : DataLoader, dev : DataLoader, test : DataLoader, model : TokenClassifier, logdir : str, fold : int, metadata : Metadata,
                master_logdir : str):
    step_metrics, epoch_metrics = create_metrics(args.ignore_label)

    logger = TensorBoardLogger(logdir, name=f'tb_log')

    # Use deepspeed 
    if torch.cuda.device_count() > 1:
        strategy = "deepspeed_stage_2"
    else:
        strategy = "auto"
 

    # Frozen training
    if args.frozen_epochs > 0 and not metadata.data['frozen_finished'][fold]:
        callbacks = create_callbacks(logdir, patience=args.patience, suffix='_frozen')
        print('Frozen phase training')
        model.freeze_phase()
        if not isinstance(model, LightningWrapper):
            training_model = LightningWrapper(args, model, step_metrics=step_metrics, epoch_metrics=epoch_metrics, ds_size=len(train), logdir=logdir,
                                    train_epochs=args.frozen_epochs, lr=args.frozen_lr)
        trainer = L.Trainer(logger=logger, callbacks=callbacks, max_epochs=args.frozen_epochs,
                            deterministic=True, log_every_n_steps=1,  accumulate_grad_batches=args.accum, strategy=strategy,
                            default_root_dir=logdir, num_sanity_val_steps=0)

        trainer.fit(training_model, train, dev, ckpt_path=find_checkpoint(logdir, suffix='_frozen'))
        best = torch.load(f'{logdir}/best_frozen.ckpt')
        training_model.load_state_dict(best['state_dict'])
        model = training_model.classifier
        metadata.data['frozen_finished'][fold] = True
        metadata.save(master_logdir)

    print('Unfrozen phase training')
    callbacks = create_callbacks(logdir, patience=args.patience)
    # Unfrozen training
    trainer = L.Trainer(logger=logger, callbacks=callbacks, max_epochs=args.epochs,
                        deterministic=True, log_every_n_steps=1,  accumulate_grad_batches=args.accum, strategy=strategy,
                        default_root_dir=logdir, num_sanity_val_steps=0)
    model.unfreeze_phase()
    if not isinstance(model, LightningWrapper):
        training_model = LightningWrapper(args, model, step_metrics=step_metrics, epoch_metrics=epoch_metrics, ds_size=len(train), logdir=logdir,
                                train_epochs=args.epochs, lr=args.lr)
    trainer.fit(training_model, train, dev, ckpt_path=find_checkpoint(logdir))
    best = torch.load(f'{logdir}/best.ckpt')
    training_model.load_state_dict(best['state_dict'])
    # Validation metrics of the best checkpoint, meant to be used for model selection
    training_model.save_val_preds = True
    val_metrics = trainer.validate(training_model, dev)
    test_metrics = trainer.test(training_model, test)

    # Save predictions into a DataFrame
    columns = ['logits', 'labels', 'sequence_indices', 'df_index']
    if args.kinase:
        columns += ['kinase_logits']

    val_metrics[0].update(save_predictions(training_model.val_preds, columns, dev.dataset.data, logdir,
                                           f'val_preds_fold_{fold}', args.ignore_label, prefix='stitched_val_'))
    test_metrics[0].update(save_predictions(training_model.test_preds, columns, test.dataset.data, logdir,
                                            f'test_preds_fold_{fold}', args.ignore_label, prefix='stitched_test_'))

    print(val_metrics)
    print(test_metrics)

    return model, val_metrics, test_metrics

def enable_grad_checkpointing(model : TokenClassifier):
    """
    Makes the base model layers drop their intermediate activations in the forward pass and
    recompute them in the backward pass. Activation memory stops growing with the depth of the
    model, at the cost of running the forward pass of every layer twice.

    use_reentrant=False is required. The reentrant implementation decides whether to recompute
    from whether the checkpointed input requires grad, which it does not when the base model is
    frozen, and the LoRA adapters would silently never receive a gradient.
    """
    if not hasattr(model.base, 'gradient_checkpointing_enable'):
        raise ValueError(f'The base model of {type(model).__name__} does not support gradient checkpointing')

    model.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant' : False})

    return model

def compile_model(model : TokenClassifier):
    """
    Compiles the base model, which holds nearly all of the compute.

    The bound forward is compiled instead of wrapping the module, so that the state dict keys stay
    the same as in an uncompiled run and checkpoints remain interchangeable between the two.
    """
    # Sequences are padded to the longest one in the batch, so the input shape changes from batch
    # to batch and the graph has to be compiled for dynamic shapes
    model.base.forward = torch.compile(model.base.forward, dynamic=True)

    return model

def prepare_model(args, create_model_fn):
    model, tokenizer = create_model_fn(args)

    if args.grad_checkpointing:
        model = enable_grad_checkpointing(model)

    if args.compile:
        if getattr(args, 'embedding_cache', None):
            # Cached batches bypass base.forward and call the remaining blocks directly.
            model.forward = torch.compile(model.forward, dynamic=True)
        else:
            model = compile_model(model)

    return model, tokenizer

def handle_metadata(args, n_folds=5):
    """
    Loads the metadata of the run in args.logdir, creating it if the run does not exist yet.

    An existing run is resumed on its own: 'fold_finished' decides where to continue, and the
    training args are restored from the metadata, so no arguments beyond the output folder have to
    be repeated. The one argument that still wins over the metadata is --fold, which restricts the
    run to a single fold. Whether the fold that is continued starts from scratch or from a
    checkpoint is decided later, by find_checkpoint, per fold.
    """
    meta_path = os.path.join(args.logdir, 'metadata.json')

    if not os.path.exists(meta_path):
        # Create metadata

        meta = Metadata()
        meta.data = {'args' : args }
        meta.data['current_fold'] = 0
        meta.data['test_metrics'] = [{} for _ in range(n_folds)]
        meta.data['val_metrics'] = [{} for _ in range(n_folds)]
        meta.data['frozen_finished'] = [False for _ in range(n_folds)]
        meta.data['fold_finished'] = [False for _ in range(n_folds)]
        meta.save(args.logdir)
        return meta

    # Parse info from the metadata file

    with open(meta_path, 'r') as f:
        meta = Metadata(**json.load(f))

    # Fix old way of saving metadata if applicable
    if 'fold_finished' not in meta.data:
        meta.data['fold_finished'] = [False for _ in range(n_folds)]
        for i in range(0, meta.data.get('current_fold', 0)):
            meta.data['fold_finished'][i] = True

    meta.data.setdefault('frozen_finished', [False for _ in range(n_folds)])
    for metrics_key in ['test_metrics', 'val_metrics']:
        metrics = meta.data.setdefault(metrics_key, [])
        if len(metrics) < n_folds:
            for _ in range(n_folds - len(metrics)):
                metrics.append({})

    # An explicitly given --fold overrides the one stored in the metadata, so it has to survive
    # restoring the args of the run
    fold_override = args.fold

    # Retrieve training args from the existing metadata
    for k, v in meta.data['args'].items():
        args.__setattr__(k, v)

    if fold_override is not None:
        args.fold = fold_override

    fold_finished = meta.data['fold_finished']
    unfinished = [i for i, finished in enumerate(fold_finished) if not finished]
    # Past the last fold once every fold is done, which stops the training loop
    meta.data['current_fold'] = unfinished[0] if unfinished else len(fold_finished)

    if args.fold is not None:
        print(f'Resuming run {args.logdir}, restricted to fold {args.fold} by --fold')
    elif unfinished:
        print(f'Resuming run {args.logdir} at fold {meta.data["current_fold"]}, '
              f'finished folds: {[i for i, finished in enumerate(fold_finished) if finished]}')
    else:
        print(f'Run {args.logdir} has all {len(fold_finished)} folds finished')

    return meta

def create_metrics(ignore_index):
    step_metrics = MetricCollection({
        'f1' : F1Score(task='binary', ignore_index=ignore_index),
        'precision' : Precision(task='binary',ignore_index=ignore_index),
        'recall' : Recall(task='binary', ignore_index=ignore_index),
    })

    epoch_metrics = MetricCollection({
        'f1' : F1Score(task='binary', ignore_index=ignore_index),
        'precision' : Precision(task='binary',ignore_index=ignore_index),
        'recall' : Recall(task='binary', ignore_index=ignore_index),
        'auroc' : AUROC('binary', ignore_index=ignore_index),
        'auprc' : AveragePrecision('binary', ignore_index=ignore_index),
        'mcc' : MatthewsCorrCoef('binary', ignore_index=ignore_index)
    })
    
    return step_metrics, epoch_metrics

def save_predictions(preds, columns, dataset : pd.DataFrame, logdir, name, ignore_index, prefix):
    """
    Saves the predictions of one evaluated set, both per chunk ("<name>.json") and per whole protein
    ("<name>_stitched.json"). Returns the metrics recomputed over the whole protein predictions.
    """
    pred_df = pd.DataFrame.from_records(preds, columns=columns)
    pred_df.to_json(f'{logdir}/{name}.json')

    # On chunked datasets the chunk level metrics count the positions shared by overlapping chunks
    # twice, the stitched ones count every position once.
    stitched_df = stitch_chunk_predictions(pred_df, dataset)
    stitched_df.to_json(f'{logdir}/{name}_stitched.json')

    return compute_stitched_metrics(stitched_df, ignore_index, prefix=prefix)

def compute_stitched_metrics(stitched_df : pd.DataFrame, ignore_index, prefix='stitched_test_'):
    """
    Recomputes the test metrics over whole protein predictions, so that positions covered by
    several overlapping chunks are counted once instead of once per chunk.
    """
    _, metrics = create_metrics(ignore_index)
    metrics = metrics.clone(prefix=prefix)

    logits = torch.as_tensor([value for values in stitched_df['logits'] for value in values], dtype=torch.float32)
    labels = torch.as_tensor([value for values in stitched_df['labels'] for value in values], dtype=torch.float32)
    metrics.update(logits, labels.int())

    return {name : float(value) for name, value in metrics.compute().items()}

def compute_averages(meta : Metadata, metrics_key='test_metrics', avg_key='test_metric_avg', verbose=True):
    if verbose:
        print(f'Overall {metrics_key} averages')

    buffer = {k : 0 for k in meta.data[metrics_key][-1].keys()}
    for fold in range(len(meta.data[metrics_key])):
        fold_metrics = meta.data[metrics_key][fold]
        for k, v in fold_metrics.items():
            buffer[k] += v

    for k, v in buffer.items():
        buffer[k] = v / len(meta.data[metrics_key])
        if verbose:
            print(f'mean {k} : {buffer[k]}')

    meta.data[avg_key] = buffer

def run_training(args : Namespace, create_model_fn):
    if args.hpc:
            torch.set_float32_matmul_precision('high')

    if args.release:
        run_release_training(args, create_model_fn)
        return

    L.seed_everything(args.seed)

    log_dirname = args.o if args.o else "{}_{}".format(
            os.path.basename(globals().get("__file__", "notebook")),
            datetime.datetime.now().strftime("%Y_%m_%d_%H%M"),
        )

    args.logdir = os.path.join("new_logs", log_dirname)

    meta = handle_metadata(args)
    full_dataset = prepare_datasets(args, ignore_label=args.ignore_label)


    master_logdir = args.logdir
    to_train = [False for _ in range(full_dataset.n_splits)]
    if args.fold is not None:
        # Single fold training. args.fold may come from the command line or, when resuming, from
        # the metadata of the run
        if meta.data['fold_finished'][args.fold]:
            print(f'Training for fold {args.fold} already finished.')
            return

        to_train[args.fold] = True

    else:
        for i in range(len(meta.data['fold_finished'])):
            if not meta.data['fold_finished'][i]:
                to_train[i] = True

    print(f'Folds to train: {to_train}')

    for fold in range(len(to_train)):
        if not to_train[fold]:
            continue

        print(f'Training on fold: {fold}')
        train_ds, dev_ds, test_ds = full_dataset.get_fold(fold)
        model, tokenizer = prepare_model(args, create_model_fn)
        cache = None
        if getattr(args, 'embedding_cache', None):
            from embedding_cache import EmbeddingCache
            cache = EmbeddingCache.for_training(args, model)
            if meta.data.setdefault('embedding_cache', cache.metadata) != cache.metadata:
                raise ValueError('Embedding cache settings changed since this run started. Use a fresh -o.')
            meta.save(master_logdir)
        collate = partial(prep_batch, tokenizer=tokenizer, ignore_label=args.ignore_label,
                          kinases=args.kinase, embedding_cache=cache)
        train = DataLoader(train_ds, args.batch_size, shuffle=True,
                            collate_fn=partial(collate, modify_prob=args.modify_prob, mask_prob=args.mask_prob,
                                               rand_prob=args.rand_prob, sub_prob=args.sub_prob),
                            persistent_workers=True if args.num_workers > 0 else False, 
                            num_workers=args.num_workers )
        
        # Do not modify input residues when not training
        dev = DataLoader(dev_ds, args.batch_size, shuffle=False,
                            collate_fn=collate,
                            persistent_workers=True if args.num_workers > 0 else False,
                            num_workers=args.num_workers)
        
        test = DataLoader(test_ds, args.batch_size, shuffle=False,
                            collate_fn=collate,
                            persistent_workers=True if args.num_workers > 0 else False,
                            num_workers=args.num_workers)
        
        

        logdir = os.path.join(master_logdir, f'fold_{fold}')
        model, val_metrics, test_metrics = train_model(args, train, dev, test, model, logdir, fold=fold,
                                                   metadata=meta, master_logdir=master_logdir)
        meta.data['test_metrics'][fold]= test_metrics[0]
        meta.data['val_metrics'][fold]= val_metrics[0]

        print(f'Validation metrics for fold {fold}')
        print(meta.data['val_metrics'][fold])
        print(f'Test metrics for fold {fold}')
        print(meta.data['test_metrics'][fold])

        meta.data['current_fold'] = fold + 1
        meta.data['fold_finished'][fold] = True
        meta.save(master_logdir)
    if args.fold is None:
        compute_averages(meta)
        compute_averages(meta, metrics_key='val_metrics', avg_key='val_metric_avg')
    meta.save(master_logdir)


def run_release_training(args, create_model_fn):
    L.seed_everything(args.seed, workers=True)

    log_dirname = args.o if args.o else "{}_{}".format(
            os.path.basename(globals().get("__file__", "notebook")),
            datetime.datetime.now().strftime("%Y_%m_%d_%H%M%S"),
        )

    args.logdir = os.path.join("new_logs", log_dirname)

    meta = handle_metadata(args)    
    full_dataset = prepare_full_dataset(args, ignore_label=args.ignore_label)
    step_metrics, epoch_metrics = create_metrics(args.ignore_label)

    master_logdir = args.logdir
    logdir = os.path.join(master_logdir, f'_release')
    model, tokenizer = prepare_model(args, create_model_fn)
    train = DataLoader(full_dataset, args.batch_size, shuffle=True,
                            collate_fn=partial(prep_batch, tokenizer=tokenizer, ignore_label=args.ignore_label, modify_prob=args.modify_prob,
                                                mask_prob=args.mask_prob, sub_prob=args.sub_prob, rand_prob=args.rand_prob),
                            persistent_workers=True if args.num_workers > 0 else False, 
                            num_workers=args.num_workers )
    
    if not isinstance(model, LightningWrapper):
            model = LightningWrapper(args, model, step_metrics=step_metrics, epoch_metrics=epoch_metrics, ds_size=len(train), logdir=logdir)

    model.to(device)
    train_release_model(args, logdir, model, train)

def train_release_model(args, logdir, model, train, dev=None):
    logger = TensorBoardLogger(logdir, name=f'tb_log')
    # Training checkpoint (because having a defined ModelCheckpoint overrides the default checkpointing)
    # Best model checkpoint
    best_callback = ModelCheckpoint(logdir, filename='best', monitor='val_f1', mode='max',
                                    save_on_train_epoch_end=True, auto_insert_metric_name=True)

    # Training checkpoint (because having a defined ModelCheckpoint overrides the default
    # checkpointing), the one find_checkpoint resumes from
    chkpt_callback = ModelCheckpoint(logdir, filename='chkpt')
    es_callback = EarlyStopping('val_f1', patience=args.patience, mode="max")
    callbacks : list[Callback] = [es_callback, best_callback, chkpt_callback]

    # Use deepspeed 
    if torch.cuda.device_count() > 1:
        strategy = "deepspeed_stage_2"
    else:
        strategy = "auto"
    trainer = L.Trainer(logger=logger, callbacks=callbacks, max_epochs=args.epochs,
                        deterministic=True, log_every_n_steps=1,  accumulate_grad_batches=args.accum, strategy=strategy,
                        default_root_dir=logdir)
    trainer.fit(model, train, dev, ckpt_path=find_checkpoint(logdir))
    best = torch.load(f'{logdir}/best.ckpt', weights_only=False)
    model.load_state_dict(best['state_dict'])
    final_metrics = trainer.test(model, dev)

    # Save predictions into a DataFrame
    pred_df = pd.DataFrame.from_records(model.test_preds, columns=['logits', 'labels', 'sequence_indices', 'df_index'])
    pred_df.to_json(f"{logdir}/release_dev_preds.json")
    print(final_metrics)

    return model, final_metrics

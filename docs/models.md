# Model architectures

[Component guide](README.md) · [Data](data.md) · [Training](training.md)

A trainer module chooses a pretrained protein language model, a classification
head and which parameters can change. [training.py](../model/training.py) owns
the fold loop. For a first read, follow `create_model` in
[ft_selective.py](../model/ft_selective.py) into
[TokenClassifier](../model/token_classifier_base.py).

## Choosing an entry point

| Module in `model/` | What it changes |
| --- | --- |
| [baseline.py](../model/baseline.py) | A linear head on frozen embeddings. It keeps the backbone in evaluation mode even during head training. |
| [ft_selective.py](../model/ft_selective.py) | A linear head plus selected backbone layers. `--indices '[-1,-2,-3]'` trains the last three. |
| [lora_model.py](../model/lora_model.py) | PEFT adapters in attention projections plus the head. Rank-stabilized scaling is the default. Check `--lora_rank`, `--lora_alpha`, `--lora_dropout` and `--lora_targets`. |
| [llrd_model.py](../model/llrd_model.py) | Full fine-tuning with layer-wise learning rate decay. `--llrd_decay` controls the ratio and `--head_lr` can set a separate head rate. |
| [ft_multi_residue.py](../model/ft_multi_residue.py) | One backbone with separate linear heads routed by residue token ID. A standard joint STY run in `ft_selective.py` shares one head. |
| [ft_recycling.py](../model/ft_recycling.py) | Reapplies selected ESM2 layers to hidden states. `--n_steps` controls repetitions. |
| [recycling_encoder.py](../model/recycling_encoder.py) | A separate recycling encoder on frozen representations. `--n_enc_layers` and `--n_recycle_steps` control depth and repetition. |
| [encoder.py](../model/encoder.py), [rnn.py](../model/rnn.py), [linear.py](../model/linear.py), [uniptm.py](../model/uniptm.py) | Alternative classifiers using convolution and a transformer, recurrent features, a linear layer or the UniPTM-style encoder. Shared building blocks live in [modules.py](../model/modules.py). |
| [kinase.py](../model/kinase.py) | An auxiliary kinase head. The additional loss uses positive sites only. Check `--kinase` and the alignment of `kinase_labels` in the input table. |
| [ft_selective_lm.py](../model/ft_selective_lm.py) | Combines site prediction with masked language modeling through [BaseModel](../model/base_model.py) and [LMModel](../model/lm_model_base.py). |
| [dummy.py](../model/dummy.py) | A training debug model. Use a small real backbone when checking checkpoint restoration. |

For a saved run, reconstruct the **same entry point** used in training. Several
names recur in [classifiers.py](../model/classifiers.py). The older
[finetuning.py](../model/finetuning.py) imports `esm_train`, which is absent here.
The release LoRA path uses PEFT in `lora_model.py`. [lora.py](../model/lora.py)
contains a separate adapter implementation.

## Backbone and output conventions

[get_esm](../model/utils.py) returns a model and its tokenizer. The `--type` values
`8M`, `35M`, `150M`, `650M` (default), `3B` and `15B` select ESM2. `600M-C` selects
ESM-C via Transformers' Auto classes. The `esm` import registers ESM-C. Keep
the ESM-C model and tokenizer on the same revision when restoring checkpoints.

| Backbone | Transformer layers | Default LoRA targets |
| --- | --- | --- |
| ESM2 | `encoder.layer` | `query`, `key`, `value` |
| ESM-C | `transformer.blocks` | `layernorm_qkv.1`, `out_proj` |

Some experimental trainers access ESM2 internals directly. Check the layer path,
token IDs and tokenizer for the specific trainer before changing backbones.

For binary token classifiers, `forward` returns `(logits, base_model_outputs)`.
The linear head returns one logit per token, including special tokens. The base
loss uses the attention mask and skips label `-1`. With labels supplied,
`train_predict` and `predict` return `(loss, logits, outputs)` to Lightning.
Keep logits unscaled here. Downstream code converts them to probabilities.

## Adding a trainer

1. Define the configuration and classifier in a module under `model/`. Implement
   `create_model(args)` returning `(model, tokenizer)`. Register any extra CLI
   arguments through `add_arguments(parser)` before parsing.
2. Pass the parsed arguments and factory to `run_training`. Keep model-specific
   optimizer groups in `get_param_groups(lr, weight_decay, fix_decay=...)`.
3. Check trainable parameters before and after `unfreeze_phase()`. It runs even
   with zero frozen epochs. Wrappers such as LoRA need phase methods that preserve
   their own trainable parameters. For selective fine-tuning, the flag read by
   the factory is `--indices`. The shared `--unfreeze_indices` flag is legacy.
4. Exercise a [small fold](training.md#run-one-small-fold). Check that saved
   predictions align with candidate tokens, then restore the checkpoint with
   the new entry point before relying on [ensemble export](release.md).

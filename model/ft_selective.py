"""Selective fine-tuning with optional cached inputs to the trainable suffix."""
import ast
import torch

from utils import get_esm
from training import parser, create_loss, run_training
from token_classifier_base import TokenClassifier, TokenClassifierConfig
from dataclasses import dataclass, field
from torch.nn import Module
from transformers.modeling_outputs import BaseModelOutput
from embedding_cache import blocks, finish_backbone

@dataclass
class SelectiveFinetuningClassifierConfig(TokenClassifierConfig):
    unfreeze_indices : list[int]|str = field(default_factory= lambda : [-1])
    dropout_rate = 0

class SelectiveFinetuningClassifier(TokenClassifier):
    def __init__(self, config: SelectiveFinetuningClassifierConfig, base_model: Module) -> None:
        super().__init__(config, base_model)
        base_hidden_size = base_model.config.hidden_size if 'hidden_size' in base_model.config else base_model.config.d_model
        self.classifier = torch.nn.Linear(base_hidden_size, config.n_labels)
        self.init_weights(self.classifier)
        self.set_base_requires_grad(False)

        self.set_indexed_layers_grad(config.unfreeze_indices, True)

        # Overrides dropout in the unfrozen base model layers
        self.set_dropout_unfrozen()

    def forward(self, input_ids=None, attention_mask=None, cached_embeddings=None, cache_layer=None, **kwargs):
        if cached_embeddings is None:
            return super().forward(input_ids=input_ids, attention_mask=attention_mask, **kwargs)

        hidden = cached_embeddings.to(dtype=self.classifier.weight.dtype)
        hidden = finish_backbone(self.base, hidden, attention_mask, cache_layer)
        features = self.classifier_features(hidden, **kwargs)
        return self.classifier(features), BaseModelOutput(last_hidden_state=hidden)

    def set_indexed_layers_grad(self, indices: list[int] | str, req_grad_value: bool):
        layers = blocks(self.base)
        if indices == 'all':
            self.modified_indices = range(len(layers))
            self.set_base_requires_grad(req_grad_value)
            return
        self.modified_indices = set(indices)
        for i in self.modified_indices:
            layers[i].requires_grad_(req_grad_value)

    def set_dropout_unfrozen(self):
        root = blocks(self.base)
        for i in self.modified_indices:
            self.set_dropout_prob(root[i], self.config.dropout_rate)
    

def create_model(args):
    indices = 'all' if args.indices == 'all' else ast.literal_eval(args.indices)
    if getattr(args, 'embedding_cache', None) and indices == 'all':
        raise ValueError('--indices all trains the token embeddings and cannot use --embedding_cache')
    esm, tokenizer = get_esm(args.type)
    config = SelectiveFinetuningClassifierConfig(n_labels=1,loss=create_loss(args), unfreeze_indices=indices,
                                                 base_type=args.type, dropout_rate=args.dropout)
    model = SelectiveFinetuningClassifier(base_model=esm, config=config)

    return model, tokenizer

def main(args):
    if getattr(args, 'embedding_cache', None) and args.release:
        raise ValueError('Use ordinary training with release splits instead of --release for cached embeddings')
    run_training(args, create_model)
    
def add_indices_argument(parser):
    parser.add_argument('--indices', default="[-1]", help='Indices of base model layers to be unfrozen. Input "all" to unfreeze the whole base model.')

def add_arguments(parser):
    add_indices_argument(parser)
    parser.add_argument('--embedding_cache', help='Directory created by compute_embeddings.py --before_layer')
    
if __name__ == '__main__':
    add_arguments(parser)
    args = parser.parse_args()
    main(args)

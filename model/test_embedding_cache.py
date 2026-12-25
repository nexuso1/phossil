"""Offline regression tests. Run from model/ with ../venv/bin/python test_embedding_cache.py."""

import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from transformers import EsmConfig, EsmModel, EsmTokenizer

from data_loading import prep_batch
from embedding_cache import EmbeddingCache, precompute
from ft_selective import SelectiveFinetuningClassifier, SelectiveFinetuningClassifierConfig


class CacheTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        vocab = Path(folder.name) / 'vocab.txt'
        vocab.write_text('<cls>\n<pad>\n<eos>\n<unk>\nS\nT\nY\nA\n<mask>\n')
        self.tokenizer = EsmTokenizer(str(vocab))
        config = EsmConfig(vocab_size=9, hidden_size=16, num_hidden_layers=4,
                           num_attention_heads=2, intermediate_size=32, pad_token_id=1,
                           mask_token_id=8, token_dropout=True, position_embedding_type='rotary',
                           attention_probs_dropout_prob=0, hidden_dropout_prob=0)
        self.base = EsmModel(config).eval()
        self.args = Namespace(type='tiny', before_layer=-3, device='cpu', dtype='float32',
                              batch_size=1, out_folder=folder.name, embedding_cache=folder.name,
                              modify_prob=0)
        # Reorder and repad overlapping chunks. Labels are always local to the row.
        self.data = pd.DataFrame({'sequence': ['SATY', 'TYAAST', 'SATY']})
        self.rows = [(1, 'TYAAST', [0, 1, -1, -1, 0, 1]), (0, 'SATY', [1, -1, 0, 1])]

    def model(self, indices):
        config = SelectiveFinetuningClassifierConfig(1, torch.nn.BCEWithLogitsLoss(), indices)
        return SelectiveFinetuningClassifier(config, self.base)

    def test_selective_gradients_and_warmup(self):
        precompute(self.args, self.data, self.base, self.tokenizer)
        self.assertEqual(len(list(Path(self.args.out_folder).glob('*.npy'))), 2)
        model = self.model([1, -1])
        cache = EmbeddingCache.for_training(self.args, model)
        live = prep_batch(self.rows, self.tokenizer)
        cached = prep_batch(self.rows, self.tokenizer, embedding_cache=cache)
        for key in live:
            torch.testing.assert_close(live[key], cached[key])
        model.freeze_phase()
        model.train_predict(**cached)[0].backward()
        self.assertTrue(all(p.grad is None for p in self.base.parameters()))
        self.assertIsNotNone(model.classifier.weight.grad)
        model.unfreeze_phase()

        model.zero_grad()
        loss, logits, _ = model.train_predict(**live)
        loss.backward()
        gradients = {k: p.grad for k, p in model.named_parameters() if p.grad is not None}
        model.zero_grad()
        with patch.object(self.base.encoder.layer[0], 'forward', side_effect=AssertionError('prefix ran')):
            cached_loss, cached_logits, _ = model.train_predict(**cached)
            cached_loss.backward()
        valid = live['attention_mask'].bool()
        torch.testing.assert_close(cached_logits[valid], logits[valid])
        torch.testing.assert_close(cached_loss, loss)
        for name, param in model.named_parameters():
            torch.testing.assert_close(param.grad, gradients.get(name))
        self.assertEqual([any(p.grad is not None for p in block.parameters())
                          for block in self.base.encoder.layer], [False, True, False, True])

    def test_head_only_half_precision(self):
        self.args.before_layer = 4
        self.args.dtype = 'float16'
        precompute(self.args, self.data, self.base, self.tokenizer)
        model = self.model([])
        cache = EmbeddingCache.for_training(self.args, model)
        batch = prep_batch(self.rows, self.tokenizer, embedding_cache=cache)
        self.assertEqual(batch['cached_embeddings'].dtype, torch.float16)
        with patch.object(self.base.encoder.layer[-1], 'forward', side_effect=AssertionError('prefix ran')):
            model.train_predict(**batch)[0].backward()
        self.assertIsNotNone(model.classifier.weight.grad)

    def test_incompatible_inputs(self):
        precompute(self.args, self.data, self.base, self.tokenizer)
        with self.assertRaisesRegex(ValueError, 'skipped'):
            EmbeddingCache.for_training(self.args, self.model([-4]))
        full = self.model('all')
        full.freeze_phase()
        full.unfreeze_phase()
        self.assertTrue(all(p.requires_grad for p in self.base.parameters()))
        with self.assertRaisesRegex(ValueError, 'skipped'):
            EmbeddingCache.for_training(self.args, full)
        model = self.model([-1])
        cache = EmbeddingCache.for_training(self.args, model)
        with self.assertRaises(FileNotFoundError):
            prep_batch([(0, 'SATS', [1, -1, 0, 1])], self.tokenizer, embedding_cache=cache)
        self.args.modify_prob = 0.1
        with self.assertRaisesRegex(ValueError, 'modify_prob'):
            EmbeddingCache.for_training(self.args, model)
        self.args.modify_prob = 0
        self.args.type = 'other'
        with self.assertRaisesRegex(ValueError, 'Incompatible'):
            EmbeddingCache.for_training(self.args, model)

    def test_resume_and_validate_arrays(self):
        precompute(self.args, self.data, self.base, self.tokenizer)
        with patch.object(self.base.embeddings, 'forward', side_effect=AssertionError('recomputed')):
            precompute(self.args, self.data, self.base, self.tokenizer)
        cache = EmbeddingCache.for_training(self.args, self.model([-1]))
        for path in cache.folder.glob('*.npy'):
            np.save(path, np.zeros((1, cache.width), dtype=cache.dtype))
        with self.assertRaisesRegex(ValueError, 'Invalid cached embedding'):
            prep_batch(self.rows, self.tokenizer, embedding_cache=cache)
        self.args.before_layer = -2
        with self.assertRaisesRegex(ValueError, 'Incompatible'):
            precompute(self.args, self.data, self.base, self.tokenizer)


if __name__ == '__main__':
    unittest.main()

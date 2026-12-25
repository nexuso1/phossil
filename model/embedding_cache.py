"""Per-sequence inputs to a transformer block, including BOS and EOS, without padding."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch


def blocks(base):
    return base.encoder.layer if hasattr(base, 'encoder') else base.transformer.blocks


def run_blocks(base, hidden, attention_mask, start, stop):
    """Run [start, stop) with the same padding mask as the pretrained backbone."""
    layers = blocks(base)
    if hasattr(base, 'encoder'):
        mask = attention_mask
        if base.config._attn_implementation != 'flash_attention_2':
            mask = base.get_extended_attention_mask(mask, mask.shape)
        for i in range(start, stop):
            hidden = layers[i](hidden, attention_mask=mask)
            if isinstance(hidden, tuple):
                hidden = hidden[0]
    else:
        # ESM-C uses chain 0 for the sequence and -1 for padding.
        if base._use_flash_attn:
            raise ValueError('Cached ESM-C training requires SDPA or eager attention')
        sequence_id = None if attention_mask.all() else attention_mask.long() - 1
        for i in range(start, stop):
            hidden, _ = layers[i](hidden, sequence_id)
    return hidden


def finish_backbone(base, hidden, attention_mask, start):
    hidden = run_blocks(base, hidden, attention_mask, start, len(blocks(base)))
    norm = base.encoder.emb_layer_norm_after if hasattr(base, 'encoder') else base.transformer.norm
    return norm(hidden)


def cache_metadata(base, model_type, layer, dtype):
    depth = len(blocks(base))
    if type(layer) is not int or not 0 <= layer <= depth:
        raise ValueError(f'Invalid cache boundary {layer} for {depth} transformer blocks')
    if dtype not in ('float16', 'float32'):
        raise ValueError(f'Unsupported cache dtype {dtype}')
    config = base.config
    return dict(version=1, model_type=model_type.lower(), revision=getattr(config, '_commit_hash', None),
                depth=depth, width=config.hidden_size if hasattr(config, 'hidden_size') else config.d_model,
                before_layer=layer, dtype=dtype)


class EmbeddingCache:
    """Small, picklable cache descriptor for DataLoader workers. No model or open files."""

    def __init__(self, folder, metadata):
        self.folder = Path(folder)
        self.metadata = metadata
        self.layer = metadata['before_layer']
        self.width = metadata['width']
        self.dtype = metadata['dtype']
        self.prefix = json.dumps(metadata, sort_keys=True).encode()

    @classmethod
    def for_training(cls, args, model):
        if args.modify_prob:
            raise ValueError('--modify_prob changes the input and cannot be used with --embedding_cache')
        path = Path(args.embedding_cache) / 'cache.json'
        if not path.is_file():
            raise ValueError(f'Missing {path}. Run compute_embeddings.py --before_layer first')
        meta = json.loads(path.read_text())
        expected = cache_metadata(model.base, args.type, meta.get('before_layer'), meta.get('dtype'))
        if meta != expected:
            raise ValueError(f'Incompatible embedding cache in {path}: expected {expected}, found {meta}')
        layer = meta['before_layer']
        indices = model.config.unfreeze_indices
        depth = meta['depth']
        if indices == 'all' or any(i % depth < layer for i in indices):
            raise ValueError(f'--indices {indices} would train weights skipped by the cache before layer {layer}')
        print(f'Using {path} (skipping {layer} frozen blocks)')
        return cls(path.parent, meta)

    def path(self, sequence, token_ids):
        # A chunk's full context determines its representation. IDs and row numbers
        # can repeat across datasets, folds or different chunking schemes.
        key = hashlib.sha256(self.prefix + sequence.encode() + token_ids.numpy().tobytes()).hexdigest()
        return self.folder / f'{key}.npy'

    def load_batch(self, sequences, input_ids):
        hidden = np.zeros((*input_ids.shape, self.width), dtype=self.dtype)
        for i, sequence in enumerate(sequences):
            length = len(sequence) + 2
            path = self.path(sequence, input_ids[i, :length])
            if not path.is_file():
                raise FileNotFoundError(f'Missing cached embedding {path}. Check --prot_info and --before_layer')
            array = np.load(path, allow_pickle=False)
            if array.shape != (length, self.width) or array.dtype != self.dtype:
                raise ValueError(f'Invalid cached embedding {path}: {array.shape}, {array.dtype}')
            hidden[i, :length] = array
        return torch.from_numpy(hidden)


@torch.no_grad()
def precompute(args, data, base, tokenizer):
    """Export a reusable frozen prefix of the pretrained model, independently per chunk."""
    depth = len(blocks(base))
    layer = args.before_layer
    if layer < 0:
        layer += depth
    meta = cache_metadata(base, args.type, layer, args.dtype)
    cache = EmbeddingCache(args.out_folder, meta)
    cache.folder.mkdir(parents=True, exist_ok=True)
    manifest = cache.folder / 'cache.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != meta:
            raise ValueError(f'Incompatible cache in {manifest}. Use a separate --out_folder')
    else:
        manifest.write_text(json.dumps(meta, indent=2))

    sequences = data.sequence.drop_duplicates().tolist()
    n_tokens = sum(len(sequence) + 2 for sequence in sequences)
    size = n_tokens * cache.width * np.dtype(cache.dtype).itemsize
    print(f'Caching inputs to layer {layer} of {depth} for {len(sequences)} unique sequences '
          f'({size / 2**30:.2f} GiB of {cache.dtype} embeddings)')
    for start in range(0, len(sequences), args.batch_size):
        batch = sequences[start:start + args.batch_size]
        tokens = tokenizer(batch, padding='longest', return_tensors='pt')
        paths = []
        for i, sequence in enumerate(batch):
            length = len(sequence) + 2
            if tokens.attention_mask[i].sum() != length or not tokens.attention_mask[i, :length].all():
                raise ValueError('Expected one token per residue with BOS, EOS and right padding')
            paths.append(cache.path(sequence, tokens.input_ids[i, :length]))
        if all(path.exists() for path in paths):
            continue

        tokens = tokens.to(args.device)
        embed = base.embeddings if hasattr(base, 'encoder') else base.embed
        hidden = run_blocks(base, embed(tokens.input_ids), tokens.attention_mask, 0, layer)
        arrays = hidden.to(device='cpu', dtype=getattr(torch, cache.dtype)).numpy()
        for sequence, path, array in zip(batch, paths, arrays):
            if path.exists():
                continue
            # Interrupted exports can be resumed without reading partially written arrays.
            with NamedTemporaryFile(dir=cache.folder, delete=False) as tmp:
                np.save(tmp, array[:len(sequence) + 2], allow_pickle=False)
            Path(tmp.name).replace(path)
        print(f'{start + len(batch)}/{len(sequences)} sequences', end='\r')
    print(f'\nSaved embedding cache to {cache.folder}')

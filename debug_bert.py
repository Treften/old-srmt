"""Inspect gradients and memory dependencies in the SRMT BERT core."""

import argparse
import json
import pickle
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch
import numpy as np

from srmt.bert_core import BertTransformerCore


def load_saved_model(checkpoint, trusted=False):
    if trusted:
        return torch.load(checkpoint, map_location='cpu', weights_only=False)['model']
    # Some Sample Factory checkpoints also store NumPy scalar metrics.
    scalar = np._core.multiarray.scalar if hasattr(np, '_core') else np.core.multiarray.scalar
    numpy_types = [(scalar, 'numpy.core.multiarray.scalar'), np.dtype]
    numpy_types.extend(type(np.dtype(name)) for name in ('float64', 'float32', 'int64', 'int32', 'bool'))
    safe_globals = getattr(torch.serialization, 'safe_globals', None)
    try:
        with safe_globals(numpy_types) if safe_globals else nullcontext():
            return torch.load(checkpoint, map_location='cpu', weights_only=True)['model']
    except pickle.UnpicklingError as exc:
        raise RuntimeError('Could not load checkpoint with weights_only=True. '
                           'For your own trusted checkpoint, pass --trusted-checkpoint.') from exc


def weight_changes(first, second, trusted=False):
    a, b = load_saved_model(first, trusted), load_saved_model(second, trusted)
    changes = {}
    for name, value in a.items():
        if name.startswith('core.') and name in b and torch.is_tensor(value):
            delta = (value.float() - b[name].float()).norm().item()
            changes[name] = delta
    return changes


def inspect_core(config, checkpoint=None, trusted=False):
    cfg = SimpleNamespace(**config)
    width = cfg.core['core_hidden_size']
    input_size = config.get('encoder', {}).get('hidden_size', width)
    torch.manual_seed(42)
    core = BertTransformerCore(cfg, input_size).eval()
    if checkpoint:
        state = {key[len('core.'):]: value for key, value in load_saved_model(checkpoint, trusted).items()
                 if key.startswith('core.')}
        core.load_state_dict(state, strict=True)

    batch, agents = 4, 2
    current = torch.randn(batch, input_size, requires_grad=True)
    memory = torch.randn(batch, width, requires_grad=True)
    shared = torch.randn(batch, agents * width, requires_grad=True)
    history = torch.randn(batch, 8 * width, requires_grad=True)
    output, _, extra = core(current, None, agent_memory=memory,
                            global_memory=shared, history_seq=history)
    # A fixed random projection avoids a constant loss after LayerNorm.
    policy_probe = (output * torch.randn_like(output)).sum()
    named = list(core.named_parameters())
    grads = torch.autograd.grad(policy_probe, [p for _, p in named],
                                retain_graph=True, allow_unused=True)
    groups = {}
    for (name, _), grad in zip(named, grads):
        if name.startswith('core_transformer.attention.'):
            group = 'self_attention'
        elif name.startswith('core_transformer.'):
            group = 'feed_forward'
        else:
            group = name.split('.')[0]
        entry = groups.setdefault(group, {'with_grad': 0, 'without_grad': 0, 'norm_squared': 0.0})
        if grad is None:
            entry['without_grad'] += 1
        else:
            if not torch.isfinite(grad).all():
                raise RuntimeError(f'Non-finite gradient in {name}')
            entry['with_grad'] += 1
            entry['norm_squared'] += grad.detach().float().square().sum().item()
    for entry in groups.values():
        entry['norm'] = entry.pop('norm_squared') ** 0.5

    def sensitivity(tensor, inputs):
        grad, = torch.autograd.grad((tensor * torch.randn_like(tensor)).sum(), inputs,
                                    retain_graph=True, allow_unused=True)
        return None if grad is None else grad.detach().float().norm().item()

    return {
        'policy_gradient_groups': groups,
        'policy_from_current': sensitivity(output, current),
        'policy_from_agent_memory': sensitivity(output, memory),
        'policy_from_global_memory': sensitivity(output, shared),
        'new_memory_from_current': sensitivity(extra['agent_new_memory'], current),
        'attention_shape': list(core.last_self_attention.shape),
        'cross_attention_shape': list(core.last_cross_attention.shape) if core.last_cross_attention is not None else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', help='Experiment directory containing config.json')
    parser.add_argument('--checkpoint', help='Optional trusted checkpoint path for the saved configuration')
    parser.add_argument('--trusted-checkpoint', action='store_true',
                        help='Allow pickle loading only for checkpoints you trust')
    parser.add_argument('--compare-checkpoint', help='Compare core weights with another checkpoint')
    parser.add_argument('--compare-masks', action='store_true',
                        help='Compare causal and bidirectional attention with the same checkpoint')
    args = parser.parse_args()
    if args.checkpoint and not args.experiment:
        parser.error('--checkpoint requires --experiment')
    if args.compare_checkpoint and not args.checkpoint:
        parser.error('--compare-checkpoint requires --checkpoint')
    if args.compare_masks and not args.checkpoint:
        parser.error('--compare-masks requires --checkpoint')
    torch.set_num_threads(1)
    if args.experiment:
        config = json.loads((Path(args.experiment) / 'config.json').read_text(encoding='utf-8'))
    else:
        config = {'core': {'core_hidden_size': 16, 'num_attention_heads': 4,
                           'max_position_embeddings': 16384, 'add_cross_attention': True},
                  'core_memory': True, 'use_global_memory': True, 'bert_dropout': 0.0}
    if args.compare_masks:
        results = {
            f'causal={causal}': inspect_core(dict(config, bert_causal=causal), args.checkpoint, args.trusted_checkpoint)
            for causal in (False, True)
        }
        if args.compare_checkpoint:
            results['weight_changes'] = weight_changes(args.checkpoint, args.compare_checkpoint, args.trusted_checkpoint)
    elif args.checkpoint:
        results = {'saved_configuration': inspect_core(config, args.checkpoint, args.trusted_checkpoint)}
        if args.compare_checkpoint:
            results['weight_changes'] = weight_changes(args.checkpoint, args.compare_checkpoint, args.trusted_checkpoint)
    else:
        results = {}
        for pre_norm in (False, True):
            for causal in (False, True):
                for readout in (False, True):
                    variant = dict(config, bert_pre_norm=pre_norm, bert_causal=causal,
                                   bert_memory_readout=readout)
                    name = f'pre_norm={pre_norm},causal={causal},readout={readout}'
                    results[name] = inspect_core(variant)
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()

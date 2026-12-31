"""Evaluate two SRMT checkpoints on the same sequence of environment seeds."""

import argparse
import json
import math
from argparse import Namespace
from pathlib import Path
from statistics import mean

from example import create_custom_env
from srmt.inference import AttnCoreMemInference, AttnCoreMemInferenceConfig
from srmt.preprocessing import follower_preprocessor
from utils.eval_utils import run_episode


def evaluate(path, checkpoint_type, seeds, map_name, deterministic,
             zero_agent_memory=False, zero_global_memory=False, bert_memory_scale_override=None):
    config = AttnCoreMemInferenceConfig(
        path_to_weights=path, checkpoint_type=checkpoint_type,
        seed=seeds[0], deterministic=deterministic,
        zero_agent_memory=zero_agent_memory, zero_global_memory=zero_global_memory,
        bert_memory_scale_override=bert_memory_scale_override,
    )
    agent = AttnCoreMemInference(config)
    episodes = []
    for seed in seeds:
        config.seed = seed
        env = create_custom_env(Namespace(animation=False, map_name=map_name, seed=seed))
        env = follower_preprocessor(env, config)
        try:
            metrics = run_episode(env, agent)
        finally:
            env.close()
        if 'CSR' not in metrics or 'ISR' not in metrics:
            raise RuntimeError(f"Episode {seed} returned no CSR or ISR: {metrics}")
        episodes.append({
            'seed': seed,
            **{key: float(metrics[key]) for key in ('CSR', 'ISR', 'ep_length', 'makespan', 'SoC')
               if key in metrics},
        })
    summary = {
        key: mean(episode[key] for episode in episodes if key in episode)
        for key in ('CSR', 'ISR', 'ep_length', 'makespan', 'SoC')
        if any(key in episode for episode in episodes)
    }
    successful = [episode for episode in episodes if episode['CSR'] >= 1.0]
    if successful:
        for key in ('ep_length', 'makespan', 'SoC'):
            values = [episode[key] for episode in successful if key in episode]
            if values:
                summary[f'{key}_successful'] = mean(values)
    return {'summary': summary, 'episodes': episodes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpt', required=True, help='GPT experiment directory')
    parser.add_argument('--bert', required=True, help='BERT experiment directory')
    parser.add_argument('--gpt-checkpoint', choices=('best', 'latest'), default='latest')
    parser.add_argument('--bert-checkpoint', choices=('best', 'latest'), default='best')
    parser.add_argument('--map-name', default='bottlenecks9-v_corr-8_len')
    parser.add_argument('--seed', type=int, default=5)
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--deterministic', action='store_true')
    parser.add_argument('--zero-agent-memory', action='store_true',
                        help='Zero agent memory inputs at every evaluation step')
    parser.add_argument('--zero-global-memory', action='store_true',
                        help='Zero global memory inputs at every evaluation step')
    parser.add_argument('--bert-memory-scale', type=float, default=None,
                        help='Override the second model’s BERT readout scale during evaluation')
    parser.add_argument('--output', help='Optional JSON output path')
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('--episodes must be positive')
    if args.bert_memory_scale is not None and (
            not math.isfinite(args.bert_memory_scale) or args.bert_memory_scale < 0):
        parser.error('--bert-memory-scale must be finite and nonnegative')
    seeds = list(range(args.seed, args.seed + args.episodes))
    results = {
        'map_name': args.map_name,
        'deterministic': args.deterministic,
        'zero_agent_memory': args.zero_agent_memory,
        'zero_global_memory': args.zero_global_memory,
        'bert_memory_scale': args.bert_memory_scale,
        'gpt': evaluate(args.gpt, args.gpt_checkpoint, seeds, args.map_name, args.deterministic,
                        args.zero_agent_memory, args.zero_global_memory),
        'bert': evaluate(args.bert, args.bert_checkpoint, seeds, args.map_name, args.deterministic,
                         args.zero_agent_memory, args.zero_global_memory, args.bert_memory_scale),
    }
    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(json.dumps({name: results[name]['summary'] for name in ('gpt', 'bert')}, indent=2))


if __name__ == '__main__':
    main()

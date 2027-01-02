"""Split the supplied maze layouts reproducibly into train and test files."""

import argparse
import random
import re
from pathlib import Path

import yaml


class LiteralDumper(yaml.SafeDumper):
    pass


def represent_string(dumper, value):
    return dumper.represent_scalar('tag:yaml.org,2002:str', value,
                                   style='|' if '\n' in value else None)


LiteralDumper.add_representer(str, represent_string)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train-fraction', type=float, default=0.8)
    args = parser.parse_args()
    if not 0 < args.train_fraction < 1:
        parser.error('--train-fraction must be between 0 and 1')

    folder = Path(__file__).resolve().parent / 'env'
    maps = yaml.safe_load((folder / 'mazes.yaml').read_text(encoding='utf-8'))
    if len(maps) < 2 or len(set(maps.values())) != len(maps):
        raise ValueError('Expected at least two distinct maze layouts')
    if not all(re.fullmatch(r'validation-mazes-seed-\d+', key) for key in maps):
        raise ValueError('Unexpected maze names in mazes.yaml')

    keys = sorted(maps)
    random.Random(args.seed).shuffle(keys)
    n_train = max(1, min(len(keys) - 1, round(len(keys) * args.train_fraction)))
    for split, selected in [('train', keys[:n_train]), ('test', keys[n_train:])]:
        result = {
            key.replace('validation-mazes-seed-', f'mazes-{split}-seed-', 1): maps[key]
            for key in sorted(selected)
        }
        path = folder / f'mazes_{split}.yaml'
        path.write_text(yaml.dump(result, Dumper=LiteralDumper, sort_keys=False,
                                  allow_unicode=True), encoding='utf-8')
        print(f'{path}: {len(result)} maps')


if __name__ == '__main__':
    main()

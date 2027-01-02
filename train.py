from sys import argv

from srmt.training_config import ExperimentBtlnck, ExperimentMazes
from srmt.training_utils import run, create_sf_config
import logging

def recursive_update(experiment: dict, key, value):
    if key in experiment:
        experiment[key] = value
        return True
    else:
        for k, v in experiment.items():
            if isinstance(v, dict):
                if recursive_update(v, key, value):
                    return True
        return False


def update_dict(target_dict, keys, values):
    for key, value in zip(keys, values):
        if recursive_update(target_dict, key, value):
            print(f'Updated {key} to {value}')
        else:
            raise KeyError(f'Could not find {key} in experiment')


def parse_args_to_items(argv_):
    keys = []
    values = []

    for arg in argv_[1:]:
        key, value = arg.split('=')
        key = key.replace('--', '')

        keys.append(key)
        values.append(value)

    return keys, values


def main():
    #logging.getLogger().setLevel(logging.ERROR)
    #logging.getLogger("sample_factory").setLevel(logging.ERROR)
    keys, values = parse_args_to_items(list(argv))
    if 'preset' in keys:
        index = keys.index('preset')
        preset = values.pop(index)
        keys.pop(index)
    else:
        preset = 'btlnck'
    presets = {'btlnck': ExperimentBtlnck, 'mazes': ExperimentMazes}
    if preset not in presets:
        raise ValueError(f'Unknown preset {preset!r}. Choose from {tuple(presets)}')
    experiment = presets[preset]()
    experiment = create_sf_config(experiment).__dict__
    update_dict(experiment, keys, values)
    run(config=experiment)


if __name__ == '__main__':
    main()

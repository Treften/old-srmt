# Shared Recurrent Memory Transformer

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/Aloriosa/srmt/blob/main/LICENSE)

This work was done in collaboration of AIRI, DeepPavlov.ai, and London Institute for Mathematical Sciences.

## Installation

Create a conda environment from the export file:
```bash
conda env create -f srmt_env_export.yml
```
## Training

**SRMT** training is done with the `train.py` script.
To modify the default training configuration values, one can use the command line arguments corresponding to the names of variables in `srmt/training_config.py`. 

### Mazes training

Select the Mazes preset explicitly. The default preset remains Bottlenecks.

```bash
python train.py \
    --preset=mazes \
    --experiment=mazes_gpt \
    --attn_core=true \
    --use_rnn=false \
    --core_memory=true \
    --use_global_memory=true
```

The preset uses 64 agents, observation radius 5, soft collisions and restarts
at targets. It selects `mazes-train-*` from `env/mazes_train.yaml`. The remaining
layouts are in `env/mazes_test.yaml` and are selected with `mazes-test-.+`.
Both files were split from the original `env/mazes.yaml` with seed 42, using
102 training and 26 test layouts. The numeric suffix identifies the original
`validation-mazes-seed-*` map. To reproduce the split, run
`python split_mazes.py --seed=42 --train-fraction=0.8`.

For evaluation with two Mazes checkpoints, use the test pattern explicitly:

```bash
python compare_cores.py \
    --gpt experiments/train_dir/mazes_gpt \
    --bert experiments/train_dir/mazes_bert \
    --gpt-checkpoint=latest --bert-checkpoint=latest \
    --map-name='mazes-test-.+' --map-per-episode --episodes=26 --seed=5 \
    --deterministic --output=mazes_comparison.json
```

`--map-per-episode` cycles through matching maps in sorted order. With 26
episodes each test map is evaluated once. Without it, maps are sampled at reset.

The source file originally labels all layouts as validation maps. Training on
the train split consumes those layouts. Use `--preset=btlnck` for Bottlenecks.

### BERT core

The default core remains GPT-2. To train the bidirectional BERT version, select
`core_backbone=bert` and enable attention history and memory:

```bash
python train.py --experiment=srmt_bert --core_backbone=bert --attn_core=true --core_memory=true --use_global_memory=true
```

Use `--core_backbone=gpt` to select the original core explicitly. The BERT core
uses the same observation encoder and memory interface. It operates on continuous
features and trains from scratch without a tokenizer or pretrained language model.
Its checkpoints have different parameters from GPT checkpoints, so use a separate
experiment directory. Evaluation reads the backbone from the checkpoint's
`config.json`.

For PPO training, `bert_dropout` controls dropout in the BERT layer and shared
memory attention. It defaults to zero to keep rollout and learner predictions
consistent for the same weights and inputs. `bert_memory_readout=true` adds the
projected memory token to the policy representation. This gives `mem_head` a
direct gradient from the policy and value losses. It changes the model's forward
pass, so use a new experiment directory when enabling it.

```bash
python train.py --experiment=bert_ppo_readout --core_backbone=bert --attn_core=true --core_memory=true --use_global_memory=true --bert_dropout=0 --bert_memory_readout=true
```

The readout does not backpropagate through earlier rollout steps. The Sample
Factory learner consumes stored memory as input. To isolate the effects, also
run with `bert_memory_readout=false` under a different experiment name.

### Memory ablation during evaluation

`compare_cores.py` accepts `--zero-agent-memory` and `--zero-global-memory`.
Each option zeros the corresponding input on every inference step for both
models. Checkpoints and model architecture remain unchanged. Omit both flags
for the baseline, or pass either or both to evaluate the other three modes.

```bash
python compare_cores.py \
    --gpt experiments/train_dir/nak64 \
    --bert experiments/train_dir/bert_scale01 \
    --gpt-checkpoint=latest \
    --bert-checkpoint=best \
    --episodes 20 --seed 5 --deterministic \
    --zero-agent-memory --output zero_agent.json
```

For direct inference, set `zero_agent_memory=True` or
`zero_global_memory=True` in `AttnCoreMemInferenceConfig`. History remains
enabled. Zeroing global memory leaves the attention module active, so its
output can still include learned biases. In GPT, agent ablation retains the
zero memory token to keep global attention available.

To override the BERT readout coefficient for evaluation, pass
`--bert-memory-scale` to `compare_cores.py`. It applies to the second model
and requires a BERT checkpoint trained with `bert_memory_readout=true`.
The saved checkpoint and training configuration remain unchanged. A value of
zero disables the direct readout contribution while leaving memory inputs active.

```bash
python compare_cores.py --gpt experiments/train_dir/vvm62 \
    --bert experiments/train_dir/bert_scale01 --bert-checkpoint=latest \
    --bert-memory-scale=0 --deterministic --output scale0.json
```

For direct inference, use `bert_memory_scale_override=0.0` in
`AttnCoreMemInferenceConfig`.

`bert_memory_scale` controls the fixed coefficient applied to the projected
memory in the policy representation. Its default is `1.0` for compatibility
with existing checkpoints. It only affects the forward pass when
`bert_memory_readout=true`. For a smaller contribution, train a separate run:

```bash
python train.py --experiment=bert_readout_scale01 --core_backbone=bert --attn_core=true --use_rnn=false --core_memory=true --use_global_memory=true --bert_dropout=0 --bert_memory_readout=true --bert_memory_scale=0.1 --target_reward=true --positive_reward=true --intrinsic_target_reward=0.005 --seed=42
```

### Residual core

The `resnet` backbone uses residual blocks on the encoder's feature vectors.
It pools history with increasing weights for recent observations, reads shared
memory with multi-head attention, and writes a new memory vector from the
processed features. The memory projection also contributes to the policy
representation so it receives a direct gradient from PPO losses.

```bash
python train.py --experiment=resnet_core --core_backbone=resnet --attn_core=true --use_rnn=false --core_memory=true --use_global_memory=true --resnet_core_blocks=2 --resnet_core_expansion=2 --resnet_core_dropout=0 --target_reward=true --positive_reward=true --intrinsic_target_reward=0.005 --seed=42
```

`resnet_core_blocks` sets the number of residual blocks and
`resnet_core_expansion` sets their hidden width multiplier. This core operates
on vectors produced by the existing convolutional observation encoder. Use a
separate experiment directory for its checkpoints.

### BERT normalization and attention experiment

`bert_pre_norm` moves the self-attention, feed-forward and global cross-attention
normalizations before their respective sublayers. `bert_causal` applies a strict
causal mask to self-attention. With the memory token first, that token cannot
read later observation or history tokens through self-attention. Global cross
attention still reads the previous shared memory.

Both switches default to `false` so existing checkpoints retain their behavior.
Train each configuration in a separate directory. The following commands use
the bottleneck settings from the BERT comparison:

```bash
python train.py --experiment=bert_pre_norm --core_backbone=bert --attn_core=true --core_memory=true --use_global_memory=true --bert_dropout=0 --bert_memory_readout=false --bert_pre_norm=true --bert_causal=false --positive_reward=true --intrinsic_target_reward=0.005 --seed=42
python train.py --experiment=bert_causal --core_backbone=bert --attn_core=true --core_memory=true --use_global_memory=true --bert_dropout=0 --bert_memory_readout=false --bert_pre_norm=false --bert_causal=true --positive_reward=true --intrinsic_target_reward=0.005 --seed=42
python train.py --experiment=bert_pre_norm_causal --core_backbone=bert --attn_core=true --core_memory=true --use_global_memory=true --bert_dropout=0 --bert_memory_readout=false --bert_pre_norm=true --bert_causal=true --positive_reward=true --intrinsic_target_reward=0.005 --seed=42
```

Compare with the original `rebert` run only after confirming its remaining
training settings match. Select checkpoints on validation maps and report results
on held-out maps using the same evaluation seeds.

### Inspect BERT gradients

```bash
python debug_bert.py --experiment experiments/train_dir/rebert
python debug_bert.py --experiment experiments/train_dir/rebert --checkpoint experiments/train_dir/rebert/checkpoint_p0/best_000000560_9175040_CSR_1.000.pth
python debug_bert.py --experiment experiments/train_dir/rebert --checkpoint experiments/train_dir/rebert/checkpoint_p0/best_000000560_9175040_CSR_1.000.pth --compare-checkpoint experiments/train_dir/rebert/checkpoint_p0/checkpoint_000000000_0.pth
```

The script uses synthetic inputs and a random projection of the core output as a
gradient probe. Without a checkpoint it compares the normalization, causal mask
and memory readout settings. With a checkpoint it uses the saved configuration
and weights. Older PyTorch versions may not support loading NumPy metrics from
checkpoints with `weights_only=True`. The optional comparison reports the L2
change in each core parameter between checkpoints.
For checkpoints you created and trust, add `--trusted-checkpoint` if your
PyTorch version cannot load the stored NumPy metrics. This enables pickle
loading for every checkpoint passed to the command. Pickle files can execute
code when loaded, so do not use this flag with untrusted files.

### Compare checkpoints

Evaluate GPT and BERT on the same environment seeds. The defaults select the
latest GPT checkpoint and the best BERT checkpoint.

```bash
python compare_cores.py --gpt experiments/train_dir/nak64 --bert experiments/train_dir/rebert --episodes 20 --seed 5 --output comparison.json
```

Use `--deterministic` to select the most likely action. The report includes
per-episode results and mean metrics. Metrics with the `_successful` suffix
are averaged over episodes where all agents reached their targets.

For example, SRMT with reward functions from the [paper](https://arxiv.org/abs/2501.13200) is trained as follows.

Sparse reward function:
```bash
python train.py --experiment=<name of the folder to store checkpoints> --attn_core=true --use_rnn=false --core_memory=true --const_reward=true --intrinsic_target_reward=0 --seed=<random seed>
```
Dense reward function:
```bash
python3 train.py --experiment=<name of the folder to store checkpoints> --attn_core=true --use_rnn=false --core_memory=true --const_reward=true --seed=<random seed>
```
Moving Negative reward function:
```bash
python3 train.py --experiment=<name of the folder to store checkpoints> --attn_core=true --use_rnn=false --core_memory=true --any_move_reward=true --seed=<random seed>
```
Directional reward function:
```bash
python3 train.py --experiment=<name of the folder to store checkpoints> --attn_core=true --use_rnn=false --core_memory=true --target_reward=true --positive_reward=true --intrinsic_target_reward=0.005 --seed=<random seed>
```
Directional Negative reward function:
```bash
python3 train.py --experiment=<name of the folder to store checkpoints> --attn_core=true --use_rnn=false --core_memory=true --target_reward=true --reversed_reward=true --seed=<random seed>
```


### Evaluation 
To evaluate the trained model on the test set of environments, use:
```bash
python eval.py
```

## Episode Visualization

To run a single episode with the trained **SRMT** agents and produce an animation:

```bash
python3 example.py
```

The animation will be stored in the folder containing the experiment checnkpoints.

To avoid performance issues, it is recommended to set the following environment variables restricting Numpy CPU threads to 1:

```bash
export OMP_NUM_THREADS="1" 
export MKL_NUM_THREADS="1" 
export OPENBLAS_NUM_THREADS="1"
```

## Citation

```
@misc{sagirova2025srmtsharedmemorymultiagent,
      title={SRMT: Shared Memory for Multi-agent Lifelong Pathfinding}, 
      author={Alsu Sagirova and Yuri Kuratov and Mikhail Burtsev},
      year={2025},
      eprint={2501.13200},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2501.13200}, 
}
```

## Acknowledgements

The repository is inspired by the [Learn to Follow](https://github.com/AIRI-Institute/learn-to-follow) repository.

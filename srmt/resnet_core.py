"""Residual network core for SRMT with shared memory attention."""

import torch
from torch import nn
from sample_factory.model.core import ModelCore
from sample_factory.utils.typing import Config

from srmt.model import CoreConfig


class ResidualBlock(nn.Module):
    """A pre-normalized residual block for vector features."""

    def __init__(self, width: int, expansion: int, dropout: float):
        super().__init__()
        self.branch = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width * expansion, width),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.branch(x)


class ResnetCore(ModelCore):
    """Residual SRMT core. History is pooled and shared memory is read by attention."""

    def __init__(self, cfg: Config, input_size: int):
        super().__init__(cfg)
        if not cfg.attn_core:
            raise ValueError('ResnetCore requires attn_core=true for the SRMT interface')
        self.core_cfg = CoreConfig(**cfg.core)
        self.use_memory = cfg.core_memory
        width = self.core_cfg.core_hidden_size
        heads = self.core_cfg.num_attention_heads
        self.input_projection = nn.Identity() if input_size == width else nn.Linear(input_size, width)
        self.history_projection = nn.Linear(width, width, bias=False)
        self.memory_projection = nn.Linear(width, width, bias=False) if self.use_memory else None

        self.global_attention = None
        if self.use_memory and cfg.use_global_memory and self.core_cfg.add_cross_attention:
            if width % heads:
                raise ValueError('core_hidden_size must be divisible by num_attention_heads')
            self.query_norm = nn.LayerNorm(width)
            self.shared_norm = nn.LayerNorm(width)
            self.global_attention = nn.MultiheadAttention(
                width, heads, dropout=cfg.resnet_core_dropout, batch_first=True,
            )

        self.blocks = nn.Sequential(*[
            ResidualBlock(width, cfg.resnet_core_expansion, cfg.resnet_core_dropout)
            for _ in range(cfg.resnet_core_blocks)
        ])
        self.output_norm = nn.LayerNorm(width)
        self.mem_head = nn.Linear(width, width, bias=False) if self.use_memory else None
        self.rnn_placeholder = nn.Linear(width, 1, bias=False)
        self.last_cross_attention = None

    def forward(self, head_output, rnn_states, agent_memory=None, global_memory=None,
                history_seq=None, **kwargs):
        current = self.input_projection(head_output)
        batch, width = current.shape
        x = current
        history = None
        if history_seq is not None:
            history = history_seq.reshape(batch, -1, width)
            if history.size(1):
                # Give recent observations more weight in the history summary.
                weights = torch.arange(1, history.size(1) + 1, device=x.device, dtype=x.dtype)
                weights = weights / weights.sum()
                x = x + self.history_projection((history * weights[None, :, None]).sum(dim=1))
        if self.memory_projection is not None and agent_memory is not None:
            x = x + self.memory_projection(agent_memory.reshape(batch, width))

        self.last_cross_attention = None
        if self.global_attention is not None and global_memory is not None:
            shared = self.shared_norm(global_memory.reshape(batch, -1, width))
            context, weights = self.global_attention(
                self.query_norm(x).unsqueeze(1), shared, shared,
                need_weights=True, average_attn_weights=False,
            )
            x = x + context.squeeze(1)
            self.last_cross_attention = weights.detach()

        x = self.output_norm(self.blocks(x))
        extra = {}
        if self.mem_head is not None:
            new_memory = self.mem_head(x)
            # Share the write projection with the policy path for PPO gradients.
            x = x + new_memory
            extra['agent_new_memory'] = new_memory
            extra['global_memory'] = global_memory
        if history is not None:
            updated = torch.cat([history[:, 1:], current.unsqueeze(1)], dim=1)
            extra['new_history_seq'] = updated.flatten(start_dim=1)
        return x, self.rnn_placeholder(x), extra

    def get_out_size(self):
        return self.core_cfg.core_hidden_size

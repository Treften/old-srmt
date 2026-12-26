"""Bidirectional BERT core for SRMT. The original GPT core lives in model.py."""

import torch
from torch import nn
from sample_factory.model.core import ModelCore
from sample_factory.utils.typing import Config
from transformers import BertConfig
from transformers.models.bert.modeling_bert import BertLayer

from srmt.model import CoreConfig


class BertTransformerCore(ModelCore):
    """SRMT core with bidirectional attention and optional shared memory attention.

    The forward arguments and return values follow TransformerCore. Inputs are
    continuous encoder features, so no BERT tokenizer or vocabulary is needed.
    """

    def __init__(self, cfg: Config, input_size: int):
        super().__init__(cfg)
        self.core_cfg = CoreConfig(**cfg.core)
        self.use_memory = cfg.core_memory
        self.use_global_memory = cfg.use_global_memory
        self.bert_variant = getattr(cfg, 'bert_variant', 'current')
        legacy = self.bert_variant in ('legacy', 'legacy_norm')
        hidden_size = self.core_cfg.core_hidden_size
        num_heads = self.core_cfg.num_attention_heads
        if hidden_size % num_heads:
            raise ValueError("core_hidden_size must be divisible by num_attention_heads")
        if legacy and input_size != hidden_size:
            raise ValueError("Legacy BERT requires encoder size to match core_hidden_size")

        bert_config = BertConfig(
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            intermediate_size=4 * hidden_size,
            max_position_embeddings=self.core_cfg.max_position_embeddings,
            is_decoder=False,
            add_cross_attention=False,
        )
        # BertLayer returns attention probabilities with the eager implementation.
        bert_config._attn_implementation = "eager"
        self.input_projection = (
            nn.Identity() if input_size == hidden_size else nn.Linear(input_size, hidden_size)
        )
        self.wpe = nn.Embedding(self.core_cfg.max_position_embeddings, hidden_size)
        if self.bert_variant == 'legacy_norm':
            self.input_layer_norm = nn.LayerNorm(hidden_size, eps=bert_config.layer_norm_eps)
        elif not legacy:
            self.input_norm = nn.LayerNorm(hidden_size, eps=bert_config.layer_norm_eps)
        self.input_dropout = nn.Dropout(bert_config.hidden_dropout_prob if self.bert_variant != 'legacy' else 0.0)
        self.core_transformer = BertLayer(bert_config)

        self.global_cross_attention = None
        self.cross_attention_norm = None
        if legacy or (self.use_memory and self.use_global_memory and self.core_cfg.add_cross_attention):
            self.global_cross_attention = nn.MultiheadAttention(
                hidden_size, num_heads, dropout=0.0 if legacy else bert_config.attention_probs_dropout_prob,
                batch_first=True,
            )
            self.cross_attention_norm = nn.LayerNorm(hidden_size, eps=1e-5 if legacy else bert_config.layer_norm_eps)

        self.rnn_placeholder = nn.Linear(hidden_size, 1, bias=False)
        if self.use_memory:
            self.mem_head = nn.Linear(hidden_size, hidden_size, bias=False)
        self.last_self_attention = None
        self.last_cross_attention = None

    def forward(self, head_output, rnn_states, agent_memory=None, global_memory=None,
                history_seq=None, **kwargs):
        # One observation per batch item, as in the GPT core.
        current = self.input_projection(head_output).unsqueeze(1)
        batch_size, _, hidden_size = current.shape
        tokens = []
        has_agent_memory = self.use_memory and agent_memory is not None
        legacy = self.bert_variant in ('legacy', 'legacy_norm')
        if legacy and has_agent_memory:
            # Older checkpoints used the all-zero memory as the first-step marker.
            has_agent_memory = bool(torch.count_nonzero(agent_memory).item())
        if has_agent_memory:
            tokens.append(agent_memory.reshape(batch_size, 1, hidden_size))

        history = None
        if history_seq is not None:
            history = history_seq.reshape(batch_size, -1, hidden_size)
            tokens.append(history)
        tokens.append(current)
        inputs = torch.cat(tokens, dim=1)
        if inputs.size(1) > self.core_cfg.max_position_embeddings:
            raise ValueError("Core sequence exceeds max_position_embeddings")

        positions = torch.arange(inputs.size(1), device=inputs.device).unsqueeze(0)
        hidden = inputs + self.wpe(positions)
        if self.bert_variant == 'legacy_norm':
            hidden = self.input_layer_norm(hidden)
        elif not legacy:
            hidden = self.input_norm(hidden)
        hidden = self.input_dropout(hidden)
        # Encoder mode has no causal mask. Every token can attend to every other token.
        outputs = self.core_transformer(hidden_states=hidden, output_attentions=True)
        hidden = outputs[0]
        self.last_self_attention = outputs[1].detach()
        self.last_cross_attention = None

        if (self.global_cross_attention is not None and global_memory is not None
                and (not legacy or (has_agent_memory and self.use_global_memory))):
            shared = global_memory.reshape(batch_size, -1, hidden_size)
            cross, weights = self.global_cross_attention(
                hidden, shared, shared, need_weights=True, average_attn_weights=False,
            )
            hidden = self.cross_attention_norm(hidden + cross)
            self.last_cross_attention = weights.detach()

        core_out = hidden[:, -1:]
        rnn_out = self.rnn_placeholder(core_out).squeeze(1)
        extra = {}
        if self.use_memory:
            # With no previous token, initialize memory from the current output.
            memory_token = hidden[:, :1] if has_agent_memory else core_out
            extra['agent_new_memory'] = self.mem_head(memory_token).squeeze(1)
            extra['global_memory'] = global_memory
        if history is not None:
            updated = torch.cat([history[:, 1:], current], dim=1)
            extra['new_history_seq'] = updated.flatten(start_dim=1)
        return core_out.squeeze(1), rnn_out, extra

    def get_out_size(self) -> int:
        return self.core_cfg.core_hidden_size

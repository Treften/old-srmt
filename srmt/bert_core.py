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
        hidden_size = self.core_cfg.core_hidden_size
        num_heads = self.core_cfg.num_attention_heads
        if hidden_size % num_heads:
            raise ValueError("core_hidden_size must be divisible by num_attention_heads")
        dropout = getattr(cfg, 'bert_dropout', 0.0)
        self.memory_readout = getattr(cfg, 'bert_memory_readout', False)
        self.memory_scale = getattr(cfg, 'bert_memory_scale', 1.0)
        self.pre_norm = getattr(cfg, 'bert_pre_norm', False)
        self.causal = getattr(cfg, 'bert_causal', False)
        if self.memory_readout and not self.use_memory:
            raise ValueError("bert_memory_readout requires core_memory=true")

        bert_config = BertConfig(
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            intermediate_size=4 * hidden_size,
            max_position_embeddings=self.core_cfg.max_position_embeddings,
            hidden_dropout_prob=dropout,
            attention_probs_dropout_prob=dropout,
            is_decoder=False,
            add_cross_attention=False,
        )
        # BertLayer returns attention probabilities with the eager implementation.
        bert_config._attn_implementation = "eager"
        self.input_projection = (
            nn.Identity() if input_size == hidden_size else nn.Linear(input_size, hidden_size)
        )
        self.wpe = nn.Embedding(self.core_cfg.max_position_embeddings, hidden_size)
        self.input_norm = nn.LayerNorm(hidden_size, eps=bert_config.layer_norm_eps)
        self.input_dropout = nn.Dropout(bert_config.hidden_dropout_prob)
        self.core_transformer = BertLayer(bert_config)

        self.global_cross_attention = None
        self.cross_attention_norm = None
        if self.use_memory and self.use_global_memory and self.core_cfg.add_cross_attention:
            self.global_cross_attention = nn.MultiheadAttention(
                hidden_size, num_heads, dropout=bert_config.attention_probs_dropout_prob,
                batch_first=True,
            )
            self.cross_attention_norm = nn.LayerNorm(hidden_size, eps=bert_config.layer_norm_eps)

        self.rnn_placeholder = nn.Linear(hidden_size, 1, bias=False)
        if self.use_memory:
            self.mem_head = nn.Linear(hidden_size, hidden_size, bias=False)
        self.last_self_attention = None
        self.last_cross_attention = None

    def _run_bert_layer(self, hidden):
        mask = None
        if self.causal:
            length = hidden.size(1)
            blocked = torch.ones(length, length, dtype=torch.bool, device=hidden.device).triu(1)
            mask = torch.zeros(length, length, dtype=hidden.dtype, device=hidden.device)
            mask = mask.masked_fill(blocked, torch.finfo(hidden.dtype).min)[None, None]

        layer = self.core_transformer
        if not self.pre_norm:
            attention_output, weights = layer.attention(hidden, attention_mask=mask, output_attentions=True)
            return layer.output(layer.intermediate(attention_output), attention_output), weights

        # Reuse the BERT projections and move each LayerNorm before its sublayer.
        attention = layer.attention
        normalized = attention.output.LayerNorm(hidden)
        outputs = attention.self(normalized, attention_mask=mask, output_attentions=True)
        hidden = hidden + attention.output.dropout(attention.output.dense(outputs[0]))
        normalized = layer.output.LayerNorm(hidden)
        feed_forward = layer.output.dense(layer.intermediate(normalized))
        hidden = hidden + layer.output.dropout(feed_forward)
        return hidden, outputs[1]

    def forward(self, head_output, rnn_states, agent_memory=None, global_memory=None,
                history_seq=None, **kwargs):
        # One observation per batch item, as in the GPT core.
        current = self.input_projection(head_output).unsqueeze(1)
        batch_size, _, hidden_size = current.shape
        tokens = []
        has_agent_memory = self.use_memory and agent_memory is not None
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
        hidden = self.input_dropout(self.input_norm(inputs + self.wpe(positions)))
        hidden, attention = self._run_bert_layer(hidden)
        self.last_self_attention = attention.detach()
        self.last_cross_attention = None
        # print(
        #     self.last_self_attention[0, :, -1, :]
        #     .mean(dim=0)
        #     .detach()
        #     .cpu()
        #     .numpy()
        # )

        if self.global_cross_attention is not None and global_memory is not None:
            shared = global_memory.reshape(batch_size, -1, hidden_size)
            query = self.cross_attention_norm(hidden) if self.pre_norm else hidden
            cross, weights = self.global_cross_attention(
                query, shared, shared, need_weights=True, average_attn_weights=False,
            )
            hidden = hidden + cross if self.pre_norm else self.cross_attention_norm(hidden + cross)
            self.last_cross_attention = weights.detach()

        core_out = hidden[:, -1:]
        extra = {}
        if self.use_memory:
            # With no previous token, initialize memory from the current output.
            memory_token = hidden[:, :1] if has_agent_memory else core_out
            new_memory = self.mem_head(memory_token)
            if self.memory_readout:
                # PPO consumes stored memory as a constant. Include the write
                # projection in the policy path so it receives a direct gradient.
                core_out = core_out + self.memory_scale * new_memory
            extra['agent_new_memory'] = new_memory.squeeze(1)
            extra['global_memory'] = global_memory
        rnn_out = self.rnn_placeholder(core_out).squeeze(1)
        if history is not None:
            updated = torch.cat([history[:, 1:], current], dim=1)
            extra['new_history_seq'] = updated.flatten(start_dim=1)
        return core_out.squeeze(1), rnn_out, extra

    def get_out_size(self) -> int:
        return self.core_cfg.core_hidden_size

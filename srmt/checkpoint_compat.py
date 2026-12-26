"""Resolve the SRMT core architecture from checkpoint parameter names."""


def resolve_core_config(config: dict, state_dict: dict) -> dict:
    """Return a copy of the config matching the saved core, including older runs."""
    resolved = dict(config)
    keys = state_dict.keys()
    is_bert = any(key.endswith('core_transformer.attention.self.query.weight') for key in keys)
    is_gpt = any(key.endswith('core_transformer.attn.c_attn.weight') for key in keys)

    if is_bert:
        resolved['core_backbone'] = 'bert'
        if any(key.endswith('core.input_layer_norm.weight') for key in keys):
            resolved['bert_variant'] = 'legacy_norm'
        elif any(key.endswith('core.input_norm.weight') for key in keys):
            resolved['bert_variant'] = 'current'
        else:
            resolved['bert_variant'] = 'legacy'
    elif is_gpt:
        resolved['core_backbone'] = 'gpt'

    return resolved

"""Hugging Face loader for copy64 checkpoints with two resized decoder layers."""
from torch import nn

from .modeling_copia import CopiaConfig, CopiaLM


class LayoutConfig(CopiaConfig):
    model_type = "neox_copia_layout"

    def __init__(self, layout_layer=0, **kwargs):
        super().__init__(**kwargs)
        if layout_layer not in (0, 7) or layout_layer + 1 >= self.num_hidden_layers:
            raise ValueError("Expected the L00 or L07 layout")
        if self.num_attention_heads <= 7 or self.hidden_size % self.num_attention_heads:
            raise ValueError("Invalid attention dimensions")
        self.layout_layer = layout_layer


class LayoutLM(CopiaLM):
    config_class = LayoutConfig

    def __init__(self, config):
        super().__init__(config)
        width = config.hidden_size
        dim = width // config.num_attention_heads
        # GPT-NeoX infers the head count from QKV width. Retain the original
        # head dimension, RoPE frequencies, scaling and residual width.
        for i, removed in enumerate((7, 1), start=config.layout_layer):
            block = self.gpt_neox.layers[i]
            inner = width - removed * dim
            mlp = config.intermediate_size + 2 * removed * dim
            block.attention.query_key_value = nn.Linear(width, 3 * inner, bias=config.attention_bias)
            block.attention.dense = nn.Linear(inner, width, bias=config.attention_bias)
            block.mlp.dense_h_to_4h = nn.Linear(width, mlp)
            block.mlp.dense_4h_to_h = nn.Linear(mlp, width)


LayoutConfig.register_for_auto_class()
LayoutLM.register_for_auto_class("AutoModelForCausalLM")

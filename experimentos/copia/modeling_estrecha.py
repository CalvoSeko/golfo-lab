"""Copia con consultas y claves más estrechas en los últimos bloques."""
import torch
from torch import nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb, eager_attention_forward

from .modeling_copia import CopiaConfig, CopiaLM


class EstrechaConfig(CopiaConfig):
    model_type = "neox_copia_estrecha"

    def __init__(self, narrow_layers=4, qk_dim=32, rotary_pct=1., **kwargs):
        super().__init__(rotary_pct=rotary_pct, **kwargs)
        head = self.hidden_size // self.num_attention_heads
        if not 1 <= narrow_layers <= self.num_hidden_layers:
            raise ValueError("Número de capas estrechas no válido")
        if not 0 < qk_dim < head or qk_dim % 2 or head % qk_dim:
            raise ValueError("La dimensión Q/K debe ser par y dividir la dimensión de V")
        if rotary_pct != 1. or self.rope_scaling is not None:
            raise ValueError("Esta variante usa RoPE completo sin reescalado")
        self.narrow_layers = narrow_layers
        self.qk_dim = qk_dim


class AtencionEstrecha(nn.Module):
    def __init__(self, config, dense):
        super().__init__()
        self.config = config
        self.is_causal = True
        self.heads = config.num_attention_heads
        self.v_dim = config.hidden_size // self.heads
        self.qk_dim = config.qk_dim
        self.scaling = self.qk_dim ** -0.5
        self.query_key_value = nn.Linear(config.hidden_size, self.heads * (2*self.qk_dim + self.v_dim),
                                         bias=config.attention_bias)
        nn.init.normal_(self.query_key_value.weight, std=config.initializer_range)
        if self.query_key_value.bias is not None:
            nn.init.zeros_(self.query_key_value.bias)
        self.dense = dense

    def forward(self, hidden_states, attention_mask=None, position_embeddings=None,
                head_mask=None, layer_past=None, **kwargs):
        if layer_past is not None:
            raise ValueError("Se necesita el prefijo completo")
        b, t, width = hidden_states.shape
        qkv = self.query_key_value(hidden_states).view(b, t, self.heads, -1).transpose(1, 2)
        q, k, v = qkv.split((self.qk_dim, self.qk_dim, self.v_dim), dim=-1)
        # Para RoPE de 32 dimensiones usamos las frecuencias pares de cada mitad de 64.
        stride = self.v_dim // self.qk_dim
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos[..., ::stride], sin[..., ::stride])
        impl = self.config._attn_implementation
        attention = eager_attention_forward if impl == "eager" else ALL_ATTENTION_FUNCTIONS[impl]
        result, weights = attention(self, q, k, v, attention_mask, scaling=self.scaling,
                                    dropout=self.config.attention_dropout if self.training else 0.,
                                    head_mask=head_mask)
        return self.dense(result.reshape(b, t, width)), weights


class EstrechaLM(CopiaLM):
    config_class = EstrechaConfig

    def __init__(self, config):
        super().__init__(config)
        for layer in self.gpt_neox.layers[-config.narrow_layers:]:
            layer.attention = AtencionEstrecha(config, layer.attention.dense)

    @torch.no_grad()
    def match_initial_weights(self, control):
        """Copia el inicio del control, nunca un checkpoint entrenado."""
        original = dict(control.named_parameters())
        heads = self.config.num_attention_heads
        head_dim = self.config.hidden_size // heads
        for name, target in self.named_parameters():
            src = original[name]
            if src.shape == target.shape:
                target.copy_(src)
            elif ".attention.query_key_value." in name:
                q, k, v = src.view(heads, 3, head_dim, *src.shape[1:]).unbind(1)
                stride = head_dim // self.config.qk_dim
                target.copy_(torch.cat((q[:, ::stride], k[:, ::stride], v), dim=1).reshape_as(target))
            elif ".mlp." in name:
                target[tuple(slice(n) for n in src.shape)].copy_(src)
            else:
                raise ValueError(f"Dimensiones incompatibles en {name}")


EstrechaConfig.register_for_auto_class()
EstrechaLM.register_for_auto_class("AutoModelForCausalLM")

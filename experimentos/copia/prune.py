"""Inference-only head removal for the full-width GPT-NeoX copy model."""
from copy import deepcopy

import torch
from torch import nn


def _replace(linear, weight, bias):
    linear.out_features, linear.in_features = weight.shape
    linear.weight = nn.Parameter(weight.contiguous(), requires_grad=False)
    if bias is not None:
        linear.bias = nn.Parameter(bias.contiguous(), requires_grad=False)


def _widen(mlp, extra, std):
    up, down = mlp.dense_h_to_4h, mlp.dense_4h_to_h
    rows = up.weight.new_empty(extra, up.in_features).normal_(std=std)
    _replace(up, torch.cat((up.weight, rows)), torch.cat((up.bias, up.bias.new_zeros(extra))))
    zeros = down.weight.new_zeros(down.out_features, extra)
    _replace(down, torch.cat((down.weight, zeros), dim=1), down.bias)


@torch.no_grad()
def compact(model, heads, *, means=None, reallocate=False):
    """Return a frozen copy with zero-based (layer, head) pairs removed.

    Optional means[L,H,D] replace the removed heads just before the output
    projection. The original config preserves RoPE and head size, so this
    per-layer layout is for in-memory evaluation only.
    """
    cfg = model.config
    count, width = cfg.num_attention_heads, cfg.hidden_size
    dim = width // count
    if cfg.model_type != "neox_copia" or count * dim != width:
        raise ValueError("Expected a full-width CopiaLM")
    if means is not None and means.shape != (cfg.num_hidden_layers, count, dim):
        raise ValueError("Expected calibration means shaped [layers, heads, head_dim]")
    removed = {}
    for i, h in heads:
        if not (0 <= i < cfg.num_hidden_layers and 0 <= h < count):
            raise ValueError("Layer or head index out of range")
        drop = removed.setdefault(i, set())
        if h in drop:
            raise ValueError("Repeated head")
        drop.add(h)
        if len(drop) == count:
            raise ValueError("Keep at least one head per layer")

    result = deepcopy(model).eval().requires_grad_(False)
    for i, drop in removed.items():
        layer = result.gpt_neox.layers[i]
        attn = layer.attention
        qkv, out = attn.query_key_value, attn.dense
        if qkv.out_features != 3 * width or out.in_features != width:
            raise ValueError("Apply all removals to the original dense model in one call")
        keep = [h for h in range(count) if h not in drop]
        # GPT-NeoX packs Q, K, V together inside each head.
        rows = qkv.weight.view(count, 3 * dim, width)[keep].flatten(0, 1)
        bias = None if qkv.bias is None else qkv.bias.view(count, 3 * dim)[keep].flatten()
        _replace(qkv, rows, bias)

        columns = out.weight.view(width, count, dim)
        bias = out.bias
        if means is not None:
            indices = sorted(drop)
            dtype = torch.float64 if columns.dtype == torch.float64 else torch.float32
            values = means[i].to(device=columns.device, dtype=dtype)[indices]
            offset = (columns[:, indices].to(dtype) * values).sum((1, 2))
            bias = (offset if bias is None else bias + offset).to(columns.dtype)
        _replace(out, columns[:, keep].flatten(1), bias)
        if reallocate:
            _widen(layer.mlp, 2 * dim * len(drop), cfg.initializer_range)
    return result

"""Train fresh copy64 layouts with the same attention and MLP budget at different depths."""
import torch

from .pilot import make_model, ref
from .prune import compact


REMOVALS = (7, 1)


@torch.no_grad()
def growth(net, layer: int) -> list[float]:
    """L2 norms of the newly allocated MLP output columns, in layer order."""
    start = net.config.intermediate_size
    dim = net.config.hidden_size // net.config.num_attention_heads
    norms = []
    for i, count in enumerate(REMOVALS, start=layer):
        extra = net.gpt_neox.layers[i].mlp.dense_4h_to_h.weight[:, start:]
        if extra.size(1) != 2 * dim * count:
            raise ValueError("Unexpected MLP width for this layout")
        norms.append(torch.linalg.vector_norm(extra.float()))
    return torch.stack(norms).tolist()


def fresh_model(layer: int, seed: int):
    """Use only the layer allocation from the frozen study. Start all weights from scratch."""
    if not 0 <= layer <= ref.MODEL["layers"] - len(REMOVALS):
        raise ValueError("Expected two consecutive layers, indexed from zero")
    torch.manual_seed(seed)
    with torch.device("cpu"):
        base = make_model()
    cfg = base.config
    heads = cfg.num_attention_heads
    dim = cfg.hidden_size // heads
    # Head labels are exchangeable at initialization. Keep the same prefix at every depth.
    drop = [(i, h) for i, n in enumerate(REMOVALS, start=layer) for h in range(heads - n, heads)]
    net = compact(base, drop, reallocate=True).requires_grad_(True).train()
    # Each removed head loses 3*dim QKV biases and gains 2*dim MLP biases.
    if ref.n_params(net) != ref.n_params(base) - len(drop) * dim:
        raise RuntimeError("Unexpected parameter count after reallocation")
    if net.embed_out.weight is not net.gpt_neox.embed_in.weight or not all(p.requires_grad for p in net.parameters()):
        raise RuntimeError("Expected tied embeddings and trainable weights")
    for i, n in enumerate(REMOVALS, start=layer):
        block = net.gpt_neox.layers[i]
        inner = (heads - n) * dim
        mlp = cfg.intermediate_size + 2 * n * dim
        if (block.attention.query_key_value.weight.shape != (3 * inner, cfg.hidden_size)
                or block.attention.dense.weight.shape != (cfg.hidden_size, inner)
                or block.mlp.dense_h_to_4h.weight.shape != (mlp, cfg.hidden_size)
                or block.mlp.dense_4h_to_h.weight.shape != (cfg.hidden_size, mlp)):
            raise RuntimeError(f"Unexpected layout in layer {i}")
    if any(growth(net, layer)):
        raise RuntimeError("New MLP output columns must start at zero")
    return net

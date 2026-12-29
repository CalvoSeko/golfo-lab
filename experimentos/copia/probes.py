"""Observaciones de coste acotado sobre los mismos prefijos de desarrollo."""
import math
import torch

from .weights import PESOS


@torch.inference_mode()
def inspect_model(net, docs):
    """Una ventana de hasta 256 objetivos por celda, sin cambiar el entrenamiento."""
    selected = [max((d for d in docs if d.lang == lang and d.source == source),
                    key=lambda d: len(d.tokens)) for lang in PESOS for source in ("web", "wiki")]
    length = min(256, net.config.max_position_embeddings, min(len(d.tokens) for d in selected))
    device = next(net.parameters()).device
    batch = torch.tensor([[1] + d.tokens[:length] for d in selected], device=device)
    x, y = batch[:, :-1], batch[:, 1:]
    layers = [{} for _ in net.gpt_neox.layers]

    def observe(i):
        def hook(module, inputs, outputs):
            layers[i]["residual_rms"] = outputs[0].float().square().mean().sqrt().item()
        return hook

    def activations(i):
        def hook(module, inputs):
            layers[i]["mlp_variance"] = inputs[0].float().var(unbiased=False).item()
        return hook

    def entropy(i):
        def hook(module, inputs, outputs):
            weights = outputs[1].float()
            layers[i]["entropy_bits_by_head"] = (torch.special.entr(weights).sum(-1)
                                                 .mean((0, 2)) / math.log(2)).tolist()
        return hook

    handles = []
    impl = net.config._attn_implementation
    try:
        # Solo la lectura de pesos de atención requiere la ruta explícita.
        net.config._attn_implementation = "eager"
        for i, block in enumerate(net.gpt_neox.layers):
            handles.append(block.register_forward_hook(observe(i)))
            # Transformers recoge las atenciones de las clases que reconoce.
            # Enganchar cada módulo también cubre los cuatro bloques personalizados.
            handles.append(block.attention.register_forward_hook(entropy(i)))
            handles.append(block.mlp.dense_4h_to_h.register_forward_pre_hook(activations(i)))
        net.gpt_neox(x, use_cache=False, output_attentions=True, return_dict=True)
        if any(len(layer.get("entropy_bits_by_head", [])) != net.config.num_attention_heads
               for layer in layers):
            raise RuntimeError("Faltan pesos de atención en el diagnóstico")
    finally:
        for handle in handles:
            handle.remove()
        net.config._attn_implementation = impl

    loss, vocab, gate, _ = net.token_losses(x, y)
    # P(repetición) incluye el vocabulario. La puerta por sí sola no predice ese evento.
    prob = net(input_ids=x).logits.exp()
    seen = torch.zeros_like(prob).scatter_(2, x.unsqueeze(-1), 1.).cumsum_(1).clamp_max_(1.)
    seen[:, :, 1] = 0
    predicted = (prob * seen).sum(2)
    positions = torch.arange(1, length+1, device=device)
    match = (y[:, :, None] == x[:, None, :]).tril()
    last = (match * positions).amax(-1)
    repeated = last > 0
    distance = positions + 1 - last
    groups = {"novel": ~repeated, "1-8": repeated & (distance <= 8),
              "9-64": repeated & (distance > 8) & (distance <= 64),
              "65+": repeated & (distance > 64)}
    metrics = {}
    for name, mask in groups.items():
        if mask.any():
            metrics[name] = dict(count=int(mask.sum()), nll=loss[mask].mean().item(),
                                 vocab_nll=vocab[mask].mean().item(), gate=gate[mask].mean().item(),
                                 bits_saved=(vocab-loss)[mask].mean().item()/math.log(2))
    calibration = []
    for bucket in range(10):
        mask = (predicted*10).long().clamp(0, 9) == bucket
        if mask.any():
            calibration.append(dict(bin=bucket, count=int(mask.sum()), predicted=predicted[mask].mean().item(),
                                    observed=repeated[mask].float().mean().item(), gate=gate[mask].mean().item()))
    return dict(tokens_per_cell=length, layers=layers, by_distance=metrics, repeat_calibration=calibration,
                repeat_brier=(predicted-repeated.float()).square().mean().item())

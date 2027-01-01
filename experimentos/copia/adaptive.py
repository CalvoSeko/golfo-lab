"""Dos reglas de copia y cambio simétrico de experto en cada ventana."""
import math

import torch


def _prior_p(p, q, reset, h):
    """Peso de P antes de cada predicción. p y q solo contienen tokens ya vistos."""
    # Cada matriz aplica primero la verosimilitud y luego el cambio de experto.
    # En EOS las filas idénticas descartan toda la evidencia anterior.
    x, y = p.double(), q.double()
    m = torch.stack(((1-h)*x, h*x, h*y, (1-h)*y), dim=-1).unflatten(-1, (2, 2))
    m.masked_fill_(reset[..., None, None], 0.5)
    m /= m.sum((-2, -1), keepdim=True)

    # Productos de prefijos en paralelo. Se puede reescalar cada producto
    # sin alterar el posterior. FP64 evita el redondeo de autocast en matmul.
    stride = 1
    while stride < m.size(1):
        joint = m[:, :-stride] @ m[:, stride:]
        joint /= joint.sum((-2, -1), keepdim=True)
        m = torch.cat((m[:, :stride], joint), dim=1)
        stride *= 2
    initial = p.new_full((p.size(0), 1), 0.5)
    return torch.cat((initial, m[..., 0].sum(-1).to(p.dtype)), dim=1)


@torch.inference_mode()
def adaptive_log_probs(model, ids, *, factor=1, second=1, odds=1., unmatched=1., paired=1.,
                       denominator=1024):
    """Log-probabilidades [B,T,V] del siguiente token, con reinicio por fila y EOS."""
    if not all(math.isfinite(x) and x > 0 for x in (factor, second, odds, unmatched, paired)):
        raise ValueError("Los multiplicadores deben ser positivos y finitos")
    if not math.isfinite(denominator) or denominator < 2:
        raise ValueError("La probabilidad de cambio debe estar en (0, 1/2]")
    if model.config.induction_bias:
        raise ValueError("P requiere un modelo de copia sin bonificación de inducción")

    logits, log_z, g, a = model.components(ids)
    vocab = (logits - log_z.unsqueeze(-1)).exp_()
    del logits
    eos = ids.eq(model.config.eos_token_id)
    # La columna 0 es la reserva. La columna j+1 copia ids[j].
    match = (ids[:, :, None] == ids[:, None, :-1]) & ~eos[:, None, :-1]
    b = a.clone()
    b[:, :, 2:] *= 1 + (factor - 1) * match.float()
    if second != 1 or paired != 1:
        pair = match[:, 1:, 1:] & match[:, :-1, :-1]
        b[:, 1:, 3:] *= 1 + (second - 1) * pair.float()
    b /= b.sum(-1, keepdim=True)
    if unmatched != 1 or paired != 1:
        # La atención original ya enmascara futuro, relleno y otros documentos.
        one = ((a[:, :, 2:] > 0) & match).any(-1)
        odds = torch.where(one, odds, odds * unmatched)
        if paired != 1:
            two = ((a[:, 1:, 3:] > 0) & pair).any(-1)
            odds[:, 1:] *= torch.where(two, paired, 1.)
    gq = odds * g / (1 - g + odds * g)

    # El token ids[t+1] actualiza la mezcla desde la posición t+1 en adelante.
    seen = ids[:, 1:]
    value = vocab[:, :-1].gather(-1, seen.unsqueeze(-1)).squeeze(-1)
    hits = seen[:, :, None] == ids[:, None, :]
    tiny = torch.finfo(vocab.dtype).tiny

    def evidence(gate, attn):
        copy = (attn[:, :-1, 1:] * hits).sum(-1)
        fallback = 1 - gate[:, :-1] * (1 - attn[:, :-1, 0])
        return (fallback * value + gate[:, :-1] * copy).clamp_min(tiny)

    w = _prior_p(evidence(g, a), evidence(gq, b), eos[:, 1:], 1 / denominator)
    # Una sola suma por índice para ambos punteros y todas las repeticiones.
    u, v = w * g, (1 - w) * gq
    base = w * (1 - g * (1 - a[:, :, 0])) + (1 - w) * (1 - gq * (1 - b[:, :, 0]))
    mass = u.unsqueeze(-1) * a[:, :, 1:] + v.unsqueeze(-1) * b[:, :, 1:]
    vocab.mul_(base.unsqueeze(-1))
    vocab.scatter_add_(-1, ids[:, None, :].expand_as(mass), mass)
    return vocab.clamp_min_(tiny).log_()

"""Reglas de lectura y mezclas causales. No se optimizan los pesos del modelo."""
from dataclasses import dataclass
import math

import numpy as np
import torch


@dataclass(frozen=True)
class Rule:
    factor: int = 1      # bono por un predecesor coincidente
    second: int = 1      # bono adicional si también coincide el anterior
    odds: float = 1.0    # multiplicador de g/(1-g)
    unmatched: float = 1.0  # sin continuación previa del último token
    paired: float = 1.0     # con continuación previa de los dos últimos

    def __post_init__(self):
        if not all(math.isfinite(x) and x > 0 for x in
                   (self.factor, self.second, self.odds, self.unmatched, self.paired)):
            raise ValueError("Los multiplicadores deben ser positivos y finitos")


RULES = {**{f"one{k}": Rule(k) for k in (2, 4, 16, 64)},
         **{f"two{k}": Rule(k, k) for k in (2, 4, 16)},
         "half_gate": Rule(odds=.5), "double_gate": Rule(odds=2.)}


def statistics(model, x, y):
    """Una llamada por lote. x e y son ventanas sin máscara con relleno EOS a la derecha."""
    logits, log_z, g, a = model.components(x)
    v = (logits.gather(-1, y.unsqueeze(-1)).squeeze(-1) - log_z).double().exp()
    del logits
    correct = x[:, None, :] == y[:, :, None]
    match = (x[:, :, None] == x[:, None, :-1]) & (x[:, None, :-1] != model.config.eos_token_id)
    double = match[:, 1:, 1:] & match[:, :-1, :-1]
    # La reserva está en la columna 0. La columna j+1 copia x[j].
    one = a[:, :, 2:] * match
    two = a[:, 1:, 3:] * double
    def pad(z):
        return torch.nn.functional.pad(z, (1, 0))

    return torch.stack((v, g, a[:, :, 0], (a[:, :, 1:] * correct).sum(-1),
                        one.sum(-1), (one * correct[:, :, 1:]).sum(-1),
                        pad(two.sum(-1)), pad((two * correct[:, 1:, 2:]).sum(-1))), -1)


def probability(stats, rule):
    """Probabilidad del token observado, incluida la masa de la reserva."""
    v, g, sink, correct, one, hit1, two, hit2 = np.moveaxis(stats, -1, 0)
    extra1, extra2 = rule.factor - 1, rule.factor * (rule.second - 1)
    z = 1 + extra1 * one + extra2 * two
    # Solo depende del prefijo. Las masas de aciertos contienen el objetivo.
    odds = rule.odds
    if rule.unmatched != 1 or rule.paired != 1:
        odds *= np.where(two > 0, rule.paired, np.where(one > 0, 1., rule.unmatched))
    g = odds * g / (1 - g + odds * g)
    q = (1 - g + g * sink / z) * v + g * (correct + extra1 * hit1 + extra2 * hit2) / z
    if not np.all(np.isfinite(q) & (q > 0) & (q <= 1 + 1e-6)):
        raise ValueError("Probabilidad inválida en el reproductor")
    return q


def replay(p, q, lengths, scored, denominators):
    """[tiempo, ventanas] → pérdidas por ventana en nats. El prefijo se observa sin puntuar."""
    if p.ndim != 2 or p.shape != q.shape or not 1 <= len(p) <= 1000:
        raise ValueError("Forma incorrecta o contexto fuera de la prueba")
    if (lengths.shape != (p.shape[1],) or scored.shape != lengths.shape
            or not np.all((0 < scored) & (scored <= lengths) & (lengths <= len(p)))):
        raise ValueError("Sufijos no válidos")
    if any(d < 2 for d in denominators):
        raise ValueError("Tasa de cambio inválida")
    i = np.arange(len(p))[:, None]
    prefix = i < lengths - scored
    mask = ~prefix & (i < lengths)
    lp, lq = np.log(p), np.log(q)
    def total(x, where):
        return x.sum(0, where=where, dtype=np.float64)

    base, fixed = -total(lp, mask), -total(lq, mask)
    # Mezcla sin cambios de experto. Restar el logaritmo de la evidencia previa.
    a, b = total(lp, prefix), total(lq, prefix)
    static = np.logaddexp(a, b) - np.logaddexp(a - base, b - fixed)
    if not np.isfinite(base + fixed + static).all():
        raise ValueError("Pérdida no finita")
    results = {"base": base, "fixed": fixed, "static": static}
    h = 1. / np.array(denominators, dtype=np.float64)[:, None]
    w = np.full((len(h), p.shape[1]), .5)
    loss = np.zeros_like(w)
    for pt, qt, take in zip(p, q, mask):
        pred = w * pt + (1 - w) * qt
        loss -= np.where(take, np.log(pred), 0.)
        # Solo después de predecir se incorpora la evidencia de este token.
        w = h + (1 - 2*h) * (w * pt / pred)
    regret = loss - np.minimum(base, fixed)
    bound = -np.log(h) - scored * np.log1p(-h)
    if not np.all(np.isfinite(loss) & (regret <= bound + 1e-8)):
        raise ArithmeticError("El filtro numérico incumple la cota analítica")
    results.update(zip(denominators, loss))
    return results

import unittest
from unittest.mock import patch

import torch

from experimentos.copia.adaptive import _prior_p, adaptive_log_probs
from experimentos.copia.modeling_copia import CopiaConfig, CopiaLM


@torch.inference_mode()
def reference(model, ids, factor, second, odds, denominator):
    """Oráculo secuencial con dos distribuciones completas y masas conjuntas."""
    logits, _, gate, attn = model.components(ids)
    vocab = logits.double().softmax(-1)
    original = model(ids).logits.double().exp()
    result = torch.empty_like(vocab)
    eos, h = model.config.eos_token_id, 1 / denominator
    for row, tokens in enumerate(ids.tolist()):
        x = y = 0.5
        for i, current in enumerate(tokens):
            if current == eos:
                x = y = 0.5
            weights = attn[row, i].double()
            for j in range(1, i + 1):
                if current != eos and current == tokens[j-1]:
                    weights[j+1] *= factor
                    if j >= 2 and tokens[i-1] == tokens[j-2] != eos:
                        weights[j+1] *= second
            weights /= weights.sum()
            g = float(gate[row, i])
            g = odds * g / (1 - g + odds * g)
            q = vocab[row, i] * (1 - g + g * weights[0])
            for j in range(i + 1):
                q[tokens[j]] += g * weights[j+1]
            p = original[row, i]
            result[row, i] = (x * p + y * q) / (x + y)
            if i + 1 < len(tokens):
                t = tokens[i+1]
                x, y = x * p[t], y * q[t]
                x, y = (1-h)*x + h*y, h*x + (1-h)*y
    return result.log().float()


class Adaptive(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        config = CopiaConfig(vocab_size=16, hidden_size=16, num_hidden_layers=1,
                             num_attention_heads=2, intermediate_size=32, copy_dim=4,
                             max_position_embeddings=32, eos_token_id=1, rotary_pct=1.)
        self.net = CopiaLM(config).eval()
        self.ids = torch.tensor([[1, 2, 3, 4, 3, 5, 2, 3, 4, 1, 2, 3, 2, 3],
                                 [5, 6, 5, 6, 5, 7, 7, 7, 7, 7, 1, 1, 1, 1]])

    def test_oraculo_y_normalizacion(self):
        for params in (dict(factor=16, second=4, odds=2., denominator=1024),
                       dict(factor=1, second=8, odds=.5, denominator=4)):
            with self.subTest(**params):
                expected = reference(self.net, self.ids, **params)
                with patch.object(self.net, "components", wraps=self.net.components) as call:
                    actual = adaptive_log_probs(self.net, self.ids, **params)
                    call.assert_called_once_with(self.ids)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(actual.logsumexp(-1), torch.zeros_like(actual[..., 0]))

    def test_prefijos_e_identidad(self):
        torch.testing.assert_close(adaptive_log_probs(self.net, self.ids), self.net(self.ids).logits)
        params = dict(factor=8, second=16, odds=2., unmatched=.5, paired=4.)
        full = adaptive_log_probs(self.net, self.ids, **params)
        for n in (1, 2, 7, 8, 11):
            prefix = adaptive_log_probs(self.net, self.ids[:, :n], **params)
            torch.testing.assert_close(prefix, full[:, :n])

    def test_reinicio_en_eos(self):
        # Anulamos el tronco para aislar la memoria del filtro.
        with torch.no_grad():
            for param in self.net.parameters():
                param.zero_()
        ids = torch.tensor([[2, 3, 2, 3, 2, 3, 2, 3, 1, 2, 3, 2, 3]])
        params = dict(factor=16, second=4, odds=8.)
        full = adaptive_log_probs(self.net, ids, **params)
        suffix = adaptive_log_probs(self.net, ids[:, 8:], **params)
        torch.testing.assert_close(full[:, 8:], suffix)

    def test_ventana_larga(self):
        # Los productos de verosimilitudes sin normalizar se anularían.
        p = torch.tensor([[1e-35, .001, .2] * 333])
        q = torch.tensor([[.001, 1e-35, .1] * 333])
        h = 1 / 2048
        expected = [.5]
        for x, y in zip(p[0].tolist(), q[0].tolist()):
            a, b = expected[-1] * x, (1 - expected[-1]) * y
            expected.append(h + (1 - 2*h) * a / (a + b))
        actual = _prior_p(p, q, torch.zeros_like(p, dtype=torch.bool), h)
        torch.testing.assert_close(actual[0], torch.tensor(expected), atol=1e-7, rtol=0)

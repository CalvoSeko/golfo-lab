import tempfile
import unittest

import torch
from transformers import AutoModelForCausalLM

from experimentos.copia.modeling_copia import CopiaConfig, CopiaLM


class Copia(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        cfg = CopiaConfig(vocab_size=32, hidden_size=16, num_hidden_layers=2,
                          num_attention_heads=2, intermediate_size=32, copy_dim=4,
                          max_position_embeddings=32, eos_token_id=1, rotary_pct=1.0,
                          use_parallel_residual=False, tie_word_embeddings=True)
        self.net = CopiaLM(cfg).eval()
        self.ids = torch.tensor([[1, 5, 6, 5, 6, 1, 7, 7], [2, 4, 3, 5, 2, 4, 7, 1]])

    def test_causalidad_y_documentos(self):
        ids = self.ids
        out = self.net(ids).logits
        torch.testing.assert_close(out[:, :4], self.net(ids[:, :4]).logits)
        torch.testing.assert_close(out.exp().sum(-1), torch.ones_like(ids, dtype=torch.float))
        attn = self.net.components(ids)[-1]
        self.assertTrue((attn[:, :, 1:].triu(1) == 0).all())
        self.assertTrue((attn[0, [0, 5], 0] == 1).all())
        self.assertTrue((attn[0, 6:, 1:7] == 0).all())
        mask = torch.ones_like(ids)
        mask[0, :2] = 0
        mask[1, 6:] = 0
        attn = self.net.components(ids, mask)[-1]
        self.assertTrue((attn[0, :, 1:3] == 0).all())
        self.assertTrue((attn[1, 6:, 0] == 1).all())

    def test_perdida_y_gradiente(self):
        x, y = self.ids[:, :-1], self.ids[:, 1:]
        nll, vocab, gate, seen = self.net.token_losses(x, y)
        full = self.net(x).logits
        torch.testing.assert_close(nll, -full.gather(-1, y.unsqueeze(-1)).squeeze(-1))
        torch.testing.assert_close(nll.mean(), self.net(self.ids, labels=self.ids).loss)
        torch.testing.assert_close(nll[~seen], (vocab - torch.log1p(-gate))[~seen])
        self.assertTrue(seen[0, 3])
        self.assertFalse(seen[0, 5])
        nll.mean().backward()
        for p in (self.net.sink, self.net.qk.weight, self.net.gate.weight,
                  self.net.gpt_neox.embed_in.weight):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.norm().item(), 0)

    def test_suma_repeticiones_y_reserva(self):
        # Con pesos cero la puerta vale 1/33. Se reparten tres posiciones
        # y una reserva a partes iguales. El token 5 aparece dos veces.
        with torch.no_grad():
            for param in self.net.parameters():
                param.zero_()
        ids = torch.tensor([[1, 5, 6, 5]])
        probs = self.net(ids).logits.exp()
        expected = torch.full((32,), (1 - 3/132) / 32)
        expected[5] += 2/132
        expected[6] += 1/132
        torch.testing.assert_close(probs[0, -1], expected)
        torch.testing.assert_close(probs[0, 0], torch.full((32,), 1/32))

    def test_exportacion_hf(self):
        self.net.config.induction_bias = torch.log(torch.tensor(16.)).item()
        with tempfile.TemporaryDirectory() as output:
            self.net.save_pretrained(output)
            restored = AutoModelForCausalLM.from_pretrained(
                output, local_files_only=True, trust_remote_code=True)
            torch.testing.assert_close(self.net(self.ids).logits, restored(self.ids).logits)

    def test_induccion_causal(self):
        with torch.no_grad():
            for param in self.net.parameters():
                param.zero_()
        self.net.config.induction_bias = torch.log(torch.tensor(16.)).item()
        ids = torch.tensor([[1, 5, 6, 5, 8, 1, 5, 6]])
        attn = self.net.components(ids)[-1]
        self.assertAlmostEqual(attn[0, 3, 3].item(), 16/19, places=6)
        self.assertEqual(attn[0, 3, 5].item(), 0.)
        self.assertEqual(attn[0, 6, 3].item(), 0.)
        self.assertEqual(attn[0, 6, 0].item(), .5)
        mask = torch.ones_like(ids)
        mask[0, 1] = 0
        self.assertAlmostEqual(self.net.components(ids, mask)[-1][0, 3, 3].item(), 1/3, places=6)
        torch.testing.assert_close(attn[:, :4, :5], self.net.components(ids[:, :4])[-1])
        self.net.token_losses(ids[:, :-1], ids[:, 1:])[0].mean().backward()
        self.assertTrue(torch.isfinite(self.net.gate.weight.grad).all())

    def test_phrase_and_eos(self):
        self.net.config.induction_bias = torch.log(torch.tensor(16.)).item()
        self.net.config.two_tokens = True
        ids = torch.tensor([[1, 2, 3, 4, 3, 5, 2, 3, 1, 2, 3]])
        with torch.no_grad():
            for param in self.net.parameters():
                param.zero_()
        p = self.net.components(ids)[-1]
        # El token 4 sigue a 2 3. El 5 solo sigue a 3.
        self.assertAlmostEqual((p[0, 7, 4]/p[0, 7, 0]).item(), 256., places=4)
        self.assertAlmostEqual((p[0, 7, 6]/p[0, 7, 0]).item(), 16., places=4)
        self.assertEqual(p[0, 10, 4].item(), 0.)
        for n in (1, 2, 8):
            torch.testing.assert_close(p[:, :n, :n+1], self.net.components(ids[:, :n])[-1])
        self.net.token_losses(ids[:, :-1], ids[:, 1:])[0].mean().backward()
        self.assertTrue(torch.isfinite(self.net.gate.weight.grad).all())

    def test_detach_only_changes_gradient(self):
        def loss_and_grad():
            loss = self.net.token_losses(self.ids[:, :-1], self.ids[:, 1:])[0]
            return loss, torch.autograd.grad(loss.mean(), self.net.embed_out.weight)[0]
        original, grad = loss_and_grad()
        self.net.config.detach_gate_norm = True
        detached, changed = loss_and_grad()
        torch.testing.assert_close(original, detached, atol=0, rtol=0)
        self.assertGreater((grad-changed).norm().item(), 0)

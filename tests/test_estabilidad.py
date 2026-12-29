import unittest
from unittest.mock import patch

import torch

from experimentos.copia.pilot import learning_rate, make_model, ref
from experimentos.copia.stability import training_stats


class Estabilidad(unittest.TestCase):
    def test_salto_despues_del_calentamiento(self):
        curve = [dict(nll_on=loss, copy_weight=gate) for loss, gate in
                 [(10., .01), (9., .02), (8., .5), (7., .4), (7., .4), (7.5, .2),
                  (7., .1), (7., .1), (11., .95), (8., .5)]]
        stats = training_stats(curve)
        self.assertEqual(stats["rise_step"], 9)
        self.assertEqual(stats["max_rise"], 4.)
        self.assertEqual(stats["step6"], 7.5)
        self.assertEqual(stats["peak_copy_step"], 9)
        self.assertAlmostEqual(stats["max_copy_swing"], .85)

    def test_calendario(self):
        base = [ref.lr_at(i, 40) for i in range(40)]
        self.assertEqual([learning_rate(i, 40, 1) for i in range(40)], base)
        long = [learning_rate(i, 40, 8) for i in range(40)]
        self.assertEqual(long[:8], [ref.LR * i / 8 for i in range(1, 9)])
        self.assertEqual(max(long), max(base))
        self.assertEqual(long[-1], base[-1])
        self.assertTrue(all(b <= a for a, b in zip(long[7:], long[8:])))
        for invalid in (0, 39, 40):
            with self.assertRaises(ValueError):
                learning_rate(0, 40, invalid)

    def test_cero_solo_en_columnas_nuevas(self):
        sizes = dict(layers=4, width=64, heads=1, mlp=3072)
        with patch.object(ref, "MODEL", sizes), patch.object(ref, "VOCAB", 32):
            torch.manual_seed(101)
            base = make_model()
            torch.manual_seed(101)
            wide = make_model(wide=True)
            torch.manual_seed(101)
            zero = make_model(wide=True, zero_extra_output=True)
            with self.assertRaises(ValueError):
                make_model(zero_extra_output=True)
        old = dict(wide.named_parameters())
        for name, value in zero.named_parameters():
            if name.endswith("mlp.dense_4h_to_h.weight"):
                self.assertEqual(value.shape, (64, 3200))
                self.assertTrue(torch.equal(value[:, :3072], old[name][:, :3072]))
                self.assertEqual(value[:, 3072:].count_nonzero(), 0)
                self.assertGreater(old[name][:, 3072:].count_nonzero(), 0)
            else:
                self.assertTrue(torch.equal(value, old[name]), name)
        ids = torch.tensor([[1, 2, 5, 2, 4, 3]])
        with torch.no_grad():
            torch.testing.assert_close(zero(ids).logits, base(ids).logits)
        # Los pesos que empiezan a cero deben poder aprender.
        opt = torch.optim.AdamW(zero.parameters(), lr=ref.LR)
        for step in (1, 2):
            opt.zero_grad()
            zero.token_losses(ids[:, :-1], ids[:, 1:])[0].mean().backward()
            for block in zero.gpt_neox.layers:
                out = block.mlp.dense_4h_to_h.weight.grad[:, 3072:]
                inp = block.mlp.dense_h_to_4h.weight.grad[3072:]
                self.assertGreater(out.norm(), 0.)
                self.assertEqual(bool(inp.norm() > 0), step == 2)
            opt.step()

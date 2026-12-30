import unittest
from unittest.mock import patch

import torch

from experimentos.copia.pilot import causal_training, make_model, ref
from experimentos.copia.transfer_model import fresh_model, growth


class TransferModel(unittest.TestCase):
    def setUp(self):
        # Preserve the 12-head layout while making backward passes cheap on CPU.
        self.enterContext(patch.dict(ref.MODEL, layers=4, width=48, heads=12, mlp=96))
        self.enterContext(patch.object(ref, "VOCAB", 64))
        self.enterContext(patch.object(ref, "CTX", 16))

    def test_paired_initialization(self):
        torch.manual_seed(505)
        base = make_model()
        early = fresh_model(0, 505)
        late = fresh_model(2, 505)
        self.assertEqual(ref.n_params(early), ref.n_params(base) - 8 * 4)
        self.assertEqual(ref.n_params(late), ref.n_params(early))
        self.assertTrue(early.training)
        self.assertTrue(all(p.requires_grad and p.device.type == "cpu" for p in early.parameters()))
        self.assertIs(early.embed_out.weight, early.gpt_neox.embed_in.weight)
        self.assertTrue(torch.equal(early.embed_out.weight, base.embed_out.weight))
        self.assertFalse(torch.equal(early.embed_out.weight, fresh_model(0, 606).embed_out.weight))
        for i, kept in enumerate((5, 11, 12, 12)):
            original = base.gpt_neox.layers[i]
            block = early.gpt_neox.layers[i]
            self.assertTrue(torch.equal(block.attention.query_key_value.weight,
                                        original.attention.query_key_value.weight[:12 * kept]))
            self.assertTrue(torch.equal(block.attention.dense.weight,
                                        original.attention.dense.weight[:, :4 * kept]))
            self.assertEqual(block.mlp.dense_h_to_4h.out_features, 96 + 8 * (12 - kept))
            if i < 2:
                # Extra units share the same random draws regardless of their location.
                other = late.gpt_neox.layers[i + 2]
                self.assertTrue(torch.equal(block.mlp.dense_h_to_4h.weight[96:],
                                            other.mlp.dense_h_to_4h.weight[96:]))

    def test_first_update(self):
        net = fresh_model(1, 505)
        self.assertEqual(growth(net, 1), [0., 0.])
        ids = torch.tensor([[1, 3, 5, 6, 3, 2, 4], [1, 9, 2, 9, 3, 2, 6]])
        optimizer = torch.optim.SGD(net.parameters(), lr=.1)
        with causal_training(net):
            for step in (0, 1):
                optimizer.zero_grad(set_to_none=True)
                net.token_losses(ids[:, :-1], ids[:, 1:])[0].mean().backward()
                for block in net.gpt_neox.layers[1:3]:
                    up = block.mlp.dense_h_to_4h.weight.grad[96:]
                    down = block.mlp.dense_4h_to_h.weight.grad[:, 96:]
                    self.assertEqual(up.norm().item() > 0, bool(step))
                    self.assertGreater(down.norm().item(), 0)
                optimizer.step()
                self.assertTrue(all(isinstance(x, float) and x > 0 for x in growth(net, 1)))

    def test_invalid_depth(self):
        for i in (-1, 3):
            with self.assertRaises(ValueError):
                fresh_model(i, 505)
        with self.assertRaises(ValueError):
            growth(fresh_model(1, 505), 0)

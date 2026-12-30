from contextlib import ExitStack
import unittest

import torch

from experimentos.copia.modeling_copia import CopiaConfig, CopiaLM
from experimentos.copia.prune import compact


HEADS = [(2, 2), (0, 1), (2, 0)]


def intervene(model, ids, means):
    """Replace head outputs in the full model without changing any weights."""
    with ExitStack() as stack:
        for i, h in HEADS:
            def replace(module, inputs, layer=i, head=h):
                x = inputs[0].clone()
                x[..., head*8:(head+1)*8] = 0 if means is None else means[layer, head]
                return (x,)

            out = model.gpt_neox.layers[i].attention.dense
            stack.enter_context(out.register_forward_pre_hook(replace))
        return model(ids).logits


class Prune(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(202)
        config = CopiaConfig(vocab_size=48, eos_token_id=1, hidden_size=32, num_hidden_layers=3,
                             num_attention_heads=4, intermediate_size=64, max_position_embeddings=32,
                             use_parallel_residual=False, rotary_pct=1., hidden_act="gelu",
                             attention_bias=True, copy_dim=8, tie_word_embeddings=True,
                             attn_implementation="sdpa")
        self.net = CopiaLM(config).eval()
        with torch.no_grad():
            # Zero biases at initialization would hide slicing and folding errors.
            for block in self.net.gpt_neox.layers:
                block.attention.query_key_value.bias.normal_(std=.1)
                block.attention.dense.bias.normal_(std=.1)
        self.ids = torch.tensor([[1, 4, 5, 6, 4, 1, 8, 8], [1, 7, 9, 4, 7, 9, 4, 3]])

    @torch.no_grad()
    def test_interventions_and_causality(self):
        original = self.net(self.ids).logits
        for means in (None, torch.randn(3, 4, 8)):
            expected = intervene(self.net, self.ids, means)
            self.assertFalse(torch.allclose(original, expected))
            for widen in (False, True):
                with self.subTest(mean=means is not None, reallocate=widen):
                    net = compact(self.net, HEADS, means=means, reallocate=widen)
                    torch.testing.assert_close(net(self.ids).logits, expected)
                    torch.testing.assert_close(net(self.ids[:, :5]).logits, expected[:, :5])
        torch.testing.assert_close(self.net(self.ids).logits, original, rtol=0, atol=0)

    def test_sizes_and_reallocation(self):
        def count(net):
            return sum(p.numel() for p in net.parameters())

        for widen in (False, True):
            net = compact(self.net, HEADS, reallocate=widen)
            saved = 8 * (4 * 32 + 3) - (16 * (2 * 32 + 1) if widen else 0)
            self.assertEqual(count(self.net) - count(net), len(HEADS) * saved)
            for layer, removed in zip(net.gpt_neox.layers, [1, 0, 2]):
                attn = layer.attention
                self.assertEqual(attn.head_size, 8)
                self.assertEqual(attn.query_key_value.out_features, (4 - removed) * 24)
                self.assertEqual(attn.dense.in_features, (4 - removed) * 8)
                extra = 16 * removed if widen else 0
                self.assertEqual(layer.mlp.dense_h_to_4h.out_features, 64 + extra)
                down = layer.mlp.dense_4h_to_h
                self.assertEqual(down.in_features, 64 + extra)
                self.assertEqual(down.weight[:, 64:].count_nonzero().item(), 0)

    @torch.no_grad()
    def test_identity_and_independence(self):
        net = compact(self.net, [])
        self.assertIs(net.embed_out.weight, net.gpt_neox.embed_in.weight)
        self.assertFalse(any(p.requires_grad for p in net.parameters()))
        self.assertTrue(self.net.embed_out.weight.requires_grad)
        for original, copy in zip(self.net.parameters(), net.parameters(), strict=True):
            self.assertNotEqual(original.data_ptr(), copy.data_ptr())
        torch.testing.assert_close(net(self.ids).logits, self.net(self.ids).logits, rtol=0, atol=0)

    def test_invalid_removals(self):
        for heads in ([(0, 1)] * 2, [(3, 0)], [(0, -1)], [(1, 4)], [(1, j) for j in range(4)]):
            with self.subTest(heads=heads), self.assertRaises(ValueError):
                compact(self.net, heads)
        with self.assertRaises(ValueError):
            compact(self.net, HEADS, means=torch.zeros(3, 4, 7))

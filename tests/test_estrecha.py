import math
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from experimentos.copia.ablation import BOTH, COPY, MLP, QK, effects
from experimentos.copia.compare import check_runs, model_name, paired
from experimentos.copia.modeling_copia import CopiaConfig, CopiaLM
from experimentos.copia.modeling_estrecha import EstrechaConfig, EstrechaLM
from experimentos.copia.pilot import make_model, ref


class Variantes(unittest.TestCase):
    def test_cambiar_solo_las_proyecciones_pedidas(self):
        sizes = dict(layers=5, width=64, heads=1, mlp=128)
        with patch.object(ref, "MODEL", sizes), patch.object(ref, "VOCAB", 32):
            nets = {}
            for narrow in (False, True):
                for wide in (False, True):
                    torch.manual_seed(101)
                    net = make_model(narrow=narrow, wide=wide).eval()
                    nets[narrow, wide] = net
                    self.assertIs(type(net), EstrechaLM if narrow else CopiaLM)
                    self.assertEqual(net.config.intermediate_size, 3200 if wide else 128)
                    for i, block in enumerate(net.gpt_neox.layers):
                        self.assertEqual(block.mlp.dense_h_to_4h.out_features, net.config.intermediate_size)
                        self.assertEqual(block.attention.query_key_value.out_features,
                                         128 if narrow and i > 0 else 192)
        base = dict(nets[False, False].named_parameters())
        both = dict(nets[True, True].named_parameters())
        for narrow, wide in ((True, False), (False, True)):
            for name, value in nets[narrow, wide].named_parameters():
                changed = (narrow and ".attention." in name) or (wide and ".mlp." in name)
                expected = both[name] if changed else base[name]
                self.assertTrue(torch.equal(value, expected), name)

        ids = torch.tensor([[1, 2, 3, 2, 3]])
        for flags in ((True, False), (False, True)):
            net = nets[flags]
            with tempfile.TemporaryDirectory() as output:
                net.save_pretrained(output)
                restored = AutoModelForCausalLM.from_pretrained(
                    output, local_files_only=True, trust_remote_code=True, attn_implementation="sdpa")
                torch.testing.assert_close(net(ids).logits, restored(ids).logits)


class Estrecha(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        args = dict(vocab_size=32, hidden_size=16, num_hidden_layers=3, num_attention_heads=2,
                    max_position_embeddings=32, eos_token_id=1, rotary_pct=1., copy_dim=4,
                    use_parallel_residual=False, tie_word_embeddings=True, attn_implementation="sdpa")
        self.control = CopiaLM(CopiaConfig(intermediate_size=32, **args)).eval()
        self.net = EstrechaLM(EstrechaConfig(narrow_layers=2, qk_dim=4, intermediate_size=40,
                                             **args)).eval()
        self.net.match_initial_weights(self.control)
        self.ids = torch.tensor([[1, 5, 6, 5, 6, 1, 7, 7], [2, 4, 3, 5, 2, 4, 7, 1]])

    def test_inicializacion(self):
        self.assertEqual(self.net.embed_out.weight.data_ptr(), self.net.gpt_neox.embed_in.weight.data_ptr())
        torch.testing.assert_close(self.net.qk.weight, self.control.qk.weight)
        for i, (new, old) in enumerate(zip(self.net.gpt_neox.layers, self.control.gpt_neox.layers)):
            torch.testing.assert_close(new.mlp.dense_4h_to_h.weight[:, :32], old.mlp.dense_4h_to_h.weight)
            torch.testing.assert_close(new.mlp.dense_h_to_4h.weight[:32], old.mlp.dense_h_to_4h.weight)
            a, b = new.attention.query_key_value.weight, old.attention.query_key_value.weight
            if i == 0:
                torch.testing.assert_close(a, b)
            else:
                self.assertEqual(a.shape, (32, 16))
                torch.testing.assert_close(a.view(2, 16, 16)[:, 8:], b.view(2, 24, 16)[:, 16:])

    def test_atencion_con_rope_independiente(self):
        x = torch.randn(2, 7, 16)
        module = self.net.gpt_neox.layers[-1].attention
        pos = torch.arange(7)[None, :]
        rope = self.net.gpt_neox.rotary_emb(x, pos)
        actual = module(x, position_embeddings=rope)[0]
        q, k, v = module.query_key_value(x).view(2, 7, 2, 16).transpose(1, 2).split([4, 4, 8], -1)
        angles = pos.T * torch.tensor([1., 0.01])

        def rotate(y):
            a, b = y.chunk(2, -1)
            return torch.cat((a*angles.cos()-b*angles.sin(), a*angles.sin()+b*angles.cos()), -1)

        scores = rotate(q) @ rotate(k).transpose(-1, -2) / math.sqrt(4)
        scores.masked_fill_(torch.ones(7, 7, dtype=torch.bool).triu(1), -torch.inf)
        expected = module.dense((scores.softmax(-1) @ v).transpose(1, 2).reshape(2, 7, 16))
        torch.testing.assert_close(actual, expected)

    def test_causalidad_gradientes_y_exportacion(self):
        y = self.net(self.ids).logits
        torch.testing.assert_close(y[:, :4], self.net(self.ids[:, :4]).logits)
        nll = self.net.token_losses(self.ids[:, :-1], self.ids[:, 1:])[0]
        torch.testing.assert_close(nll, -y[:, :-1].gather(-1, self.ids[:, 1:, None]).squeeze(-1))
        nll.mean().backward()
        grad = self.net.gpt_neox.layers[-1].attention.query_key_value.weight.grad.view(2, 16, 16)
        for part in grad.split((4, 4, 8), dim=1):
            self.assertTrue(part.isfinite().all() and part.norm() > 0)
        with tempfile.TemporaryDirectory() as output:
            self.net.save_pretrained(output)
            for mode in ("sdpa", "eager"):
                restored = AutoModelForCausalLM.from_pretrained(output, local_files_only=True,
                    trust_remote_code=True, attn_implementation=mode)
                torch.testing.assert_close(y, restored(self.ids).logits)


class Comparacion(unittest.TestCase):
    def test_interaccion_por_fila(self):
        losses = np.zeros((8, 6))
        losses[:, 0] = np.arange(8) + 2.
        scores = {name: losses.copy() for name in (COPY, QK, MLP, BOTH)}
        for name, shift in ((QK, -.25), (MLP, .5), (BOTH, .375)):
            scores[name][:, 0] += shift * math.log(2)
        result = effects(scores, 101)
        self.assertAlmostEqual(result["comparisons"][QK]["delta_bits"], -.25)
        self.assertAlmostEqual(result["comparisons"][MLP]["delta_bits"], .5)
        self.assertAlmostEqual(result["qk_at_wide"]["delta_bits"], -.125)
        self.assertAlmostEqual(result["mlp_at_narrow"]["delta_bits"], .625)
        for key in ("delta_bits", "lo", "hi"):
            self.assertAlmostEqual(result["interaction"][key], .125)

    def test_identificar_arquitectura(self):
        for width, original, narrow in ((3072, COPY, QK), (3200, MLP, BOTH)):
            self.assertEqual(model_name(dict(intermediate_size=width)), original)
            self.assertEqual(model_name(dict(intermediate_size=width, qk_dim=32, narrow_layers=4)), narrow)
            with self.assertRaises(ValueError):
                model_name(dict(intermediate_size=width, qk_dim=32, narrow_layers=3))

    def test_signo_y_emparejamiento(self):
        losses = np.zeros((8, 6))
        losses[:, 0] = np.arange(8) + 2.
        better = losses.copy()
        better[:, 0] -= math.log(2)
        result = paired(losses, better, 101)
        for key in ("delta_bits", "lo", "hi"):
            self.assertAlmostEqual(result[key], -1.)
        with self.assertRaises(ValueError):
            paired(losses, better[:-1], 101)

    def test_rechazar_otro_prefijo(self):
        reference = dict(seed=101, steps=40, batch=128, microbatch=4, revision="abc",
                         dataset="datos", copy_dim=64, probe={"all": {"rows": 1024}})
        check_runs([reference, reference.copy()])
        for key, value in (("revision", "def"), ("steps", 10), ("seed", 3)):
            with self.assertRaisesRegex(ValueError, key):
                check_runs([reference, reference.copy(), reference.copy(), {**reference, key: value}])

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from experimentos.copia.export_layout import export_model
from experimentos.copia.panel import TOKENIZER_SHA
from experimentos.copia.pilot import make_model, ref
from experimentos.copia.transfer_model import fresh_model


class ExportLayout(unittest.TestCase):
    def setUp(self):
        # Keep the official vocabulary, all 12 heads and enough layers for L07.
        self.enterContext(patch.dict(ref.MODEL, layers=9, width=48, heads=12, mlp=96))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    @torch.no_grad()
    def test_round_trip(self):
        ids = torch.tensor([[1, 4, 6, 4, 1, 7, 7], [1, 5, 6, 3, 5, 1, 1]])
        mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0, 0]])
        for layer in (None, 0, 7):
            with self.subTest(layer=layer):
                net = make_model() if layer is None else fresh_model(layer, 505)
                if layer is not None:
                    # Exercise learned values in the initially zero output columns.
                    for block in net.gpt_neox.layers[layer:layer + 2]:
                        block.mlp.dense_4h_to_h.weight[:, 96:].normal_(std=.02)
                out = self.root / f"model-{layer}"
                before = net.config.to_dict()
                export_model(net, layer, out)
                self.assertEqual(net.config.to_dict(), before)
                self.assertTrue(net.training)
                self.assertTrue((out / "modeling_copia.py").is_file())
                self.assertTrue((out / "model.safetensors").is_file())
                self.assertEqual(hashlib.sha256((out/"tokenizer.json").read_bytes()).hexdigest(), TOKENIZER_SHA)
                config = json.loads((out / "config.json").read_text(encoding="utf-8"))
                self.assertEqual(config.get("layout_layer"), layer)
                if layer is not None:
                    self.assertTrue((out / "modeling_layout.py").is_file())
                local = dict(local_files_only=True, trust_remote_code=True)
                tokenizer = AutoTokenizer.from_pretrained(out, **local)
                self.assertEqual((len(tokenizer), tokenizer.eos_token_id), (16384, 1))
                loaded, info = AutoModelForCausalLM.from_pretrained(out, output_loading_info=True, **local)
                for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
                    self.assertFalse(info[key])
                self.assertIs(loaded.embed_out.weight, loaded.gpt_neox.embed_in.weight)
                torch.testing.assert_close(loaded.state_dict(), net.state_dict(), rtol=0, atol=0)
                for attention_mask in (None, mask):
                    expected = net.eval()(ids, attention_mask=attention_mask).logits
                    actual = loaded(ids, attention_mask=attention_mask).logits
                    torch.testing.assert_close(actual, expected)

    def test_wrong_layout_is_rejected(self):
        net = fresh_model(0, 505)
        out = self.root / "wrong"
        with self.assertRaises(ValueError):
            export_model(net, 1, out)
        for layer in (7, None):
            with self.assertRaises(RuntimeError):
                export_model(net, layer, out)
        self.assertFalse((out / "model.safetensors").exists())

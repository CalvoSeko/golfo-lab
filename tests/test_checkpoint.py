from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experimentos.copia import search, study
from experimentos.copia.modeling_copia import CopiaConfig, CopiaLM
from experimentos.copia.panel import Document, PANELS


class Checkpoint(unittest.TestCase):
    def test_plan(self):
        plan = study.make_plan("checkpoint")
        self.assertEqual(plan["seeds"], [202])
        self.assertEqual(list(plan["arms"]), ["copy64"])
        self.assertEqual(plan["arms"]["copy64"]["cuts"], [256])
        self.assertIn("weights.py", plan["source_sha256"])
        maximum = study.make_plan("checkpoint", 512, [0])
        self.assertEqual(maximum["arms"]["copy64"]["steps"], 512)
        for kwargs in (dict(steps=0), dict(steps=513), dict(seeds=[1, 2]), dict(seeds=[-1]),
                       dict(arms=["plain64"]), dict(control="plain64"), dict(match="flops")):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                study.make_plan("checkpoint", **kwargs)
        for stage in ("smoke", "screen", "confirm"):
            with self.subTest(stage=stage), self.assertRaises(ValueError):
                study.make_plan(stage, arms=["copy64"], control="copy64")

    def test_export_and_search(self):
        # Usar el tokenizador real y un modelo diminuto en CPU, sin entrenar ni descargar datos.
        dev = [Document(lang, src, lang + src, 12, 0, [4, 5, 4])
               for lang in search.PESOS for src in ("web", "wiki")]
        validation = [Document("es", "web", "new", 10, 0, [7, 8])]
        confirm = [Document("es", "web", "old", 10, 0, [2, 3])]
        samples = {PANELS["dev"]: dev, search.SPLITS["validation"]: validation,
                   PANELS["confirm"]: confirm}
        plan = study.make_plan("checkpoint", steps=1, seeds=[202], micro=2)
        model = CopiaLM(CopiaConfig(vocab_size=16384, eos_token_id=1, max_position_embeddings=1000,
                                    hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                                    intermediate_size=32, rotary_pct=1.))
        plan["arms"]["copy64"]["parameters"] = study.ref.n_params(model)
        with tempfile.TemporaryDirectory() as tmp, patch.object(study, "ROOT", Path(tmp)):
            out = Path(tmp) / "resultados/demo"
            with (patch.object(study, "torch") as runtime,
                  patch.object(study, "model_for", return_value=model),
                  patch.object(model, "cuda", return_value=model),
                  patch.object(study.ref, "build_optimizer"),
                  patch.object(study, "load_panel", return_value=dev) as panel,
                  patch.object(study, "load_prefix", return_value=([], None, None)) as prefix,
                  patch.object(study, "measure", return_value=np.zeros((1, 3))) as step):
                runtime.cuda.get_device_name.return_value = "test"
                runtime.cuda.max_memory_allocated.return_value = 0
                study.run(out, plan)
                panel.assert_called_once_with("dev")
                prefix.assert_called_once_with(study.ref.BATCH)
                step.assert_called_once()
            ck = out/"copy64-s202/step-0001"
            self.assertTrue((ck/"model.safetensors").is_file())
            self.assertFalse((ck/"confirm.json").exists())
            with patch.object(search, "sample_documents", side_effect=lambda *spec: samples[spec]):
                docs, stored = search.prepare(ck)
                self.assertEqual(docs, {"dev": dev, "validation": validation})
                self.assertEqual(stored["tokens"], study.BATCH_TOKENS)
                self.assertEqual(stored["diagnostics"]["split"], "dev")
                self.assertEqual(set(stored["diagnostics"]["by_distance"]), {"novel", "1-8"})
                self.assertGreater(stored["scores"]["dev"]["all"]["weighted_bpb"], 0)
                samples[PANELS["confirm"]] = validation
                with self.assertRaisesRegex(ValueError, "otro panel"):
                    search.prepare(ck)
                study.write_json(ck/"confirm.json", [d.metadata() for d in confirm])
                self.assertEqual(search.prepare(ck)[0], docs)

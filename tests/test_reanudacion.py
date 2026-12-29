"""Reanudación en CPU, sin descargar el corpus ni inicializar CUDA."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "baseline"), *sys.path]):
    import train


class Reanudacion(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "resume.pt"
        self.args = ["--pasos", "40", "--salida", tmp.name]
        self.config = train.run_config(train.parse_args(self.args), 1)
        self.state = {"config": self.config, "total": 40, "step": 10, "elapsed": 0.5,
                      "model": {"peso": torch.ones(1)}, "opt": {"lr": train.LR}}

    def test_rutas_distintas(self):
        base = train.ROOT / "resultados/baseline"
        self.assertEqual(train.parse_args([]).salida, base / "minigolfo/base-s101")
        self.assertEqual(train.parse_args(["--etapa", "golfo"]).salida, base / "golfo/base-s101")
        args = train.parse_args(["--variante", "prueba", "--semilla", "102", "--pasos", "40"])
        self.assertEqual(args.salida, base / "minigolfo/prueba-s102-p40")

    def test_misma_configuracion(self):
        self.assertIsNone(train.load_resume(self.path, self.config, 40))
        torch.save(self.state, self.path)
        restored = train.load_resume(self.path, train.run_config(train.parse_args(self.args), 1), 40)
        self.assertEqual(restored["step"], 10)
        self.assertEqual(restored["opt"], self.state["opt"])
        torch.testing.assert_close(restored["model"]["peso"], self.state["model"]["peso"])

    def test_otra_etapa_con_los_mismos_40_pasos(self):
        torch.save(self.state, self.path)
        with patch.dict(os.environ, WORLD_SIZE="1"), patch.object(torch.cuda, "set_device") as cuda, \
                patch.object(sys, "argv", ["train.py", *self.args, "--etapa", "golfo"]):
            with self.assertRaisesRegex(ValueError, "etapa"):
                train.main()
            cuda.assert_not_called()

    def test_configuraciones_incompatibles(self):
        torch.save(self.state, self.path)
        for key, value in (("variante", "otra"), ("semilla", 102), ("lr", 0.1), ("modelo_sha256", "otro")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                train.load_resume(self.path, {**self.config, key: value}, 40)
        with self.assertRaisesRegex(ValueError, "total"):
            train.load_resume(self.path, self.config, 41)

    def test_cambio_de_calendario_u_optimizador_con_los_mismos_parametros(self):
        def linear_lr(step, total):
            return train.LR * (1 - step / total)

        def build_sgd(net):
            return torch.optim.SGD(net.parameters(), lr=train.LR)

        torch.save(self.state, self.path)
        for name, replacement, field in (("lr_at", linear_lr, "calendario_sha256"),
                                         ("build_optimizer", build_sgd, "optimizador_sha256")):
            with self.subTest(name=name), patch.object(train, name, replacement):
                config = train.run_config(train.parse_args(self.args), 1)
                with self.assertRaisesRegex(ValueError, field):
                    train.load_resume(self.path, config, 40)

    def test_estado_anterior_sin_huellas_del_entrenador(self):
        old = self.config.copy()
        del old["calendario_sha256"], old["optimizador_sha256"]
        torch.save({**self.state, "config": old}, self.path)
        with self.assertRaisesRegex(ValueError, "calendario_sha256, optimizador_sha256"):
            train.load_resume(self.path, self.config, 40)

    def test_estado_antiguo_sin_configuracion(self):
        del self.state["config"]
        torch.save(self.state, self.path)
        with self.assertRaisesRegex(ValueError, "sin configuración"):
            train.load_resume(self.path, self.config, 40)

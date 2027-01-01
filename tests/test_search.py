"""Controles independientes del buscador. Sin datos, examen ni GPU."""
from dataclasses import asdict
from itertools import product
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experimentos.copia.adaptive import adaptive_log_probs
from experimentos.copia.certify import admitted
from experimentos.copia.mechanisms import RULES, Rule, probability, replay, statistics
from experimentos.copia.modeling_copia import CopiaConfig, CopiaLM
from experimentos.copia.panel import Document, aggregate
from experimentos.copia.search import cached, compare, jobs_for, lock, select


def evidence(p, q, h):
    # Sumar todas las trayectorias sin usar la recurrencia del filtro.
    if not len(p):
        return 1.
    total = 0.
    for states in product((0, 1), repeat=len(p)):
        term = .5
        for i, state in enumerate(states):
            term *= (p, q)[state][i]
            if i:
                term *= h if states[i-1] != state else 1-h
        total += term
    return total


class Search(unittest.TestCase):
    def test_sufijos_exhaustivos(self):
        p = np.array([.88, .3, .1, .2, .99])
        q = np.array([.06, .01, .8, .9, .88])
        lengths = np.array([1, 5, 5, 4])
        scored = np.array([1, 5, 1, 3])
        out = replay(np.tile(p[:, None], 4), np.tile(q[:, None], 4), lengths, scored, [2, 512, 2048])
        for kind in ("static", 2, 512, 2048):
            h = 0 if kind == "static" else 1/kind
            for i, (n, k) in enumerate(zip(lengths, scored)):
                expected = evidence(p[:n], q[:n], h) / evidence(p[:n-k], q[:n-k], h)
                self.assertAlmostEqual(out[kind][i], -math.log(expected), places=11)

    def test_contexto_adverso(self):
        # La mezcla estática puede asignar un peso arbitrariamente pequeño al ganador del sufijo.
        p = np.r_[np.full(999, .99), .000001][:, None]
        out = replay(p, 1-p, np.array([1000]), np.array([1]), [512, 1024, 2048])
        self.assertGreater((out["static"] - out["fixed"])[0], math.log(4096))
        for d in (512, 1024, 2048):
            self.assertLess((out[d] - out["fixed"])[0], math.log(4096))
        with self.assertRaises(ValueError):
            replay(p, p, np.array([1000]), np.array([1001]), [512])

    @torch.inference_mode()
    def test_reproduccion_con_distribuciones_completas(self):
        torch.manual_seed(7)
        net = CopiaLM(CopiaConfig(vocab_size=16, hidden_size=16, num_hidden_layers=1,
                                   num_attention_heads=2, intermediate_size=32, copy_dim=4,
                                   max_position_embeddings=32, eos_token_id=1, rotary_pct=1.)).eval()
        batch = torch.tensor([[1, 5, 6, 7, 5, 6, 7, 7, 5, 6, 7, 1],
                              [4, 6, 5, 4, 6, 4, 6, 5, 4, 6, 5, 9]])
        x, y = batch[:, :-1], batch[:, 1:]
        with patch.object(net, "components", wraps=net.components) as call:
            stats = statistics(net, x, y).transpose(0, 1).numpy()
            call.assert_called_once_with(x)
        p = probability(stats, Rule())
        np.testing.assert_allclose(-np.log(p), net.token_losses(x, y)[0].numpy().T, atol=1e-6)
        for name, rule in {**RULES, "context": Rule(4, 2, .5, .25, 4.)}.items():
            with self.subTest(name=name):
                out = replay(p, probability(stats, rule), np.array([10, 11]), np.array([10, 5]), [512])
                full = adaptive_log_probs(net, x, **asdict(rule), denominator=512)
                log = full.gather(-1, y.unsqueeze(-1)).squeeze(-1).double()
                expected = [-float(log[0, :10].sum()), -float(log[1, 6:].sum())]
                np.testing.assert_allclose(out[512], expected, atol=4e-6)

    def test_ventanas_y_solapamiento(self):
        ids = list(range(2, 2007))
        jobs, owners, lengths, scored = jobs_for([Document("gl", "wiki", "d", 3, 0, ids)])
        self.assertEqual([x for _, row, n in jobs for x in row[-n:]], ids)
        self.assertEqual((lengths-scored).tolist(), [0, 0, 995])
        self.assertEqual(owners.tolist(), [0, 0, 0])

    def test_admision(self):
        lines = [f"'Buscar.{k}' does not depend on any axioms" for k in
                 ("posteriorFloor", "suffixBound", "twelveBits", "rollingBound", "acceptedList")]
        good = "\n".join(lines + ["ACCEPT 512", "ACCEPT 1024", "ACCEPT 2048"])
        self.assertEqual(admitted(good), [512, 1024, 2048])
        for bad in (good.replace("512", "256"), good.replace("rollingBound", "missing"),
                    good.replace("does not depend on any axioms", "depends on axioms: [sorryAx]")):
            with self.assertRaises(ValueError):
                admitted(bad)

    def test_sentido_del_intervalo(self):
        labels = ["share/one4/512", "static/one4", "fixed/one4", "static/one16", "copy64"]
        rows = {name: [dict(lang=lang, source=source, nll=(i+1)*math.log(2), nbytes=1, spaces=0)
                       for lang in ("es", "gl", "ca", "eu") for source in ("web", "wiki")]
                for i, name in enumerate(labels)}
        scores = {name: aggregate(records) for name, records in rows.items()}
        deltas = compare(rows, scores, select(scores))
        for i, name in enumerate(labels[1:], 1):
            self.assertAlmostEqual(deltas[name]["delta_bpb"], -i)
            np.testing.assert_allclose(deltas[name]["ci95"], [-i, -i])

    def test_seleccion_y_cache(self):
        scores = {k: {"all": {"weighted_bpb": b}} for k, b in
                  [("static/one16", 1.2), ("fixed/one2", 1.3), ("share/one4/512", 1.6),
                   ("share/one2/512", 1.5), ("copy64", 1.4)]}
        selection = select(scores)
        self.assertEqual(selection["selected"], "share/one2/512")
        self.assertEqual(selection["simpler"], "static/one16")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            lock(out / "choice.json", selection)
            with self.assertRaises(ValueError):
                lock(out / "choice.json", {"changed": True})
            with patch("experimentos.copia.search.extract", return_value=(np.ones(2), {})) as fn:
                for _ in range(2):
                    cached(out, "dev", {"micro": 1}, [], lambda: None)
                fn.assert_called_once()
                (out / "dev.npy").write_bytes(b"bad")
                with self.assertRaises(ValueError):
                    cached(out, "dev", {"micro": 1}, [], lambda: None)

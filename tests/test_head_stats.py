import math
import unittest
from dataclasses import replace

import numpy as np

from experimentos.copia.head_stats import contrast
from experimentos.copia.panel import Document, aggregate
from experimentos.copia.weights import PESOS


class HeadStats(unittest.TestCase):
    def setUp(self):
        self.docs = [
            Document(lang, src, f"{lang}-{src}-{i}", 11 + i * 19, 0, [])
            for lang in PESOS for src in ("web", "wiki") for i in range(2 if src == "web" else 3)
        ]
        rng = np.random.default_rng(42)
        self.base = rng.uniform(10, 30, len(self.docs))
        self.ablated = self.base + rng.uniform(-5, 6, len(self.docs))

    def scores(self, losses, indices):
        records = [dict(**self.docs[i].metadata(), nll=losses[i]) for i in indices]
        result = aggregate(records)
        return dict(weighted=result["all"]["weighted_bpb"], **result["all"]["by_language"],
                    web=result["web"]["weighted_bpb"], wiki=result["wiki"]["weighted_bpb"])

    def test_points_match_panel_aggregate(self):
        result = contrast(self.docs, self.base, self.ablated, draws=0)
        baseline = self.scores(self.base, range(len(self.docs)))
        ablated = self.scores(self.ablated, range(len(self.docs)))
        self.assertEqual(result.keys(), baseline.keys())
        for key, row in result.items():
            self.assertEqual(set(row), {"baseline", "ablated", "delta"})
            self.assertAlmostEqual(row["baseline"], baseline[key])
            self.assertAlmostEqual(row["ablated"], ablated[key])
            self.assertAlmostEqual(row["delta"], ablated[key] - baseline[key])

    def test_interval_matches_explicit_stratified_draws(self):
        rng = np.random.default_rng(33)
        draws = 101
        samples = []
        for lang in PESOS:
            for src in ("web", "wiki"):
                idx = [i for i, d in enumerate(self.docs) if d.lang == lang and d.source == src]
                samples.append(rng.choice(idx, (draws, len(idx))))
        result = contrast(self.docs, self.base, self.ablated, draws=draws, seed=33, upper=.9)
        changes = {key: [] for key in result}
        for indices in np.concatenate(samples, axis=1):
            base = self.scores(self.base, indices)
            ablated = self.scores(self.ablated, indices)
            for key in changes:
                changes[key].append(ablated[key] - base[key])
        for key, row in result.items():
            expected = np.quantile(changes[key], [.025, .975, .9])
            np.testing.assert_allclose([*row["ci95"], row["upper"]], expected, atol=1e-14)

    def test_pairing_preserves_constant_bpb_change_across_batches(self):
        shifted = self.base + .125 * math.log(2) * np.array([d.nbytes for d in self.docs])
        result = contrast(self.docs, self.base, shifted, draws=1100)
        for row in result.values():
            np.testing.assert_allclose([row["delta"], *row["ci95"], row["upper"]], .125)

    def test_invalid_inputs(self):
        for docs, losses in ((self.docs, self.base[:-1]), (self.docs, self.base * np.nan),
                             (self.docs, -self.base), (self.docs, self.base[:, None]),
                             ([replace(self.docs[0], nbytes=0), *self.docs[1:]], self.base),
                             (self.docs[2:], self.base[2:])):
            with self.assertRaises(ValueError):
                contrast(docs, losses, self.ablated[-len(docs):], draws=0)
        for kwargs in (dict(draws=-1), dict(upper=1.1)):
            with self.assertRaises(ValueError):
                contrast(self.docs, self.base, self.ablated, **kwargs)

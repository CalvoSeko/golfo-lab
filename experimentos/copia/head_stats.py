"""Paired document bootstrap for head ablations on the Minigolfo panels."""
import math

import numpy as np

from .weights import PESOS


def contrast(docs, baseline, ablated, *, draws=10000, seed=111, upper=.975):
    """Compare aligned document NLL totals in nats. Positive BPB deltas mean harm.

    The upper quantile bounds the increase for a prespecified non-inferiority
    margin. Both the interval and the bound describe document sampling only.
    """
    if not isinstance(draws, (int, np.integer)) or draws < 0 or not 0 < upper < 1:
        raise ValueError("Expected nonnegative integer draws and an upper quantile in (0, 1)")
    losses = np.asarray([baseline, ablated], dtype=np.float64)
    if losses.shape != (2, len(docs)) or not np.isfinite(losses).all() or (losses < 0).any():
        raise ValueError("Supply one finite, nonnegative NLL per model and document")
    sources = ("web", "wiki")
    cells = {(lang, src): [] for lang in PESOS for src in sources}
    for i, doc in enumerate(docs):
        if (doc.lang, doc.source) not in cells or not 0 < doc.nbytes < math.inf:
            raise ValueError("Invalid language, source or document byte count")
        cells[doc.lang, doc.source].append(i)
    if not all(cells.values()):
        raise ValueError("Each language needs both web and wiki documents")

    # Column zero holds the observed totals. Subsequent columns are replicates.
    # Indexing all three rows together keeps losses and byte counts paired.
    values = np.vstack((losses, [d.nbytes for d in docs]))
    rng = np.random.default_rng(seed)
    scores = {key: np.zeros((2, draws + 1)) for key in ("weighted", *PESOS, *sources)}
    for lang, weight in PESOS.items():
        pooled = np.zeros((3, draws + 1))
        for src in sources:
            idx = cells[lang, src]
            totals = np.empty_like(pooled)
            totals[:, 0] = values[:, idx].sum(axis=1)
            for start in range(1, draws + 1, 1024):
                stop = min(start + 1024, draws + 1)
                sample = rng.choice(idx, size=(stop - start, len(idx)))
                totals[:, start:stop] = values[:, sample].sum(axis=-1)
            pooled += totals
            scores[src] += weight * totals[:2] / totals[2] / math.log(2)
        scores[lang] = pooled[:2] / pooled[2] / math.log(2)
        scores["weighted"] += weight * scores[lang]

    result = {}
    for key, (base, removed) in scores.items():
        delta = removed - base
        row = dict(baseline=float(base[0]), ablated=float(removed[0]), delta=float(delta[0]))
        if draws:
            lo, hi, bound = np.quantile(delta[1:], [.025, .975, upper])
            row.update(ci95=[float(lo), float(hi)], upper=float(bound))
        result[key] = row
    return result

# Minigolfo Worked Example

This directory shows how the generalized [`golfo_lab`](../../golfo_lab/) harness applies to **Parámetro Golfo (Minigolfo)** — a multilingual (Spanish, Catalan, Galician, Basque) small language model benchmark evaluated by weighted bits per byte (BPB):

```text
Weighted BPB = 0.40 * ES + 0.20 * CA + 0.20 * GL + 0.20 * EU
```

## 1. Run the 1-second offline harness demo (CPU, zero downloads)

This script runs a complete two-round autoresearch cycle locally without a GPU or dataset download:

```bash
python examples/minigolfo/demo_cycle.py
```

What it verifies end to end:

1. **Leak-free panel locking (`golfo_lab.lock`)**: Samples 64 stratified documents (`lang x source x panel`) via deterministic midpoint sampling, drops training-prefix overlaps, and carries cumulative `excluded.json` digests into round 2 so round 2 gets 64 strictly disjoint documents (128 cumulative excluded).
2. **Exam-firewalled bundling (`golfo_lab.pack`)**: Walks AST imports starting from `experimentos.copia.example`, pins the official tokenizer SHA-256, strips CRLF, blocks `evals/`, and verifies `inputs.sha256`.
3. **Guard & remote bootstrap (`golfo_lab.guard`, `golfo_lab.remote`)**: Renders a hardened `run.sh` (`umask 077`, `flock`, secret-stripping, dynamic `timeout`) and checks `guard.status` reserves.
4. **Untrusted result ingestion (`golfo_lab.verify`)**: Reads a simulated remote `complete.tar` under an explicit allowlist, validates causality/norm/batch probes, and independently recomputes weighted BPB from per-document losses.
5. **Preregistered promotion gate (`golfo_lab.stats`)**: Rejects round 1 (effect below the 0.0005 BPB floor) and promotes round 2 (beats both `base` and `rotated` negative controls across both pools and at least 3 of 4 languages with paired 95% CI below zero).
6. **Append-only ledger (`golfo_lab.ledger`)**: Validates monotonic exclusion counts and renders a Markdown summary.

## 2. Pack a real Minigolfo bundle declaratively

Instead of maintaining one custom pack script per experiment, declare entry modules, pinned hashes, and forbidden prefixes in [`bundle_example.json`](bundle_example.json):

```bash
python -m golfo_lab pack --config examples/minigolfo/bundle_example.json --out resultados/minigolfo-bundle
python -m golfo_lab pack-verify resultados/minigolfo-bundle/input.tar.gz --forbid evals/
```

## 3. Run the PyTorch & Lean 4 Minigolfo experiments

The concrete PyTorch training, paired ablation, adaptive copy filter, and Lean 4 certification code lives in [`experimentos/copia/`](../../experimentos/copia/):

| Component | Entry point | Guide |
|---|---|---|
| CPU toy & checkpoint walkthrough | `python -m experimentos.copia.example` | [Root README](../../README.md) |
| Lean 4 proof gate (Fixed Share bound) | `python -m golfo_lab certify experimentos/copia/Buscar.lean --support experimentos/copia/Mezcla.lean --theorem Buscar.posteriorFloor --theorem Buscar.suffixBound --theorem Buscar.twelveBits --theorem Buscar.rollingBound --theorem Buscar.acceptedList` | [Proof details](../../experimentos/copia/busqueda.md) |
| Paired GPU training studies | `python -m experimentos.copia.study plan --stage screen` | [Paired studies](../../experimentos/copia/estudio.md) |
| Frozen search & adaptive filter | `python -m experimentos.copia.search` | [Experiment report](../../docs/experiment.md) |
| Overnight screen + 3-seed confirmation | `python -m experimentos.copia.overnight` | [Performance & selection](../../experimentos/copia/rendimiento.md) |

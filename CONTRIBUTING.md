# Contributing to Golfo Lab

## Before opening a pull request

1. **Run the fast CPU harness tests** (no GPU or downloads required):

   ```bash
   python -m unittest discover -s tests/harness -v
   python examples/minigolfo/demo_cycle.py
   ```

2. **Run the privacy and secret scan**:

   ```bash
   python -m golfo_lab doctor .
   ```

3. If you touch PyTorch models or Minigolfo experiments under `experimentos/copia/`, also run the model test suite:

   ```bash
   python -m unittest discover -s tests -v
   ```

## Standards for harness modules (`golfo_lab/`)

- Keep the core harness **pure Python 3.11+ standard library** (any third-party acceleration such as NumPy must be optional with a tested stdlib fallback).
- Preserve all security and reproducibility invariants: deterministic manifests, `allow_nan=False` canonical JSON, immutable writes for sealed artifacts, allowlist-only tar extraction, and credential isolation (`CONTAINER_API_KEY` never exposed to workloads).
- Every new feature, cloud provider adapter, or CLI subcommand needs offline unit tests covering both success and failure/rejection paths.

## Standards for experiments and worked examples

- Check prior work and existing implementations first. Link relevant sources, explain what changed, and include the simplest matched negative or placebo control.
- Lock the evaluation panel and promotion rule **before** scoring. For the [next lock](docs/harness.md#lock-a-fresh-panel), supply both the previous `excluded.json` and `expected.json`. Keep the original manifests unchanged.
- For Lean 4 proof gates, check axioms via `golfo-lab certify` and explicitly document assumptions left to numerical tests.
- Keep raw text samples, model weights, credentials, personal paths, billing records, and `resultados/` folders out of commits. Share aggregate statistics, hashes, and reproducible commands.

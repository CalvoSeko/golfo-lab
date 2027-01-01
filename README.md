# Golfo Lab

**A reproducible autoresearch and ML experimentation harness — battle-tested on multilingual small language models.**

Golfo Lab separates two cleanly layered pieces:

1. **The reusable harness core (`golfo_lab/`)** — a zero-dependency Python library and CLI for leak-free panel locking, exam-firewalled code bundling, ephemeral GPU budget/transfer self-destruct guards, untrusted artifact verification, paired stratified bootstrap promotion gates, append-only experiment ledgers, and Lean 4 proof gates.
2. **The Minigolfo worked example (`examples/minigolfo/` & `experimentos/copia/`)** — multilingual (Spanish, Catalan, Galician, Basque) small language model experiments for [Parámetro golfo](https://github.com/cervanteslabs/parametro-golfo), combining PyTorch training, paired ablations, interpretability probes, adaptive copying, and Lean 4 regret bounds.

![One frozen copy64 model supplies two predictions for Juan. Their weighted mixture assigns it 28.49% probability.](docs/architecture.png)

## Why Golfo Lab?

Running multi-round human or autonomous ("autoresearch") experiments on rented GPUs breaks in predictable ways: development sets get reused until selection overfits, held-out test assets slip into uploads, stalled containers drain cloud credit, and small differences get promoted without matched controls.

Golfo Lab turns those discipline rules into mechanical checks:

| Stage | CLI / Module | Guarantee |
|---|---|---|
| **Lock** | `golfo-lab lock` (`golfo_lab.lock`) | Deterministic stratified sampling + monotonic cumulative `excluded.json` digest registry (zero panel reuse across rounds). |
| **Certify** | `golfo-lab certify` (`golfo_lab.certify`) | Lean 4 proof gate with `#print axioms` verification, `sorry` rejection, and source SHA-256 immutability checks. |
| **Pack** | `golfo-lab pack` (`golfo_lab.pack`) | Static AST dependency closure, `evals/` exam firewall, pinned file hashes, LF normalization, and deterministic `inputs.sha256` bundles. |
| **Guard** | `golfo-lab guard` & `bootstrap` (`golfo_lab.guard`, `golfo_lab.remote`) | Pure-stdlib time + network-transfer self-destruct watchdog (`guard.status` heartbeat) paired with `flock`, secret-stripping, and dynamic `timeout`. |
| **Verify** | `golfo-lab verify` (`golfo_lab.verify`) | Untrusted tar allowlist ingestion, non-destructive transactional commits, probe bounds, and independent score recomputation from per-item rows. |
| **Decide** | `golfo-lab stats` (`golfo_lab.stats`) | Paired stratified bootstrap CIs (NumPy-accelerated with stdlib fallback) and declarative preregistered promotion gates. |
| **Record** | `golfo-lab ledger` (`golfo_lab.ledger`) | Append-only JSONL run registry verifying unique run IDs and monotonic exclusion counts, with Markdown export. |
| **Audit** | `golfo-lab doctor` (`golfo_lab.cli`) | Local hygiene scan catching accidental personal paths or leaked tokens before commits. |

Read the full architecture and adoption guide in [docs/harness.md](docs/harness.md) and our threat model in [SECURITY.md](SECURITY.md).

## Quickstart (CPU, zero external dependencies)

The core harness requires only **Python 3.11+**. Run the unit tests and the two-round offline Minigolfo demo in seconds without a GPU or dataset download:

```bash
git clone https://github.com/CalvoSeko/golfo-lab.git
cd golfo-lab
python -m pip install -e .

# Run all harness unit tests (pure stdlib; install `.[fast]` for NumPy acceleration)
python -m unittest discover -s tests/harness -v

# Run the offline 2-round autoresearch cycle (lock -> pack -> guard -> verify -> stats -> ledger)
python examples/minigolfo/demo_cycle.py

# Pack a declarative, exam-firewalled Minigolfo bundle and verify its SHA-256 manifest
golfo-lab pack --config examples/minigolfo/bundle_example.json --out resultados/example-bundle
golfo-lab pack-verify resultados/example-bundle/input.tar.gz --forbid evals/

# Run privacy and credential hygiene checks
golfo-lab doctor .
```

See [examples/minigolfo/README.md](examples/minigolfo/README.md) for a step-by-step walkthrough of the worked example.

## Minigolfo PyTorch & Lean 4 Setup

To run the concrete PyTorch training, paired ablations, and adaptive copying experiments in `experimentos/copia/`, use Python 3.12 on Linux or WSL2. Select a [PyTorch build](https://pytorch.org/get-started/locally/) for your GPU (or CPU) before installing the remaining requirements:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m experimentos.copia.example
python -m unittest discover -s tests -v
```

The **copy64** model learns when to generate from its vocabulary and when to copy an earlier token using 64-dimensional copy queries and keys. A second rule boosts positions that followed the same one or two tokens, sharing one Transformer pass, while a [Fixed Share filter](https://jmlr.org/papers/volume17/13-533/13-533.pdf#page=9) updates predictor weights after observing each token.

### Check the Lean 4 proof

Install [Lean via elan](https://lean-lang.org/install/). `lean-toolchain` pins Lean 4.37.1, and only the Lean standard library is required:

```bash
lean --version
mkdir -p resultados/lean
golfo-lab certify experimentos/copia/Buscar.lean \
  --support experimentos/copia/Mezcla.lean \
  --theorem Buscar.posteriorFloor \
  --theorem Buscar.suffixBound \
  --theorem Buscar.twelveBits \
  --theorem Buscar.rollingBound \
  --theorem Buscar.acceptedList \
  --out-dir resultados/lean
```

The expected admitted denominators are **512, 1024, and 2048**. For switching probability 1/d, [Buscar.lean](experimentos/copia/Buscar.lean) bounds excess loss against either fixed predictor by 12 bits per scored suffix of up to 1,000 tokens, even after warming up on overlapping context.

### Train a checkpoint and search (GPU)

Requires an NVIDIA GPU with BF16 support. The first run downloads the pinned first training shard (~830 MB) and writes to a fresh folder under `resultados/`. Change `256` to `1` and `step-0256` to `step-0001` for a quick software check.

```bash
python -m experimentos.copia.study run --stage checkpoint --steps 256 --seeds 202 --microbatch 2 --salida resultados/demo
ck=resultados/demo/copy64-s202/step-0256
out=resultados/search
python -m experimentos.copia.example --checkpoint "$ck"
python -m experimentos.copia.search --checkpoint "$ck" --out "$out" --micro 2
python -m experimentos.copia.check_search --checkpoint "$ck" --out "$out"
python -m experimentos.copia.search_report "$out"
```

### Compare training runs

```bash
python -m experimentos.copia.study plan --stage screen --arms plain64 copy64
python -m experimentos.copia.study run --stage smoke --arms plain64 copy64 --steps 2 --microbatch 2 --salida resultados/smoke
```

| Question | Guide | Code |
|---|---|---|
| How does the reusable experimentation harness work? | [Harness guide](docs/harness.md) | [golfo_lab/](golfo_lab/) |
| How do I run an end-to-end Minigolfo harness cycle offline? | [Worked example](examples/minigolfo/README.md) | [demo_cycle.py](examples/minigolfo/demo_cycle.py) |
| When does copying help? | [Copy mechanism (ES)](experimentos/copia/README.md) | [modeling_copia.py](experimentos/copia/modeling_copia.py) |
| What changes when Q/K or the MLP changes? | [Paired studies (ES)](experimentos/copia/estudio.md) | [study.py](experimentos/copia/study.py) |
| Does switching help on a frozen model? | [Search protocol (ES)](experimentos/copia/busqueda.md) | [adaptive.py](experimentos/copia/adaptive.py) |
| Which training backend is faster? | [Profiling & benchmarks (ES)](experimentos/copia/rendimiento.md) | [benchmark.py](experimentos/copia/benchmark.py) |

## Minigolfo Data and Pilot Results

Training uses [the official training dataset](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/tree/afaac338583a34e7437504a26f2bfb12f7424285) in published order and the [16k tokenizer](tokenizer/spanislm-16k-baseline/README.md). Development panels are drawn from later training shards and excluded cumulatively across rounds; the official held-out exam stays strictly isolated from model selection.

In the frozen `copy64` pilot at 32.768M training tokens (27 adaptive candidates competing on development data, evaluated on 1,024 separate validation documents; lower weighted BPB is better):

| Prediction rule | Validation BPB |
|---|---:|
| Original copy64 | 1.669222 |
| Two-token bonus alone | 1.663258 |
| Bayesian mixture without switching | 1.661571 |
| Adaptive mixture with switching | **1.660044** |

The paired 95% interval against `copy64` was −0.010391 to −0.008150 BPB (document variation at one seed). Full details and limits are in [docs/experiment.md](docs/experiment.md).

## Contributing & License

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

Licensed under [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for upstream attributions (baseline trainer, evaluation weights, and tokenizer). Model checkpoints, training text, billing records, and official exam samples are excluded from this repository.

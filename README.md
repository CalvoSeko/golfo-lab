# Golfo Lab

Train small multilingual language models on one GPU, compare architectures on the same tokens, and test new ways of predicting the next token without retraining the Transformer.

Golfo Lab is an independent research framework for [Parámetro golfo](https://github.com/cervanteslabs/parametro-golfo). It combines PyTorch training, paired ablations, interpretability probes and a Lean 4 check that filters candidate prediction rules before evaluation.

![One frozen copy64 model supplies two predictions for Juan. Their weighted mixture assigns it 28.49% probability.](docs/architecture.png)

The **copy64** model learns when to generate from its vocabulary and when to copy an earlier token. Its copy head uses 64-dimensional queries and keys. The second rule gives extra weight to positions that followed the same one or two tokens. Both rules share one Transformer pass. After observing each token, a [Fixed Share filter](https://jmlr.org/papers/volume17/13-533/13-533.pdf#page=9) updates their weights for the next prediction.

## Setup

Use Python 3.12. Run these commands from the repository root on Linux or WSL2. Select a [PyTorch build](https://pytorch.org/get-started/locally/) that supports your GPU before installing the remaining requirements. The example and unit tests also run on CPU.

~~~bash
git clone https://github.com/CalvoSeko/golfo-lab.git
cd golfo-lab
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m experimentos.copia.example
python -m unittest discover -s tests -v
~~~

The CPU example uses a tiny randomly initialized model and verifies every prediction against the full vocabulary. The diagram shows the trained checkpoint described below. No dataset or model download is needed for either CPU check.

## Check the proof

Install [Lean via elan](https://lean-lang.org/install/). The toolchain file pins Lean 4.37.1. Only the Lean standard library is needed.

~~~bash
lean --version
mkdir -p resultados/lean
python -c "from pathlib import Path; from experimentos.copia.certify import certify; print(certify(Path('resultados/lean'))['denominators'])"
~~~

The expected denominators are **512, 1024 and 2048**. For a switching probability of 1/d, [the proof](experimentos/copia/Buscar.lean) bounds the mixture's excess loss against either fixed predictor by 12 bits per scored suffix of up to 1,000 tokens, even after warming up on overlapping context. It assumes positive rational likelihoods. Tests check floating-point behavior separately. An improvement in validation loss remains an empirical question.

## Train a checkpoint and search

Use an NVIDIA GPU with BF16 support. The first run downloads the first pinned training shard, about 830 MB. The training run writes to a new folder under `resultados/`. To check the pipeline quickly, change 256 to 1 and use `step-0001`. A one-step run only checks the software.

~~~bash
python -m experimentos.copia.study run --stage checkpoint --steps 256 --seeds 202 --microbatch 2 --salida resultados/demo
ck=resultados/demo/copy64-s202/step-0256
out=resultados/search
python -m experimentos.copia.example --checkpoint "$ck"
python -m experimentos.copia.search --checkpoint "$ck" --out "$out" --micro 2
python -m experimentos.copia.check_search --checkpoint "$ck" --out "$out"
python -m experimentos.copia.search_report "$out"
~~~

Read `resultados/search/report.md`. The search locks the plan and candidate selection, checks the model and source hashes, and caches eight numbers per token position. Repeating the same command can reuse those caches. Use a fresh output directory for a changed experiment.

## Compare training runs

~~~bash
python -m experimentos.copia.study plan --stage screen --arms plain64 copy64
python -m experimentos.copia.study run --stage smoke --arms plain64 copy64 --steps 2 --microbatch 2 --salida resultados/smoke
~~~

Planning uses no GPU or data. The smoke run trains two variants and saves checkpoints. The larger studies support matched token counts or estimated FLOPs, fixed seeds, resume checks and paired confidence intervals.

| Question | Guide | Code |
|---|---|---|
| When does copying help? | [Copy mechanism](experimentos/copia/README.md) | [Model](experimentos/copia/modeling_copia.py) |
| What changes when Q/K or the MLP changes? | [Paired studies](experimentos/copia/estudio.md) | [Runner](experimentos/copia/study.py) |
| Does switching help on a frozen model? | [Search protocol](experimentos/copia/busqueda.md) | [Filter](experimentos/copia/adaptive.py) |
| Which training backend is faster? | [Profiling and benchmarks](experimentos/copia/rendimiento.md) | [Benchmark](experimentos/copia/benchmark.py) |

The detailed experiment guides are in Spanish. See also the [research notes](experimentos/copia/reutilizacion.md) and [contribution guide](CONTRIBUTING.md).

## Data and evaluation

Training uses [the official training dataset](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/tree/afaac338583a34e7437504a26f2bfb12f7424285) in published order and the [16k tokenizer](tokenizer/spanislm-16k-baseline/README.md). Pilot evaluation uses later documents from that training corpus. Those documents would be seen in a full-length training run. Keep the official exam separate.

In one experiment with a frozen checkpoint at 32.768 million training tokens, 27 candidates competed on development data. Only the selected mixture and its controls were scored on 1,024 separate validation documents. Lower weighted bits per byte (BPB) is better.

| Prediction rule | Validation BPB |
|---|---:|
| Original copy64 | 1.669222 |
| Two-token bonus alone | 1.663258 |
| Bayesian mixture without switching | 1.661571 |
| Adaptive mixture with switching | **1.660044** |

The paired 95% interval for the difference against copy64 was −0.010391 to −0.008150 BPB. It measures document variation at one seed. These are pilot scores. [Experiment details and limits](docs/experiment.md).

## License

[Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for the upstream trainer, evaluation weights and tokenizer. The repository excludes model checkpoints, training text and official exam samples.

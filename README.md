# Golfo Lab

Golfo Lab helps researchers decide which model change to try next. It reads development measurements and a ledger of past experiments, proposes one change, and records the criteria for accepting it. You score the candidate and the control on the same documents. Golfo Lab checks the results, estimates uncertainty and uses the recorded decision to plan the next round.

The included **Minigolfo** experiment asks when a language model should copy an earlier token. The proposal policy is specific to this model. You can reuse the sampling, verification, statistics and ledger tools with your own model or benchmark.

## Run two rounds offline

Use **Python 3.11 or newer**. Open a terminal at the root of the source tree containing `golfo_lab/`, `examples/` and `pyproject.toml`. These commands need only the Python standard library. They work without a GPU, data download or account.

```bash
python examples/minigolfo/demo_cycle.py --out resultados/walkthrough
python -m golfo_lab ledger check resultados/walkthrough/ledger.jsonl
```

The demo simulates probes, scores and costs. It runs the actual proposal, sampling, bundle, verification, statistics and ledger code. Look for **2 runs**, **128 distinct panel items** and the message `Minigolfo two-round offline demo passed.`

| Round | Change when the last token has no previous continuation | Change in bits per byte | Decision |
|---|---|---:|---|
| 1 | Halve the odds of copying | −0.000181 | Reject. The gain falls short of the required 0.0005. |
| 2 | Reduce those odds by 20% | −0.001201 | Promote. All criteria pass. |

Lower bits per byte (BPB) means better predictions. Open `resultados/walkthrough/ledger.md` for the comparisons and `next.json` in the same folder for the next question. The second change becomes the control. The next candidate quadruples the copy weight at positions that followed the same token.

Use a new output directory to repeat the demo. The [walkthrough](examples/minigolfo/README.md) shows how to reproduce a decision from saved scores and run a complete round with **measured CPU predictions**.

## Choose a starting point

| I want to… | Start here | What I need |
|---|---|---|
| Trace one prediction experiment from probes to the next proposal | [CPU walkthrough](examples/minigolfo/README.md#measure-one-round-on-cpu) | PyTorch, bundled tokenizer, no external data |
| Use my own scores or model | [Harness guide](docs/harness.md) | Paired scores, document IDs and a decision rule |
| Understand the mathematical guarantee | [Lean proof and its limits](docs/harness.md#check-the-lean-proof) | Lean 4 to rerun the proof |
| Evaluate a trained model | [Checkpoint and search](#train-a-checkpoint-and-search) | BF16-capable NVIDIA GPU, training shard, Lean 4 |
| Inspect the historical result | [Pilot report](docs/experiment.md) | No installation |

## Setup

Run `python -m golfo_lab --help` from the repository root. To install the equivalent `golfo-lab` command, use `python -m pip install -e .`. The package contains the harness. Keep the source tree for the examples, tokenizer and proof files.

For model experiments, use Python 3.12. These setup commands use Bash on Linux or WSL2. If you need a specific CPU or CUDA build, install the matching [PyTorch wheel](https://pytorch.org/get-started/locally/) in the environment before installing the requirements.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m examples.minigolfo.paired_copy --out resultados/paired
```

The last command measures a small untrained model on invented sentences. It writes the proposed rule, per-document scores, decision, ledger and next proposal. [Read the results](examples/minigolfo/README.md#measure-one-round-on-cpu).

## Train a checkpoint and search

This separate experiment compares a **fixed grid** of copy rules on a frozen model. It does not consume `next.json`. The checkpoint step also saves development diagnostics you can [use to start a new campaign](docs/harness.md#propose-the-next-minigolfo-experiment).

Complete the model setup and [Lean check](docs/harness.md#check-the-lean-proof) first. The training code downloads the first training shard (about 830 MB). Run from the repository root in Bash.

```bash
python -m experimentos.copia.study run --stage checkpoint --steps 256 --seeds 202 --microbatch 2 --salida resultados/demo
ck=resultados/demo/copy64-s202/step-0256
out=resultados/search
python -m experimentos.copia.example --checkpoint "$ck"
python -m experimentos.copia.search --checkpoint "$ck" --out "$out" --micro 2
python -m experimentos.copia.check_search --checkpoint "$ck" --out "$out"
python -m experimentos.copia.search_report "$out"
```

For a short training check, use `--steps 1` and `step-0001`. The [pilot](docs/experiment.md#reproduction-limits) used compiled training and a different microbatch size. This recipe produces a compatible checkpoint. Scores will vary.

## Data and evaluation

Minigolfo uses the first 500,000 rows of the [pinned training dataset](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/tree/afaac338583a34e7437504a26f2bfb12f7424285) in published order and the [16k tokenizer](tokenizer/spanislm-16k-baseline/README.md) from [Parámetro golfo](https://github.com/cervanteslabs/parametro-golfo). The pilot trained on the first 32,768 rows and drew development and validation documents from separate, later ranges of that shard. Keep the official held-out exam out of training, diagnostics and selection.

The historical pilot reduced weighted BPB from **1.669222 to 1.660044** on 1,024 validation documents at one training seed. The [report](docs/experiment.md) gives the controls, intervals and limitations. Neither walkthrough reproduces that scientific result.

## Check the harness and contribute

```bash
python -m unittest discover -s tests/harness -v
python -m golfo_lab doctor .
```

See [Contributing](CONTRIBUTING.md) and [Security](SECURITY.md). The code is licensed under [Apache 2.0](LICENSE). [NOTICE](NOTICE) credits the upstream trainer, weights and tokenizer. The source distribution omits model checkpoints, training text and official exam samples.

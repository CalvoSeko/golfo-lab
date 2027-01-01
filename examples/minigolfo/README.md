# Follow a Minigolfo experiment from question to decision

A language model can generate a token from its vocabulary or copy one it saw earlier. Suppose copying helps with repeats but hurts predictions of new tokens. **Should we reduce the odds of copying when the last token has never been followed by anything in the visible text?**

The first example uses scripted outcomes to show how the answer shapes the next question. The second runs the same policy with measured model predictions. Run all commands from the **repository root**. Use a fresh output directory for each run.

## Run two rounds with simulated scores

With Python 3.11 or newer, run the [demo](demo_cycle.py) without installing any packages.

```bash
python examples/minigolfo/demo_cycle.py --out resultados/walkthrough
python -m golfo_lab ledger check resultados/walkthrough/ledger.jsonl
```

The script generates synthetic probes, scores, checks and costs. It builds and verifies a code bundle, exercises the guard with a dry-run provider and imports a simulated results archive. No remote job starts. If you omit `--out`, the script removes the temporary artifacts when it exits.

### Read the evidence in order

Start in `resultados/walkthrough/`. The files below tell the story of one decision.

| Open | What to check |
|---|---|
| `probes.json` | Copying costs 0.15 bits per new token and saves 1.5 bits per nearby repeat. These are invented development observations. |
| `round-01-weak/proposal.json` | Compare `control` and `candidate`. Only `unmatched` changes, from 1 to 0.5. The proposal includes the [decision rule](promotion_rule.json). |
| `round-01-weak/lock/expected.json` | The panel contains 64 documents. Each of two pools contributes four items for every language and source combination. |
| `round-01-weak/measured/scores.json` | Each row contains the same document's losses under the base, candidate and rotated control. |
| `round-01-weak/report.md` | The candidate improves all four languages but saves only 0.000181 BPB against the base. |
| `round-02-branch/report.md` | A smaller reduction in copy odds, from 1 to 0.8, saves 0.001201 BPB on 64 fresh documents. |
| `ledger.md` and `ledger.jsonl` | The first format is for readers. The planner uses the second. Expect one rejection, one promotion and 128 excluded items. |
| `next.json` | Both rules keep `unmatched` at 0.8. The proposed change increases `factor` from 1 to 4. No third experiment has run. |

**Why reject a statistically clear improvement?** The rule requires a gain of at least 0.0005 BPB against the base and 0.0001 against the rotated control. For both comparisons the paired 95% interval must fall below zero and both pools must improve. Against the base, at least three languages must improve and neither source may regress. Round one misses the minimum gain against the base.

### Reproduce a decision without rerunning the experiment

Use the saved proposal so the CLI applies exactly the rule chosen before scoring. The second command compares the original and replayed decision files.

```bash
python -m golfo_lab stats resultados/walkthrough/round-01-weak/measured/scores.json --rule resultados/walkthrough/round-01-weak/proposal.json --json-out resultados/walkthrough/replay.json
python -c "from pathlib import Path; p=Path('resultados/walkthrough'); assert (p/'replay.json').read_bytes()==(p/'round-01-weak/decision.json').read_bytes(); print('Decision matches')"
```

Expect `Hold reference` and `Decision matches`. The CLI exits successfully for either scientific outcome. Read `advance` in the decision JSON to determine whether the candidate passed.

Now regenerate the next proposal from the ledger. Supply the demo's three-arm rule again. With unchanged inputs, this safely matches the existing file. A changed proposal requires a different output path.

```bash
python -m golfo_lab propose resultados/walkthrough/ledger.jsonl --probes resultados/walkthrough/probes.json --rule examples/minigolfo/promotion_rule.json --out resultados/walkthrough/next.json
```

Use the same Python environment for generation and replay. The standard library and NumPy can draw different bootstrap samples. Timestamps and archive metadata can also change across independent runs. Compare the decisions and parameters across runs.

## Measure one round on CPU

Follow the [model setup](../../README.md#setup). If you already ran its last command, open `resultados/paired/report.md` now. Otherwise run the [CPU example](paired_copy.py) once.

```bash
python -m examples.minigolfo.paired_copy --out resultados/paired
python -m golfo_lab ledger check resultados/paired/ledger.jsonl
```

The script builds a tiny untrained Transformer with a 64-dimensional copy head. It uses seed 101, one CPU thread and the bundled tokenizer. After dependency installation it needs no network, trained weights or external data.

1. **Measure copying.** On eight invented development sentences, [the probe](../../experimentos/copia/probes.py) compares token losses with and without copying. Open `probes.json` and look at `by_distance`. Positive `bits_saved` means copying helped.
2. **Propose one change.** The planner reads the distance groups and an empty history. It writes `proposal.json` with both rules and the criteria for promotion.
3. **Freeze the comparison.** The script excludes the eight development digests and selects 32 other sentences. The labels `web` and `wiki` distinguish two sentence templates per language. All text is invented.
4. **Predict each token twice.** The same model processes the same targets under both rules with a switching rate of 1/512. The script verifies the document identities and losses before running the paired comparison.
5. **Record and replan.** Check `decision.json`, `ledger.jsonl` and `next.json`. The ledger counts 40 excluded documents, including the eight used for probes.

### Compare with a reference run

With Python 3.12.13, PyTorch 2.14.1, Transformers 4.57.6, tokenizers 0.22.2 and NumPy 2.5.5, the first proposal halved copy odds in unmatched contexts. The measured result was **rejected**.

| Control BPB | Candidate BPB | Candidate minus control | Paired 95% interval |
|---:|---:|---:|---:|
| 3.953178 | 3.954469 | +0.001291 | +0.001239 to +0.001344 |

The interval lies entirely above zero. The planner skips a smaller retry of the same parameter and proposes a fourfold continuation weight next. Compare this with the simulated first round, where the candidate helped too little and a smaller retry remained eligible.

Replay the analysis and regenerate the next proposal with the two-arm default rule.

```bash
python -m golfo_lab stats resultados/paired/scores.json --rule resultados/paired/proposal.json --json-out resultados/paired/replay.json
python -m golfo_lab propose resultados/paired/ledger.jsonl --probes resultados/paired/probes.json --out resultados/paired/next.json
```

Library versions can change the random initialization or floating-point results. The templates share most of their words, so the interval describes a deliberately narrow exercise. Use the [trained-model report](../../docs/experiment.md) for empirical findings and the [harness guide](../../docs/harness.md) to start your own experiment.

## If a check fails

| Symptom | Action |
|---|---|
| Python cannot import `golfo_lab` or `examples` | Run from the directory containing `pyproject.toml`. Use `python -m` for the CPU example. |
| Missing `torch`, `transformers` or `tokenizers` | Activate the environment used for [model setup](../../README.md#setup). The first demo works without these dependencies. |
| Directory exists or a sealed artifact differs | Keep the old run for comparison. Choose a new `--out` and update the paths in subsequent commands. |
| The planner returns `stop` | Inspect the probe groups and prior decisions. No eligible change remains under the current policy. |

# Use Golfo Lab for a research campaign

A **round** compares one candidate with a control on a fixed set of documents, called a panel. A **campaign** is a sequence of rounds with a shared ledger. A promotion makes the candidate the control for the next comparison. It has no effect on a deployed model.

Start with the [runnable walkthrough](../examples/minigolfo/README.md) to generate the files used here. Commands assume the repository root. Multiline commands use Bash. Use `python -m golfo_lab COMMAND --help` for the full options.

| Stage | What Golfo Lab does | What the researcher supplies |
|---|---|---|
| Propose | Selects one supported change to the copy predictor or returns `stop` | Development probes, prior decisions and a rule for accepting a result |
| Lock | Selects a deterministic panel and writes its ordered document IDs | Eligible metadata, group quotas and all exclusion lists |
| Score | Checks returned rows against the panel and recomputes aggregates | Model execution and a loss for every document under every rule |
| Decide | Estimates a paired interval and checks the criteria fixed before scoring | The saved proposal and verified scores |
| Record | Appends a linked decision and checks the ledger | Measured results, panel counts and a unique run ID |

The [CPU script](../examples/minigolfo/paired_copy.py) connects these steps locally. The CLI exposes them separately. Running `propose` alone leaves the ledger untouched and starts no training or remote job.

## Propose the next Minigolfo experiment

The **copy64** model can generate from its vocabulary or copy a token from the visible prefix. Its copy head uses 64-dimensional queries and keys. A [development probe](../experimentos/copia/probes.py) compares the model's loss with the vocabulary-only loss. It groups targets by how recently they occurred. Positive `bits_saved` means copying helped, averaged per token in that group.

For a new campaign, use the `metrics.json` produced by the [checkpoint recipe](../README.md#train-a-checkpoint-and-search). For an offline trial, substitute `resultados/paired/probes.json` from the CPU walkthrough. Create the ledger only once.

```bash
mkdir -p resultados/campaign
touch resultados/campaign/ledger.jsonl
python -m golfo_lab propose resultados/campaign/ledger.jsonl \
  --probes resultados/demo/copy64-s202/step-0256/metrics.json \
  --out resultados/campaign/round-01/proposal.json
```

You may pass several development files after `--probes`. Use a single campaign for a consistent checkpoint and evaluation protocol. Each input must contain a group for new tokens and at least one group for repeats. Here is a minimal synthetic example.

```json
{
  "split": "dev",
  "arm": "copy64",
  "by_distance": {
    "novel": {"count": 90, "bits_saved": -0.15},
    "1-8": {"count": 20, "bits_saved": 1.5}
  }
}
```

The planner also accepts the same information under `diagnostics`. For older files without a split label it recognizes diagnostics paired with `scores.dev`. Check the provenance yourself. Keep every document that informed a proposal out of later comparisons.

### How a measurement becomes a hypothesis

Each distinct snapshot gets one vote. A signal needs a strict majority. Counts weight the reported mean for each distance group. Snapshots can share documents, so the votes alone do not measure statistical confidence.

| Observed on development data | Eligible change to the predictor |
|---|---|
| Copying costs bits on new tokens and saves bits on repeats | Reduce copy odds without a previous continuation (`unmatched`), or reward matching continuations of one or two tokens (`factor`, `second`). |
| Copying costs bits overall | Reduce copy odds everywhere (`odds`). |
| Copying helps repeats at least 65 tokens away | Increase copy odds after a two-token prefix match (`paired`). |

The observed target tells us whether a token was new. At prediction time the model can only see the prefix. A missing continuation is a testable cue for reducing copying. It can be wrong, as the CPU example shows. The planner uses distance summaries. Other diagnostics, such as attention entropy, remain available for inspection.

The [policy](../golfo_lab/hypotheses.py) changes one parameter from its default at a time. It takes the first supported option unless you supply `--model NAME`. That optional mode sends aggregate distance measurements and allowed parameter sets to an existing Ollama service on the local machine. The service can select an index only.

The last linked promotion becomes the control. Previously tried parameters and questions constrain what comes next. A rejection allows a smaller change unless the recorded 95% interval for candidate minus control lies entirely above zero in weighted BPB. In that case the planner skips that parameter against the same parent. Aborted attempts can be retried. Older entries without a proposal link suppress repeated questions but cannot establish a new control.

Inspect `status` before continuing. For `stop`, read `reason` and end the round. For `proposed`, review the control, candidate, rationale, prediction and promotion rule. The proposal includes a digest of the ledger and a checksum of the plan. Save the original file. To use different acceptance criteria, pass `--rule path/to/rule.json` **when proposing**, before observing panel scores.

## Lock a fresh panel

Use the same content digest convention for training, probes, prior panels and candidates. For example, the CPU script uses SHA-256 of each sentence's UTF-8 bytes. Exact matches catch duplicates under that convention. They cannot detect paraphrases or missing exclusion lists.

Prepare a JSON list or JSONL file with one metadata object per candidate. Include `digest`, `lang`, `source` and `nbytes`. Keep text and token IDs in a separate store keyed by digest. The CLI copies supplied fields into the manifest. Digest lists are JSON arrays of strings or objects containing `digest`.

Here is a template for your own inputs. The first round excludes the probe documents. Resupply the training digests every round.

```bash
python -m golfo_lab lock --pool test=candidates.jsonl --strata lang source --quota 4 \
  --exclude probe-digests.json --train-digests train-digests.json \
  --out resultados/campaign/round-01/lock
```

The sampler selects evenly spaced items from each group in input order unless you provide `--order-key`. Four languages, two sources and a quota of four give 32 documents. Check the returned counts and group coverage against your design. For a required set of groups, pass `--strata-order` with the ordered values for each field.

| File in `lock/` | Contents |
|---|---|
| `expected.json` | The selected documents in scoring order |
| `excluded.json` | The supplied prior exclusions, including probe IDs if provided |
| `lock.json` | Counts and checksums for the two files |

For round two, pass **both** previous files to `--exclude`. In this example eight probes and 32 previous documents give 40 prior exclusions. Change `--expect-prior` if the actual union differs. Add any new probe digests as another exclusion file.

```bash
python -m golfo_lab lock --pool test=candidates.jsonl --strata lang source --quota 4 \
  --exclude resultados/campaign/round-01/lock/excluded.json \
  --exclude resultados/campaign/round-01/lock/expected.json \
  --train-digests train-digests.json --expect-prior 40 \
  --out resultados/campaign/round-02/lock
```

The two-round demo has a different design. Check its second panel against the 64 earlier documents with this command.

```bash
python -m golfo_lab lock-verify resultados/walkthrough/round-02-branch/lock/expected.json resultados/walkthrough/round-02-branch/lock/excluded.json --strata lang source --expect-prior 64
```

## Score the same targets under both rules

Run your own scorer or adapt [the CPU scoring function](../examples/minigolfo/paired_copy.py). For the default proposal, call `adaptive_log_probs(model, ids, **plan[arm], denominator=512)` once per arm, keeping the model weights, switching probability, tokenizer, prefix, windows and target mask identical. In overlapping windows, charge loss only for new targets.

Preserve each locked metadata row and add one total negative log likelihood in **nats** for each arm. The example below shows the shape of one row. A full input needs all groups. Use the actual digest and lengths from your lock.

```json
{"rows": [
  {"panel":"test","digest":"example-id","lang":"es","source":"web",
   "nbytes":1200,"control":842.0,"candidate":840.0}
]}
```

Call [`verify_scored_rows`](../golfo_lab/verify.py) with the locked metadata, prior exclusions, arms and group weights before analysis. For remote archives, use [the import check](#verify-a-remote-result). The `stats` command expects verified input. It cannot establish that the submitted losses came from the intended model.

### Decide whether the candidate advances

For each language, sum losses, divide by the sum of UTF-8 bytes and divide by ln(2). Weight Spanish by 0.4 and Catalan, Galician and Basque by 0.2 each. A negative candidate-minus-control difference means an improvement.

The default rule resamples documents within each language and source, using the same sampled indices for both arms. With 10,000 draws and seed 202, the 95% interval must lie below zero and at least three languages must improve. This measures document variation at fixed weights. It cannot estimate variation across training seeds. The [three-arm demo rule](../examples/minigolfo/promotion_rule.json) adds minimum gains and checks by panel and source.

```bash
r=resultados/campaign/round-01
python -m golfo_lab stats "$r/scores.json" --rule "$r/proposal.json" \
  --json-out "$r/decision.json" --report-out "$r/report.md"
```

Read `advance` and the per-reference comparisons. Exit code zero means the calculation completed. Both rejection and promotion are valid results.

## Record the outcome and plan again

Use the measured values from `decision.json` and counts from the lock. The following **template** illustrates a rejection with eight prior exclusions and 32 newly scored items. Replace the numbers before using it. The [CPU example](../examples/minigolfo/paired_copy.py) transfers the exact values programmatically.

```bash
ledger=resultados/campaign/ledger.jsonl
python -m golfo_lab ledger record "$ledger" --run-id round-01 \
  --proposal resultados/campaign/round-01/proposal.json --decision rejected \
  --panel-items 32 --prior-excluded 8 --delta 0.0001 --ci -0.0001 0.0003
python -m golfo_lab ledger check "$ledger"
python -m golfo_lab ledger render "$ledger" --out resultados/campaign/ledger.md
```

The ledger validates unique run IDs, digest formats and nondecreasing cumulative exclusion counts. It records the outcome you supply. Keep the actual lock files, proposal, scores, decision and environment together. A count alone cannot identify a document. Rerun `propose` with the updated ledger, the development probes and a new output path such as `resultados/campaign/round-02/proposal.json`.

## Check the Lean proof

The adaptive predictor mixes two fixed prediction rules. After each observed token, it updates their relative weights and transfers a small share to the other rule. The [proof](../experimentos/copia/Buscar.lean) bounds the extra loss relative to either fixed rule by **12 bits per scored suffix of up to 1,000 tokens**, even after a warm-up prefix. It assumes positive likelihoods and exact arithmetic.

Install [Lean via elan](https://lean-lang.org/install/). The [toolchain file](../lean-toolchain) selects Lean 4.37.1. Only the Lean standard library is required.

```bash
lean --version
python -m golfo_lab certify experimentos/copia/Buscar.lean \
  --support experimentos/copia/Mezcla.lean \
  --theorem Buscar.posteriorFloor \
  --theorem Buscar.suffixBound \
  --theorem Buscar.twelveBits \
  --theorem Buscar.rollingBound \
  --theorem Buscar.acceptedList \
  --out-dir resultados/lean
```

The CLI checks the named theorems' reported axioms and checks that sources remain unchanged during compilation. Look for `admitted` in the printed JSON. The expected denominators are **512, 1024 and 2048** for switching probability 1/d. The proof covers the formula. Floating-point accuracy, model quality and data separation require separate checks. The CPU walkthrough fixes d at 512 and can run without Lean.

## Package an experiment for another machine

The [example bundle](../examples/minigolfo/bundle_example.json) packages the single-prediction script and its local dependencies. It pins the tokenizer and forbids paths under `evals/`.

```bash
python -m golfo_lab pack --config examples/minigolfo/bundle_example.json --out resultados/example-bundle
python -m golfo_lab pack-verify resultados/example-bundle/input.tar.gz --forbid evals/
```

For your own code, set `package_prefix` and `entry_modules`. Declare dynamic imports and data files explicitly. Inspect the resulting manifest before sending anything. A path filter cannot detect exam text copied into another file.

The optional `bootstrap` command writes a Bash runner. The `guard` process monitors the time and transfer budget and can destroy a remote instance. Use the dry-run provider for local checks. The walkthrough uses it without credentials. Read [Security](../SECURITY.md) before configuring a real provider.

## Verify a remote result

After the two-round walkthrough, reimport the simulated first archive into a separate directory. This example explicitly allows two files, checks the reported diagnostics and recomputes the scores from the locked rows.

```bash
python -m golfo_lab verify resultados/walkthrough/round-01-weak/complete.tar \
  --dest resultados/reimport --allow scores.json --allow environment.json \
  --scores-file scores.json --expected resultados/walkthrough/round-01-weak/lock/expected.json \
  --excluded resultados/walkthrough/round-01-weak/lock/excluded.json \
  --arm base --arm candidate --arm rotated --suffix _full --bits --check-probes \
  --group-weights '{"es":0.4,"ca":0.2,"gl":0.2,"eu":0.2}'
```

Expect about 1.037944 BPB for the base and 1.037764 for the candidate. For a real transfer, supply `--sha256` with the expected archive digest from a trusted source. The importer rejects unexpected members, conflicting files and misaligned scores. It checks submitted diagnostics against limits. Independent model execution is still required to reproduce the measurements.

## Adapt the harness to another benchmark

Keep the lock, verifier, statistics and ledger. Supply your own proposal policy and model runner. For accuracy, emit per-item 0 or 1, use `denominator_key: null`, `scale: 1.0` and `lower_is_better: false` in your rule, and set the group weights and label for your task. Use `ledger record --question` for decisions without a copy64 proposal. For a different cloud provider, implement `verify(instance_id)` and `destroy(instance_id)` from the [provider interface](../golfo_lab/guard.py).

The [Spanish study notes](../experimentos/copia/estudio.md) cover training comparisons. The following commands show a plan and a separate two-step GPU check.

```bash
python -m experimentos.copia.study plan --stage screen --arms plain64 copy64
python -m experimentos.copia.study run --stage smoke --arms plain64 copy64 --steps 2 --microbatch 2 --salida resultados/smoke
```

Further reading includes the [copy mechanism](../experimentos/copia/README.md), [search protocol](../experimentos/copia/busqueda.md) and [training benchmarks](../experimentos/copia/rendimiento.md) in Spanish.

# A frozen copy head on Minigolfo

We tested whether a language model should lean more heavily on earlier text when the previous one or two tokens repeat. On 1,024 validation documents the largest improvement came from the copy rule itself. Allowing the preferred rule to change within a document improved the score further.

This was a fixed search over 27 candidates on one trained checkpoint. The [harness walkthrough](../examples/minigolfo/README.md) shows a separate workflow that proposes one change at a time from development probes and a ledger. Its demo scores and CPU measurements are independent of this table.

## What changed

One 12-layer Transformer produces a distribution over 16,384 tokens, a copy gate and attention to earlier positions. The original prediction P sends the gate's unused attention mass back to the vocabulary. The alternative Q multiplies attention at selected positions and normalizes again, including that fallback. Both predictors sum the mass of repeated occurrences of a token.

![A worked prediction from the frozen model](architecture.png)

In the synthetic example, two words preceded Juan that match the end of our prefix, “casa de”. Only “de” matches before Ana. The raw attention for Juan gets a factor of 16, while Ana gets a factor of 4. Renormalization means the final token probabilities need not grow by those factors.

The filter begins each input window with equal weights. For every position, let p and q be the likelihoods assigned to its observed token, w the prior weight of P, and h the switching probability.

~~~text
mixture   = w p + (1 − w) q
posterior = w p / mixture
next w    = h + (1 − 2h) posterior
~~~

The current mixture is scored before its observation updates the weights. The filter sees only the prefix available to the model. In an overlapping window it uses the visible context to recover the weights and charges loss only on new targets. The learned gate and the filter serve different functions. The gate allocates mass to copying, while the filter chooses how much to trust each copy rule.

## Search and evaluation

The search screened nine copy-rule variants. Four reward one matching predecessor by 2×, 4×, 16× or 64×. Three apply 2×, 4× or 16× for each matching predecessor up to two. Two halve or double the copy gate's odds.

For each rule, Lean admitted three switching rates out of eight, yielding 27 adaptive candidates. The bound assumes strictly positive likelihoods in exact arithmetic. The [Lean proof](../experimentos/copia/Buscar.lean) covers a scored suffix of up to 1,000 tokens after any warm-up prefix. It limits excess loss relative to either fixed predictor to 12 bits per suffix. It does not rank the predictions.

The configuration with the lowest weighted development BPB used a 4× bonus per match and h = 1/512. The runner locked this choice and the best simpler control before evaluating validation data.

| Panel | Row range, end excluded | Documents | Scored targets |
|---|---|---:|---:|
| Development | 100,000–120,000 | 512 | 407,393 |
| Validation | 400,000–440,000 | 1,024 | 847,497 |

The validation panel contains 128 documents per language and source combination. The sources are web and wiki. It excludes exact duplicates from the development and earlier confirmation panels. For each language, total bits are divided by total UTF-8 bytes. The weights are 40% Spanish and 20% each Catalan, Galician and Basque.

| Validation language | Original BPB | Adaptive BPB | Difference |
|---|---:|---:|---:|
| Spanish | 1.598330 | 1.591412 | −0.006918 |
| Catalan | 1.410213 | 1.399418 | −0.010795 |
| Galician | 1.801383 | 1.791273 | −0.010110 |
| Basque | 1.937853 | 1.926703 | −0.011150 |
| **Weighted** | **1.669222** | **1.660044** | **−0.009178** |

The paired 95% interval against the original model was [−0.010391, −0.008150] BPB. The two-token bonus alone scored 1.663258 BPB. The best matched control, a Bayesian mixture with the same bonuses and h = 0, scored 1.661571 BPB. The adaptive mixture improved on it by 0.001527 BPB. The paired 95% interval was [−0.001681, −0.001387]. The bootstrap used 10,000 resamples within each language and source, with the same documents drawn for each predictor. It captures uncertainty across documents for one checkpoint. A replication should use additional training seeds and reserve new validation documents for further design changes.

## Reproduction limits

The [original study](../experimentos/copia/rendimiento.md) used seed 202, 256 updates at 128,000 prediction targets each, BF16, microbatches of four, compiled training and a preference for FlashAttention. It ran on an RTX 5060 Laptop GPU. Training used the first 32,768 rows of the published shard. The checkpoint had 97,738,048 parameters. Its safetensors file had SHA-256 `9f0a9329ca89ee503840cffbdec80b1ebf84656645188009144ad569bad232f2`.

The [checkpoint recipe](../README.md#train-a-checkpoint-and-search) creates a compatible checkpoint using eager training. It uses a different execution path and microbatch size. Exact numerical reproduction of the table is not guaranteed. The original weights and validation documents are excluded from this repository.

The frozen search needed one Transformer pass per batch to extract the statistics. This took 68.1 seconds and peaked at 663 MiB of PyTorch-allocated GPU memory, excluding model setup, CPU scoring and separate verification. The full-vocabulary implementation agreed with cached replay to within 0.000001 in log probability over 12 development windows. Both the diagrams and CPU example use an invented sentence.

## Prior work

The filter follows [Koolen and de Rooij, section 4.2](https://arxiv.org/pdf/0802.2015#page=25) and [Adamskiy et al., theorem 4](https://jmlr.org/papers/volume17/13-533/13-533.pdf#page=9). Related ideas include [neural caches](https://arxiv.org/abs/1612.04426) and [induction heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html). See the [Spanish design notes](../experimentos/copia/busqueda.md) for proof details and reuse decisions.

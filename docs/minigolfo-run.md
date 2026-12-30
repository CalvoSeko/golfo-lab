# Confirm three layouts and train the Minigolfo winner

This branch preserves the [training plan for L00, seed 101](minigolfo-l00.json). The source hashes refer to the bytes in a fresh Git checkout. The two reference scripts use CRLF as on the training machine. The model has 97,737,536 active parameters. Its 64-dimensional pointer can copy from the current document through the current input position, excluding EOS. The Transformer itself uses the usual causal mask across the full 1,000-token row.

## Evaluate the published weights without retraining

Download the five folders from the model revision linked in the submission. Review the two Python files in each folder before loading a model. From the Golfo Lab root, with the competition at ../SpaniSLM and the checkpoint folders in ./weights, run

~~~bash
for ck in ck_010 ck_025 ck_050 ck_075 ck_100; do
  python -m experimentos.copia.official_score --repo ../SpaniSLM \
    --model "weights/$ck" --out "resultados/recheck/$ck" --device cuda --batch 4
done
~~~

Each call uses the official BPB tasks, the 1,000-token context, the EOS prefix and all 600 documents. The special input loader runs the local model code. The original evaluation used lm-eval 0.4.13 and Transformers 4.57.6.

## Repeat the architecture selection

The confirmation compares original copy64 and two alternatives that move capacity from attention to feed-forward layers. In the first affected block the head count falls from 12 to 5 and the feed-forward width rises from 3,072 to 3,968. In the next block use 11 heads and 3,200 units. L00 starts at block 0 and L07 at block 7.

Each of three seeds (808, 909, 1001) starts from matched random weights and trains all three layouts. Every trial consumes the first 32,768 rows in the same order. Each uses 256 updates of 128,000 targets with the full 3,906-step cosine schedule. The first 78 updates warm up to 0.0006. Training uses PyTorch compilation, BF16, causal SDPA with FlashAttention preferred and fused AdamW.

L00 won at each seed. Its mean development BPB was 1.688369, against 1.724951 for L07 and 1.742280 for copy64. Those nine pilot runs used 294,912,000 targets in total, separately from the final run. Small numerical differences across GPUs can affect the outcome. Verify that the selected layout is L00 before repeating the full run.

The winner has the lowest mean weighted bits per byte (BPB) over all three seeds. We measure on 1,024 development documents from rows 40,000 through 79,999, sampled equally by language and source. The decision is fixed before the full training stream reaches these rows. The official exam stays outside selection.

## Running from the Golfo Lab root

Use the environment in the [main guide](../README.md) and a local checkout of the [competition](https://github.com/cervanteslabs/parametro-golfo) with the official evaluation files. Replace the path below if it lives elsewhere.

~~~bash
repo=../SpaniSLM
python "$repo/tokenizer/spanislm-16k-baseline/verify.py"
python "$repo/evals/bpb_heldout/tools/verify_bpb_heldout.py"
python -m experimentos.copia.threeway --out resultados/threeway-01
python -m experimentos.copia.winner --repo "$repo" --confirmation resultados/threeway-01 --out resultados/minigolfo-01
~~~

To start the second job while confirmation is running, add --wait after the first job has written its run.log file. This option expects the confirmation output to be redirected to that log. Keep the two commands in separate terminals in that case. The winner launcher waits for the decision file, checks the nine records and uses the independent reference seed 101. It trains from scratch. It pauses at update 16 and resumes in another process, then saves a rolling recovery file every 128 steps and at all five checkpoints.

If interrupted, repeat the command with its original directory. A mismatched schedule, training code, dataset, checkpoint or experiment identifier triggers an error. Keep the source files unchanged for the duration of a run. The training code streams the first 499,968 rows from the pinned first shard, including batches that span Parquet row groups. It skips the final 32 rows to match the reference batch count.

## What the outputs mean

The comparison report is in resultados/threeway-01/report.md. Each completed trial retains training metrics and document losses. The final trainer keeps full model exports and a rolling AdamW recovery state in resultados/minigolfo-01. The five exports are named ck_010, ck_025, ck_050, ck_075 and ck_100. Training records both the dense 6ND estimate with the copy product and a second estimate that includes the ordinary attention matrix products. The stopping rule follows the published dense approximation plus the copy product. See [the accounting discussion](https://github.com/cervanteslabs/parametro-golfo/pull/27) for uncertainty in this convention.

After training, the launcher evaluates each trusted local export in an independent process using the competition tasks, prefix token 1 and the original tokenizer. Only full results accepted by bpb_ponderado.py appear in the final report. Repeating the launcher verifies completed outputs and retries missing evaluations in new attempt directories. Never run the custom-code loader against unreviewed model directories.

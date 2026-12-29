"""Compara la mezcla y el vocabulario sobre las mismas filas sin volver a entrenar."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


def paired_stats(rows, rng):
    gains = np.array([float(r["bits_saved"]) for r in rows])
    nll_off = np.array([float(r["nll_off"]) for r in rows])
    nll_on = np.array([float(r["nll_on"]) for r in rows])
    np.testing.assert_allclose(gains, (nll_off - nll_on) / math.log(2), atol=1e-5)
    repeat = np.mean([float(r["repeat_contribution"]) for r in rows])
    weight = np.mean([float(r["copy_weight"]) for r in rows])
    # Una unidad de remuestreo = una fila entera con las dos predicciones.
    means = np.concatenate([rng.choice(gains, (100, len(gains))).mean(1) for _ in range(50)])
    low, high = np.quantile(means, [0.025, 0.975])
    return dict(rows=len(rows), nll_off=nll_off.mean(), nll_on=nll_on.mean(),
                bits_saved=gains.mean(), lo=low, hi=high, weight=weight,
                repeat=repeat, novel=gains.mean()-repeat, share_better=(gains > 0).mean())


def report(out):
    run = json.loads((out / "resumen.json").read_text(encoding="utf-8"))
    log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    with (out / "probe.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    start = run["steps"] * run["batch"]
    assert len(log) == run["steps"] and len(rows) == run["probe"]["all"]["rows"]
    assert [int(r["row"]) for r in rows] == list(range(start, start + len(rows)))
    rng = np.random.default_rng(run["seed"])
    groups = {"all": rows}
    for lang in ("es", "ca", "gl", "eu"):
        groups[lang] = [r for r in rows if r["lang"] == lang]
        for src in ("web", "wiki"):
            groups[f"{lang}_{src}"] = [r for r in groups[lang] if r["source"] == src]
    stats = {k: paired_stats(v, rng) for k, v in groups.items() if v}
    for lang, values in run["probe"].items():
        np.testing.assert_allclose(stats[lang]["bits_saved"], values["bits_saved"])
    (out / "paired.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    projection = run["full_projection"]
    cfg = json.loads((out / "ck_100/config.json").read_text())
    context = cfg["max_position_embeddings"]
    tokens = projection["predictions"]
    cap = 3 * 10**17
    headroom = (cap - projection["subtotal"]) / tokens
    batch = run["batch"] * context
    max_tokens = min(tokens, cap * tokens // (projection["subtotal"] * batch) * batch)
    if headroom < 0:
        margin = (f"The projection exceeds the cap by {-headroom:,.0f} FLOPs per target. "
                  f"At most {max_tokens:,} targets fit in full batches under this estimate.")
    else:
        margin = f"The projection leaves {headroom:,.0f} FLOPs per target."
    # Sensibilidad si además se cobran QK y AV causales de todo el Transformer.
    width = cfg["hidden_size"]
    value_width = cfg["num_hidden_layers"] * width
    qk_width = value_width - cfg.get("narrow_layers", 0) * (
        width - cfg["num_attention_heads"] * cfg.get("qk_dim", 0))
    attn = 6 * (qk_width + value_width) * (context+1) / 2
    with_attn = (projection["subtotal"] + attn * tokens) / cap
    warmup = run.get("warmup_steps", max(1, int(run["steps"] * .02)))
    init = ("The 128 extra output columns per MLP started at zero."
            if run.get("zero_extra_output") else "Standard initialization.")
    text = [
        f"# Minigolfo copy pilot | Q/K {cfg.get('qk_dim', 64)} in the last four layers, "
        f"MLP {cfg['intermediate_size']:,}",
        "",
        f"Seed {run['seed']}, {run['steps']} updates, {run['pilot_budget']['predictions']:,} training "
        f"targets, {run['parameters']:,} parameters. The next {len(rows):,} rows "
        f"({start:,} through {start+len(rows)-1:,}, zero-based) were scored after training. "
        "No official exam data entered this experiment.",
        "", f"Linear warmup over {warmup} update(s), then cosine decay. {init}",
        "",
        "## What the copy head contributed",
        "",
        "Off and on use the same trained model and hidden states. Closing the gate returns all "
        "probability to the ordinary vocabulary. NLL is in nats per target. Positive savings "
        "mean that copying helped. The two contribution columns sum to the net bits saved "
        "per target, up to rounding. Gate is the mean probability assigned to copying after fallback.",
        "",
        "| Group | Rows | NLL off | NLL on | Bits saved | 95% interval | Repeats | New | Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in sorted(stats, key=lambda x: "_" in x):
        x = stats[name]
        text.append(f"| {name} | {x['rows']} | {x['nll_off']:.4f} | {x['nll_on']:.4f} "
                    f"| {x['bits_saved']:+.4f} | {x['lo']:+.4f} to {x['hi']:+.4f} "
                    f"| {x['repeat']:+.4f} | {x['novel']:+.4f} | {x['weight']:.1%} |")
    text += [
        "",
        "The intervals resample paired rows 5,000 times within each group. They describe "
        "variation in this prefix, assuming independent rows. They omit seed uncertainty. "
        "Small source groups are exploratory. The all-row average follows the observed training mix. "
        "This test measures the immediate effect of the gate. Measuring the total training effect "
        "requires a separate matched control. It provides no official weighted BPB score.",
        "",
        "## Compute and memory",
        "",
        f"- {run['device']}, batch {run['batch']}, microbatch {run['microbatch']}, BF16 autocast.",
        f"- Peak PyTorch allocation {run['peak_allocated']/2**30:.2f} GiB, "
        f"peak reserved {run['peak_reserved']/2**30:.2f} GiB. Other applications are excluded.",
        f"- {run['tokens_s']:,.0f} training targets/s over {run['train_seconds']:.1f} s of updates. "
        f"Training including checkpoint writes took {run['train_wall_seconds']:.1f} s.",
        f"- Pilot training subtotal {run['pilot_budget']['subtotal']:.5e} FLOPs. "
        f"Projection for {projection['predictions']:,} training targets "
        f"is {projection['subtotal']:.5e} FLOPs or {projection['fraction']:.3%} of the cap.",
        "- This uses 6ND plus six operations per pointer dimension per key per target "
        "for score products and their gradients, including the fallback key. The dense approximation "
        "omits explicit backbone attention products. Masking, normalization, aggregation, "
        "optimizer, logging and the separate inference probe are outside this subtotal. "
        "Custom accounting still needs confirmation.",
        f"- {margin} If all standard Transformer "
        f"attention products were also counted, even using just the causal triangle for the "
        f"backbone would add about {attn:,.0f} FLOPs per target and bring the projection "
        f"to {with_attn:.2%}. This sensitivity check uses a different convention than the "
        "[published dense baseline](https://github.com/SpaniSLM/parametro-golfo#reglas).",
    ]
    if (out / "checks.json").exists():
        checks = json.loads((out / "checks.json").read_text())
        text += [
            "", "## Export checks", "",
            f"All {checks['checked_checkpoints']} checkpoints had the expected parameter count. "
            f"After reloading the final Hugging Face model, the maximum change in mean loss "
            f"over the first {checks['probe_rows_rechecked']} probe rows was "
            f"{checks['probe_max_row_nll_change']:.2g} nats. The maximum absolute difference "
            f"between the full distribution and the target-only loss was "
            f"{checks['full_vs_target_max_error']:.3g} nats per target.",
            "",
            "[Verification and forward operator counts](checks.json) include shape-based "
            "matrix multiplication counts from PyTorch. The attention counter uses the full "
            "square, even for causal attention. These are separate from the competition estimate.",
        ]
    text += ["", "[Run summary](resumen.json) · [Paired statistics](paired.json) · "
             "[Probe rows](probe.csv) · [Training log](log.jsonl) · [Final checkpoint](ck_100/)"]
    (out / "report.md").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    report(parser.parse_args().out)

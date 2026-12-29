"""Mide los efectos de Q/K y del MLP por separado y su interacción, sin entrenar."""
import argparse
import csv
import json
import math
from pathlib import Path

from .compare import MODELS, group_masks, interval, paired, read_runs, score_runs


COPY, QK, MLP, BOTH = MODELS.values()


def effects(scores, seed):
    """Las cuatro pérdidas deben corresponder a las mismas filas, en el mismo orden."""
    base = scores[COPY]
    changes = {name: paired(base, scores[name], seed) for name in (QK, MLP, BOTH)}
    a, b, c, d = (scores[name][:, 0] / math.log(2) for name in (COPY, QK, MLP, BOTH))
    return dict(rows=len(base), comparisons=changes,
                qk_at_wide=interval(d - c, seed), mlp_at_narrow=interval(d - b, seed),
                interaction=interval((d - c) - (b - a), seed))


def estimate(x):
    return f"{x['delta_bits']:+.5f} [{x['lo']:+.5f}, {x['hi']:+.5f}]"


def training_curve(path):
    log = (path / "log.jsonl").read_text(encoding="utf-8").splitlines()
    return [{k: entry["metrics"]["all"][k] for k in ("nll_on", "nll_off", "copy_weight")}
            for entry in map(json.loads, log)]


def markdown(data):
    runs = data["runs"]
    control = runs[COPY]
    primary = data["matched"]["groups"]["all"]
    lines = [
        "# Minigolfo | Separating Q/K width from feed-forward width", "",
        f"Seed {control['seed']}, {control['steps']} updates and "
        f"{control['pilot_budget']['predictions']:,} targets per model. The same ordered prefix, "
        "batch size, learning-rate schedule and copy mechanism were used in all four runs. "
        "QK32 halves query and key width in layers 9–12. MLP3200 adds 128 units in each of 12 layers.",
        "", "## Matched evaluation", "",
        "Loss is in nats per target. Changes are in bits per token relative to Copy. "
        "Positive changes mean higher loss. The primary rows match the previous comparison. "
        "All evaluation rows come from the training shard beyond the pilot prefix. "
        "The official BPB exam was excluded.", "",
        "| Model | Loss | Change [95% interval] | Change with copying off | Copy savings | Copy weight |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    ref = primary["comparisons"][QK]
    lines.append(f"| Copy | {ref['nll_control']:.5f} | — | — | {ref['copy_gain_control']:.5f} "
                 f"| {ref['gate_control']:.2%} |")
    for name, x in primary["comparisons"].items():
        lines.append(f"| {name} | {x['nll_variant']:.5f} | {estimate(x)} "
                     f"| {x['vocab_delta_bits']:+.5f} | {x['copy_gain_variant']:.5f} "
                     f"| {x['gate_variant']:.2%} |")
    lines += [
        "", "Closing the copy gate at evaluation keeps the hidden states fixed. The difference "
        "in total loss equals the change with copying off minus the change in copy savings.",
        "", "## Does the effect of one change depend on the other?", "",
        "| Change | Other setting | Bits/token [95% interval] |", "|---|---|---:|",
        f"| Narrow Q/K | MLP 3,072 | {estimate(primary['comparisons'][QK])} |",
        f"| Narrow Q/K | MLP 3,200 | {estimate(primary['qk_at_wide'])} |",
        f"| Widen MLP | Q/K 64 | {estimate(primary['comparisons'][MLP])} |",
        f"| Widen MLP | Q/K 32 | {estimate(primary['mlp_at_narrow'])} |",
        f"| Interaction | Combined change minus both individual changes | {estimate(primary['interaction'])} |",
    ]
    for key, title in (("matched", "Primary rows"), ("probe", "Original diagnostic rows")):
        group = data[key]
        lines += ["", f"## {title} {group['first']}–{group['last']} (zero-based)", "",
                  "| Group | Rows | QK32 | MLP3200 | Both | Interaction |",
                  "|---|---:|---:|---:|---:|---:|"]
        for name, g in group["groups"].items():
            deltas = " | ".join(f"{x['delta_bits']:+.5f}" for x in g["comparisons"].values())
            lines.append(f"| {name} | {g['rows']} | {deltas} | {g['interaction']['delta_bits']:+.5f} |")
    lines += ["", "The pooled mean follows the observed language mix. Intervals use 5,000 paired "
              "bootstrap samples of rows and assume independent rows. The model seed is fixed. "
              "The intervals omit training variability and cannot predict full-run BPB."]
    if control["steps"] >= 7:
        lines += [
            "", "## Early training", "",
            "The original combined pilot had a loss spike at step 6. These are batch averages "
            "before the corresponding optimizer updates. Loss is in nats per target.", "",
            "| Model | Step 6 loss | Step 6 loss with copying off | Step 6 copy weight | Step 7 copy weight |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, curve in data["training"].items():
            six, seven = curve[5:7]
            lines.append(f"| {name} | {six['nll_on']:.4f} | {six['nll_off']:.4f} "
                         f"| {six['copy_weight']:.2%} | {seven['copy_weight']:.2%} |")
    lines += [
        "", "## Training cost", "",
        "| Model | Parameters | Peak allocated | Training time | Estimated cap at 499.968M targets |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, run in runs.items():
        lines.append(f"| {name} | {run['parameters']:,} | {run['peak_allocated']/2**30:.3f} GiB "
                     f"| {run['train_wall_seconds']:.1f} s | {run['full_projection']['fraction']:.3%} |")
    lines += [
        "", "Wall time includes checkpoints. Background GPU load varied. The estimate uses "
        "6ND plus pointer score products and their gradients. Standard attention products and "
        "other operations are excluded. The competition's custom accounting is pending.",
        "", "[All estimates](ablation.json) · [Per-row measurements](rows.csv)",
    ]
    return "\n".join(lines) + "\n"


def run(paths, out):
    runs = read_runs(paths)
    if list(runs) != [COPY, QK, MLP, BOTH]:
        raise ValueError("Orden esperado: control, solo Q/K, solo MLP, ambos cambios")
    out.mkdir(parents=True, exist_ok=False)
    scores, start, n, langs, sources = score_runs(paths, runs)
    result = {"runs": {key: {k: v for k, v in run.items() if k != "probe"}
                       for key, run in runs.items()},
              "training": {name: training_curve(path) for name, path in zip(runs, paths)}}
    with (out / "rows.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["row", "lang", "source", "model", "nll_on", "nll_off", "copy_weight",
                         "repeat_fraction", "bits_saved", "repeat_contribution"])
        for index, key in enumerate(("probe", "matched")):
            first = start + index*n
            masks = group_masks(langs[first:first+n], sources[first:first+n])
            groups = {}
            for name, mask in masks.items():
                selected = {model: values[index][mask] for model, values in scores.items()}
                groups[name] = effects(selected, runs[COPY]["seed"])
            result[key] = dict(first=first, last=first+n-1, groups=groups)
            for model, values in scores.items():
                for i, row in enumerate(values[index], first):
                    writer.writerow([i, langs[i], sources[i], model, *row])
    (out / "ablation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out / "ablation.md").write_text(markdown(result), encoding="utf-8")
    print(json.dumps(result["matched"]["groups"]["all"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs=4, type=Path, help="Control, solo Q/K, solo MLP, ambos cambios")
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()
    run(args.paths, args.salida)

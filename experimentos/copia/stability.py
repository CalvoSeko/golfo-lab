"""Compara el calentamiento y la inicialización de dos pilotos de MLP ancho."""
import argparse
import csv
import json
import math
from pathlib import Path

from .ablation import COPY, MLP, estimate
from .compare import check_runs, group_masks, paired, read_runs, score_runs
from .pilot import learning_rate, ref

WARM = "Longer warmup"
ZERO = "Zero extra outputs"


def training_stats(curve):
    """Localiza también saltos posteriores al calentamiento. Pasos desde uno."""
    def rise(i):
        return curve[i]["nll_on"] - curve[i-1]["nll_on"]

    jump = max(range(1, len(curve)), key=rise)
    peak = max(range(len(curve)), key=lambda i: curve[i]["copy_weight"])
    return dict(max_rise=rise(jump), rise_step=jump+1, step6=curve[5]["nll_on"],
                peak_copy=curve[peak]["copy_weight"], peak_copy_step=peak+1,
                max_copy_swing=max(abs(b["copy_weight"] - a["copy_weight"])
                                   for a, b in zip(curve, curve[1:])))


def read_trials(paths):
    runs = read_runs(paths[:2])
    if list(runs) != [COPY, MLP] or runs[COPY]["steps"] < 6:
        raise ValueError("Se necesita el control y el MLP ancho con al menos seis pasos")
    cfg = json.loads((paths[1] / "ck_100/config.json").read_text(encoding="utf-8"))
    for label, path in zip((WARM, ZERO), paths[2:]):
        runs[label] = json.loads((path / "resumen.json").read_text(encoding="utf-8"))
        if json.loads((path / "ck_100/config.json").read_text(encoding="utf-8")) != cfg:
            raise ValueError("Las tres arquitecturas de MLP ancho deben ser idénticas")
    check_runs(list(runs.values()))
    steps = runs[COPY]["steps"]
    default = max(int(steps * ref.WARMUP), 1)
    curves = {}
    for (name, run), path in zip(runs.items(), paths):
        warm = run.get("warmup_steps", default)
        correct_warmup = warm > default if name == WARM else warm == default
        if not correct_warmup or run.get("zero_extra_output", False) != (name == ZERO):
            raise ValueError(f"El tratamiento no está aislado en {name}")
        log = [json.loads(s) for s in (path / "log.jsonl").read_text(encoding="utf-8").splitlines()]
        if len(log) != steps or any(row["step"] != i+1 or row["lr"] != learning_rate(i, steps, warm)
                                     for i, row in enumerate(log)):
            raise ValueError(f"Calendario incompleto o distinto en {name}")
        curves[name] = []
        for row in log:
            metrics = row["metrics"]["all"]
            curves[name].append(dict(lr=row["lr"], nll_on=metrics["nll_on"],
                                     nll_off=metrics["nll_off"], copy_weight=metrics["copy_weight"]))
    for name, reference in ((WARM, MLP), (ZERO, COPY)):
        if not math.isclose(curves[name][0]["nll_on"], curves[reference][0]["nll_on"], abs_tol=1e-4):
            raise ValueError(f"La pérdida inicial de {name} no coincide con {reference}")
    return runs, curves


def markdown(data):
    control = data["runs"][COPY]
    warm = data["runs"][WARM]["warmup_steps"]
    lines = [
        "# Minigolfo | Stabilizing the wider feed-forward layers", "",
        f"Seed {control['seed']}, {control['steps']} updates and "
        f"{control['pilot_budget']['predictions']:,} targets per model. The three wide models "
        "have 3,200 MLP units in all layers. Copy has 3,072. All use 64-dimensional Q/K.",
        "", f"- Longer warmup reaches the same peak learning rate after {warm} updates. "
        "The cosine decay starts later and ends at the original floor.",
        "- Zero extra outputs keeps the original schedule and starts only the 128 new output "
        "columns per layer at zero. The new input weights retain their random initialization.",
        "", "## Stability during training", "",
        "Loss is in nats per target before each optimizer update. The largest increase is over "
        "all consecutive batches. Different batches vary in difficulty. All models see them in the same order.",
        "", "| Model | Step 6 loss | Largest rise | At step | Peak copy weight | Largest copy weight swing |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, x in data["stability"].items():
        lines.append(f"| {name} | {x['step6']:.4f} | {x['max_rise']:+.4f} | {x['rise_step']} "
                     f"| {x['peak_copy']:.1%} | {100*x['max_copy_swing']:.1f} pp |")
    lines += ["", "## Final checkpoints", "",
              "Differences are in bits per token. Negative values favor the tested change. "
              "Intervals use 5,000 paired row resamples. They omit seed uncertainty. "
              "The samples follow the training mix and exclude the official BPB exam."]
    for key in ("matched", "probe"):
        part = data[key]
        lines += ["", f"### Rows {part['first']}–{part['last']} (zero-based)", "",
                  "| Group | Rows | Warmup vs wide [95% interval] | Zero vs wide [95% interval] "
                  "| Warmup vs Copy | Zero vs Copy |", "|---|---:|---:|---:|---:|---:|"]
        for label, g in part["groups"].items():
            lines.append(f"| {label} | {g[WARM]['rows']} | {estimate(g[WARM])} | {estimate(g[ZERO])} "
                         f"| {g[WARM]['vs_copy']:+.5f} | {g[ZERO]['vs_copy']:+.5f} |")
    lines += ["", "## Resources", "",
              "| Model | Parameters | Peak allocated | Wall time | Projected cap at 499.968M targets |",
              "|---|---:|---:|---:|---:|"]
    for name, run in data["runs"].items():
        lines.append(f"| {name} | {run['parameters']:,} | {run['peak_allocated']/2**30:.3f} GiB "
                     f"| {run['train_wall_seconds']:.1f} s | {run['full_projection']['fraction']:.3%} |")
    lines += ["", "The projection counts 6ND and copy score products with gradients. "
              "Custom accounting is provisional. The wide model would need a shorter prefix at full scale.",
              "", "[Statistics and training curves](stability.json) · [Per-row measurements](rows.csv)"]
    return "\n".join(lines) + "\n"


def run(paths, out):
    runs, curves = read_trials(paths)
    out.mkdir(parents=True, exist_ok=False)
    scores, start, n, langs, sources = score_runs(paths, runs)
    data = {"training": curves, "stability": {k: training_stats(v) for k, v in curves.items()},
            "runs": {k: {key: v for key, v in r.items() if key != "probe"} for k, r in runs.items()}}
    with (out / "rows.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["row", "lang", "source", "model", "nll_on", "nll_off", "copy_weight",
                         "repeat_fraction", "bits_saved", "repeat_contribution"])
        for index, key in enumerate(("probe", "matched")):
            first = start + index*n
            groups = {}
            for label, mask in group_masks(langs[first:first+n], sources[first:first+n]).items():
                groups[label] = {}
                for name in (WARM, ZERO):
                    v = scores[name][index][mask]
                    pair = paired(scores[MLP][index][mask], v, runs[COPY]["seed"])
                    pair["vs_copy"] = (v[:, 0] - scores[COPY][index][mask, 0]).mean() / math.log(2)
                    groups[label][name] = pair
            data[key] = dict(first=first, last=first+n-1, groups=groups)
            for name, values in scores.items():
                for i, row in enumerate(values[index], first):
                    writer.writerow([i, langs[i], sources[i], name, *row])
    (out / "stability.json").write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
    (out / "stability.md").write_text(markdown(data), encoding="utf-8")
    print(json.dumps(data["matched"]["groups"]["all"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs=4, type=Path, help="Control, MLP ancho, calentamiento, salida a cero")
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()
    run(args.paths, args.salida)

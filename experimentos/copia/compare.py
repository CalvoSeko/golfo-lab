"""Compara dos pilotos en las filas originales y en un tramo nuevo, sin entrenar."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


MODELS = {
    (64, 3072): "Copy",
    (32, 3072): "QK32",
    (64, 3200): "MLP3200",
    (32, 3200): "QK32 + MLP3200",
}


def interval(delta, seed):
    rng = np.random.default_rng(seed)
    samples = np.concatenate([rng.choice(delta, (100, len(delta))).mean(1) for _ in range(50)])
    lo, hi = np.quantile(samples, [.025, .975])
    return dict(delta_bits=delta.mean(), lo=lo, hi=hi, share_better=(delta < 0).mean())


def paired(control, variant, seed):
    """Un valor por fila. Una diferencia negativa favorece la variante."""
    if control.shape != variant.shape or not len(control):
        raise ValueError("Se necesitan observaciones emparejadas")
    delta = (variant[:, 0] - control[:, 0]) / math.log(2)
    return dict(rows=len(delta), nll_control=control[:, 0].mean(), nll_variant=variant[:, 0].mean(),
                **interval(delta, seed),
                gate_control=control[:, 2].mean(), gate_variant=variant[:, 2].mean(),
                vocab_delta_bits=(variant[:, 1]-control[:, 1]).mean()/math.log(2),
                copy_gain_control=control[:, 4].mean(), copy_gain_variant=variant[:, 4].mean())


def check_runs(runs):
    for key in ("seed", "steps", "batch", "microbatch", "revision", "dataset", "copy_dim"):
        if any(run[key] != runs[0][key] for run in runs[1:]):
            raise ValueError(f"Las ejecuciones difieren en {key}")
    if len({run["probe"]["all"]["rows"] for run in runs}) != 1:
        raise ValueError("Las muestras de diagnóstico no coinciden")


def model_name(cfg):
    key = (cfg.get("qk_dim", 64), cfg["intermediate_size"])
    if key not in MODELS or cfg.get("narrow_layers", 0) != (4 if key[0] == 32 else 0):
        raise ValueError("Configuración Q/K o MLP desconocida")
    return MODELS[key]


def read_runs(paths):
    runs = [json.loads((p/"resumen.json").read_text(encoding="utf-8")) for p in paths]
    check_runs(runs)
    if len({r.get("zero_extra_output", False) for r in runs}) != 1:
        raise ValueError("No se puede aislar la arquitectura con inicializaciones distintas")
    labels = []
    schedules = []
    common = []
    variable = {"model_type", "architectures", "auto_map", "qk_dim", "narrow_layers", "intermediate_size"}
    for path in paths:
        cfg = json.loads((path/"ck_100/config.json").read_text(encoding="utf-8"))
        labels.append(model_name(cfg))
        common.append({k: v for k, v in cfg.items() if k not in variable})
        logs = [json.loads(s) for s in (path/"log.jsonl").read_text(encoding="utf-8").splitlines()]
        schedules.append([(entry["step"], entry["lr"]) for entry in logs])
    if labels[0] != "Copy" or len(set(labels)) != len(labels):
        raise ValueError("Se necesita el control original seguido de variantes distintas")
    if any(cfg != common[0] for cfg in common[1:]):
        raise ValueError("Hay otros cambios de configuración además de Q/K y MLP")
    if len(schedules[0]) != runs[0]["steps"] or any(s != schedules[0] for s in schedules[1:]):
        raise ValueError("Calendarios de entrenamiento distintos o incompletos")
    return dict(zip(labels, runs))


def evaluate(path, model_cls, rows, langs, sources, start, n, micro):
    import torch
    from .pilot import measure

    with (path / "probe.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        records = list(reader)
    keys = [(int(r["row"]), r["lang"], r["source"]) for r in records]
    if keys != [(i, langs[i], sources[i]) for i in range(start, start+n)]:
        raise ValueError(f"Filas desalineadas en {path}")
    old = np.array([[float(r[k]) for k in ("nll_on", "nll_off", "copy_weight", "repeat_fraction",
                                            "bits_saved", "repeat_contribution")] for r in records])
    net = model_cls.from_pretrained(path/"ck_100", local_files_only=True,
                                    attn_implementation="sdpa").eval().cuda()
    with torch.inference_mode():
        replay = measure(net, rows[start:start+micro], micro)
        np.testing.assert_allclose(replay, old[:micro], rtol=0, atol=1e-4)
        fresh = measure(net, rows[start+n:start+2*n], micro)
    print(f"{path.name}: {n} filas nuevas", flush=True)
    return old, fresh


def markdown(data):
    label = list(data["runs"])[1]
    qk, mlp = next(dims for dims, name in MODELS.items() if name == label)
    lines = [f"# {label} vs. the original copy model", "",
             "Both models use the same seed, data order, batch size and learning-rate schedule. "
             f"The variant uses Q/K width {qk} in blocks 9–12 and MLP width {mlp:,} in all blocks. "
             "Both retain 64-dimensional values and the copy head.",
             "", "**Negative differences favor the variant.** Loss is in nats per target. "
             "Differences and intervals are in bits per target. The two sets of rows come from "
             "the training shard after the pilot prefix. The original rows informed the design, "
             "so the fresh rows are the primary comparison. Neither set is the official BPB exam."]
    for key, title in (("fresh", "Fresh comparison"), ("original", "Original diagnostic rows")):
        group = data[key]
        lines += ["", f"## {title} ({group['first']}–{group['last']}, zero-based)", "",
                  "| Group | Rows | Control loss | Variant loss | Δ bits/token | 95% interval | Gate, control → variant |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for lang, x in group["groups"].items():
            lines.append(f"| {lang} | {x['rows']} | {x['nll_control']:.5f} | {x['nll_variant']:.5f} | "
                         f"{x['delta_bits']:+.5f} | {x['lo']:+.5f} to {x['hi']:+.5f} | "
                         f"{x['gate_control']:.2%} → {x['gate_variant']:.2%} |")
    lines += ["", "Intervals use 5,000 resamples of paired rows. They capture sampling variation "
              "in these rows, assuming independence. One seed cannot measure run-to-run variation. "
              "The pooled mean follows the observed language mix.",
              "", "## Training cost", "",
              "| Model | Parameters | Projected cap used | Peak allocated | Peak reserved | Targets/s | Wall time |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, run in data["runs"].items():
        lines.append(f"| {name} | {run['parameters']:,} | {run['full_projection']['fraction']:.4%} | "
                     f"{run['peak_allocated']/2**30:.3f} GiB | {run['peak_reserved']/2**30:.3f} GiB | "
                     f"{run['tokens_s']:,.0f} | {run['train_wall_seconds']:.1f} s |")
    lines += ["", "Throughput excludes checkpoint writes. Wall time includes them. The runs "
              "used the same laptop at different times under changing background load. The projection "
              "uses 6ND plus pointer score products and their gradients, with the same omissions "
              "as the [pilot report](report.md). It is an estimate, pending custom accounting.",
              "", "[Paired statistics](comparison.json) · [Fresh per-row results](fresh.csv)"]
    return "\n".join(lines)+"\n"


def score_runs(paths, runs):
    import torch
    from .pilot import load_prefix, ref
    from .modeling_copia import CopiaLM
    from .modeling_estrecha import EstrechaLM

    run = runs["Copy"]
    if (run["dataset"], run["revision"]) != (ref.DATASET, ref.REVISION):
        raise ValueError("Los pilotos no usan la revisión de datos fijada")
    start = run["steps"] * run["batch"]
    n = run["probe"]["all"]["rows"]
    rows, langs, sources = load_prefix(start + 2*n)
    torch.set_float32_matmul_precision("high")
    scores = {}
    for path, name in zip(paths, runs):
        cls = EstrechaLM if name in (MODELS[32, 3072], MODELS[32, 3200]) else CopiaLM
        scores[name] = evaluate(path, cls, rows, langs, sources, start, n, run["microbatch"])
    return scores, start, n, langs, sources


def group_masks(language, source):
    groups = {"all": np.ones(len(language), dtype=bool)}
    groups.update({lang: language == lang for lang in ("es", "ca", "gl", "eu")})
    groups.update({str(s): source == s for s in np.unique(source)})
    return {k: v for k, v in groups.items() if v.any()}


def compare(control, variant):
    paths = (control, variant)
    runs = read_runs(paths)
    scores, start, n, langs, sources = score_runs(paths, runs)
    a, b = scores.values()
    result = {"runs": {name: {k:v for k,v in r.items() if k != "probe"}
                       for name, r in runs.items()}}
    for i, key in enumerate(("original", "fresh")):
        first = start + i*n
        language = langs[first:first+n]
        source = sources[first:first+n]
        groups = group_masks(language, source)
        result[key] = dict(first=first, last=first+n-1, groups={
            name: paired(a[i][mask], b[i][mask], runs["Copy"]["seed"]) for name, mask in groups.items()})
    with (variant/"fresh.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["row", "lang", "source", "nll_control", "nll_variant", "gate_control", "gate_variant"])
        for j, (x, y) in enumerate(zip(a[1], b[1]), start+n):
            writer.writerow([j, langs[j], sources[j], x[0], y[0], x[2], y[2]])
    (variant/"comparison.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    (variant/"comparison.md").write_text(markdown(result), encoding="utf-8")
    print(json.dumps(result["fresh"]["groups"]["all"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("variant", type=Path)
    args = parser.parse_args()
    compare(args.control, args.variant)

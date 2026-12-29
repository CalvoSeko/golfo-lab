"""Comparación emparejada de un estudio ya terminado. No usa la GPU ni el examen."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from .panel import PESOS, aggregate
from .study import FACTORIAL, digest, write_json

LABELS = {"plain64": "No copy, Q/K 64", "copy64": "Copy, Q/K 64",
          "induction64": "Copy, 16× prior for repeated continuations",
          "phrase64": "Copy, 16× per matching token up to two",
          "detach64": "Copy, stop the gate gradient into vocabulary normalization",
          "plain32": "No copy, Q/K 32", "copy32": "Copy, Q/K 32",
          "wide_zero64": "Copy, Q/K 64, wider MLP", "wide_zero32": "Copy, Q/K 32, wider MLP"}
EFFECTS = {"copy_at_64": ("copy64", "plain64", "Enable copying at Q/K 64"),
           "copy_at_32": ("copy32", "plain32", "Enable copying at Q/K 32"),
           "narrow_without_copy": ("plain32", "plain64", "Narrow Q/K without copying"),
           "narrow_with_copy": ("copy32", "copy64", "Narrow Q/K with copying")}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def contrasts(values, control):
    effects = {f"{arm} - {control}": values[arm] - values[control] for arm in values if arm != control}
    if set(FACTORIAL).issubset(values):
        a, b, c, d = (values[k] for k in FACTORIAL)
        effects.update(copy_at_64=b-a, copy_at_32=d-c, narrow_without_copy=c-a,
                       narrow_with_copy=d-b, interaction=(d-c)-(b-a))
    return effects


def bootstrap(records, seed, control, draws=2000):
    """Los mismos documentos remuestreados para todos los modelos dentro de cada celda."""
    rng = np.random.default_rng(seed)
    reference = records[control]
    names = list(records)
    values = np.array([[r["nll"] for r in records[a]] for a in names])
    sizes = np.array([r["nbytes"] for r in reference])
    scores = np.zeros((len(names), draws))
    for lang, weight in PESOS.items():
        total = np.zeros_like(scores)
        count = np.zeros(draws)
        for src in ("web", "wiki"):
            idx = [i for i, r in enumerate(reference) if r["lang"] == lang and r["source"] == src]
            if not idx:
                raise ValueError(f"Falta la celda {lang}/{src}")
            sample = rng.choice(idx, (draws, len(idx)))
            total += values[:, sample].sum(-1)
            count += sizes[sample].sum(-1)
        scores += weight*total/count/math.log(2)
    return {k:np.quantile(v, [.025, .975]).tolist()
            for k, v in contrasts(dict(zip(names, scores)), control).items()}


def checked_run(out, plan, arm, seed, panel):
    folder = out/f"{arm}-s{seed}"
    data = read(folder/"complete.json")
    cell = plan["arms"][arm]
    if data["config"] != dict(study=digest(plan), arm=arm, seed=seed):
        raise ValueError(f"{folder} pertenece a otro plan")
    if ([x["step"] for x in data["checks"]] != cell["cuts"]
            or [x["step"] for x in data["history"]] != list(range(1,cell["steps"]+1))):
        raise ValueError(f"Faltan actualizaciones o checkpoints en {folder}")
    rows = read(folder/f"step-{cell['steps']:04d}"/f"{panel}.json")
    docs = plan["panels"][panel]["documents"]
    if len(rows) != len(docs) or any(any(r[k] != d[k] for k in d) for r, d in zip(rows, docs)):
        raise ValueError("Muestras desalineadas")
    saved = data["checks"][-1]["scores"][panel]
    for group, score in aggregate(rows).items():
        expected = saved[group]
        # Los datos anteriores al uso de escalares Python pueden diferir en un ulp.
        def close(x, y):
            return x == y or (x is not None and y is not None and
                              math.isclose(x, y, rel_tol=1e-13, abs_tol=1e-14))
        if (score["documents"] != expected["documents"]
                or not close(score["weighted_bpb"], expected["weighted_bpb"])
                or score["by_language"].keys() != expected["by_language"].keys()
                or any(not close(v, expected["by_language"][l]) for l, v in score["by_language"].items())):
            raise ValueError("Las pérdidas no coinciden con las del checkpoint")
    return data, rows


def tensorboard(out, arm, seed, data):
    from torch.utils.tensorboard import SummaryWriter
    with SummaryWriter(str(out/"events"/f"{arm}-s{seed}"), purge_step=0) as writer:
        for record in data["history"]:
            for key, value in record.items():
                if key != "step":
                    writer.add_scalar(f"train/{key}", float(value), record["step"])
        for check in data["checks"]:
            step, probe = check["step"], check["diagnostics"]
            for panel, scores in check["scores"].items():
                for group, score in scores.items():
                    if score["weighted_bpb"] is not None:
                        writer.add_scalar(f"{panel}/{group}_bpb", score["weighted_bpb"], step)
                for lang, value in scores["all"]["by_language"].items():
                    writer.add_scalar(f"{panel}/{lang}_bpb", value, step)
                writer.add_scalar(f"by_flops/{panel}_bpb", scores["all"]["weighted_bpb"], check["flops"])
                writer.add_scalar(f"by_tokens/{panel}_bpb", scores["all"]["weighted_bpb"], check["tokens"])
            writer.add_scalar("repeat/brier", probe["repeat_brier"], step)
            for i, layer in enumerate(probe["layers"], 1):
                for key in ("residual_rms", "mlp_variance"):
                    writer.add_scalar(f"layer/{i}/{key}", layer[key], step)
                writer.add_scalar(f"layer/{i}/entropy_bits", mean(layer["entropy_bits_by_head"]), step)
            for distance, stats in probe["by_distance"].items():
                writer.add_scalar(f"distance/{distance}/nll", stats["nll"], step)


def report(out, *, events=False):
    plan = read(out/"plan.json")
    panel = {"smoke":"smoke", "screen":"dev", "confirm":"confirm"}[plan["stage"]]
    control = plan["control"]
    heading = {"smoke":"Pipeline check", "dev":"Architecture screening", "confirm":"Confirmation"}[panel]
    lines = [f"# Minigolfo | {heading}", ""]
    if panel == "smoke":
        lines += ["**This run checks the pipeline. It cannot establish which architecture performs best.**", ""]
    matching = "equal training tokens" if plan["match"] == "tokens" else "a common estimated FLOP limit"
    lines += [f"The comparison uses {matching} and {len(plan['panels'][panel]['documents'])} "
              f"internal documents. The control is **{LABELS[control]}**. Lower bits per byte (BPB) is better. "
              "The official exam is excluded.", "",
              "Q/K is the dimension of each query and key in the last four layers. Clip rate is the fraction "
              "of updates where the gradient norm exceeded the clipping threshold.", "",
              "| Seed | Model | Steps | Est. 10¹² FLOPs | Weighted BPB | ES | CA | GL | EU | Clip rate | Peak train GiB |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    curves, results = [], {}
    for seed in plan["seeds"]:
        records, scores = {}, {}
        for arm in plan["arms"]:
            data, records[arm] = checked_run(out, plan, arm, seed, panel)
            if events:
                tensorboard(out, arm, seed, data)
            hist = data["history"]
            for check in data["checks"]:
                for sample, metrics in check["scores"].items():
                    curves.append(dict(seed=seed, arm=arm, panel=sample, step=check["step"],
                                       tokens=check["tokens"], flops=check["flops"],
                                       bpb=metrics["all"]["weighted_bpb"], **metrics["all"]["by_language"],
                                       web=metrics["web"]["weighted_bpb"], wiki=metrics["wiki"]["weighted_bpb"],
                                       low_space=metrics["low_space"]["weighted_bpb"]))
            final = data["checks"][-1]
            score = final["scores"][panel]["all"]
            scores[arm] = score["weighted_bpb"]
            langs = " | ".join(f"{score['by_language'][k]:.5f}" for k in PESOS)
            lines.append(f"| {seed} | {LABELS[arm]} | {final['step']} | {final['flops']/1e12:,.1f} "
                         f"| {scores[arm]:.6f} | {langs} | {mean(r['clipped'] for r in hist):.0%} "
                         f"| {max(r['train_peak_bytes'] for r in hist)/2**30:.3f} |")
        results[seed] = dict(scores=scores, effects=contrasts(scores, control),
                             intervals=bootstrap(records, seed, control))
    lines += ["", "## Paired BPB differences", "",
              "A negative difference favors the named change. The interaction is the effect of copying at "
              "width 32 minus its effect at width 64. Brackets show 95% paired document bootstrap intervals "
              "within each seed and language/source stratum. They exclude training variation.", "",
              "| Change | " + " | ".join(f"Seed {s}" for s in results) + (" | Mean |" if len(results)>1 else " |"),
              "|---|" + "---:|"*(len(results)+int(len(results)>1))]
    contrasts_shown = {f"{a} - {b}" for a,b,_ in EFFECTS.values()} if set(FACTORIAL) <= plan["arms"].keys() else set()
    for key in next(iter(results.values()))["effects"]:
        if key in contrasts_shown:
            continue
        if key in EFFECTS:
            label = EFFECTS[key][2]
        elif key == "interaction":
            label = "Interaction"
        else:
            label = LABELS[key.split(" - ")[0]] + " vs control"
        cells = []
        for r in results.values():
            lo, hi = r["intervals"][key]
            cells.append(f"{r['effects'][key]:+.6f} [{lo:+.6f}, {hi:+.6f}]")
        if len(results)>1:
            cells.append(f"{mean(r['effects'][key] for r in results.values()):+.6f}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "FLOPs use 6ND plus copy score products, gradients and any induction bias. The projection excludes explicit "
              "backbone attention products, optimizer work and evaluation. Custom accounting remains provisional.",
              "", "[Plan](plan.json) · [Learning curves](curves.csv) · [Paired results](comparison.json)"]
    with (out/"curves.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(curves[0]))
        writer.writeheader()
        writer.writerows(curves)
    write_json(out/"comparison.json", results)
    (out/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(out/"report.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tensorboard", action="store_true")
    args = parser.parse_args()
    report(args.out, events=args.tensorboard)

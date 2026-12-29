"""Cribado y confirmación de una sola alternativa. No abre el examen oficial."""
import argparse
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import platform
from statistics import mean

import torch

from .panel import aggregate
from .study import ROOT, make_plan, run, write_json
from .study_report import LABELS, bootstrap, checked_run, read

CONTROL = "copy64"
SCREEN = [CONTROL, "induction64", "phrase64", "detach64", "copy32", "wide_zero64", "plain64", "plain32"]
SEEDS = [202, 303, 404]


def freeze(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"No se puede cambiar {path} tras iniciar el estudio")
    else:
        write_json(path, value)


def choose_challenger(folder):
    plan = read(folder/"plan.json")
    scores = {}
    for arm in plan["arms"]:
        _, rows = checked_run(folder, plan, arm, 101, "dev")
        scores[arm] = aggregate(rows)["all"]["weighted_bpb"]
    best = min((a for a in scores if a != CONTROL), key=scores.get)
    return dict(challenger=best, weighted_bpb=scores)


def decide(pairs, challenger):
    """Una muestra por documento, compartida entre modelos y semillas."""
    if list(pairs) != SEEDS:
        raise ValueError("Se necesitan todas las semillas emparejadas")
    averaged, scores = {}, {}
    docs = pairs[SEEDS[0]][CONTROL]
    keys = ("digest", "lang", "source", "nbytes", "spaces", "tokens")
    for arm in (CONTROL, challenger):
        samples = [pair[arm] for pair in pairs.values()]
        for rows in samples:
            if len(rows) != len(docs) or any(row[k] != d[k] for row, d in zip(rows, docs) for k in keys):
                raise ValueError("Documentos desalineados")
        averaged[arm] = [dict(doc, nll=mean(r["nll"] for r in group))
                         for doc, group in zip(docs, zip(*samples))]
        scores[arm] = aggregate(averaged[arm])
    deltas = [aggregate(p[challenger])["all"]["weighted_bpb"] -
              aggregate(p[CONTROL])["all"]["weighted_bpb"] for p in pairs.values()]
    interval = bootstrap(averaged, 1729, CONTROL, draws=10000)[f"{challenger} - {CONTROL}"]
    winner = challenger if max(deltas) < 0 and interval[1] < 0 else CONTROL
    return dict(selected=winner, challenger=challenger, seeds=SEEDS, deltas=deltas, delta=mean(deltas),
                interval=interval, scores=scores)


def finish(out, challenger):
    folder = out/"confirm"
    plan = read(folder/"plan.json")
    pairs = {s:{arm:checked_run(folder, plan, arm, s, "confirm")[1] for arm in (CONTROL, challenger)}
             for s in SEEDS}
    result = decide(pairs, challenger)
    winner = result["selected"]
    step = plan["arms"][winner]["steps"]
    ck = folder/f"{winner}-s{SEEDS[0]}"/f"step-{step:04d}"
    for name in ("config.json", "model.safetensors", "optimizer.pt", "tokenizer.json"):
        if not (ck/name).is_file():
            raise ValueError(f"No se ha guardado {ck/name}")
    result["checkpoint"] = ck.relative_to(out).as_posix()
    lo, hi = result["interval"]
    lines = [f"# Continue with {LABELS[winner]}", "",
             f"The challenger was {LABELS[challenger]}. Its mean change against the original copy model "
             f"was {result['delta']:+.6f} weighted bits per byte (BPB). Lower is better.",
             "", "The challenger must win on all three seeds and the 95% paired document interval "
             f"must exclude zero in its favor. The interval was [{lo:+.6f}, {hi:+.6f}]. "
             "It measures document uncertainty for these seeds. It excludes variation across new seeds.",
             "", "| Seed | Challenger minus control |", "|---|---:|"]
    lines += [f"| {s} | {d:+.6f} |" for s, d in zip(SEEDS, result["deltas"])]
    lines += ["", "| Model | Weighted BPB | ES | CA | GL | EU | Web | Wiki | Low whitespace |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, scores in result["scores"].items():
        values = [scores["all"]["weighted_bpb"]]
        values.extend(scores["all"]["by_language"][l] for l in ("es", "ca", "gl", "eu"))
        values.extend(scores[g]["weighted_bpb"] for g in ("web", "wiki", "low_space"))
        lines.append(f"| {LABELS[arm]} | " + " | ".join(
            "n/a" if v is None else f"{v:.6f}" for v in values) + " |")
    lines += ["", "These are internal validation results on a separate panel from the training corpus. "
              "The official exam was excluded. Confirmation uses a common estimated FLOP cap.",
              "", f"[Weights and AdamW state for the prespecified seed {SEEDS[0]}]({result['checkpoint']}/) · "
              "[Screen](screen/report.md) · [Confirmation](confirm/report.md)"]
    (out/"decision.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    write_json(out/"decision.json", result)
    print(lines[0], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--screen-steps", type=int, default=128)
    parser.add_argument("--confirm-steps", type=int, default=256)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--flash", action="store_true", help="Preferir Flash donde las dimensiones lo permitan")
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to((ROOT/"resultados").resolve()):
        parser.error("Indica una carpeta dentro de resultados/")
    out.mkdir(exist_ok=True, parents=True)
    if args.flash and not torch.backends.cuda.is_flash_attention_available():
        parser.error("Esta versión de PyTorch no incluye FlashAttention")
    if not 10 <= args.screen_steps <= args.confirm_steps <= 480:
        parser.error("Se esperan 10–480 actualizaciones, con confirmación al menos tan larga como el cribado")
    strategy = dict(compact_pilot=True, compile_train=args.compile, causal_train=True, flash_preferred=args.flash,
                    platform=platform.platform(), launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if args.compile:
        strategy["triton"] = version("triton-windows" if os.name == "nt" else "triton")
    screen = make_plan("screen", args.screen_steps, [101], SCREEN, CONTROL, "tokens")
    # Las dos reglas sobre el contexto añaden menos del 0,001 % de FLOPs.
    # Fijar antes del cribado un único límite que admita sus lotes completos.
    cap = args.confirm_steps * screen["arms"]["phrase64"]["step_flops"]
    freeze(out/"protocol.json", dict(**strategy, control=CONTROL, screen=SCREEN, seeds=SEEDS, flop_cap=cap,
           screen_steps=args.screen_steps, confirm_steps=args.confirm_steps,
           rule="Lowest final dev BPB challenger. Promote if all paired deltas and upper document CI < 0."))
    run(out/"screen", dict(screen, **strategy))
    choice = choose_challenger(out/"screen")
    freeze(out/"shortlist.json", choice)
    challenger = choice["challenger"]
    print("Challenger", challenger, flush=True)
    plan = make_plan("confirm", args.confirm_steps, SEEDS, [CONTROL, challenger], CONTROL, "flops",
                     flop_cap=cap)
    run(out/"confirm", dict(plan, **strategy))
    finish(out, challenger)


if __name__ == "__main__":
    main()

"""Resumen de una búsqueda terminada. Solo usa la biblioteca estándar."""
import argparse
import json
from pathlib import Path


def report(out):
    def read(name):
        return json.loads((out / (name + ".json")).read_text(encoding="utf-8"))

    plan, result = read("plan"), read("result")
    dev, val = read("dev"), read("validation")
    caches = [read(k + "-cache") for k in ("dev", "validation")]
    selected, simpler = result["selected"], result["simpler"]
    controls = result["comparisons"]
    p = result["params"]
    passed = "Avanza a una réplica" if result["advance"] else "No supera el criterio de réplica"
    base = "copy64"

    def score(split, label):
        return split["scores"][label]["all"]["weighted_bpb"]

    gate = ("La puerta de copia conserva su valor." if p["odds"] == 1 else
            f"La razón entre copiar y generar se multiplica por {p['odds']:g}.")
    lines = [
        f"# {passed} · {selected}",
        "",
        f"El BPB ponderado pasó de {score(val, base):.6f} a {score(val, selected):.6f} "
        f"en {val['documents']} documentos de validación. Un valor menor es mejor. "
        f"El checkpoint estaba congelado en el paso {plan['step']} con {plan['tokens']:,} tokens de entrenamiento.",
        "",
        f"El multiplicador del puntero es {p['factor']} con una coincidencia y "
        f"{p['factor']*p['second']} con dos. {gate} "
        f"La probabilidad de cambiar de experto es 1/{p['denominator']}.",
        "",
        "## Validación de la única mezcla seleccionada",
        "",
        "Cada diferencia resta el control al candidato. El criterio exige un extremo superior negativo "
        f"frente a {base} y frente a {simpler}, el mejor control sencillo en desarrollo.",
        "",
        "| Control | BPB del control | Diferencia | IC del 95 % |",
        "|---|---:|---:|---:|",
    ]
    for name, row in controls.items():
        lo, hi = row["ci95"]
        lines.append(f"| {name} | {score(val, name):.6f} | {row['delta_bpb']:+.6f} | [{lo:+.6f}, {hi:+.6f}] |")
    lines += ["", f"Se remuestrearon los mismos documentos {plan['draws']:,} veces por lengua y fuente. "
              "Los intervalos solo reflejan variación entre documentos en este checkpoint.",
              "", "| Lengua | Original | Candidato | Diferencia |",
              "|---|---:|---:|---:|"]
    for k in plan["weights"]:
        a, b = [val["scores"][arm]["all"]["by_language"][k] for arm in (base, selected)]
        lines.append(f"| {k} | {a:.6f} | {b:.6f} | {b-a:+.6f} |")
    lines += [
        "", "## Selección en desarrollo", "",
        f"Lean admitió {len(plan['denominators'])} tasas de cambio. Se probaron "
        f"{result['candidates']} mezclas con cambio en {dev['documents']} documentos. "
        "Cada fila muestra la mejor tasa de esa regla. Los controles usan solo la regla "
        "o una mezcla bayesiana sin cambios de experto.", "",
        "| Regla | Solo regla | Mezcla sin cambios | Con cambios | Tasa |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in plan["rules"]:
        loss, d = min((score(dev, f"share/{name}/{d}"), d) for d in plan["denominators"])
        lines.append(f"| {name} | {score(dev, 'fixed/'+name):.6f} | "
                     f"{score(dev, 'static/'+name):.6f} | {loss:.6f} | 1/{d} |")
    lines += [
        "", "## Alcance y coste", "",
        f"En validación se puntuaron {val['tokens']:,} tokens en {val['windows']:,} ventanas. "
        f"Otros {val['warmup']:,} tokens actualizaron el filtro sin volver a puntuarse. "
        f"La mayor pérdida adicional observada frente a la mejor regla fija en un sufijo fue de "
        f"{val['max_regret_bits'][selected]:.3f} bits. La cota teórica es de {read('proof')['max_bits']} bits.",
        "",
        f"La extracción de ambos paneles tardó {sum(c['seconds'] for c in caches):.1f} s en "
        f"{plan['gpu']}. El máximo asignado por PyTorch fue de "
        f"{max(c['peak_allocated_mib'] for c in caches):.0f} MiB. Estas cifras excluyen la preparación, "
        "el análisis en CPU y la verificación independiente. No se usó el examen oficial.",
    ]
    if (out / "inference-check.json").exists():
        check = read("inference-check")
        if check["selected"] != selected:
            raise ValueError("La verificación corresponde a otra regla")
        lines += ["", f"El contraste independiente con el vocabulario completo cubrió "
                  f"{len(check['windows'])} ventanas. El mayor error absoluto de log-probabilidad fue "
                  f"{check['max_log_error']:.3g}."]
    lines += ["", "[Protocolo](plan.json) · [Lean](proof.json) · [Selección](selection.json) · "
              "[Validación](validation.json) · [Intervalos](result.json) · [Pares](pairs.json)"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    folder = parser.parse_args().out
    (folder / "report.md").write_text(report(folder), encoding="utf-8")

"""Búsqueda en copy64 congelado. Ejecutar con python -m experimentos.copia.search."""
import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from .certify import HERE, certify, sha
from .mechanisms import RULES, Rule, probability, replay, statistics
from .modeling_copia import CopiaLM
from .panel import PANELS, PESOS, TOKENIZER_SHA, aggregate, ref, sample_documents, windows
from .study import digest, write_json
from .study_report import bootstrap, read


SPLITS = {"dev": PANELS["dev"], "validation": (400_000, 40_000, 128)}
DRAWS, SEED = 10_000, 202
BASE = "copy64"


def lock(path, data):
    if path.exists():
        if digest(read(path)) != digest(data):
            raise ValueError(f"{path} ya tiene otra configuración. Usa una carpeta nueva.")
    else:
        write_json(path, data)


def prepare(ck):
    config, metrics = read(ck / "config.json"), read(ck / "metrics.json")
    expected = dict(model_type="neox_copia", copy_dim=64, induction_bias=0.,
                    eos_token_id=1, max_position_embeddings=1000, vocab_size=16384)
    if any(config.get(k) != v for k, v in expected.items()) or sha(ck / "tokenizer.json") != TOKENIZER_SHA:
        raise ValueError("Se necesita copy64 sin bono y con el tokenizador oficial")
    if not 0 < metrics["tokens"] <= min(x[0] for x in SPLITS.values()) * ref.CTX:
        raise ValueError("El entrenamiento debe terminar antes de los dos paneles")
    docs = {name: sample_documents(*spec) for name, spec in SPLITS.items()}
    # El piloto de una semilla solo puntúa desarrollo. Reserva también el panel del estudio.
    if (ck / "confirm.json").exists():
        old = {r["digest"] for r in read(ck / "confirm.json")}
    else:
        old = {d.digest for d in sample_documents(*PANELS["confirm"])}
    if [d.digest for d in docs["dev"]] != [r["digest"] for r in read(ck / "dev.json")]:
        raise ValueError("El desarrollo no coincide con el del checkpoint")
    if (old | {d.digest for d in docs["dev"]}) & {d.digest for d in docs["validation"]}:
        raise ValueError("La validación contiene documentos de otro panel")
    return docs, metrics


def jobs_for(docs):
    jobs = [(i, ids, n) for i, d in enumerate(docs) for ids, n in windows(d.tokens, ref.CTX)]
    owners, lengths, scored = np.array([(i, len(ids)-1, n) for i, ids, n in jobs]).T
    if not np.array_equal(np.bincount(owners, weights=scored), [len(d.tokens) for d in docs]):
        raise ValueError("No se ha puntuado cada objetivo exactamente una vez")
    return jobs, owners, lengths, scored


@torch.inference_mode()
def extract(model, jobs, micro):
    """Guarda ocho escalares por posición. Sin corpus, logits ni pesos del modelo."""
    device = next(model.parameters()).device
    stats = np.empty((ref.CTX, len(jobs), 8), dtype=np.float64)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for i in range(0, len(jobs), micro):
        part = jobs[i:i+micro]
        batch = torch.ones((len(part), ref.CTX+1), dtype=torch.long)
        for j, (_, ids, _) in enumerate(part):
            batch[j, :len(ids)] = torch.tensor(ids)
        batch = batch.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            data = statistics(model, batch[:, :-1], batch[:, 1:])
        stats[:, i:i+len(part)] = data.transpose(0, 1).cpu().numpy()
        if i % (100*micro) == 0:
            print(f"  {i+len(part)}/{len(jobs)} ventanas", flush=True)
    return stats, dict(seconds=time.monotonic()-start, batches=math.ceil(len(jobs)/micro),
                       peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                       peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)


def cached(out, split, plan, jobs, get_model):
    path, info = out / f"{split}.npy", out / f"{split}-cache.json"
    key = digest(dict(plan=digest(plan), split=split))
    if info.exists():
        meta = read(info)
        if meta["key"] != key or sha(path) != meta["sha256"]:
            raise ValueError("La caché ha cambiado o pertenece a otro protocolo")
        return np.load(path, allow_pickle=False)
    data, cost = extract(get_model(), jobs, plan["micro"])
    np.save(path, data, allow_pickle=False)
    write_json(info, dict(key=key, sha256=sha(path), **cost))
    return data


def evaluate(stats, docs, owners, lengths, scored, grid):
    """grid asocia cada regla con sus denominadores. Solo devuelve contrastes solicitados."""
    p = probability(stats, Rule())
    rows, regret = {}, {}
    for name, ds in grid.items():
        losses = replay(p, probability(stats, RULES[name]), lengths, scored, ds)
        for kind, nll in losses.items():
            label = BASE if kind == "base" else (f"{kind}/{name}" if isinstance(kind, str)
                                                else f"share/{name}/{kind}")
            if label in rows:
                continue
            totals = np.bincount(owners, weights=nll, minlength=len(docs))
            rows[label] = [dict(**doc.metadata(), nll=value) for doc, value in zip(docs, totals.tolist())]
            if isinstance(kind, int):
                regret[label] = float(np.max(nll - np.minimum(losses["base"], losses["fixed"])) / math.log(2))
    scores = {name: aggregate(records) for name, records in rows.items()}
    return rows, scores, regret


def bpb(scores, label):
    return scores[label]["all"]["weighted_bpb"]


def select(scores):
    def winner(group):
        return min((name for name in scores if name.startswith(group + "/")),
                   key=lambda name: (bpb(scores, name), name))
    selected = winner("share")
    _, rule, d = selected.split("/")
    return dict(selected=selected, simpler=min((winner("fixed"), winner("static")),
                key=lambda name: (bpb(scores, name), name)), rule=rule,
                params=dict(**asdict(RULES[rule]), denominator=int(d)))


def compare(rows, scores, selection):
    primary = selection["selected"]
    controls = [BASE, selection["simpler"], "fixed/"+selection["rule"],
                "static/"+selection["rule"], "static/one16"]
    subset = {name: rows[name] for name in [primary, *controls]}
    # El estimador compartido devuelve control - candidato. Invertir extremos y signo.
    intervals = bootstrap(subset, SEED, primary, draws=DRAWS)
    comparisons = {}
    for name in dict.fromkeys(controls):
        lo, hi = intervals[f"{name} - {primary}"]
        langs = {k: scores[primary]["all"]["by_language"][k] - scores[name]["all"]["by_language"][k]
                 for k in PESOS}
        comparisons[name] = dict(delta_bpb=bpb(scores, primary) - bpb(scores, name),
                                 ci95=[-hi, -lo], by_language=langs)
    return comparisons


def run(ck, out, micro):
    if micro < 1:
        raise ValueError("El lote debe ser positivo")
    out.mkdir(parents=True, exist_ok=True)
    proof = certify(out)
    lock(out / "proof.json", proof)
    ds = proof["denominators"]
    print("Denominadores admitidos por Lean", ds, flush=True)
    docs, metrics = prepare(ck)
    sources = ["search.py", "certify.py", "mechanisms.py", "modeling_copia.py", "panel.py",
               "study.py", "study_report.py", "weights.py"]
    plan = dict(proof=digest(proof), sources={f: sha(HERE/f) for f in sources},
                checkpoint={f: sha(ck/f) for f in ("model.safetensors", "config.json", "metrics.json")},
                step=metrics["step"], tokens=metrics["tokens"], tokenizer=TOKENIZER_SHA,
                dataset=ref.DATASET, revision=ref.REVISION, splits=SPLITS, weights=PESOS,
                panels={k: [d.metadata() for d in panel] for k, panel in docs.items()},
                rules={k: asdict(r) for k, r in RULES.items()}, denominators=ds,
                select="min dev weighted BPB per family, then label", seed=SEED, draws=DRAWS,
                advance="upper paired 95% delta < 0 vs copy64 and best dev fixed/static on validation",
                micro=micro, precision="cuda bf16 / cpu fp64", gpu=torch.cuda.get_device_name(),
                versions={k: version(k) for k in ("torch", "transformers", "lm_eval", "numpy")})
    lock(out / "plan.json", plan)
    model = None

    def get_model():
        nonlocal model
        if model is None:
            torch.set_float32_matmul_precision("high")
            model = CopiaLM.from_pretrained(ck, local_files_only=True, attn_implementation="sdpa")
            model.eval().requires_grad_(False).cuda()
        return model

    def score(split, grid):
        part = docs[split]
        jobs, owners, lengths, scored = jobs_for(part)
        print(split, len(part), "documentos,", len(jobs), "ventanas", flush=True)
        stats = cached(out, split, plan, jobs, get_model)
        records, scores, regret = evaluate(stats, part, owners, lengths, scored, grid)
        summary = dict(documents=len(part), windows=len(jobs), tokens=int(scored.sum()),
                       warmup=int((lengths - scored).sum()), scores=scores, max_regret_bits=regret)
        write_json(out / f"{split}.json", summary)
        return records, scores

    _, dev = score("dev", dict.fromkeys(RULES, ds))
    selection = select(dev)
    lock(out / "selection.json", dict(plan=digest(plan), **selection))
    print("Selección fijada", selection, flush=True)
    # Solo se evalúa una mezcla con cambio. Los demás son controles fijados en desarrollo.
    grid = {"one16": [], selection["simpler"].split("/")[1]: [],
            selection["rule"]: [selection["params"]["denominator"]]}
    rows, scores = score("validation", grid)
    comparisons = compare(rows, scores, selection)
    advance = all(comparisons[k]["ci95"][1] < 0 for k in (BASE, selection["simpler"]))
    if sha(ck / "model.safetensors") != plan["checkpoint"]["model.safetensors"]:
        raise ValueError("Los pesos cambiaron durante la búsqueda")
    write_json(out / "pairs.json", rows)
    result = dict(**selection, candidates=len(ds)*len(RULES), comparisons=comparisons, advance=advance,
                  vs_stored_dev=bpb(dev, BASE) - metrics["scores"]["dev"]["all"]["weighted_bpb"])
    write_json(out / "result.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--micro", type=int, default=2)
    args = parser.parse_args()
    run(args.checkpoint, args.out, args.micro)

"""Entrena un checkpoint de copy64 o pilotos emparejados de Minigolfo, sin usar el examen."""
import argparse
from contextlib import nullcontext
import hashlib
from importlib.metadata import version
from itertools import product
import json
import math
from pathlib import Path
import platform
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import PreTrainedTokenizerFast

from .panel import PANELS, TOKENIZER, TOKENIZER_SHA, aggregate, evaluate, load_panel
from .pilot import LIMIT, ROOT, budget, causal_training, load_prefix, make_model, measure, ref
from .probes import inspect_model

# ancho de Q/K en los últimos cuatro bloques, copia, MLP ancho con salidas nuevas a cero
ARMS = {"plain64": (64, False, False), "copy64": (64, True, False),
        "plain32": (32, False, False), "copy32": (32, True, False),
        "wide_zero64": (64, True, True), "wide_zero32": (32, True, True),
        "induction64": (64, True, False), "phrase64": (64, True, False),
        "detach64": (64, True, False)}
FACTORIAL = ("plain64", "copy64", "plain32", "copy32")
STEPS = {"checkpoint": 256, "smoke": 12, "screen": 128, "confirm": 256}
BATCH_TOKENS = ref.CTX * ref.BATCH
HORIZON = ref.STAGES["minigolfo"]["tokens"] // BATCH_TOKENS


def model_for(arm):
    qk, copy, wide = ARMS[arm]
    net = make_model(narrow=qk == 32, wide=wide, zero_extra_output=wide)
    if arm in ("induction64", "phrase64"):
        net.config.induction_bias = math.log(16.)
        net.config.two_tokens = arm == "phrase64"
    if arm == "detach64":
        net.config.detach_gate_norm = True
    if not copy:
        net.remove_copy_head()
    return net


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def estimate(params, tokens, dim, bias, two_tokens):
    cost = budget(params, tokens, dim)
    if bias:
        # add_(..., alpha=...) sobre T-1 posiciones por predicción.
        cost["induction_comparisons"] = tokens * (ref.CTX - 1)
        cost["induction_flops"] = 2 * tokens * (ref.CTX - 1)
        if two_tokens:
            pairs = tokens // ref.CTX * (ref.CTX - 1) * (ref.CTX - 2)
            cost["phrase_boolean_ands"] = 2 * pairs
            cost["induction_flops"] += 2 * pairs
        cost["subtotal"] += cost["induction_flops"]
        cost["fraction"] = cost["subtotal"] / LIMIT
    return cost


def make_plan(stage, steps=None, seeds=None, arms=None, control=None, match=None, micro=4, *, flop_cap=None):
    steps = STEPS[stage] if steps is None else steps
    if stage == "checkpoint":
        seeds = [202] if seeds is None else seeds
        if (len(seeds) != 1 or arms not in (None, ["copy64"]) or
                control not in (None, "copy64") or match not in (None, "tokens")):
            raise ValueError("checkpoint requiere una semilla y solo copy64, con pasos fijos")
        arms, control = ["copy64"], "copy64"
    else:
        seeds = seeds or ([101, 202, 303] if stage == "confirm" else [101])
        arms = arms or list(FACTORIAL)
        control = "plain64" if control is None else control
        if len(set(arms)) != len(arms) or control not in arms or len(arms) < 2:
            raise ValueError("Incluye el control y al menos otra variante, sin repetir")
    match = match or ("flops" if stage == "confirm" else "tokens")
    if len(set(seeds)) != len(seeds) or not all(0 <= s < 2**32 for s in seeds):
        raise ValueError("Se necesitan semillas distintas de 32 bits")
    if stage == "confirm" and len(seeds) < 3:
        raise ValueError("Confirmación requiere al menos tres semillas")
    if not 1 <= steps <= 512 or (stage in ("screen", "confirm") and steps < 10):
        raise ValueError("Usa 10–512 actualizaciones de referencia o 1–512 en smoke y checkpoint")
    if match not in ("tokens", "flops") or micro <= 0 or ref.BATCH % micro:
        raise ValueError("Modo o microlote no válido")

    cells = {}
    with torch.device("meta"):
        for arm in arms:
            net = model_for(arm)
            params = ref.n_params(net)
            dim = net.config.copy_dim
            bias = net.config.induction_bias
            two = net.config.two_tokens
            cells[arm] = dict(parameters=params, copy_dim=dim, mlp=net.config.intermediate_size,
                              qk_last_four=ARMS[arm][0], zero_extra_output=ARMS[arm][2],
                              induction_bias=bias, two_tokens=two, detach_gate_norm=net.config.detach_gate_norm,
                              step_flops=estimate(params, BATCH_TOKENS, dim, bias, two)["subtotal"])
    if flop_cap is not None and (match != "flops" or not 0 < flop_cap <= LIMIT):
        raise ValueError("El límite solo se aplica a la comparación por FLOPs")
    cap = steps * cells[control]["step_flops"] if flop_cap is None else flop_cap
    for arm, cell in cells.items():
        n = steps if match == "tokens" else cap // cell["step_flops"]
        if not n or n*ref.BATCH > min(p[0] for p in PANELS.values()):
            raise ValueError("Presupuesto insuficiente o prefijo incompatible con los paneles")
        cuts = [n] if stage == "checkpoint" else sorted({max(1, round(n*f)) for f in ref.CHECKPOINTS})
        cell.update(steps=n, cuts=cuts, estimates=estimate(cell["parameters"], n*BATCH_TOKENS,
                                                          cell["copy_dim"], cell["induction_bias"], cell["two_tokens"]),
                    full_steps_under_cap=min(HORIZON, LIMIT//cell["step_flops"]))
    files = [Path(__file__), Path(ref.__file__), ROOT/"baseline/model.py"]
    files.extend(Path(__file__).with_name(k+".py") for k in
                 ("modeling_copia", "modeling_estrecha", "pilot", "panel", "probes", "weights"))
    return dict(stage=stage, seeds=seeds, arms=cells, control=control, match=match, reference_steps=steps,
                dataset=ref.DATASET, revision=ref.REVISION, tokenizer_sha256=TOKENIZER_SHA,
                flop_cap=cap if match == "flops" else None,
                batch=ref.BATCH, micro=micro, context=ref.CTX, lr=ref.LR, betas=list(ref.BETAS),
                weight_decay=ref.WEIGHT_DECAY, clip=ref.CLIP, floor=ref.FLOOR, precision="bf16",
                schedule_steps=HORIZON, warmup_steps=max(1, int(HORIZON*ref.WARMUP)),
                source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                python=platform.python_version(), versions={p:version(p) for p in
                    ("torch", "transformers", "lm_eval", "numpy", "pyarrow", "tokenizers")})


def save_checkpoint(net, tokenizer, path):
    net.save_pretrained(path)
    tokenizer.save_pretrained(path)


def train(folder, plan, arm, seed, rows, panels, tokenizer):
    cell, micro = plan["arms"][arm], plan["micro"]
    config = dict(study=digest(plan), seed=seed, arm=arm)
    folder.mkdir(exist_ok=True)
    if (folder/"complete.json").exists():
        if json.loads((folder/"complete.json").read_text())["config"] != config:
            raise ValueError("Resultado incompatible")
        return
    torch.manual_seed(seed)
    torch.cuda.empty_cache()
    net = model_for(arm).cuda()
    if ref.n_params(net) != cell["parameters"]:
        raise ValueError("Recuento de parámetros inesperado")
    opt = ref.build_optimizer(net)
    resume = folder/"resume.pt"
    state = ref.load_resume(resume, config, cell["steps"])
    history, checks = [], []
    if state is not None:
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        history, checks = state["history"], state["checks"]
        del state
    loss_fn = net.token_losses
    if plan.get("compile_train", False):
        # Las variantes especializan el mismo código de token_losses.
        loss_fn = torch.compile(loss_fn, backend="inductor", fullgraph=True, dynamic=False, recompile_limit=32)
    backends = [SDPBackend.EFFICIENT_ATTENTION]
    if plan.get("flash_preferred"):
        backends.insert(0, SDPBackend.FLASH_ATTENTION)
    with (folder/"log.jsonl").open("w", encoding="utf-8") as log:
        for record in history:
            print(json.dumps(record), file=log)
        for i in range(len(history), cell["steps"]):
            lr = ref.lr_at(i, HORIZON)
            for group in opt.param_groups:
                group["lr"] = lr
            step = i+1
            batch = rows[i*ref.BATCH:step*ref.BATCH]
            record = dict(step=step, lr=lr, tokens=step*BATCH_TOKENS, flops=step*cell["step_flops"])
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            kernel = sdpa_kernel(backends, set_priority=True) if "flash_preferred" in plan else nullcontext()
            with kernel, causal_training(net, plan.get("causal_train", False)):
                values = measure(net, batch, micro, opt, diagnostics=record, loss_fn=loss_fn)
            dt = time.perf_counter()-start
            loss, vocab, gate = values.mean(axis=0).tolist()
            record.update(nll=loss, vocab_nll=vocab, copy_weight=gate, seconds=dt,
                          tokens_s=BATCH_TOKENS/dt, train_peak_bytes=torch.cuda.max_memory_allocated())
            history.append(record)
            print(json.dumps(record, allow_nan=False), file=log, flush=True)
            print(f"{arm} s{seed} {step}/{cell['steps']} loss={loss:.4f} lr={lr:.3g}", flush=True)
            if step not in cell["cuts"]:
                continue
            ck = folder/f"step-{step:04d}"
            net.eval()
            compact = plan.get("compact_pilot", False)
            keep_pair = (plan["stage"] == "confirm" and seed == plan["seeds"][0]
                         and step == cell["steps"])
            ck.mkdir(exist_ok=True)
            if not compact or keep_pair:
                save_checkpoint(net, tokenizer, ck)
            if compact and keep_pair:
                tmp = ck/"optimizer.tmp"
                torch.save(dict(opt=opt.state_dict(), step=step, config=config), tmp)
                tmp.replace(ck/"optimizer.pt")
            torch.cuda.reset_peak_memory_stats()
            check = dict(step=step, flops=record["flops"], tokens=record["tokens"], scores={})
            for name, docs in panels.items():
                if name == "confirm" and step != cell["steps"]:
                    continue
                records = evaluate(net, docs, micro)
                write_json(ck/f"{name}.json", records)
                check["scores"][name] = aggregate(records)
            if "dev" in panels or "smoke" in panels:
                panel = "dev" if "dev" in panels else "smoke"
                check["diagnostics"] = inspect_model(net, panels[panel])
                check["diagnostics"].update(split=panel, arm=arm)
            check["eval_peak_bytes"] = torch.cuda.max_memory_allocated()
            checks.append(check)
            write_json(ck/"metrics.json", check)
            net.train()
            if step != cell["steps"]:
                tmp = resume.with_suffix(".tmp")
                torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), config=config,
                                total=cell["steps"], step=step, history=history, checks=checks), tmp)
                tmp.replace(resume)
    write_json(folder/"complete.json", dict(config=config, history=history, checks=checks))
    resume.unlink(missing_ok=True)


def run(out, plan):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Hace falta una GPU CUDA con BF16 para entrenar")
    if not out.resolve().is_relative_to((ROOT/"resultados").resolve()):
        raise ValueError("Usa una carpeta dentro de resultados/")
    torch.set_float32_matmul_precision("high")
    stage = plan["stage"]
    panel_names = {"checkpoint":["dev"], "smoke":["smoke"], "screen":["dev"], "confirm":["dev", "confirm"]}[stage]
    panels = {k:load_panel(k) for k in panel_names}
    docs = [d.digest for group in panels.values() for d in group]
    if len(set(docs)) != len(docs):
        raise ValueError("Hay documentos compartidos entre paneles")
    plan["device"] = torch.cuda.get_device_name()
    plan["panels"] = {k:dict(range=list(PANELS[k]), documents=[d.metadata() for d in v]) for k,v in panels.items()}
    manifest = out/"plan.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != plan:
            raise ValueError("Han cambiado el plan, el entorno, el código o las muestras. Usa otra salida.")
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError("La carpeta de salida contiene otros archivos")
        out.mkdir(parents=True, exist_ok=True)
        write_json(manifest, plan)
    count = max(c["steps"] for c in plan["arms"].values()) * ref.BATCH
    rows, _, _ = load_prefix(count)
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(TOKENIZER), bos_token="<bos>", eos_token="<eos>",
                                        clean_up_tokenization_spaces=False)
    for seed, arm in product(plan["seeds"], plan["arms"]):
        train(out/f"{arm}-s{seed}", plan, arm, seed, rows, panels, tokenizer)
    if stage != "checkpoint":
        from .study_report import report
        report(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "run"])
    parser.add_argument("--stage", choices=list(STEPS), default="smoke")
    parser.add_argument("--arms", nargs="+", choices=list(ARMS))
    parser.add_argument("--control", choices=list(ARMS))
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--match", choices=["tokens", "flops"])
    parser.add_argument("--microbatch", default=4, type=int)
    parser.add_argument("--salida", type=Path)
    args = parser.parse_args()
    if args.action == "run" and not args.salida:
        parser.error("Indica --salida dentro de resultados/")
    plan = make_plan(args.stage, args.steps, args.seeds, args.arms, args.control, args.match, args.microbatch)
    if args.action == "plan":
        print(json.dumps(plan, indent=2))
    else:
        run(args.salida, plan)


if __name__ == "__main__":
    main()

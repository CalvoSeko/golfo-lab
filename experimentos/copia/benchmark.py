"""Comparar dos implementaciones de SDPA para copy64. Una configuración por proceso."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import threading
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from safetensors.torch import load_model, save_model
from .pilot import ROOT, causal_training, load_prefix, make_model, measure, ref

BACKENDS = {"efficient": SDPBackend.EFFICIENT_ATTENTION, "flash": SDPBackend.FLASH_ATTENTION}
TOKENS = ref.CTX * ref.BATCH
HORIZON = ref.STAGES["minigolfo"]["tokens"] // TOKENS
MICRO = 4


def fingerprint(tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(tensor.detach().contiguous().numpy().data)
    return digest.hexdigest()


def telemetry(proc, samples):
    for line in proc.stdout:
        try:
            power, temp, clock = map(float, line.strip().split(","))
            samples.append((time.perf_counter(), power, temp, clock))
        except ValueError:
            continue


def trace_attention(net, batch):
    # Otra pasada después del cronómetro. No ejecutar el optimizador.
    with torch.profiler.profile() as prof:
        batch = batch.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses = net.token_losses(batch[:, :-1], batch[:, 1:])
        (losses[0].mean() * MICRO / ref.BATCH).backward()
        torch.cuda.synchronize()
    return {op.key[:180]: op.count for op in prof.key_averages() if
            any(s in op.key.lower() for s in ("attention", "flash", "fmha", "cutlassf", "cutlassb",
                                                "compiled region", "compiledfunction"))}


def run(args, result):
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(ref.SEED)
    rows = load_prefix((2 + args.steps) * ref.BATCH + MICRO)[0]
    net = make_model().train()
    if args.init:
        load_model(net, str(args.init))
    if args.save_init:
        if args.save_init.exists() or not args.save_init.resolve().is_relative_to((ROOT / "resultados").resolve()):
            raise ValueError("La inicialización requiere una ruta nueva en resultados/")
        save_model(net, str(args.save_init))
    result.update(initial_sha256=fingerprint(net.parameters()), data_sha256=fingerprint([rows]),
                  parameters=ref.n_params(net))
    net.cuda()
    opt = ref.build_optimizer(net)
    torch.cuda.synchronize()
    begin = time.perf_counter()
    if args.compile:
        # El estudio invoca token_losses directamente, sin pasar por forward.
        net.token_losses = torch.compile(net.token_losses, backend="inductor", fullgraph=True, dynamic=False)
    result["wrapper_s"] = time.perf_counter() - begin
    steps, samples = [], []
    smi = subprocess.Popen(["nvidia-smi", "--query-gpu=power.draw,temperature.gpu,clocks.sm",
                            "--format=csv,noheader,nounits", "-i", "0", "-lms", "1000"],
                           stdout=subprocess.PIPE, text=True)
    thread = threading.Thread(target=telemetry, args=(smi, samples), daemon=True)
    thread.start()
    try:
        for i in range(2 + args.steps):
            for group in opt.param_groups:
                group["lr"] = ref.lr_at(i, HORIZON)
            batch = rows[i * ref.BATCH:(i + 1) * ref.BATCH]
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            diag = {}
            start = time.perf_counter()
            with causal_training(net, args.causal):
                values = measure(net, batch, MICRO, opt, diagnostics=diag)
            torch.cuda.synchronize()
            end = time.perf_counter()
            sample = [s for s in samples if start <= s[0] < end]
            diag.update(step=i+1, seconds=end-start, tokens_s=TOKENS/(end-start),
                        nll=values[:, 0].mean(), peak_bytes=torch.cuda.max_memory_allocated(),
                        reserved_bytes=torch.cuda.max_memory_reserved(), samples=len(sample))
            if sample:
                diag.update(watts=statistics.mean(s[1] for s in sample),
                            temp_c=max(s[2] for s in sample), mhz=statistics.mean(s[3] for s in sample))
            steps.append(diag)
            print(json.dumps(diag), flush=True)
    finally:
        smi.terminate()
        smi.wait()
        thread.join()
    steady = steps[2:]
    result.update(steps=steps, tokens_s=TOKENS / statistics.mean(s["seconds"] for s in steady),
                  median_s=statistics.median(s["seconds"] for s in steady),
                  first_step_s=steps[0]["seconds"] + result["wrapper_s"],
                  peak_bytes=max(s["peak_bytes"] for s in steps))
    if args.compile:
        from torch._dynamo.utils import counters
        result["graphs"] = dict(counters["stats"])
    with causal_training(net, args.causal):
        result["trace"] = trace_attention(net, rows[-MICRO:])
    print(result["trace"], flush=True)
    result["status"] = "ok"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--causal", action="store_true")
    init = parser.add_mutually_exclusive_group()
    init.add_argument("--init", type=Path)
    init.add_argument("--save-init", type=Path)
    parser.add_argument("--steps", type=int, default=4, choices=range(2, 33))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to((ROOT / "resultados").resolve()):
        parser.error("Elige un archivo en resultados/")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = dict(system=platform.platform(), python=platform.python_version(), gpu=torch.cuda.get_device_name(),
                  cuda=torch.version.cuda, torch=torch.__version__, transformers=version("transformers"),
                  flash_available=torch.backends.cuda.is_flash_attention_available(),
                  backend=args.backend, compile=args.compile, causal=args.causal, revision=ref.REVISION, seed=ref.SEED,
                  ctx=ref.CTX, batch=ref.BATCH, micro=MICRO, timed=args.steps, warmup=2)
    if args.compile:
        result.update(triton=version("triton-windows" if os.name == "nt" else "triton"))
    print(json.dumps(result), flush=True)
    with args.out.open("x", encoding="utf-8") as file:
        try:
            if args.backend == "flash" and not result["flash_available"]:
                result["status"] = "unsupported"
            else:
                with sdpa_kernel(BACKENDS[args.backend]):
                    run(args, result)
        except Exception as exc:
            result.update(status="error", error=str(exc)[:2000])
            raise
        finally:
            json.dump(result, file, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()

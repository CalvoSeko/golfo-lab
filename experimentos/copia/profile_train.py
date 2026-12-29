"""Perfil de una actualización de copy64 con el microlote habitual de cuatro filas."""
import json
from pathlib import Path
import time

import torch

from .pilot import load_prefix, measure, ref
from .study import BATCH_TOKENS, HORIZON, model_for


def profile():
    rows = load_prefix(2 * ref.BATCH + 4)[0]
    torch.manual_seed(ref.SEED)
    torch.set_float32_matmul_precision("high")
    net = model_for("copy64").cuda().train()
    opt = ref.build_optimizer(net)
    for group in opt.param_groups:
        group["lr"] = ref.lr_at(0, HORIZON)
    measure(net, rows[:ref.BATCH], 4, opt, diagnostics={})
    for group in opt.param_groups:
        group["lr"] = ref.lr_at(1, HORIZON)

    # Marcas en la misma cola CUDA. No sincronizar entre capas ni microlotes.
    marks = []
    def mark(name):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        marks.append((name, event))

    handle = net.gpt_neox.register_forward_hook(lambda *_: mark("transformer"))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    mark("start")
    pieces = []
    for batch in rows[ref.BATCH:2 * ref.BATCH].split(4):
        batch = batch.cuda()
        mark("input")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses = net.token_losses(batch[:, :-1], batch[:, 1:])
        mark("vocab_copy_loss")
        (losses[0].mean() * len(batch) / ref.BATCH).backward()
        mark("backward")
        pieces.append(torch.stack([x.detach().mean(1) for x in losses[:3]], dim=1))
        del losses
        mark("metrics")
    torch.nn.utils.clip_grad_norm_(net.parameters(), ref.CLIP, error_if_nonfinite=True)
    mark("clip")
    opt.step()
    opt.zero_grad(set_to_none=True)
    mark("adamw")
    loss = torch.cat(pieces).cpu().double().mean(0)[0].item()
    mark("collect")
    torch.cuda.synchronize()
    wall = time.perf_counter() - start
    handle.remove()
    phases = {}
    for (_, a), (name, b) in zip(marks, marks[1:]):
        phases[name] = phases.get(name, 0.) + a.elapsed_time(b)
    result = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, seconds=wall,
                  tokens_s=BATCH_TOKENS / wall, nll=loss, cuda_ms=phases,
                  peak_allocated=torch.cuda.max_memory_allocated(),
                  peak_reserved=torch.cuda.max_memory_reserved())
    print(json.dumps(result), flush=True)

    # Inspeccionar operadores en un microlote aparte. CUPTI no siempre está disponible.
    with torch.profiler.profile() as prof:
        batch = rows[-4:].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            nll = net.token_losses(batch[:, :-1], batch[:, 1:])[0]
        (nll.mean() * 4 / ref.BATCH).backward()
        torch.cuda.synchronize()
    ops = prof.key_averages()
    result["attention"] = {op.key: op.count for op in ops if "attention" in op.key}
    result["operators"] = {op.key: dict(count=op.count, self_cuda_us=op.self_device_time_total,
                                        self_cpu_us=op.self_cpu_time_total) for op in ops
                           if op.key.startswith("aten::")}
    print(result["attention"])
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(profile(), file, indent=2, allow_nan=False)

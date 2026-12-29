"""Prueba corta en una GPU. Ejecutar con python -m experimentos.copia.pilot."""
import argparse
from contextlib import contextmanager
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerFast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .modeling_copia import CopiaConfig, CopiaLM
from .modeling_estrecha import EstrechaConfig, EstrechaLM

# El entrenador de referencia importa su model.py desde el directorio baseline.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "baseline"))
from baseline import train as ref
sys.path.pop(0)

PROBE = 1024
LIMIT = 3 * 10**17

# Sin fábrica de máscaras asociada, Transformers delega la causalidad a SDPA.
# Solo usamos esta ruta en token_losses con secuencias densas y posiciones 0..T-1.
_CAUSAL = "spanislm_causal_sdpa"
ALL_ATTENTION_FUNCTIONS.register(_CAUSAL, ALL_ATTENTION_FUNCTIONS["sdpa"])


@contextmanager
def causal_training(net, enabled=True):
    previous = net.config._attn_implementation
    if enabled:
        if previous != "sdpa" or not net.training:
            raise ValueError("Solo se admite el entrenamiento SDPA sin relleno")
        net.config._attn_implementation = _CAUSAL
    try:
        yield
    finally:
        if enabled:
            net.config._attn_implementation = previous


def load_prefix(count):
    path = hf_hub_download(ref.DATASET, "data/train-00000-of-00004.parquet",
                           revision=ref.REVISION, repo_type="dataset")
    batch = next(pq.ParquetFile(path).iter_batches(
        batch_size=count, columns=["tokens", "lang", "source"]))
    assert len(batch) == count
    tokens = batch.column(0).flatten().to_numpy().reshape(count, ref.CTX + 1)
    return (torch.from_numpy(tokens.astype(np.int64)), np.array(batch.column(1).to_pylist()),
            np.array(batch.column(2).to_pylist()))


def make_model(*, narrow=False, wide=False, zero_extra_output=False):
    m = ref.MODEL
    if zero_extra_output and not wide:
        raise ValueError("Se necesita un MLP ensanchado")
    control = make_model() if narrow or wide else None
    config_cls, model_cls = (EstrechaConfig, EstrechaLM) if control is not None else (CopiaConfig, CopiaLM)
    cfg = config_cls(vocab_size=ref.VOCAB, hidden_size=m["width"], num_hidden_layers=m["layers"],
                      num_attention_heads=m["heads"], intermediate_size=3200 if wide else m["mlp"],
                      hidden_act="gelu", max_position_embeddings=ref.CTX,
                      use_parallel_residual=False, tie_word_embeddings=True,
                      rotary_pct=1., rope_theta=10000., attention_bias=True, layer_norm_eps=1e-5,
                      attention_dropout=0., hidden_dropout=0., bos_token_id=0, eos_token_id=1,
                      attn_implementation="sdpa")
    net = model_cls(cfg)
    # Igualar la escala inicial de ambas proyecciones residuales al baseline.
    for layer in net.gpt_neox.layers:
        for linear in (layer.attention.dense, layer.mlp.dense_4h_to_h):
            torch.nn.init.normal_(linear.weight, std=0.02 / math.sqrt(2 * m["layers"]))
    if control is not None:
        net.match_initial_weights(control)
        if zero_extra_output:
            # Conservar la función inicial de 3072 unidades. Las columnas nuevas
            # reciben gradiente desde el primer paso y sus entradas, desde el segundo.
            with torch.no_grad():
                for layer in net.gpt_neox.layers:
                    layer.mlp.dense_4h_to_h.weight[:, m["mlp"]:].zero_()
        if not narrow:
            # Las 128 unidades nuevas deben partir de los mismos pesos que en la
            # variante combinada. Tras inicializarla, pasamos solo sus MLP al control.
            control.config.intermediate_size = cfg.intermediate_size
            for dest, src in zip(control.gpt_neox.layers, net.gpt_neox.layers):
                dest.mlp = src.mlp
            return control
    return net


def learning_rate(step, total, warmup_steps):
    """Rampa lineal y el mismo coseno del piloto, con pico y valor final fijos."""
    if not 1 <= warmup_steps <= total - 2:
        raise ValueError("Se necesitan al menos dos pasos para el coseno")
    if warmup_steps == max(int(total * ref.WARMUP), 1):
        return ref.lr_at(step, total)
    if step < warmup_steps:
        return ref.LR * (step + 1) / warmup_steps
    t = (step - warmup_steps) / (total - warmup_steps - 1)
    return ref.LR * (ref.FLOOR + (1 - ref.FLOOR) * .5 * (1 + math.cos(math.pi * t)))


def budget(params, predictions, dim):
    dense = 6 * params * predictions
    qk = 6 * dim * (ref.CTX + 1) * predictions
    return dict(predictions=predictions, dense_6nd=dense, pointer_qk=qk,
                subtotal=dense + qk, fraction=(dense + qk) / LIMIT)


def row_stats(nll, vocab, weight, seen):
    gain = (vocab - nll.detach()) / math.log(2)
    return torch.stack([nll.detach().mean(1), vocab.mean(1), weight.mean(1),
                        seen.float().mean(1), gain.mean(1), (gain * seen).mean(1)], dim=1)


def summarize(stats, langs):
    result = {}
    for lang in ["all", "es", "ca", "gl", "eu"]:
        group = stats if lang == "all" else stats[langs == lang]
        if not len(group):
            continue
        nll, vocab, gate, seen, gain, repeat = group.mean(0)
        result[lang] = dict(rows=len(group), nll_on=nll, nll_off=vocab, copy_weight=gate,
                            repeat_fraction=seen, bits_saved=gain, repeat_contribution=repeat,
                            novel_contribution=gain-repeat)
    return result


def measure(net, rows, micro, opt=None, *, diagnostics=None, loss_fn=None):
    pieces = []
    if loss_fn is None:
        loss_fn = net.token_losses
    for batch in rows.split(micro):
        batch = batch.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses = loss_fn(batch[:, :-1], batch[:, 1:])
        if opt is not None:
            (losses[0].mean() * (len(batch) / len(rows))).backward()
        if diagnostics is None:
            pieces.append(row_stats(*losses))
        else:
            pieces.append(torch.stack([x.detach().mean(1) for x in losses[:3]], dim=1))
        del losses
    if opt is not None:
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), ref.CLIP, error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if diagnostics is not None:
            diagnostics.update(grad_norm=norm.item(), clipped=bool(norm.item() > ref.CLIP))
    stats = torch.cat(pieces).cpu().numpy().astype(np.float64)
    if not np.isfinite(stats).all():
        raise FloatingPointError("Métricas no finitas")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pasos", type=int, default=40, choices=range(5, 101), metavar="5..100")
    parser.add_argument("--microbatch", type=int, default=4, choices=[1, 2, 4, 8])
    parser.add_argument("--estrecha", action="store_true", help="Q/K de 32 en capas 9–12 y MLP de 3200")
    parser.add_argument("--qk32", action="store_true", help="Q/K de 32 en capas 9–12")
    parser.add_argument("--mlp3200", action="store_true", help="MLP de 3200 en las doce capas")
    parser.add_argument("--warmup", type=int, help="Número de pasos de calentamiento lineal")
    parser.add_argument("--cero-salida-extra", action="store_true",
                        help="Inicializa a cero las 128 columnas adicionales de la salida de cada MLP")
    parser.add_argument("--salida", type=Path)
    args = parser.parse_args()
    steps = args.pasos
    narrow, wide = args.estrecha or args.qk32, args.estrecha or args.mlp3200
    warmup = max(int(steps * ref.WARMUP), 1) if args.warmup is None else args.warmup
    if not 1 <= warmup <= steps - 2:
        parser.error("--warmup debe dejar al menos dos pasos de coseno")
    if args.cero_salida_extra and not wide:
        parser.error("--cero-salida-extra requiere --mlp3200 o --estrecha")
    variant = "-".join(name for name, enabled in (("qk32", narrow), ("mlp3200", wide)) if enabled) or "piloto"
    if args.warmup is not None:
        variant += f"-warm{warmup}"
    if args.cero_salida_extra:
        variant += "-zero128"
    out = args.salida or ROOT / "resultados" / "copia" / f"{variant}-s{ref.SEED}-p{steps}"
    if out.exists():
        parser.error("Usa una --salida nueva para conservar los resultados anteriores.")
    train_rows = steps * ref.BATCH
    rows, langs, sources = load_prefix(train_rows + PROBE)
    torch.manual_seed(ref.SEED)
    torch.set_float32_matmul_precision("high")
    torch.cuda.reset_peak_memory_stats()
    net = make_model(narrow=narrow, wide=wide, zero_extra_output=args.cero_salida_extra).cuda()
    opt = ref.build_optimizer(net)
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"),
        bos_token="<bos>", eos_token="<eos>", clean_up_tokenization_spaces=False)
    params = ref.n_params(net)
    dim = net.config.copy_dim
    full_rows = ref.STAGES["minigolfo"]["tokens"] // (ref.BATCH * ref.CTX) * ref.BATCH
    report = dict(pilot=True, variant=variant, seed=ref.SEED, steps=steps, batch=ref.BATCH, microbatch=args.microbatch,
                  warmup_steps=warmup, zero_extra_output=args.cero_salida_extra,
                  dataset=ref.DATASET, revision=ref.REVISION, torch=torch.__version__,
                  device=torch.cuda.get_device_name(), parameters=params, copy_dim=dim,
                  pilot_budget=budget(params, train_rows * ref.CTX, dim),
                  full_projection=budget(params, full_rows * ref.CTX, dim))
    out.mkdir(parents=True)
    print(json.dumps(report), flush=True)
    cuts = {round(steps * frac): round(frac * 100) for frac in ref.CHECKPOINTS}
    elapsed = 0.
    started = time.perf_counter()
    with (out / "log.jsonl").open("w", encoding="utf-8") as log:
        for step in range(steps):
            lr = learning_rate(step, steps, warmup)
            for group in opt.param_groups:
                group["lr"] = lr
            start = time.perf_counter()
            sl = slice(step * ref.BATCH, (step + 1) * ref.BATCH)
            stats = measure(net, rows[sl], args.microbatch, opt)
            dt = time.perf_counter() - start
            elapsed += dt
            done = step + 1
            metrics = summarize(stats, langs[sl])
            record = dict(step=done, lr=lr, seconds=dt, tokens_s=ref.CTX * ref.BATCH / dt,
                          peak_allocated=torch.cuda.max_memory_allocated(), metrics=metrics)
            print(json.dumps(record), file=log, flush=True)
            print(done, round(dt, 2), round(metrics["all"]["nll_on"], 4),
                  round(metrics["all"]["bits_saved"], 5), round(record["peak_allocated"]/2**30, 2),
                  flush=True)
            if done in cuts:
                ck = out / f"ck_{cuts[done]:03d}"
                net.save_pretrained(ck)
                tok.save_pretrained(ck)

    report.update(train_seconds=elapsed, train_wall_seconds=time.perf_counter()-started,
                  tokens_s=train_rows * ref.CTX / elapsed,
                  peak_allocated=torch.cuda.max_memory_allocated(),
                  peak_reserved=torch.cuda.max_memory_reserved())
    del opt
    net.eval()
    with torch.inference_mode():
        stats = measure(net, rows[train_rows:], args.microbatch)
    report["probe"] = summarize(stats, langs[train_rows:])
    with (out / "probe.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["row", "lang", "source", "nll_on", "nll_off", "copy_weight",
                         "repeat_fraction", "bits_saved", "repeat_contribution"])
        for i, measures in enumerate(stats, train_rows):
            writer.writerow([i, langs[i], sources[i], *measures])
    (out / "resumen.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

"""Shared, restartable training for the three finalists. Never reads the exam."""
import os
from pathlib import Path
import time
from importlib.metadata import version

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .certify import HERE, sha
from .panel import TOKENIZER, TOKENIZER_SHA
from .pilot import ROOT, budget, causal_training, make_model, measure, ref
from .study import HORIZON, BATCH_TOKENS
from .transfer_model import fresh_model

ARMS = {"copy64":None, "L00":0, "L07":7}
PARAMS = {"copy64":97_738_048, "L00":97_737_536, "L07":97_737_536}
MICRO = 4


def recipe():
    if sha(TOKENIZER) != TOKENIZER_SHA or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("Check tokenizer, CUDA and BF16")
    if HORIZON != 3906 or BATCH_TOKENS != 128000:
        raise ValueError("Unexpected Minigolfo schedule")
    torch.set_float32_matmul_precision("high")
    sources = ["run_core","pilot","panel","prune","transfer_model","modeling_copia","study","weights"]
    return dict(model=ref.MODEL,params=PARAMS,layers=ARMS,copy_dim=64,revision=ref.REVISION,
                dataset=ref.DATASET,tokenizer=TOKENIZER_SHA,batch=ref.BATCH,context=ref.CTX,micro=MICRO,
                lr=ref.LR,betas=ref.BETAS,warmup=ref.WARMUP,clip=ref.CLIP,decay=ref.WEIGHT_DECAY,
                floor=ref.FLOOR,horizon=HORIZON,optimizer="fused AdamW",precision="BF16 autocast",
                sdpa="causal, flash preferred",device=torch.cuda.get_device_name(),
                versions={k:version(k) for k in ("torch","transformers","triton","pyarrow","numpy","lm_eval")},
                code={k:sha(HERE/f"{k}.py") for k in sources},reference=sha(ROOT/"baseline/train.py"))


def create(arm,seed):
    torch.manual_seed(seed)
    net = make_model() if ARMS[arm] is None else fresh_model(ARMS[arm],seed)
    if ref.n_params(net) != PARAMS[arm] or not all(p.requires_grad for p in net.parameters()):
        raise RuntimeError("Unexpected trainable parameters")
    net = net.train().cuda()
    return net,ref.build_optimizer(net)


def save_state(path,net,opt,key,history):
    """Atomic rolling file. Existing checkpoints stay usable if writing fails."""
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as file:
        torch.save(dict(schema=1,key=key,step=len(history),history=history,
                        model=net.state_dict(),optimizer=opt.state_dict(),
                        cpu_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state() if next(net.parameters()).is_cuda else None),file)
        file.flush()
        os.fsync(file.fileno())
    tmp.replace(path)


def restore(path,net,opt,key,max_steps):
    if not path.exists():
        return []
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    records = state["history"]
    if (state["schema"]!=1 or state["key"]!=key or not 0 < state["step"] <= max_steps
            or [r["step"] for r in records] != list(range(1,state["step"]+1))):
        raise ValueError("Mismatched or incomplete training state")
    net.load_state_dict(state["model"],strict=True)
    opt.load_state_dict(state["optimizer"])
    if any(int(v["step"].item())!=len(records) for v in opt.state.values() if "step" in v):
        raise ValueError("AdamW out of sync")
    torch.set_rng_state(state["cpu_rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])
    return records


def loss_function(net,compiled):
    if not compiled:
        return net.token_losses
    return torch.compile(net.token_losses,backend="inductor",fullgraph=True,dynamic=False,recompile_limit=32)


def update(net,opt,fn,arm,i,batch):
    if tuple(batch.shape) != (ref.BATCH,ref.CTX+1):
        raise ValueError("Incomplete batch")
    lr = ref.lr_at(i,HORIZON)
    for group in opt.param_groups:
        group["lr"] = lr
    n = (i+1)*BATCH_TOKENS
    row = dict(step=i+1,lr=lr,tokens=n,flops=budget(PARAMS[arm],n,64)["subtotal"])
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION],set_priority=True), causal_training(net):
        values = measure(net,batch,MICRO,opt,diagnostics=row,loss_fn=fn)
    dt = time.monotonic()-start
    loss,vocab,gate = values.mean(axis=0).tolist()
    row.update(nll=loss,vocab_nll=vocab,copy_weight=gate,seconds=dt,tokens_s=BATCH_TOKENS/dt,
               peak_mib=torch.cuda.max_memory_allocated()/2**20)
    return row


def show(label,row,total):
    print(f"{label} {row['step']}/{total}  NLL {row['nll']:.5f}  "
          f"{row['tokens_s']:.0f} tok/s  {row['peak_mib']:.0f} MiB",flush=True)

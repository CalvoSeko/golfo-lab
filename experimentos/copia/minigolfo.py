"""Train the winner on the ordered Minigolfo prefix. Evaluation runs separately."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

from huggingface_hub import hf_hub_download
import numpy as np
import pyarrow.parquet as pq
import torch

from .certify import HERE,sha
from .export_layout import export_model
from .panel import TOKENIZER_SHA
from .pilot import LIMIT, ROOT, budget, ref
from .run_core import (ARMS, BATCH_TOKENS, HORIZON, MICRO, PARAMS, create, loss_function,
                       recipe, restore, save_state, show, update)
from .search import lock
from .study import digest, write_json
from .study_report import read
from .threeway import FINAL_SEED, RULE, SEEDS, STEPS, schedule

CUTS = {round(f*HORIZON):f"ck_{round(100*f):03d}" for f in ref.CHECKPOINTS}
INTERVAL = 128


def batches(file, start, stop, batch_size=ref.BATCH, ctx=ref.CTX):
    """Produce batches at global boundaries, including those spanning row groups."""
    if not 0 <= start <= stop or batch_size<1:
        raise ValueError("Invalid training range")
    cursor, end = start*batch_size, stop*batch_size
    base = 0
    pending = None
    for g in range(file.num_row_groups):
        count = file.metadata.row_group(g).num_rows
        if cursor>=end:
            break
        if base+count <= cursor:
            base += count
            continue
        chunk = file.read_row_group(g,columns=["tokens"],use_threads=False).column(0).combine_chunks()
        if chunk.null_count or not np.all(chunk.value_lengths().to_numpy()==ctx+1):
            raise ValueError("Unexpected tokenized row width")
        raw = chunk.flatten().to_numpy().reshape(count,ctx+1)
        lo,hi = cursor-base,min(count,end-base)
        selected = raw[lo:hi].astype(np.int64)
        cursor = base+hi
        base += count
        if pending is not None:
            selected = np.concatenate((pending,selected))
        n = len(selected)//batch_size*batch_size
        for offset in range(0,n,batch_size):
            yield torch.from_numpy(selected[offset:offset+batch_size])
        pending = selected[n:].copy() if n<len(selected) else None
        del selected,raw,chunk
    if cursor!=end or pending is not None:
        raise ValueError("Training shard ended early")


def accounting(arm,step):
    targets = step*BATCH_TOKENS
    item = budget(PARAMS[arm],targets,64)
    # The published dense reference uses 6ND. Report ordinary attention as a
    # separate sensitivity estimate, never silently change the stopping rule.
    heads = 144 if ARMS[arm] is None else 136
    qk_av = targets*6*64*(ref.CTX+1)*heads
    item.update(ordinary_causal_qk_av=qk_av,including_ordinary_attention=item["subtotal"]+qk_av)
    return item


def confirmed(folder):
    plan = read(folder/"plan.json")
    decision = read(folder/"decision.json")
    config = digest(plan)
    if (decision["plan"]!=config or plan["steps"]!=STEPS or plan["rule"]!=RULE or
            plan["seeds"]!=list(SEEDS) or plan["final_seed"]!=FINAL_SEED or
            decision["final_seed"]!=FINAL_SEED or decision["rule"]!=RULE):
        raise ValueError("Expected the locked confirmation plan")
    scores = {k:[] for k in ARMS}
    for seed,arm in schedule():
        trial = folder/f"{arm}-s{seed}"
        run = read(trial/"complete.json")
        if (run["key"]!=dict(plan=config,arm=arm,seed=seed) or
                len(run["history"])!=STEPS or run["history"][-1]["tokens"]!=STEPS*BATCH_TOKENS or
                run["documents"]!=digest(read(trial/"documents.json"))):
            raise ValueError("Incomplete confirmation trial")
        scores[arm].append(run["scores"]["weighted_bpb"])
    for arm,values in scores.items():
        if values!=decision["scores"][arm]["by_seed"] or not np.isfinite(values).all():
            raise ValueError("Changed confirmation measurements")
    winner = min(ARMS,key=lambda k:float(np.mean(scores[k])))
    if winner!=decision["selected"]:
        raise ValueError("Decision disagrees with scores")
    return winner,plan,digest(decision)


def make_plan(folder,out,compiled):
    arm,prior,key = confirmed(folder)
    spec = recipe()
    if prior["recipe"]!=json.loads(json.dumps(spec)):
        raise ValueError("Training environment changed since confirmation")
    if HORIZON*ref.BATCH>500000 or accounting(arm,HORIZON)["subtotal"]>LIMIT:
        raise ValueError("Training plan exceeds budget or data cap")
    path = Path(hf_hub_download(ref.DATASET,"data/train-00000-of-00004.parquet",
                                revision=ref.REVISION,repo_type="dataset",local_files_only=True))
    file = pq.ParquetFile(path)
    if file.metadata.num_rows!=500000:
        raise ValueError("Expected the first 500,000 ordered rows")
    prefix = hashlib.sha256()
    for batch in batches(file,0,STEPS):
        prefix.update(batch.numpy().tobytes())
    if prefix.hexdigest()!=prior["tokens_hash"]:
        raise ValueError("Training prefix differs from confirmation")
    plan = dict(arm=arm,seed=FINAL_SEED,decision=key,recipe=spec,shard=sha(path),compiled=compiled,
                prefix=prefix.hexdigest(),steps=HORIZON,params_total=PARAMS[arm],params_active=PARAMS[arm],
                code={k:sha(HERE/f"{k}.py") for k in ("minigolfo","threeway","export_layout","modeling_layout")},
                checkpoints={name:dict(step=s,**accounting(arm,s)) for s,name in CUTS.items()},
                stopping_rule="Last full batch of the first 500000 rows within 6ND plus pointer QK.",
                counting="Dense 6ND including tied weights once, plus training pointer QK at 6*64*1001 per target. "
                         "Ordinary attention QK and AV at causal half cost shown separately. Excludes softmax, "
                         "elementwise operations, optimizer, evaluation, and prior experiments.")
    lock(out/"plan.json",plan)
    return plan,file


def check_export(folder,entry):
    if not folder.is_dir() or any(sha(folder/f)!=h for f,h in entry["hashes"].items()):
        raise ValueError(f"Checkpoint changed at {folder}")


def checkpoint(out,net,arm,step,key,history):
    name = CUTS[step]
    folder, marker = out/name, out/f"{name}.json"
    if marker.is_file():
        record = read(marker)
        if record["key"]!=key or record["step"]!=step or record["history"]!=digest(history):
            raise ValueError("Unrelated checkpoint")
        check_export(folder,record)
        return
    scratch = out/(name+".partial")
    if not folder.exists():
        export_model(net,ARMS[arm],scratch)
        if sha(scratch/"tokenizer.json")!=TOKENIZER_SHA:
            raise ValueError("Unexpected tokenizer")
        # Save the manifest before publishing the directory. Recovery works if
        # interrupted on either side of the directory rename.
        hashes = {p.name:sha(p) for p in scratch.iterdir() if p.is_file()}
        if "model.safetensors" not in hashes or "config.json" not in hashes:
            raise ValueError("Incomplete export")
        pending = dict(key=key,step=step,history=digest(history),hashes=hashes,**accounting(arm,step))
        write_json(out/f"{name}.pending.json",pending)
        scratch.replace(folder)
    pending = read(out/f"{name}.pending.json")
    if (pending["key"],pending["step"],pending["history"])!=(key,step,digest(history)):
        raise ValueError("Incompatible checkpoint")
    check_export(folder,pending)
    (out/f"{name}.pending.json").replace(marker)
    print("Saved",name,step,history[-1]["tokens"],flush=True)


def train(confirm,out,compiled=True,pause_after=None):
    if not out.resolve().is_relative_to((ROOT/"resultados").resolve()):
        raise ValueError("Outputs belong in resultados/")
    out.mkdir(exist_ok=True,parents=True)
    plan,file = make_plan(confirm,out,compiled)
    arm,seed = plan["arm"],plan["seed"]
    key = dict(plan=digest(plan),arm=arm,seed=seed)
    complete = out/"complete.json"
    if complete.exists():
        if read(complete)["key"]!=key:
            raise ValueError("Unrelated previous experiment")
        for name in CUTS.values():
            check_export(out/name,read(out/f"{name}.json"))
        return
    if pause_after is not None and not 0<pause_after<HORIZON:
        raise ValueError("Pause must be before the final update")
    net,opt = create(arm,seed)
    resume = out/"resume.pt"
    logs = restore(resume,net,opt,key,HORIZON)
    if pause_after and pause_after<=len(logs):
        raise ValueError("Requested pause already passed")
    print("Training",key,"starting at",len(logs),"of",HORIZON,flush=True)
    for step in CUTS:
        if step<=len(logs):
            checkpoint(out,net,arm,step,key,logs[:step]) if step==len(logs) else check_export(
                out/CUTS[step],read(out/f"{CUTS[step]}.json"))
    fn = loss_function(net,compiled)
    with (out/"history.jsonl").open("w",encoding="utf-8") as log:
        for record in logs:
            print(json.dumps(record),file=log)
        for i,batch in enumerate(batches(file,len(logs),HORIZON),start=len(logs)):
            row = update(net,opt,fn,arm,i,batch)
            step = row["step"]
            logs.append(row)
            print(json.dumps(row,allow_nan=False),file=log,flush=True)
            if step%32==0 or step in CUTS or step in (1,2,pause_after):
                show(arm,row,HORIZON)
            if step%INTERVAL==0 or step in CUTS or step==pause_after:
                save_state(resume,net,opt,key,logs)
                print("Recovery point",step,"free GiB",round(shutil.disk_usage(out).free/2**30,2),flush=True)
            if step in CUTS:
                checkpoint(out,net,arm,step,key,logs)
            if step==pause_after:
                print("Paused after durable save at",step,flush=True)
                return
    if len(logs)!=HORIZON:
        raise RuntimeError("Incomplete training")
    seconds = sum(r["seconds"] for r in logs)
    summary = dict(key=key,steps=len(logs),tokens=logs[-1]["tokens"],params_total=PARAMS[arm],
                   params_active=PARAMS[arm],budget=accounting(arm,HORIZON),train_seconds=seconds,
                   gpu_hours=seconds/3600,tokens_per_second=logs[-1]["tokens"]/seconds,
                   peak_mib=max(r["peak_mib"] for r in logs),history=digest(logs),
                   checkpoints={k:sha(out/f"{k}.json") for k in CUTS.values()})
    write_json(complete,summary)
    print("Training complete",summary,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmation",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--eager",action="store_true")
    parser.add_argument("--pause-after",type=int)
    args = parser.parse_args()
    train(args.confirmation,args.out,not args.eager,args.pause_after)


if __name__=="__main__":
    main()

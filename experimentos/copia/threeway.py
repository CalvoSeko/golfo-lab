"""Three matched training prefixes before one full-budget Minigolfo run."""
import argparse
import gc
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from .certify import HERE,sha
from .head_stats import contrast
from .panel import PESOS, aggregate, evaluate, sample_documents
from .pilot import ROOT, budget, load_prefix, ref
from .run_core import ARMS, PARAMS, MICRO, BATCH_TOKENS, create, recipe, restore, save_state, loss_function, update, show
from .search import lock
from .study import digest, write_json
from .study_report import read

SEEDS = (808,909,1001)
STEPS = 256
PANEL = (40000,40000,128)
RULE = "Minimize three-seed mean final weighted BPB. Break exact ties in order copy64, L00, L07."
FINAL_SEED = 101


def schedule():
    arms = list(ARMS)
    return [(s,k) for i,s in enumerate(SEEDS) for k in arms[i:]+arms[:i]]


def prepare(out, compiled):
    spec = recipe()
    if STEPS*ref.BATCH > PANEL[0]:
        raise ValueError("Panel inside training data")
    docs = sample_documents(*PANEL)
    ids = {x.digest for x in docs}
    if len(ids)!=len(docs):
        raise ValueError("Duplicate documents")
    for previous in ("heads-01","transfer-01"):
        prior = ROOT/"resultados"/previous/"plan.json"
        if prior.exists() and any(x["digest"] in ids for p in read(prior)["documents"].values() for x in p):
            raise ValueError("Panel overlaps earlier study")
    rows = load_prefix(STEPS*ref.BATCH)[0].contiguous()
    plan = dict(recipe=spec,code=sha(HERE/"threeway.py"),compiled=compiled,order=schedule(),
                panel=PANEL,documents=[d.metadata() for d in docs],weights=PESOS,rule=RULE,
                final_seed=FINAL_SEED,steps=STEPS,seeds=SEEDS,
                tokens_hash=hashlib.sha256(rows.numpy().tobytes()).hexdigest(),
                budget={k:budget(n,STEPS*BATCH_TOKENS,64) for k,n in PARAMS.items()})
    lock(out/"plan.json",plan)
    return docs, rows, digest(plan)


def trial(out,arm,seed,rows,docs,plan,compiled):
    tag = f"{arm}-s{seed}"
    path = out/tag
    path.mkdir(exist_ok=True)
    key = dict(plan=plan,arm=arm,seed=seed)
    if (path/"complete.json").exists():
        if read(path/"complete.json")["key"]!=key:
            raise ValueError("Trial changed")
        return
    gc.collect()
    torch.cuda.empty_cache()
    state = path/"resume.pt"
    start = time.monotonic()
    net,opt = create(arm,seed)
    logs = restore(state,net,opt,key,STEPS)
    print(tag,"begin at",len(logs),flush=True)
    fn = loss_function(net,compiled)
    for i in range(len(logs),STEPS):
        row = update(net,opt,fn,arm,i,rows[i*ref.BATCH:(i+1)*ref.BATCH])
        logs.append(row)
        if i==0 or (i+1)%16==0:
            show(tag,row,STEPS)
            write_json(path/"progress.json",logs)
        if i+1==128:
            save_state(state,net,opt,key,logs)
            if (seed,arm)==schedule()[0]:
                # Exercise a production restart before continuing the first trial.
                del net,opt,fn
                gc.collect()
                net,opt = create(arm,seed)
                reloaded = restore(state,net,opt,key,STEPS)
                if reloaded!=logs:
                    raise RuntimeError("Resume verification failed")
                logs = reloaded
                fn = loss_function(net,compiled)
                print("Verified live restore",tag,len(logs),flush=True)
    result = evaluate(net.eval(),docs,MICRO)
    summary = aggregate(result)["all"]
    write_json(path/"documents.json",result)
    write_json(path/"complete.json",dict(key=key,seconds=time.monotonic()-start,history=logs,
                                        scores=summary,documents=digest(result)))
    state.unlink(missing_ok=True)
    print(tag,"complete",summary["weighted_bpb"],summary["by_language"],flush=True)


def decide(out,plan,docs):
    scores,losses = {},{}
    for arm in ARMS:
        by_seed,values = [],[]
        for seed in SEEDS:
            folder = out/f"{arm}-s{seed}"
            data = read(folder/"complete.json")
            records = read(folder/"documents.json")
            hist = data["history"]
            if (data["key"]!=dict(plan=plan,arm=arm,seed=seed) or digest(records)!=data["documents"]
                    or [r["step"] for r in hist]!=list(range(1,STEPS+1))
                    or hist[-1]["tokens"]!=STEPS*BATCH_TOKENS or len(records)!=len(docs)
                    or any(r["digest"]!=d.digest for r,d in zip(records,docs))
                    or data["scores"]!=aggregate(records)["all"]):
                raise ValueError("Unpaired or incomplete results")
            by_seed.append(data["scores"]["weighted_bpb"])
            values.append([r["nll"] for r in records])
        losses[arm] = np.mean(values,axis=0)
        scores[arm] = dict(by_seed=by_seed,mean=float(np.mean(by_seed)))
    winner = min(ARMS,key=lambda k:scores[k]["mean"])
    for arm in ARMS:
        diff = contrast(docs,losses["copy64"],losses[arm],draws=10000,seed=920)
        scores[arm]["contrast"] = {k:diff[k] for k in ("weighted",*PESOS)}
        scores[arm]["paired_delta"] = [a-b for a,b in zip(scores[arm]["by_seed"],scores["copy64"]["by_seed"])]
    result = dict(plan=plan,rule=RULE,selected=winner,final_seed=FINAL_SEED,seeds=SEEDS,scores=scores)
    lock(out/"decision.json",result)
    print("Selected",winner,{arm:m["mean"] for arm,m in scores.items()},flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--eager",action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to((ROOT/"resultados").resolve()):
        raise ValueError("Use a new resultados directory")
    out.mkdir(exist_ok=True,parents=True)
    docs,rows,plan = prepare(out,not args.eager)
    print("Locked",plan,len(docs),"docs",len(rows),"rows",RULE,flush=True)
    for n,(seed,arm) in enumerate(schedule(),1):
        print(f"Trial {n}/9",flush=True)
        trial(out,arm,seed,rows,docs,plan,not args.eager)
    decide(out,plan,docs)


if __name__=="__main__":
    main()

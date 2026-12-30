"""Run the selected Minigolfo training and evaluate every checkpoint in a fresh process."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from .official_score import run

NAMES = ("ck_010","ck_025","ck_050","ck_075","ck_100")
LABELS = {"L00":"Reallocate in layers 0 and 1","L07":"Reallocate in layers 7 and 8","copy64":"Original copy64"}


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def confirmation(folder):
    decision = read(folder/"decision.json")
    winner = decision["selected"]
    lines = ["# Three-way confirmation", "",
             f"**{LABELS[winner]}** had the lowest mean weighted bits per byte (BPB) after 256 updates.",
             "", "Every trial saw the first 32,768,000 targets in order with the full learning-rate schedule. "
             "Scores use 1,024 separate development documents from the same training shard. Lower is better. "
             "No official exam result was used to choose the winner.", "",
             "| Layout | " + " | ".join(f"Seed {s}" for s in decision["seeds"]) +
             " | Mean | Change from original | 95% document interval |",
             "|:---|---:|---:|---:|---:|---:|---:|"]
    for k,item in sorted(decision["scores"].items(),key=lambda x:x[1]["mean"]):
        comp = item["contrast"]["weighted"]
        lo,hi = comp["ci95"]
        lines.append(f"| {LABELS[k]} | " + " | ".join(f"{v:.6f}" for v in item["by_seed"]) +
                     f" | {item['mean']:.6f} | {comp['delta']:+.6f} | [{lo:+.6f}, {hi:+.6f}] |")
    lines.extend(["","The intervals use 10,000 paired document resamples within language and source. "
                  "They condition on the three seeds. The ranking criterion is the predeclared mean, "
                  "so small differences do not by themselves establish superiority across new seeds.",
                  "", "## Mean BPB by language", "", "| Layout | ES | CA | GL | EU |", "|:---|---:|---:|---:|---:|"])
    for k,item in decision["scores"].items():
        lines.append(f"| {LABELS[k]} | " + " | ".join(f"{item['contrast'][l]['ablated']:.6f}"
                     for l in ("es","ca","gl","eu"))+" |")
    lines.extend(["","[Locked plan](plan.json) · [Decision and paired effects](decision.json)"])
    (folder/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("Selected",winner,"for independent training with seed",decision["final_seed"],flush=True)


def report(out, rows):
    plan,final = read(out/"plan.json"),read(out/"complete.json")
    result = rows["ck_100"]["weighted_bpb"]
    delta = result-1.1688
    budget = final["budget"]
    lines = ["# Minigolfo training and official evaluation", "",
             f"**{result:.6f} weighted BPB** for {LABELS[plan['arm']]} at seed {plan['seed']}. "
             f"The change from the published 1.1688 baseline was {delta:+.6f} BPB. Lower is better.",
             "", "| Checkpoint | Targets | ES | CA | GL | EU | Weighted BPB | Raw result |",
             "|:---|---:|---:|---:|---:|---:|---:|:---|"]
    for k,s in rows.items():
        by_lang = s["by_language"]
        score = s["weighted_bpb"]
        path = f"evaluation/{k}/"+s["result"]
        lines.append(f"| [{k}]({k}/) | {plan['checkpoints'][k]['predictions']:,} | " +
                     " | ".join(f"{by_lang[l]:.6f}" for l in ("es","ca","gl","eu"))+
                     f" | {score:.6f} | [JSON]({path}) |")
    lines.extend(["", "Each checkpoint used the official tokenizer, EOS prefix 1 and all 600 BPB documents. "
                  "The official aggregator verified each run. Scores weight Spanish at 40% and Catalan, "
                  "Galician and Basque at 20% each.", "", "## Training cost", "",
                  f"The model used {final['params_total']:,} total and active parameters and "
                  f"{final['tokens']:,} targets in the original order. Training updates took "
                  f"{final['gpu_hours']:.2f} GPU hours at {final['tokens_per_second']:,.0f} targets/s. "
                  f"Peak PyTorch allocation was {final['peak_mib']/1024:.2f} GiB. "
                  "These timings omit checkpoint I/O, evaluation and prior experiments.", "",
                  f"Estimated compute was {budget['subtotal']:.6g} FLOPs ({budget['fraction']:.2%} of the cap). "
                  "The estimate counts the dense model at 6ND and adds the copy query-key product. "
                  f"Adding ordinary causal attention separately gives {budget['including_ordinary_attention']:.6g} "
                  "FLOPs, which exceeds the cap under that alternative accounting convention. "
                  "The organizers have yet to settle the convention for custom designs.", "",
                  "This is one local run. The results have not been independently reviewed or submitted.", "",
                  "[Configuration](plan.json) · [Training summary](complete.json) · [Per-update log](history.jsonl) · "
                  "[Competition rules](https://github.com/cervanteslabs/parametro-golfo#reglas)"])
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    summary = dict(training=final,weighted_bpb=result,delta_to_reference=delta,
                   evaluations={k:dict(weighted_bpb=r["weighted_bpb"],by_language=r["by_language"],
                                      result=r["result"],sha256=r["sha256"]) for k,r in rows.items()})
    (out/"scores.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmation",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--repo",type=Path,required=True)
    parser.add_argument("--wait",action="store_true",help="Wait for the running confirmation to finish")
    parser.add_argument("--batch",type=int,default=4)
    args = parser.parse_args()
    conf,out = args.confirmation,args.out
    out.mkdir(exist_ok=True,parents=True)
    if args.wait:
        print("Waiting for all nine results in",conf,flush=True)
        while not (conf/"decision.json").is_file():
            if time.time()-(conf/"run.log").stat().st_mtime>3600:
                raise RuntimeError("Confirmation stalled. Check its training log.")
            time.sleep(20)
        time.sleep(10)  # let the confirmation process release its CUDA allocations
    confirmation(conf)
    command = [sys.executable,"-u","-m","experimentos.copia.minigolfo","--confirmation",str(conf),"--out",str(out)]
    if not (out/"resume.pt").exists() and not (out/"complete.json").exists():
        # Force an actual process boundary and reload early, then keep one rolling state.
        subprocess.run(command+["--pause-after","16"],check=True)
    subprocess.run(command,check=True)
    final = read(out/"complete.json")
    rows = {}
    for name in NAMES:
        metadata = out/f"{name}.json"
        if sha(metadata)!=final["checkpoints"][name]:
            raise ValueError(f"Changed metadata for {name}")
        for k,h in read(metadata)["hashes"].items():
            if sha(out/name/k)!=h:
                raise ValueError(f"Changed export for {name}")
        print("Official evaluation",name,flush=True)
        rows[name] = run(args.repo,out/name,out/"evaluation"/name,"cuda",args.batch,False)
        print(name,rows[name]["official"],flush=True)
    report(out,rows)
    print("Verified all five official evaluations",out/"report.md",flush=True)


if __name__=="__main__":
    main()

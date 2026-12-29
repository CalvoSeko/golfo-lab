"""Contrasta el filtro de vocabulario completo con la caché en ventanas de desarrollo."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .adaptive import adaptive_log_probs
from .certify import HERE, sha
from .mechanisms import Rule, probability
from .search import jobs_for
from .panel import ref, sample_documents
from .study import digest, write_json
from .study_report import read


@torch.inference_mode()
def check(checkpoint, out):
    from .modeling_copia import CopiaLM

    plan, choice = read(out / "plan.json"), read(out / "selection.json")
    if choice["plan"] != digest(plan) or sha(out/"dev.npy") != read(out/"dev-cache.json")["sha256"]:
        raise ValueError("Selección o caché incompatible")
    if any(sha(checkpoint/f) != s for f, s in plan["checkpoint"].items()):
        raise ValueError("El checkpoint ha cambiado")
    if any(sha(HERE/f) != s for f, s in plan["sources"].items()):
        raise ValueError("El código de búsqueda ha cambiado")
    docs = sample_documents(*plan["splits"]["dev"])
    if [d.metadata() for d in docs] != plan["panels"]["dev"]:
        raise ValueError("El panel ha cambiado")
    jobs, _, lengths, scored = jobs_for(docs)
    # Conservar exactamente el lote y la forma de la extracción BF16.
    micro = plan["micro"]
    starts = {int(i)//micro*micro for i in
              [0, len(jobs)//2, len(jobs)-1, lengths.argmin(), (lengths-scored).argmax(),
               np.flatnonzero(scored == ref.CTX)[0]]}
    cache = np.load(out / "dev.npy", mmap_mode="r", allow_pickle=False)
    torch.set_float32_matmul_precision("high")
    model = CopiaLM.from_pretrained(checkpoint, local_files_only=True, attn_implementation="sdpa")
    model.eval().requires_grad_(False).cuda()
    rule = Rule(**plan["rules"][choice["rule"]])
    h = 1 / choice["params"]["denominator"]
    results = []
    for start in sorted(starts):
        batch = jobs[start:start+micro]
        ids = torch.ones((len(batch), ref.CTX+1), dtype=torch.long)
        for i, (_, tokens, _) in enumerate(batch):
            ids[i, :len(tokens)] = torch.tensor(tokens)
        ids = ids.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logp = adaptive_log_probs(model, ids[:, :-1], **choice["params"])
        actual = logp.gather(-1, ids[:, 1:, None]).squeeze(-1).cpu().numpy()
        norm = logp.logsumexp(-1).abs().cpu().numpy()
        del logp
        for i, (_, tokens, n) in enumerate(batch):
            end = len(tokens) - 1
            stats = cache[:end, start+i]
            p, q = probability(stats, Rule()), probability(stats, rule)
            w, expected = .5, []
            for a, b in zip(p, q):
                pred = w*a + (1-w)*b
                expected.append(np.log(pred))
                w = h + (1-2*h) * w*a/pred
            diff = np.abs(actual[i, :end] - expected)
            results.append(dict(index=start+i, scored=n, warmup=end-n,
                                max_log_error=float(diff.max()), max_log_z=float(norm[i, :end].max())))
    if not all(r["max_log_error"] < 1e-4 and r["max_log_z"] < 1e-5 for r in results):
        raise ArithmeticError(results)
    report = dict(selected=choice["selected"], adaptive_sha=sha(HERE/"adaptive.py"),
                  max_log_error=max(r["max_log_error"] for r in results),
                  max_log_z=max(r["max_log_z"] for r in results), windows=results)
    write_json(out / "inference-check.json", report)
    print(report["selected"], len(results), report["max_log_error"], report["max_log_z"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    check(**vars(parser.parse_args()))

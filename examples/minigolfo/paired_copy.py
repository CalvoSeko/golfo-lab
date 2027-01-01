"""Run one proposal on CPU with an untrained copy model and invented texts."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from tokenizers import Tokenizer

from experimentos.copia.adaptive import adaptive_log_probs
from experimentos.copia.example import TOKENIZER
from experimentos.copia.modeling_copia import CopiaConfig, CopiaLM
from experimentos.copia.probes import inspect_model
from golfo_lab import (
    LedgerEntry, append_entry, canonical_json, load_ledger, lock_panels,
    persist_immutable, proposal_link, propose_next, verify_scored_rows,
)
from golfo_lab.cli import main as cli


# "web" and "wiki" are illustrative strata. All sentences are invented.
TEXT = {
    "es": ("La casa de {} y la casa de {}.", "El libro de {} y el libro de {}."),
    "ca": ("La casa de {} i la casa de {}.", "El llibre de {} i el llibre de {}."),
    "gl": ("A casa de {} e a casa de {}.", "O libro de {} e o libro de {}."),
    "eu": ("{} etxean eta {} etxean.", "{} liburuan eta {} liburuan."),
}


def documents(tokenizer, names):
    for lang, templates in TEXT.items():
        for source, template in zip(("web", "wiki"), templates):
            for name in names:
                text = template.format(name, name)
                raw = text.encode("utf-8")
                yield SimpleNamespace(
                    lang=lang, source=source, digest=hashlib.sha256(raw).hexdigest(),
                    nbytes=len(raw), tokens=tokenizer.encode(text, add_special_tokens=False).ids,
                )


def score(model, tokens, rule):
    ids = torch.tensor([[1] + tokens])  # EOS precedes each document.
    logp = adaptive_log_probs(model, ids[:, :-1], denominator=512, **rule)
    return -logp.gather(-1, ids[:, 1:, None]).double().sum().item()


@torch.inference_mode()
def run(out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(101)
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    model = CopiaLM(CopiaConfig(
        vocab_size=tokenizer.get_vocab_size(), eos_token_id=1, hidden_size=32,
        num_hidden_layers=1, num_attention_heads=2, intermediate_size=64,
        copy_dim=64, max_position_embeddings=128, rotary_pct=1., tie_word_embeddings=True,
    )).eval()

    dev = list(documents(tokenizer, ["Ana"]))
    probe = dict(split="dev", arm="copy64", **inspect_model(model, dev))
    persist_immutable(out / "probes.json", canonical_json(probe, indent=2))
    plan = propose_next([], [probe])
    persist_immutable(out / "proposal.json", canonical_json(plan, indent=2))
    if plan["status"] == "stop":
        print(plan["reason"])
        return
    print(plan["question"])

    panel = list(documents(tokenizer, ["Juan", "Marta", "Luis", "Sofía"]))
    tokens = {doc.digest: doc.tokens for doc in panel}
    metadata = [dict(lang=d.lang, source=d.source, digest=d.digest, nbytes=d.nbytes) for d in panel]
    lock = lock_panels({"test": metadata}, strata_keys=("lang", "source"), quota=4,
                       prior_excluded=[d.digest for d in dev], out_dir=out / "lock")
    arms = plan["promotion_rule"]["arms"]
    rows = []
    for doc in lock.expected:
        losses = {arm: score(model, tokens[doc["digest"]], plan[arm]) for arm in arms}
        rows.append({**doc, **losses})
    verify_scored_rows(rows, lock.expected, arms=arms, prior_excluded=lock.prior_excluded,
                       group_weights=plan["promotion_rule"]["group_weights"])
    persist_immutable(out / "scores.json", canonical_json({"rows": rows}, indent=2))

    result = out / "decision.json"
    if cli(["stats", str(out / "scores.json"), "--rule", str(out / "proposal.json"),
            "--json-out", str(result), "--report-out", str(out / "report.md")]):
        raise RuntimeError("Could not evaluate the sealed proposal")
    analysis = json.loads(result.read_text(encoding="utf-8"))
    comparison = analysis["comparisons"]["control"]
    ledger = out / "ledger.jsonl"
    decision = "promoted" if analysis["advance"] else "rejected"
    append_entry(ledger, LedgerEntry(
        run_id="cpu-01", question=plan["question"], hypothesis=proposal_link(plan),
        decision=decision, prior_excluded=len(lock.prior_excluded), panel_items=len(rows),
        primary_score=analysis["scores"]["candidate"]["all"]["weighted"],
        reference_score=analysis["scores"]["control"]["all"]["weighted"],
        delta=comparison["delta"]["all"], ci_95=tuple(comparison["interval"]),
        notes="Untrained CPU model, invented texts, seed 101, switching rate 1/512.",
    ))
    next_plan = propose_next(load_ledger(ledger), [probe])
    persist_immutable(out / "next.json", canonical_json(next_plan, indent=2))
    print(f"CPU example on {len(rows)} invented texts, untrained model. Decision: {decision}.")
    print(next_plan.get("question") or next_plan["reason"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for all artifacts")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new --out directory for each run.")
    run(args.out)

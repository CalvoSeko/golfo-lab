"""Offline CPU walkthrough of a two-round Minigolfo autoresearch cycle.

Uses synthetic scores and a dry-run provider to exercise the following steps.
  1. Leak-free stratified panel locking with training-prefix exclusion
  2. AST-closure reproducible bundling with exam firewall (evals/ blocked)
  3. Hardened remote bootstrap generation + dry-run guard heartbeat check
  4. Allowlist archive ingestion + independent weighted BPB recomputation
  5. Paired stratified bootstrap + preregistered promotion gate (reject -> promote)
  6. Append-only experiment ledger with monotonic exclusion validation
"""

from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
import sys
import tarfile
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from golfo_lab import (
    BootstrapSpec,
    DryRunProvider,
    GuardConfig,
    ImportPolicy,
    LedgerEntry,
    PromotionRule,
    append_entry,
    canonical_json,
    persist_immutable,
    proposal_link,
    propose_next,
    check_heartbeat,
    check_ledger,
    collect_bundle,
    evaluate_gate,
    import_archive,
    load_digests,
    load_ledger,
    lock_panels,
    render_bootstrap_script,
    render_gate_report,
    render_ledger_markdown,
    run_guard,
    verify_bundle,
    verify_lock,
    write_bundle,
)
from golfo_lab.guard import write_heartbeat


MINIGOLFO_WEIGHTS = {"es": 0.4, "ca": 0.2, "gl": 0.2, "eu": 0.2}
TOKENIZER_SHA = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"


def _synthetic_minigolfo_pools() -> tuple[dict[str, list[dict]], list[str]]:
    pools: dict[str, list[dict]] = {"a": [], "b": []}
    train_prefix_overlap: list[str] = []
    idx = 0
    for pool_name in ("a", "b"):
        for lang in MINIGOLFO_WEIGHTS:
            for src in ("web", "wiki"):
                for i in range(16):
                    digest = f"{pool_name}-{lang}-{src}-{i:04d}"
                    rec = {
                        "digest": digest,
                        "lang": lang,
                        "source": src,
                        "nbytes": 1200 + ((i * 73) % 400),
                        "tokens": 300 + ((i * 19) % 100),
                        "order": idx,
                    }
                    pools[pool_name].append(rec)
                    if i == 0:
                        train_prefix_overlap.append(digest)
                    idx += 1
    return pools, train_prefix_overlap


def _simulate_remote_archive(
    archive_path: Path,
    expected_meta: list[dict],
    *,
    cand_delta_bpb: float,
    rotated_delta_bpb: float = 0.00005,
) -> None:
    rows = []
    for idx, meta in enumerate(expected_meta):
        nb = meta["nbytes"]
        base_bpb = 1.02 + (0.03 if meta["source"] == "wiki" else 0.0) + 0.001 * (idx % 7)
        jitter = ((idx % 5) - 2) * 0.00003
        rows.append(
            {
                **meta,
                "base_full": base_bpb * nb * math.log(2.0),
                "candidate_full": (base_bpb + cand_delta_bpb + jitter) * nb * math.log(2.0),
                "rotated_full": (base_bpb + rotated_delta_bpb - jitter) * nb * math.log(2.0),
            }
        )

    summary = {"rows": rows}
    for arm in ("base", "candidate", "rotated"):
        by_lang = {}
        weighted = 0.0
        for lang, w in MINIGOLFO_WEIGHTS.items():
            sub = [r for r in rows if r["lang"] == lang]
            score = sum(r[arm + "_full"] for r in sub) / sum(r["nbytes"] for r in sub) / math.log(2.0)
            by_lang[lang] = score
            weighted += w * score
        summary[arm] = {"weighted_bpb": weighted, "by_language": by_lang}

    summary["checks"] = {
        "base": {"causal": 0.0, "norm": 0.0, "batch": 0.0},
        "candidate": {"causal": 1e-6, "norm": 1e-7, "batch": 1e-7, "changed": abs(cand_delta_bpb)},
        "rotated": {"causal": 1e-6, "norm": 1e-7, "batch": 1e-7, "changed": abs(rotated_delta_bpb)},
    }

    with tarfile.open(archive_path, "w") as tf:
        for name, obj in (
            ("scores.json", summary),
            ("environment.json", {"mode": "offline-demo", "tokenizer_sha256": TOKENIZER_SHA}),
        ):
            blob = (json.dumps(obj, indent=2) + "\n").encode("utf-8")
            ti = tarfile.TarInfo(name)
            ti.size = len(blob)
            tf.addfile(ti, io.BytesIO(blob))


def run_demo(work_dir: Path) -> dict:
    pools, train_overlap = _synthetic_minigolfo_pools()
    ledger_path = work_dir / "ledger.jsonl"
    if ledger_path.exists():
        raise ValueError("This demo already has a ledger. Choose a new --out directory.")

    rule_cfg = json.loads((Path(__file__).with_name("promotion_rule.json")).read_text(encoding="utf-8"))
    rule = PromotionRule(
        primary_arm=rule_cfg["primary_arm"],
        references=rule_cfg["references"],
        lower_is_better=rule_cfg["lower_is_better"],
        require_ci_excludes_zero=rule_cfg["require_ci_excludes_zero"],
        required_all_slices=tuple(rule_cfg["required_all_slices"]),
        primary_reference=rule_cfg["primary_reference"],
        primary_min_groups_improved=rule_cfg["primary_min_groups_improved"],
        primary_no_regression_slices=tuple(rule_cfg["primary_no_regression_slices"]),
        draws=rule_cfg["draws"],
        seed=rule_cfg["seed"],
    )

    # The probes, effect sizes and costs are synthetic. No real evaluation data is used.
    probes = {"split": "dev", "by_distance": {"novel": {"count": 90, "bits_saved": -.15},
                                             "1-8": {"count": 20, "bits_saved": 1.5}}}
    persist_immutable(work_dir / "probes.json", canonical_json(probes, indent=2))
    rounds = [("round-01-weak", -0.00018, 0.08), ("round-02-branch", -0.00120, 0.11)]

    prior_files: list[Path] = []
    outcomes = {}

    for run_id, delta_bpb, cost_usd in rounds:
        rdir = work_dir / run_id
        plan = propose_next(load_ledger(ledger_path), [probes], promotion_rule=rule_cfg)
        persist_immutable(rdir / "proposal.json", canonical_json(plan, indent=2))
        prior = load_digests(prior_files) if prior_files else set()

        # 1. Lock strictly unseen stratified panels (4 items/cell x 8 cells x 2 pools = 64 items)
        lock = lock_panels(
            pools,
            strata_keys=("lang", "source"),
            quota=4,
            prior_excluded=prior,
            train_digests=train_overlap,
            order_key="order",
            strata_order={"lang": list(MINIGOLFO_WEIGHTS), "source": ["web", "wiki"]},
            out_dir=rdir / "lock",
        )
        verify_lock(
            rdir / "lock/expected.json",
            rdir / "lock/excluded.json",
            strata_keys=("lang", "source"),
            expected_count=64,
            expected_prior_count=len(prior),
        )

        # 2. Generate hardened bootstrap + pack AST-closed code bundle with exam firewall
        run_sh = render_bootstrap_script(
            BootstrapSpec(
                command="python -B -m experimentos.copia.example",
                out_dir=f"resultados/{run_id}",
                guard_max_bytes=8_000_000_000,
                require_bf16_gpu=False,
            )
        )
        bundle_files = collect_bundle(
            REPO_ROOT,
            entry_modules=("example",),
            package_prefix="experimentos.copia",
            extra_files={
                "tokenizer/spanislm-16k-baseline/tokenizer.json": "tokenizer/spanislm-16k-baseline/tokenizer.json",
                "proposal.json": rdir / "proposal.json",
                "expected.json": rdir / "lock/expected.json",
                "excluded.json": rdir / "lock/excluded.json",
            },
            inline_files={"run.sh": run_sh.encode("utf-8")},
            pinned_hashes={"tokenizer/spanislm-16k-baseline/tokenizer.json": TOKENIZER_SHA},
            forbidden_prefixes=("evals/",),
        )
        bundle_info = write_bundle(rdir / "bundle", bundle_files)
        verify_bundle(
            rdir / "bundle/input.tar.gz",
            expected_sha256=bundle_info["archive_sha256"],
            forbidden_prefixes=("evals/",),
        )

        # 3. Verify dry-run guard + heartbeat reserve check
        hb_path = rdir / "guard.status"
        now = int(time.time())
        write_heartbeat(hb_path, now, now + 2400, 50_000_000)
        check_heartbeat(hb_path, max_age_seconds=110, max_bytes=8_000_000_000, min_remaining_seconds=300, now=now + 5)
        run_guard(GuardConfig(instance_id=101, deadline_epoch=None, status_path=hb_path), DryRunProvider(), destroy_now=True, log=lambda _: None)

        # 4. Simulate remote output tar -> allowlist import + independent BPB recomputation
        raw_tar = rdir / "complete.tar"
        _simulate_remote_archive(raw_tar, lock.expected, cand_delta_bpb=delta_bpb)
        imported = import_archive(
            raw_tar,
            rdir / "measured",
            ImportPolicy(allowed_files=frozenset({"scores.json", "environment.json"})),
            scores_file="scores.json",
            expected_metadata_path=rdir / "lock/expected.json",
            excluded_path=rdir / "lock/excluded.json",
            arms=("base", "candidate", "rotated"),
            group_weights=MINIGOLFO_WEIGHTS,
            arm_column_suffix="_full",
            check_probes=True,
        )

        # 5. Evaluate preregistered promotion gate + write Markdown report
        scores_data = json.loads((rdir / "measured/scores.json").read_text(encoding="utf-8"))
        rows = scores_data["rows"]
        slices = {
            "panel:a": [i for i, r in enumerate(rows) if r["panel"] == "a"],
            "panel:b": [i for i, r in enumerate(rows) if r["panel"] == "b"],
            "source:web": [i for i, r in enumerate(rows) if r["source"] == "web"],
            "source:wiki": [i for i, r in enumerate(rows) if r["source"] == "wiki"],
        }
        analysis = evaluate_gate(
            rows,
            rule,
            arms=("base", "candidate", "rotated"),
            # Match the group summation order in the canonical proposal JSON.
            group_weights=dict(sorted(rule_cfg["group_weights"].items())),
            strata_keys=tuple(rule_cfg["strata_keys"]),
            arm_column_suffix="_full",
            slices=slices,
        )
        persist_immutable(rdir / "decision.json", canonical_json(analysis, indent=2))
        report_md = render_gate_report(
            analysis,
            title=f"{run_id}: {rule_cfg['title']}",
            metric_label=rule_cfg["metric_label"],
            arm_labels=rule_cfg["arm_labels"],
            group_labels=rule_cfg["group_labels"],
        )
        (rdir / "report.md").write_text(report_md, encoding="utf-8")

        # 6. Record round in append-only ledger and carry exclusions forward
        base_comp = analysis["comparisons"]["base"]
        append_entry(
            ledger_path,
            LedgerEntry(
                run_id=run_id,
                question=plan["question"],
                hypothesis=proposal_link(plan),
                decision="promoted" if analysis["advance"] else "rejected",
                bundle_sha256=bundle_info["archive_sha256"],
                result_sha256=imported["archive_sha256"],
                prior_excluded=len(prior),
                panel_items=len(lock.expected),
                primary_score=analysis["scores"]["candidate"]["all"]["weighted"],
                reference_score=analysis["scores"]["base"]["all"]["weighted"],
                delta=base_comp["delta"]["all"],
                ci_95=tuple(base_comp["interval"]),
                cost_usd=cost_usd,
            ),
        )
        prior_files = [rdir / "lock/excluded.json", rdir / "lock/expected.json"]
        outcomes[run_id] = {
            "advance": analysis["advance"],
            "delta_vs_base": base_comp["delta"]["all"],
            "bundle_files": bundle_info["file_count"],
        }

    entries = load_ledger(ledger_path)
    summary = check_ledger(entries)
    ledger_md = render_ledger_markdown(entries, title="Minigolfo Offline Demo Ledger")
    (work_dir / "ledger.md").write_text(ledger_md, encoding="utf-8")
    next_plan = propose_next(entries, [probes], promotion_rule=rule_cfg)
    persist_immutable(work_dir / "next.json", canonical_json(next_plan, indent=2))
    return {"outcomes": outcomes, "ledger_summary": summary, "ledger_markdown": ledger_md,
            "next": next_plan}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None, help="Directory for demo artifacts (default: temporary dir)")
    args = parser.parse_args()

    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        res = run_demo(args.out)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            res = run_demo(Path(tmp))

    assert res["outcomes"]["round-01-weak"]["advance"] is False
    assert res["outcomes"]["round-02-branch"]["advance"] is True
    assert res["ledger_summary"]["cumulative_excluded_items"] == 128
    assert res["next"]["parent_run"] == "round-02-branch"
    assert res["next"]["control"]["unmatched"] == .8
    print("Synthetic scores and costs. No GPU was used.")
    print(res["ledger_markdown"])
    print(res["next"]["question"])
    print("Minigolfo two-round offline demo passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

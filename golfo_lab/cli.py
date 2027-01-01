"""Unified CLI for the Golfo Lab autoresearch and experimentation harness."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

from .certify import certify_lean
from .guard import GuardError, check_heartbeat, main as guard_main
from .hashutil import canonical_json, persist_immutable, write_json_atomic
from .hypotheses import proposal_link, propose_next
from .ledger import LedgerEntry, append_entry, check_ledger, load_ledger, render_ledger_markdown
from .lock import load_digests, load_records, lock_panels, verify_lock
from .pack import collect_bundle, load_pack_config, verify_bundle, write_bundle
from .remote import BootstrapSpec, render_bootstrap_script
from .stats import PromotionRule, evaluate_gate, render_gate_report
from .verify import ImportPolicy, import_archive


_PRIVACY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("windows_user_path", re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._-]+\\")),
    ("wsl_user_path", re.compile(r"/mnt/[a-z]/Users/[A-Za-z0-9._-]+/")),
    ("macos_user_path", re.compile(r"/Users/[A-Za-z0-9._-]+/")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{16,}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|github_pat)_[A-Za-z0-9_]{16,}\b")),
    ("api_key_assignment", re.compile(r"(?:CONTAINER_API_KEY|HF_TOKEN|OPENAI_API_KEY)\s*=\s*['\"]?[A-Za-z0-9_\-]{12,}")),
)


def _cmd_lock(args: argparse.Namespace) -> int:
    pools = {}
    for spec in args.pool:
        if "=" not in spec:
            raise SystemExit(f"--pool must be NAME=PATH, got {spec!r}")
        name, path_str = spec.split("=", 1)
        pools[name] = load_records(Path(path_str))
    prior = load_digests([Path(p) for p in args.exclude]) if args.exclude else set()
    train = load_digests([Path(p) for p in args.train_digests]) if args.train_digests else set()
    strata_order = json.loads(args.strata_order) if args.strata_order else None
    result = lock_panels(
        pools,
        strata_keys=args.strata,
        quota=args.quota,
        prior_excluded=prior,
        train_digests=train,
        expected_prior_count=args.expect_prior,
        order_key=args.order_key,
        strata_order=strata_order,
        out_dir=args.out,
        immutable=not args.allow_overwrite,
    )
    print(
        json.dumps(
            {
                "expected_count": len(result.expected),
                "prior_excluded": len(result.prior_excluded),
                "dropped_from_training": result.dropped_from_training,
                "panel_counts": result.panel_counts,
                "expected_sha256": result.expected_sha256,
                "excluded_sha256": result.excluded_sha256,
            },
            indent=2,
        )
    )
    return 0


def _cmd_lock_verify(args: argparse.Namespace) -> int:
    summary = verify_lock(
        args.expected,
        args.excluded,
        strata_keys=args.strata or None,
        expected_count=args.expect_count,
        expected_prior_count=args.expect_prior,
    )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_pack(args: argparse.Namespace) -> int:
    cfg = load_pack_config(args.config)
    config_dir = args.config.resolve().parent
    root = Path(cfg.get("root", ".")).expanduser()
    if not root.is_absolute():
        root = (config_dir / root).resolve()
    extra = {k: Path(v) for k, v in cfg.get("extra_files", {}).items()}
    files = collect_bundle(
        root,
        entry_modules=cfg.get("entry_modules", ()),
        package_prefix=cfg.get("package_prefix"),
        extra_files=extra,
        pinned_hashes=cfg.get("pinned_hashes"),
        forbidden_prefixes=tuple(cfg.get("forbidden_prefixes", ("evals/",))),
        max_file_bytes=int(cfg.get("max_file_bytes", 2_000_000)),
        check_syntax=bool(cfg.get("check_syntax", True)),
    )
    summary = write_bundle(
        args.out,
        files,
        executable_names=tuple(cfg.get("executable_names", ("run.sh",))),
        immutable=not args.allow_overwrite,
    )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_pack_verify(args: argparse.Namespace) -> int:
    summary = verify_bundle(
        args.bundle,
        expected_sha256=args.sha256,
        forbidden_prefixes=tuple(args.forbid),
        check_syntax=not args.skip_syntax,
    )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_bootstrap(args: argparse.Namespace) -> int:
    spec = BootstrapSpec(
        command=args.command,
        out_dir=args.out_dir,
        guard_max_age_seconds=args.guard_max_age,
        guard_max_bytes=args.guard_max_bytes,
        guard_min_remaining_seconds=args.guard_reserve,
        timeout_reserve_seconds=args.timeout_reserve,
        dependencies=tuple(args.dep),
        pre_checks=tuple(args.pre_check),
        post_checks=tuple(args.post_check),
        require_bf16_gpu=not args.allow_cpu,
    )
    script = render_bootstrap_script(spec)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(script.encode("utf-8"))
    else:
        sys.stdout.write(script)
    return 0


def _cmd_guard_check(args: argparse.Namespace) -> int:
    try:
        status = check_heartbeat(
            args.status_file,
            max_age_seconds=args.max_age,
            max_bytes=args.max_bytes,
            min_remaining_seconds=args.min_remaining,
        )
    except GuardError as exc:
        raise SystemExit(str(exc)) from exc
    print(
        json.dumps(
            {
                "updated_epoch": status.updated_epoch,
                "deadline_epoch": status.deadline_epoch,
                "transfer_bytes": status.transfer_bytes,
                "age_seconds": round(status.age_seconds, 2),
                "remaining_seconds": round(status.remaining_seconds, 2),
            },
            indent=2,
        )
    )
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    policy = ImportPolicy(
        allowed_files=frozenset(args.allow),
        allowed_patterns=tuple(args.allow_pattern),
        max_archive_bytes=args.max_archive_bytes,
        max_member_bytes=args.max_member_bytes,
        append_only_files=frozenset(args.append_only),
        strip_prefix=args.strip_prefix,
    )
    weights = json.loads(args.group_weights) if args.group_weights else None
    summary = import_archive(
        args.archive,
        args.dest,
        policy,
        expected_sha256=args.sha256,
        scores_file=args.scores_file,
        expected_metadata_path=args.expected,
        excluded_path=args.excluded,
        arms=args.arm,
        group_weights=weights,
        arm_column_suffix=args.suffix,
        scale=1.0 / math.log(2.0) if args.bits else 1.0,
        check_probes=args.check_probes,
    )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    payload = json.loads(args.scores.read_text(encoding="utf-8"))
    rows = payload["rows"] if isinstance(payload, dict) else payload
    cfg = json.loads(args.rule.read_text(encoding="utf-8"))
    if "proposal_sha256" in cfg or "schema" in cfg and cfg.get("status") == "stop":
        proposal_link(cfg)
        cfg = cfg["promotion_rule"]
    rule = PromotionRule(
        primary_arm=cfg["primary_arm"],
        references=cfg["references"],
        lower_is_better=bool(cfg.get("lower_is_better", True)),
        require_ci_excludes_zero=bool(cfg.get("require_ci_excludes_zero", True)),
        required_all_slices=tuple(cfg.get("required_all_slices", ())),
        primary_reference=cfg.get("primary_reference"),
        primary_min_groups_improved=cfg.get("primary_min_groups_improved"),
        primary_no_regression_slices=tuple(cfg.get("primary_no_regression_slices", ())),
        alpha=float(cfg.get("alpha", 0.05)),
        draws=int(cfg.get("draws", 10_000)),
        seed=int(cfg.get("seed", 101)),
    )
    slices: dict[str, list[int]] = {}
    for slice_field in cfg.get("slice_by_field", ()):
        values = sorted({r[slice_field] for r in rows if slice_field in r})
        for val in values:
            slices[f"{slice_field}:{val}"] = [i for i, r in enumerate(rows) if r.get(slice_field) == val]

    analysis = evaluate_gate(
        rows,
        rule,
        arms=cfg["arms"],
        group_weights=cfg["group_weights"],
        group_key=cfg.get("group_key", "lang"),
        strata_keys=tuple(cfg.get("strata_keys", ("source",))),
        denominator_key=cfg.get("denominator_key", "nbytes"),
        arm_column_suffix=cfg.get("arm_column_suffix", ""),
        scale=float(cfg.get("scale", 1.0 / math.log(2.0))),
        slices=slices,
    )
    if args.json_out:
        write_json_atomic(args.json_out, analysis)
    report = render_gate_report(
        analysis,
        title=cfg.get("title", "Paired Experiment Report"),
        metric_label=cfg.get("metric_label", "Weighted BPB"),
        arm_labels=cfg.get("arm_labels"),
        group_labels=cfg.get("group_labels"),
    )
    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(report, encoding="utf-8")
    else:
        sys.stdout.write(report)
    return 0


def _cmd_propose(args: argparse.Namespace) -> int:
    if not args.ledger.is_file():
        raise ValueError("Expected an existing ledger. Use an empty JSONL file for a new campaign.")
    probes = [json.loads(p.read_text(encoding="utf-8")) for p in args.probes]
    rule = None
    if args.rule is not None:
        rule = json.loads(args.rule.read_text(encoding="utf-8"))
        if not isinstance(rule, dict) or not all(rule.get(k) for k in (
            "primary_arm", "references", "arms", "group_weights"
        )):
            raise ValueError("Expected a stats rule with a primary arm, references, arms and group weights")
    result = propose_next(load_ledger(args.ledger), probes, model=args.model, promotion_rule=rule)
    data = canonical_json(result, indent=2)
    if args.out:
        persist_immutable(args.out, data)
    print(data.decode("utf-8"), end="")
    return 0


def _cmd_ledger(args: argparse.Namespace) -> int:
    if args.ledger_cmd == "record":
        link = None
        if args.proposal:
            plan = json.loads(args.proposal.read_text(encoding="utf-8"))
            link = proposal_link(plan)
            args.question = plan["question"]
        ci = tuple(args.ci) if args.ci else None
        entry = LedgerEntry(
            run_id=args.run_id,
            question=args.question,
            hypothesis=link,
            decision=args.decision,
            protocol_path=args.protocol,
            bundle_sha256=args.bundle_sha256,
            result_sha256=args.result_sha256,
            prior_excluded=args.prior_excluded,
            panel_items=args.panel_items,
            metric_name=args.metric_name,
            primary_score=args.primary_score,
            reference_score=args.reference_score,
            delta=args.delta,
            ci_95=ci,
            added_training_flops=args.flops,
            cost_usd=args.cost_usd,
            notes=args.notes,
        )
        saved = append_entry(args.file, entry)
        print(json.dumps(saved, indent=2))
        return 0
    entries = load_ledger(args.file)
    if args.ledger_cmd == "check":
        print(json.dumps(check_ledger(entries), indent=2))
        return 0
    if args.ledger_cmd == "render":
        md = render_ledger_markdown(entries, title=args.title)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(md, encoding="utf-8")
        else:
            sys.stdout.write(md)
        return 0
    raise SystemExit(f"Unknown ledger subcommand: {args.ledger_cmd}")


def _cmd_certify(args: argparse.Namespace) -> int:
    res = certify_lean(
        args.entry,
        support_files=args.support,
        theorems=args.theorem,
        out_dir=args.out_dir,
        accept_prefix=args.accept_prefix,
        lean_binary=args.lean_bin,
    )
    print(json.dumps(res, indent=2))
    return 0


def scan_privacy_findings(
    root: Path,
    *,
    extensions: tuple[str, ...] = (".py", ".md", ".sh", ".ps1", ".json", ".yaml", ".yml", ".toml", ".txt"),
    ignore_dirs: frozenset[str] = frozenset({".git", ".venv", "__pycache__", "resultados", "datos", ".pytest_cache"}),
) -> list[dict[str, Any]]:
    """Scan text files under ``root`` for personal paths or leaked credentials."""
    findings: list[dict[str, Any]] = []
    base = Path(root).resolve()
    for path in sorted(base.rglob("*")):
        if any(part in ignore_dirs for part in path.relative_to(base).parts):
            continue
        if not path.is_file() or path.suffix not in extensions:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            for label, pattern in _PRIVACY_PATTERNS:
                if pattern.search(line):
                    findings.append(
                        {
                            "file": path.relative_to(base).as_posix(),
                            "line": lineno,
                            "kind": label,
                        }
                    )
    return findings


def _cmd_doctor(args: argparse.Namespace) -> int:
    findings = scan_privacy_findings(args.path)
    out = {
        "root": str(args.path.resolve()),
        "python": sys.version.split()[0],
        "privacy_findings": findings,
        "ok": len(findings) == 0,
    }
    print(json.dumps(out, indent=2))
    return 0 if out["ok"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="golfo-lab",
        description="Reproducible autoresearch and ML experimentation harness.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_lock = sub.add_parser("lock", help="Lock deterministic, leak-free stratified evaluation panels.")
    p_lock.add_argument("--pool", action="append", required=True, help="Pool spec NAME=PATH (JSON/JSONL)")
    p_lock.add_argument("--strata", nargs="+", required=True, help="Stratum metadata field names")
    p_lock.add_argument("--quota", type=int, required=True, help="Items per stratum per pool")
    p_lock.add_argument("--exclude", action="append", default=[], help="Prior excluded.json or expected.json")
    p_lock.add_argument("--train-digests", action="append", default=[], help="Training digest JSON files to exclude")
    p_lock.add_argument("--expect-prior", type=int, default=None)
    p_lock.add_argument("--order-key", default=None)
    p_lock.add_argument("--strata-order", default=None, help="JSON dict mapping stratum key to ordered values")
    p_lock.add_argument("--out", type=Path, required=True)
    p_lock.add_argument("--allow-overwrite", action="store_true")
    p_lock.set_defaults(func=_cmd_lock)

    p_lv = sub.add_parser("lock-verify", help="Verify an existing expected.json and excluded.json pair.")
    p_lv.add_argument("expected", type=Path)
    p_lv.add_argument("excluded", type=Path)
    p_lv.add_argument("--strata", nargs="*", default=[])
    p_lv.add_argument("--expect-count", type=int, default=None)
    p_lv.add_argument("--expect-prior", type=int, default=None)
    p_lv.set_defaults(func=_cmd_lock_verify)

    p_pack = sub.add_parser("pack", help="Pack a deterministic, exam-firewalled code bundle from JSON config.")
    p_pack.add_argument("--config", type=Path, required=True)
    p_pack.add_argument("--out", type=Path, required=True)
    p_pack.add_argument("--allow-overwrite", action="store_true")
    p_pack.set_defaults(func=_cmd_pack)

    p_pv = sub.add_parser("pack-verify", help="Verify a bundle archive's SHA-256, manifest, and syntax.")
    p_pv.add_argument("bundle", type=Path)
    p_pv.add_argument("--sha256", default=None)
    p_pv.add_argument("--forbid", action="append", default=[])
    p_pv.add_argument("--skip-syntax", action="store_true")
    p_pv.set_defaults(func=_cmd_pack_verify)

    p_boot = sub.add_parser("bootstrap", help="Generate a hardened remote bash runner wired to guard.status.")
    p_boot.add_argument("--command", required=True)
    p_boot.add_argument("--out-dir", default="resultados/run")
    p_boot.add_argument("--guard-max-age", type=int, default=110)
    p_boot.add_argument("--guard-max-bytes", type=int, default=9_500_000_000)
    p_boot.add_argument("--guard-reserve", type=int, default=300)
    p_boot.add_argument("--timeout-reserve", type=int, default=300)
    p_boot.add_argument("--dep", action="append", default=[])
    p_boot.add_argument("--pre-check", action="append", default=[])
    p_boot.add_argument("--post-check", action="append", default=[])
    p_boot.add_argument("--allow-cpu", action="store_true")
    p_boot.add_argument("--output", type=Path, default=None)
    p_boot.set_defaults(func=_cmd_bootstrap)

    sub.add_parser("guard", help="Run the ephemeral GPU time/transfer self-destruct watchdog (pass --help for options).")

    p_gc = sub.add_parser("guard-check", help="Validate a guard.status heartbeat file.")
    p_gc.add_argument("status_file", type=Path)
    p_gc.add_argument("--max-age", type=float, default=110.0)
    p_gc.add_argument("--max-bytes", type=int, default=None)
    p_gc.add_argument("--min-remaining", type=float, default=600.0)
    p_gc.set_defaults(func=_cmd_guard_check)

    p_ver = sub.add_parser("verify", help="Verify and transactionally import an untrusted remote archive.")
    p_ver.add_argument("archive", type=Path)
    p_ver.add_argument("--dest", type=Path, required=True)
    p_ver.add_argument("--allow", action="append", default=[])
    p_ver.add_argument("--allow-pattern", action="append", default=[])
    p_ver.add_argument("--append-only", action="append", default=[])
    p_ver.add_argument("--strip-prefix", default="")
    p_ver.add_argument("--sha256", default=None)
    p_ver.add_argument("--max-archive-bytes", type=int, default=10_000_000)
    p_ver.add_argument("--max-member-bytes", type=int, default=3_500_000)
    p_ver.add_argument("--scores-file", default=None)
    p_ver.add_argument("--expected", type=Path, default=None)
    p_ver.add_argument("--excluded", type=Path, default=None)
    p_ver.add_argument("--arm", action="append", default=[])
    p_ver.add_argument("--group-weights", default=None, help="JSON dict of group weights")
    p_ver.add_argument("--suffix", default="")
    p_ver.add_argument("--bits", action="store_true", help="Scale ratios by 1/ln(2) (bits per byte)")
    p_ver.add_argument("--check-probes", action="store_true")
    p_ver.set_defaults(func=_cmd_verify)

    p_stats = sub.add_parser("stats", help="Run paired stratified bootstrap and preregistered promotion gate.")
    p_stats.add_argument("scores", type=Path)
    p_stats.add_argument("--rule", type=Path, required=True, help="JSON promotion rule config")
    p_stats.add_argument("--json-out", type=Path, default=None)
    p_stats.add_argument("--report-out", type=Path, default=None)
    p_stats.set_defaults(func=_cmd_stats)

    p_next = sub.add_parser("propose", help="Propose one copy64 experiment from development probes and history.")
    p_next.add_argument("ledger", type=Path, help="Campaign ledger JSONL")
    p_next.add_argument("--probes", type=Path, nargs="+", required=True, help="Development metrics JSON files")
    p_next.add_argument("--model", help="Optional local Ollama model to choose among supported changes")
    p_next.add_argument("--rule", type=Path, help="Seal this stats rule instead of the two-arm copy64 default")
    p_next.add_argument("--out", type=Path, help="Seal the proposal in a JSON file")
    p_next.set_defaults(func=_cmd_propose)

    p_led = sub.add_parser("ledger", help="Manage the append-only experiment ledger.")
    led_sub = p_led.add_subparsers(dest="ledger_cmd", required=True)
    p_lr = led_sub.add_parser("record", help="Append a validated run record.")
    p_lr.add_argument("file", type=Path)
    p_lr.add_argument("--run-id", required=True)
    source = p_lr.add_mutually_exclusive_group(required=True)
    source.add_argument("--question")
    source.add_argument("--proposal", type=Path, help="Use the question and rule from a sealed proposal")
    p_lr.add_argument("--decision", required=True)
    p_lr.add_argument("--protocol", default=None)
    p_lr.add_argument("--bundle-sha256", default=None)
    p_lr.add_argument("--result-sha256", default=None)
    p_lr.add_argument("--prior-excluded", type=int, default=0)
    p_lr.add_argument("--panel-items", type=int, default=0)
    p_lr.add_argument("--metric-name", default="weighted_bpb")
    p_lr.add_argument("--primary-score", type=float, default=None)
    p_lr.add_argument("--reference-score", type=float, default=None)
    p_lr.add_argument("--delta", type=float, default=None)
    p_lr.add_argument("--ci", type=float, nargs=2, default=None)
    p_lr.add_argument("--flops", type=float, default=0.0)
    p_lr.add_argument("--cost-usd", type=float, default=None)
    p_lr.add_argument("--notes", default="")
    p_lr.set_defaults(func=_cmd_ledger)

    p_lc = led_sub.add_parser("check", help="Validate ledger integrity and summarize totals.")
    p_lc.add_argument("file", type=Path)
    p_lc.set_defaults(func=_cmd_ledger)

    p_lm = led_sub.add_parser("render", help="Render the JSONL ledger to Markdown.")
    p_lm.add_argument("file", type=Path)
    p_lm.add_argument("--title", default="Experiment Ledger")
    p_lm.add_argument("--out", type=Path, default=None)
    p_lm.set_defaults(func=_cmd_ledger)

    p_cert = sub.add_parser("certify", help="Run a Lean 4 proof gate and verify axioms.")
    p_cert.add_argument("entry", type=Path)
    p_cert.add_argument("--support", type=Path, action="append", default=[])
    p_cert.add_argument("--theorem", action="append", required=True)
    p_cert.add_argument("--out-dir", type=Path, default=None)
    p_cert.add_argument("--accept-prefix", default="ACCEPT ")
    p_cert.add_argument("--lean-bin", default="lean")
    p_cert.set_defaults(func=_cmd_certify)

    p_doc = sub.add_parser("doctor", help="Scan repository for accidental personal paths or secrets.")
    p_doc.add_argument("path", type=Path, nargs="?", default=Path("."))
    p_doc.set_defaults(func=_cmd_doctor)

    return parser


def main(argv: list[str] | None = None) -> int:
    raw = sys.argv[1:] if argv is None else argv
    if raw and raw[0] == "guard":
        return guard_main(raw[1:])
    parser = build_parser()
    args = parser.parse_args(raw)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

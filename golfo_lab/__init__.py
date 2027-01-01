"""Golfo Lab: reproducible autoresearch and experimentation harness."""

from .certify import STANDARD_AXIOMS, certify_lean, parse_certified_output
from .guard import (
    DryRunProvider,
    GuardConfig,
    GuardError,
    HeartbeatStatus,
    VastProvider,
    check_heartbeat,
    run_guard,
)
from .hashutil import (
    canonical_digest,
    canonical_json,
    format_manifest,
    parse_manifest,
    persist_immutable,
    sha256_bytes,
    sha256_file,
    write_json_atomic,
)
from .hypotheses import proposal_link, propose_next
from .ledger import (
    VALID_DECISIONS,
    LedgerEntry,
    append_entry,
    check_ledger,
    load_ledger,
    render_ledger_markdown,
)
from .lock import LockResult, load_digests, load_records, lock_panels, systematic_stratified_sample, verify_lock
from .pack import collect_bundle, find_local_dependencies, pack_bundle, verify_bundle, write_bundle
from .remote import BootstrapSpec, render_bootstrap_script
from .stats import PromotionRule, evaluate_gate, paired_stratified_bootstrap, render_gate_report, weighted_ratio_score
from .verify import ImportPolicy, commit_verified_files, import_archive, read_verified_archive, verify_probe_checks, verify_scored_rows

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "BootstrapSpec",
    "DryRunProvider",
    "GuardConfig",
    "GuardError",
    "HeartbeatStatus",
    "ImportPolicy",
    "LedgerEntry",
    "LockResult",
    "PromotionRule",
    "STANDARD_AXIOMS",
    "VALID_DECISIONS",
    "VastProvider",
    "append_entry",
    "canonical_digest",
    "canonical_json",
    "certify_lean",
    "check_heartbeat",
    "check_ledger",
    "collect_bundle",
    "commit_verified_files",
    "evaluate_gate",
    "find_local_dependencies",
    "format_manifest",
    "import_archive",
    "load_digests",
    "load_ledger",
    "load_records",
    "lock_panels",
    "pack_bundle",
    "paired_stratified_bootstrap",
    "parse_certified_output",
    "parse_manifest",
    "persist_immutable",
    "proposal_link",
    "propose_next",
    "read_verified_archive",
    "render_bootstrap_script",
    "render_gate_report",
    "render_ledger_markdown",
    "run_guard",
    "sha256_bytes",
    "sha256_file",
    "systematic_stratified_sample",
    "verify_bundle",
    "verify_lock",
    "verify_probe_checks",
    "verify_scored_rows",
    "weighted_ratio_score",
    "write_bundle",
    "write_json_atomic",
]

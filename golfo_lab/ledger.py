"""Append-only structured experiment ledger with integrity checks and Markdown export."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Sequence


VALID_DECISIONS = frozenset({"promoted", "rejected", "diagnostic", "aborted", "pending"})


@dataclass(frozen=True)
class LedgerEntry:
    """One auditable round in an autonomous or human-in-the-loop research campaign."""

    run_id: str
    question: str
    decision: str
    timestamp_utc: str = ""
    protocol_path: str | None = None
    bundle_sha256: str | None = None
    result_sha256: str | None = None
    prior_excluded: int = 0
    panel_items: int = 0
    metric_name: str = "weighted_bpb"
    primary_score: float | None = None
    reference_score: float | None = None
    delta: float | None = None
    ci_95: tuple[float, float] | None = None
    added_training_flops: float = 0.0
    cost_usd: float | None = None
    notes: str = ""
    hypothesis: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        if self.hypothesis is None:
            del raw["hypothesis"]
        if not raw["timestamp_utc"]:
            raw["timestamp_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if raw["ci_95"] is not None:
            raw["ci_95"] = list(raw["ci_95"])
        return raw


def _validate_sha256(value: str | None, field_name: str) -> None:
    if value is None:
        return
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"Invalid SHA-256 in field {field_name!r}: {value!r}")


def validate_entry(entry: dict[str, Any]) -> None:
    """Validate schema, finiteness, and digest formatting of a single ledger record."""
    if not isinstance(entry.get("run_id"), str) or not entry["run_id"].strip():
        raise ValueError("Ledger entry requires a non-empty string run_id")
    if not isinstance(entry.get("question"), str) or not entry["question"].strip():
        raise ValueError(f"Ledger entry {entry['run_id']!r} requires a non-empty question")
    if entry.get("decision") not in VALID_DECISIONS:
        raise ValueError(
            f"Invalid decision {entry.get('decision')!r} in {entry['run_id']!r}; "
            f"expected one of {sorted(VALID_DECISIONS)}"
        )
    link = entry.get("hypothesis")
    if link is not None:
        if (not isinstance(link, dict) or not isinstance(link.get("schema"), str)
                or not isinstance(link.get("candidate"), dict) or not link.get("proposal_sha256")):
            raise ValueError("Invalid hypothesis link")
        _validate_sha256(link["proposal_sha256"], "proposal_sha256")
    _validate_sha256(entry.get("bundle_sha256"), "bundle_sha256")
    _validate_sha256(entry.get("result_sha256"), "result_sha256")
    for int_field in ("prior_excluded", "panel_items"):
        val = entry.get(int_field, 0)
        if not isinstance(val, int) or val < 0:
            raise ValueError(f"{int_field} must be a non-negative integer in {entry['run_id']!r}")
    for float_field in ("primary_score", "reference_score", "delta", "added_training_flops", "cost_usd"):
        val = entry.get(float_field)
        if val is not None and (not isinstance(val, (int, float)) or not math.isfinite(val)):
            raise ValueError(f"{float_field} must be finite in {entry['run_id']!r}")
    ci = entry.get("ci_95")
    if ci is not None:
        if not isinstance(ci, list) or len(ci) != 2 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in ci):
            raise ValueError(f"ci_95 must be a 2-element finite list in {entry['run_id']!r}")
        if ci[0] > ci[1]:
            raise ValueError(f"ci_95 lower bound exceeds upper bound in {entry['run_id']!r}")


def load_ledger(path: Path) -> list[dict[str, Any]]:
    """Read all entries from a JSONL ledger file."""
    target = Path(path)
    if not target.exists():
        return []
    entries: list[dict[str, Any]] = []
    for lineno, line in enumerate(target.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError(f"Ledger line {lineno} is not a JSON object")
        validate_entry(item)
        entries.append(item)
    return entries


def check_ledger(entries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Check unique run IDs, monotonic exclusion counts, and aggregate statistics."""
    seen_ids: set[str] = set()
    min_next_excluded = 0
    total_cost = 0.0
    total_flops = 0.0
    by_decision: dict[str, int] = {}

    for entry in entries:
        validate_entry(entry)
        rid = entry["run_id"]
        if rid in seen_ids:
            raise ValueError(f"Duplicate run_id in ledger: {rid!r}")
        seen_ids.add(rid)

        prior = entry.get("prior_excluded", 0)
        items = entry.get("panel_items", 0)
        if items > 0 and prior < min_next_excluded:
            raise ValueError(
                f"Non-monotonic exclusion count in {rid!r}: prior_excluded={prior} < {min_next_excluded}"
            )
        if items > 0:
            min_next_excluded = max(min_next_excluded, prior + items)

        if entry.get("cost_usd") is not None:
            total_cost += float(entry["cost_usd"])
        total_flops += float(entry.get("added_training_flops", 0.0))
        dec = entry["decision"]
        by_decision[dec] = by_decision.get(dec, 0) + 1

    return {
        "runs": len(entries),
        "by_decision": by_decision,
        "cumulative_excluded_items": min_next_excluded,
        "total_cost_usd": round(total_cost, 4),
        "total_added_training_flops": total_flops,
    }


def append_entry(path: Path, entry: LedgerEntry | dict[str, Any]) -> dict[str, Any]:
    """Validate and append a new run record to ``path``, enforcing ledger invariants."""
    record = entry.to_dict() if isinstance(entry, LedgerEntry) else dict(entry)
    validate_entry(record)
    existing = load_ledger(path)
    check_ledger([*existing, record])
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n"
    with target.open("a", encoding="utf-8") as handle:
        handle.write(line)
    return record


def render_ledger_markdown(
    entries: Sequence[dict[str, Any]],
    *,
    title: str = "Experiment Ledger",
) -> str:
    """Render a deterministic Markdown overview table and notes from ledger entries."""
    summary = check_ledger(entries)
    lines = [
        f"# {title}",
        "",
        f"Total runs: **{summary['runs']}** · "
        f"Cumulative excluded panel items: **{summary['cumulative_excluded_items']:,}** · "
        f"Observed cost: **{summary['total_cost_usd']:.2f} USD**",
        "",
        "| Run | Date (UTC) | Decision | Metric | Delta | 95% CI | Panel | Excluded | Cost (USD) |",
        "|---|---|---|---|---:|---|---:|---:|---:|",
    ]
    for e in entries:
        ts = e.get("timestamp_utc", "")[:10]
        delta_s = f"{e['delta']:+.6f}" if e.get("delta") is not None else "—"
        ci = e.get("ci_95")
        ci_s = f"[{ci[0]:+.6f}, {ci[1]:+.6f}]" if ci is not None else "—"
        cost_s = f"{e['cost_usd']:.2f}" if e.get("cost_usd") is not None else "—"
        lines.append(
            f"| `{e['run_id']}` | {ts} | {e['decision']} | {e.get('metric_name', '')} | "
            f"{delta_s} | {ci_s} | {e.get('panel_items', 0)} | {e.get('prior_excluded', 0)} | {cost_s} |"
        )

    lines.extend(["", "## Run summaries", ""])
    for e in entries:
        lines.append(f"### `{e['run_id']}` ({e['decision']})")
        lines.append("")
        lines.append(f"- **Question:** {e['question']}")
        if e.get("hypothesis"):
            lines.append(f"- Proposal SHA-256 `{e['hypothesis']['proposal_sha256']}`")
        if e.get("protocol_path"):
            lines.append(f"- **Protocol:** `{e['protocol_path']}`")
        if e.get("bundle_sha256"):
            lines.append(f"- **Bundle SHA-256:** `{e['bundle_sha256']}`")
        if e.get("result_sha256"):
            lines.append(f"- **Result SHA-256:** `{e['result_sha256']}`")
        if e.get("notes"):
            lines.append(f"- **Notes:** {e['notes']}")
        lines.append("")

    return "\n".join(lines)
